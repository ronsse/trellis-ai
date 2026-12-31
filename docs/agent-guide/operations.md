# Operations Reference

Complete CLI and Python API reference for the Trellis.

All CLI commands support `--format json` for machine-readable output. Use `--format json` when calling from scripts or agent tool adapters.

**Database driver errors (#1364).** The Postgres document, trace and event-log stores raise a driver (psycopg) error as `StoreDriverError`, a `StoreError` whose message is `<Store> <operation> failed: <class>`, for example `Document store get failed: OperationalError`. Opening any store built on the shared Postgres base (its pool and its schema) raises the same way, as `<Store> open failed: <class>`; the registry opens a store on first use, so a database that is down fails inside whichever command first touches it. It never carries the driver's text, which can quote a DSN, a host or row values; the driver's error stays on `__cause__` for logs. Every command exits 5 (`EXIT_STORE`) for it under both formats, and REST answers with `code: "store_error"`, at 503 when `retryable` is true and 409 when it is false, so an SDK client gets `TrellisServerError` (retry) or `TrellisClientError` (do not retry) to match. The JSON (CLI and REST) adds `store`, `error_class` (the driver class name) and `retryable`: `false` for `ProgrammingError`, `IntegrityError`, `DataError` and `NotSupportedError` and their subclasses, where the same call cannot succeed until the cause is fixed, and `true` otherwise (a lost connection, a pool timeout). Text output says whether retrying can help. Any other `StoreError` keeps HTTP 500. The SQLite stores still raise `sqlite3` errors unmapped, and the reads and writes of the graph, pgvector and API-key stores are not covered (opening them is).

---

## Admin Commands

### `trellis admin init`

Initialize Trellis stores and configuration.

```bash
trellis admin init [--data-dir PATH] [--force] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--data-dir` | `$TRELLIS_DATA_DIR`, else `data/` in the config dir (`$TRELLIS_CONFIG_DIR`, else `~/.trellis`) | Custom data directory path |
| `--force` | `false` | Overwrite existing config |
| `--format` | `text` | Output format |

`init` writes the data directory into `config.yaml` as `data_dir`. Every surface that opens the stores (CLI commands, `admin health`, the MCP server, the REST API and the capture sweep) reads it from there first, then from `$TRELLIS_DATA_DIR`, then uses `data/` in the config dir. With `--force`, the `--data-dir` default above applies: `init` does not read the `config.yaml` it replaces.

When `config.yaml` exists and `--force` is not given, `init` leaves the file alone. If the `stores/` directory in that data directory is missing, `init` recreates it and reports `"stores_created": true`. That is the fix when the stores were never created. The message names the `data_dir` key when that key supplied the path: if the stores were moved or restored, change `data_dir` to where they are now, because `init` without `--force` creates an empty `stores/` at the configured path and exits 0.

`config.yaml` is read strictly. The top-level keys it accepts are `knowledge`, `operational`, `embeddings`, `retrieval`, `llm`, `classify`, `learning`, `data_dir`, `default_domain`, `default_agent` and `format`, plus any key starting with `x-`. An unknown key, a store name its plane does not have, a store placed under the other plane, or the removed flat `stores:` block raises `ConfigError` naming the file and each offending entry: the CLI exits 5 (`EXIT_STORE`), REST answers 409 `config_error` when it surfaces in a request, and the API refuses to start. Keys are echoed only when they are plain names. A plane DSN env var (`TRELLIS_KNOWLEDGE_PG_DSN` or `TRELLIS_OPERATIONAL_PG_DSN`) that no store of that plane reads logs a `registry_plane_dsn_unused` warning once per process.

**JSON output (success):**

```json
{"status": "initialized", "config_dir": "/home/user/.trellis", "data_dir": "/home/user/.trellis/data", "next_steps_doc": "docs/getting-started/setup-decisions.md"}
```

**JSON output (already exists):**

```json
{"status": "exists", "config_dir": "/home/user/.trellis", "data_dir": "/home/user/.trellis/data", "stores_created": false}
```

### `trellis admin health`

Check health of Trellis stores. Read-only: it resolves each store's backend from `config.yaml` without building the store, so it makes no network connection and creates no file. A SQLite store file that exists is opened read-only (`mode=ro&immutable=1`: it is never created, takes no lock, and leaves no `-wal` or `-shm` file beside it) and must read as a database.

```bash
trellis admin health [--require-stores] [--format text|json]
```

**Exit codes.** `0` unless a store file is damaged or cannot be opened, in which case `5` (`EXIT_STORE`) in both formats. A file that exists but is not a database (random bytes, a truncated or mangled file, a schema that is not valid text) is `DAMAGED` in text output and listed in a `damaged` object in JSON (`{"documents.db": "not a valid SQLite database"}`, absent when nothing is damaged); its `.db` key stays `true`, because the file is there. A path that is there but cannot be opened read-only (a file this user may not read, a directory, a symlink loop, a symlink whose target is missing) is reported the same way as `could not be opened read-only` and also exits `5`, so a monitor that runs as a different user from the store's owner gets `5`, not `0`. A missing store file exits `0`, because `admin init` creates none; pass `--require-stores` to exit `5` when any SQLite store file is missing, for a monitor that runs against a deployment already in use. A store on another backend has no `.db` key and is never a failure. An empty file is a valid empty database.

**What the probe does not catch.** It reads each file's first page, so it finds a file that is not a database, not corruption deeper in one. A file truncated by less than a page, a good first page with the rest zeroed, and a good main file beside a garbage `-wal` all read healthy (an immutable open ignores the `-wal`).

**It holds no lock, so a read beside a writer can be wrong.** Holding no lock is what keeps the probe from touching a live store, and it means a checkpoint or `VACUUM` rewriting pages mid-read can make a healthy file fail once. A failed read is retried up to 3 times, 0.1 s apart, and a file is reported damaged only if every attempt fails; a healthy file costs one. That lowers the rate and does not remove it, so a single `5` from a store that is being written is worth one repeat run before acting. In one bounded stress against a synthetic WAL file (a single hammering writer at a time, about 15 s per run: automatic checkpoint, truncating checkpoint, schema churn, and three runs of `VACUUM`), about 661,000 probes saw 309 failed reads on healthy files, and one probe, under the `VACUUM` writer, still reported damage after its three attempts. That is a measurement of that run, not a guarantee.

**JSON output** (knowledge plane on Postgres, operational plane on SQLite):

```json
{
  "config": true,
  "data_dir": true,
  "stores_dir": true,
  "events.db": true,
  "traces.db": false,
  "backends": {
    "document": "postgres",
    "graph": "postgres",
    "vector": "pgvector",
    "event_log": "sqlite",
    "trace": "sqlite"
  }
}
```

`backends` is always present and names the configured backend of each store health reports on: `document`, `graph`, `vector`, `event_log` and `trace`. The blob, outcome, parameter, tuner_state and api_key stores are not reported. Only a `sqlite` store gets a `.db` key, and `false` means its file does not exist. That file is the store's `db_path` when `config.yaml` sets one, otherwise the key's name under the stores directory. `trellis admin init` creates no store files: each is created the first time its store is used, so `false` is normal on a fresh install. A store on any other backend has no `.db` key, and text output lists it as, for example, `postgres (not checked)`. A value that names no registered backend (a typo, `null`, or a DSN written where a name belongs) is `null` in `backends` and `unknown backend (not checked)` in text output; health never prints the value. Health opens no connection, so it cannot tell you whether that store is reachable.

When `TRELLIS_DATA_DIR` is set and names a different directory from the `data_dir` in `config.yaml`, the key wins and health says so: JSON output gains a `data_dir_disagreement` object (`in_use`, `in_use_from`, `ignored`, `ignored_from`) and text output prints the same two paths under the table. The field is absent when the variable is unset or names the same directory, however it is spelled (trailing slash, symlink, `..`). The same disagreement logs a `registry_data_dir_env_ignored` warning on stderr once per process, naming the `data_dir` key and both paths; it never changes an exit code or a command's stdout. The comparison does not expand `~`, because nothing that opens the stores does.

### `trellis admin stats`

Show store counts.

```bash
trellis admin stats [--format text|json]
```

**JSON output:**

```json
{"status": "ok", "traces": 42, "documents": 15, "document_rows": 37, "nodes": 23, "edges": 31, "events": 127}
```

`documents` counts **whole documents** and reconciles with
`GET /api/v1/documents`' `total`; `document_rows` counts **every stored row**,
including the `<parent>#chunk-N` fragments corpus ingestion writes, and
reconciles with `GET /api/v1/documents?include_chunks=true` (#412). The same
two keys are returned by `GET /api/v1/stats`, field for field.

> **Breaking, since #451:** `documents` used to be the row count. A consumer
> that wants that number reads `document_rows`. Nothing errors on the change —
> a reader that is not updated silently reports a different population.

### `save_knowledge` link-or-mint and extractor alias binding (`TRELLIS_KNOWLEDGE_LINK_OR_MINT`)

**Off by default, and off until the serving readout.** Set `TRELLIS_KNOWLEDGE_LINK_OR_MINT=1`
(or the `knowledge_link_or_mint` setting) to turn it on. A minted `domain:<slug>` node is something
graph seeding resolves, so turning it on changes which packs seed the graph axis; the design is in
[`adr-knowledge-link-or-mint.md`](../design/adr-knowledge-link-or-mint.md). Off, every surface
writes and replies exactly as before (`tests/unit/mcp/test_knowledge_link_or_mint_differential.py`
pins that against a golden captured from `main`). On:

- **`save_knowledge` mints a missing domain.** `properties.domain` is normalised to a slug
  (NFKC, case-folded, runs of letters and digits joined by `-`, the form trace extraction uses). If
  `domain:<slug>` does not exist it is created as a `Concept` through the executor, then the note is
  linked to it with `appliesTo`. The reply gains `Domain minted: domain:<slug>`. A `domain:`
  prefix is stripped first (`domain:finance` mints `domain:finance`), and a value carrying another
  namespace prefix (`tool:x`) mints nothing. A value with no letters or digits, or a mint a policy
  denies, also mints nothing; all of these count as unresolved. The mint is a create-if-absent
  (`entity.create` with `if_absent`) that also carries a key derived from the domain id, and the
  graph is checked immediately before it is written, so it does not replace the properties of a
  `domain:<slug>` node that already exists, including one a trace wrote a moment earlier; a node
  that is there by the time the write runs is linked to and not reported as minted. The key
  protects a retry or a serial save. The write is conditional on the id still being absent
  (`create_node_if_absent`), so a node that appears between the check and the write is kept, never
  replaced. That insert is atomic on SQLite and Postgres; on the Bolt backends (Neo4j, ArcadeDB) it
  is one statement without a uniqueness constraint, so two saves truly concurrent there can both
  write the same `minted_by` and possibly another spelling of the name.
- **A same-named note is attached to, not duplicated.** If the normalised name already resolves (via
  its `name` alias) to a current, semantic, non-namespaced node of the same `entity_type`, no node
  is created. An attach **writes no caller properties**, so naming a note cannot archive it
  (`lifecycle`), noise-tag it (`content_tags`) or change what it is. The only *property* write is
  one `entity.update` that appends the new evidence document id to the node's `document_ids` and
  sets `evidence_ref` when the node has none; nothing to add means no such write. The caller's
  `domain` and `relates_to` links still run, so an attach can still mint a `domain:<slug>` node and
  add `appliesTo` and `relates_to` edges from the existing note. The reply starts `Entity
  exists: <id> ... attached, not created`. `supersedes=` always creates.
- **`relates_to` resolves raw ids through external aliases.** After the existing id, slug and name
  resolution, a value is tried as a raw id under `dbt`, `openlineage_dataset`, `openlineage_job` and
  `unity_catalog`, or as `<source_system>:<raw_id>` for any other system. Two nodes claiming one raw
  id is ambiguous and links nothing. Raw ids are matched verbatim except for `unity_catalog`, whose
  identifiers are case-insensitive: `Main.Sales.Orders` and `` `main`.`sales`.`orders` `` find the
  node bound as `main.sales.orders`. A resolved reference is reported by position
  (`Resolved relates_to (position 1) -> <node id> (...)`), not by the text typed.
- **Unresolvable references are reported by count and position.** One line, only when something is
  unresolved: `Unresolved: 2 of 3 references (positions 1, 2) - not linked`. References are
  `relates_to` (when given) and then each domain value, in order. The caller's text is not echoed.
- **Extraction binds external identities.** `result_to_batch(..., bind_identity=True)` (the CLI
  `ingest dbt-manifest`, `ingest openlineage`, `extract refresh` and demo call sites read the knob)
  emits a bind-if-absent `alias.upsert` after each entity that carries
  `EntityDraft.aliases`, and passes the result's tier on every edge as `extractor_tier`. dbt binds
  `unique_id` under `dbt`; OpenLineage binds `namespace/name` under `openlineage_job` or
  `openlineage_dataset`; a JSON rule binds under its `alias_source_system` (a Unity Catalog
  `catalog.schema.table` id under `unity_catalog`, case-folded and unquoted by the same function the
  lookup uses, needs no other support; space around a dot is ignored, and an empty part such as
  `.a.b` is not a Unity Catalog name and is kept verbatim). `alias.upsert` applies that function to
  any `unity_catalog` `raw_id` before it binds, whoever sent the command, so `Main.Sales.Orders`
  bound directly is found by the same lookup; every other system's id is bound as given. A bound pair is never
  rebound, and an alias for an entity whose create did not land is refused. The REST extraction
  routes and the memory and trace ingest hooks do not bind aliases.

### The loop text has one source, and the grading trailer (`TRELLIS_GRADING_TRAILER`)

The retrieve / record / grade loop used to be restated by hand in the MCP server instructions, the
packaged prompts (`system.md`, `claude-md.md`, `agent-rule.md`), the `trellis-loop` skill and the
pack footers, and the copies drifted. `trellis_wire.loop_text` now holds the text as named fragments
and renders each of those surfaces. It lives in `trellis_wire` (stdlib only) so the SDK, which cannot
import `trellis`, reads the same fragments as the server.

- **Python surfaces read the fragments at import** (`mcp/app.py` for the server instructions,
  `retrieve/formatters.py` and `trellis_sdk/_format.py` for the footers).
- **The files the wheel ships are generated.** `python scripts/generate_loop_text.py` rewrites
  `src/trellis_cli/prompts/{system,claude-md,agent-rule}.md` and
  `src/trellis_cli/skills/trellis-loop/SKILL.md`; `--check` exits 1 and names any that differ.
  `tests/unit/test_loop_text_generated.py` runs that comparison, the way `openapi-check` pins the
  spec, so editing a shipped file by hand, or a fragment without running the script, fails the suite.
- **The text changes only on purpose.** Moving to a single source changed nothing a client reads:
  every rendered surface was byte-identical to the build before it existed.
  `tests/unit/mcp/test_loop_text_surfaces.py` pins each one (server instructions, tool descriptions,
  prompts, skills, footers, and the `get_context` / `search` / `get_items` replies) against
  `tests/unit/mcp/golden/loop_text_surfaces.json`, first captured from the old code and edited by
  hand since; the code it checks cannot regenerate it. A change to the wording is a change to
  `loop_text.py` made together with a hand-edited golden in the same change, and says so in the PR.
- The tool docstrings (`record_feedback` among them) and the other two packaged skills are not
  generated; the golden pins them.

**The grading trailer** is one line appended to a pack reply (`get_context`, `search`, the sectioned
and index forms, an empty pack, and `get_items` when it is given a `pack_id`), naming the pack and the
minimal grading call (`rating` included, since a call without one has the server derive it from the cited ids):

```markdown
*Grade this pack: `record_feedback(pack_id="01HABCDEF...", rating=..., helpful_item_ids=[...], unhelpful_item_ids=[...])`.*
```

**Off by default, and off until the serving readout.** Set `TRELLIS_GRADING_TRAILER=1` (or the
`grading_trailer` setting) to turn it on; it applies to the MCP surface only. Off, every reply is
byte-identical to before. The line carries no caller text: `get_items` takes its `pack_id` from the
caller, so the trailer is added only when the id is a well-formed pack id (26 characters of the ULID
alphabet) and is otherwise omitted. It is wrapped whole, so a failure assembling it returns the reply
unchanged rather than failing the retrieval. The settings registry marks the knob `caution`: the
text is part of what an agent reads.

**Which server instructions are sent (`TRELLIS_MCP_INSTRUCTIONS`).** The `initialize` instructions
are the only guidance a hosted or remote client receives, so an operator who wants Trellis consulted
only when the user asks cannot say so from a client-side file. `TRELLIS_MCP_INSTRUCTIONS` chooses the
text:

| Value | Instructions sent |
|-------|-------------------|
| `loop` (default; unset or blank) | The retrieve / record / grade loop, byte-identical to before the knob existed. |
| `on_request` | Use the tools when the user asks for memory to be consulted or saved (what Trellis knows, a check of prior work, something to record or save), not as an automatic step of every task or of a dispatched subagent. Keeps the reference a caller needs once asked: `get_context` arguments and pack shape, the `save_experience` step shape, grading by item ids with `propose_correction`, `save_memory`, `find_entity` / `get_graph`. |

Case and surrounding space are ignored. The value is read once, when the server is built, and is not a
settings-store entry: the text goes out once per session, so a live override could not reach an open
one. An unrecognised value does not stop the server: it sends `loop` and `trellis-mcp` logs a
`mcp_instructions_env_unrecognised` warning naming the variable, never the value, once logging is on
stderr. Only the instructions change; no pack, ranking, tool description or tool behaviour does, and the
packaged prompts, skills, hooks, pack footers and grading trailer are untouched. Both texts live in
`trellis_wire.loop_text` (`mcp_instructions(mode)`); `on_request` is pinned by
`tests/unit/mcp/golden/mcp_instructions_on_request.txt`.

### Per-key access log (`trellis admin access-log`, `GET /api/v1/access-log/keys`)

Answers "what did this key read, and when did it last run?" from `access.key_read`
events. **Off by default**: set `TRELLIS_ACCESS_LOG=1` (or the `access_log` setting) to turn
it on. Read the retention paragraph below first. When on, one row is written per
authenticated read by an API key:

- **REST:** any `GET` under `/api/v1/` and `POST /api/v1/packs` and `/api/v1/packs/sectioned`,
  when the answer is 200. A 403, 404 or 422 returned nothing and records nothing.
- **MCP:** each tool registered at the `read` scope (`tests/unit/mcp/test_access_log.py`
  pins the list against the server modules). A tool that raises records nothing.

Payload: `{key_id, surface, route, item_count, item_ids, item_ids_truncated}`. `route` is the
matched route template (`GET /api/v1/documents/{doc_id:path}`) or the MCP tool name, never
the raw path. `item_ids` keeps the first 25 ids; `item_count` counts the ids the boundary
could name, so a cut is visible (`item_ids_truncated`): on REST the items in the answer's body,
on MCP the pack ids the answer printed. A row carries no document text, no query or intent text and
no secret.

**Which ids, and where they come from.** No id is read out of an answer's text.

- *REST* reads ids from an allowlist of item-serving routes, each with an exact path to its
  id field, keyed on the route template (`ITEM_ROUTES` in `trellis_api/access_log.py`):
  `GET /search` (`results[].doc_id`), `POST /packs` (`items[].item_id`),
  `POST /packs/sectioned` (`sections[].items[].item_id`), `GET /documents/{doc_id:path}`
  (`document.doc_id`), `GET /graph/search` (`results[].entity_id`),
  `GET /entities/{entity_id:path}` (`entity.node_id`), `GET /traces` (`traces[].trace_id`) and
  `GET /traces/{trace_id}` (`trace.trace_id`). Every other route records `item_count: null`
  and no ids, as does an allowlisted route whose answer is over 1 MiB, is not JSON, or does
  not have the expected shape. An empty list is a real `0`; `null` means unknown.
- *MCP* tools name the ids they served from the structured pack or items they already hold,
  so no tool's output changes. A pack tool (`get_context`, `get_sectioned_context` and the tools
  built on them) names its answer's ids after formatting and keeps only those the answer prints
  as `` `id` ``, because a formatter stops listing items when its token budget runs out and
  an id the reader never received is not logged. This looks known ids up in the answer;
  it does not read ids from it. Known bound: the whole answer is searched, so a pack item's id
  quoted in backticks anywhere in it counts as printed even if that item's own entry was cut.
  An item's body can do this, and so can the caller's own `intent` or a section name, with no
  document involved. `item_count` and `item_ids` can therefore name ids the answer never
  listed; they never name an id outside the pack. `get_items` names the ids
  its formatter reports it served (`note_served_items`). `get_file_context`,
  `get_lessons`, `get_graph`, `find_entity` and `query_observations` do not name ids and record `item_count: null`.

A call with no key id records nothing: auth mode `off`, an anonymous call, the legacy shared
secret, and stdio.

```bash
trellis admin access-log --hours 168 --format json
trellis admin access-log --key-id <id>
```

One entry per key that read inside the window: `reads`, `items_returned`, `by_surface`,
`last_read_at`, plus the key's current `name` and `revoked` flag read from the key store (the
store is never written). A key with no read inside the window is absent. Exit codes: 0, 2 for
`--hours` outside (0, 2160], 5 for a store failure, in both formats.

The scan reads at most 5000 rows. `truncated` is `true` when it bit and `note` says what that
means. In an all-keys answer a key missing from the list **may still have been used** in the
window; `--key-id` asks the store for that key's own rows, so a quiet key is not hidden behind
a noisy one. `GET /api/v1/access-log/keys?hours=&key_id=` returns the same document; it needs
the `admin` scope and an `external` key is refused. A read through it is itself logged for the
key that made it.

**How rows are written.** A read never waits for its row. After the response has been sent
(REST) or the tool has returned (MCP), one entry is put on a bounded in-process queue that a
single daemon thread drains; the thread does the parsing of REST bodies and the store write.
A pack tool's id search runs on the tool's own worker thread (about 1 ms for 50 ids in a 64 KB
answer). The one store call on the request path is the knob itself: `access_log_enabled` reads
`settings.json` once per keyed read, on the event loop on both surfaces (about 50 microseconds
with no settings file; a populated one was not measured); nothing else touches a store before
the answer is sent. The queue holds
at most 1024 entries and 16 MiB (an entry is charged its answer size plus 512 bytes, the
cost of its row), and a full queue drops the read and counts it. Shutdown drains for at most 2
seconds and never holds up exit. A slow or hung store therefore delays rows, not reads.

**It is advisory.** The step is wrapped whole, so a read never fails because it could not be
logged. When reads go unrecorded (the queue was full, or the store write raised) the process
emits one `access.log_failed` event as soon as the store can next take a write, at most once a
minute, carrying `{surface, error_type, dropped_reads, failed_reads}` and a `warning` log
line. The report shows `failure_signals`, the count of those events (rate limited, so not a
count of reads), and `dropped_reads` / `failed_reads`, the sums of the counts they carry: lower
bounds on the reads that went unrecorded, since a process that died first never wrote its count.

**Retention: there is none.** Nothing in this repository deletes events (the event log has no
prune; `RETENTION_PRUNED` archives documents). Rows accrue without bound. Measured on SQLite a
row is about 1.6 KB, so 1,000 keyed reads a day is about 590 MB a year. This is why the log is
off by default; turn it on knowing the volume you will keep.

**Not covered.** The UI events tab (`list_events`, `trellis_api/routes/explore.py`) and the
base `EventLog.get_event` read events without a type filter: with the log on, the events tab's
newest rows include access rows, and viewing it adds rows for the key that views it. Neither
was changed. Three more readers count events without a type, so access rows
inflate two of them: `GET /api/v1/stats` (`events`, `trellis_api/routes/admin.py`) and
`trellis admin stats` (`trellis_cli/admin.py`) report a total that includes access rows, and
the readiness probe in `trellis_api/routes/health.py` calls `event_log.count()` as a liveness
check, which is unaffected in meaning. The other aggregate readers filter by type, and
`tests/unit/test_access_log_event_readers_rule.py` pins the ones it names.

**Knob parsing.** `access_log` follows the `write_config` convention for a default-off flag:
only `1`, `true`, `yes` and `on` (any case) turn it on; `0`, an empty value, `n`, `f`,
`disabled` or any other spelling reads off. Like every `write_config` field it is stamped into
`write_provenance.env_flags` on every event, so `env_flags_digest` changes once for every
process after the build that adds it, whatever the flag's value. The digest is read only by
the provenance stamp and `trellis admin` (`write_provenance.py`, `admin.py`); holdout assignment
hashes the pack id, so no holdout arm is affected.

### `trellis admin backup`

Copy the SQLite stores to a directory while they are in use, and dump the Postgres
stores with `pg_dump`.

```bash
trellis admin backup --output DIR [--skip-postgres] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--output` | (required) | A new directory, or an existing empty one. A non-empty directory or a file is refused (exit 2) before any store is read, so two backups never mix. |
| `--skip-postgres` | off | Leave the `postgres` and `pgvector` stores out on purpose, for a host with no `pg_dump` (for example the API container). Each is reported `skipped` with reason `skip_postgres_flag`, no DSN is read and no dump runs. The choice does not make the run `incomplete` or an error; anything else left uncopied (a neo4j graph, a non-empty local blob directory) still does. **It also turns off the check that a run which copied nothing is an error** (see Exit codes): with the flag, a run where every SQLite store file is missing, such as one pointed at the wrong `data_dir`, still exits `0` as long as a Postgres store was skipped. That is intended, since a fresh team stack has Postgres stores and no SQLite files, but it means `0` no longer says that anything was copied; read `status` per store in the manifest. |
| `--format` | `text` | Output format. The exit code does not depend on it. |

**Do not copy the `.db` files with `cp`.** The SQLite stores run in WAL mode: a write is acknowledged once it is in the `-wal` file, and the main file lags behind until a checkpoint. A `cp` of the main file while a server runs drops those writes, and the copy still passes `PRAGMA integrity_check`, so nothing flags the loss. `admin backup` copies each store with SQLite's online backup API (`sqlite3.Connection.backup`), which reads one consistent snapshot of that store and is safe beside a running writer. Each copy is a single self-contained file with no `-wal` / `-shm` beside it.

**What is copied.** The set of stores comes from the same resolution the rest of Trellis uses (`config.yaml` and the registry), not from a filename glob, so a store with an explicit `db_path` is found. Under `OUTPUT/stores/`:

- one `.db` file per configured SQLite store that exists: `traces.db`, `documents.db`, `graph.db`, `vectors.db`, `events.db`, `outcomes.db`, `parameters.db`, `tuner_state.db` and `api_keys.db`;
- `policies.json` when the policy file exists;
- `feedback/pack_feedback.jsonl` when the feedback audit log exists.

`OUTPUT/manifest.json` records, per store, the file, its size in bytes, the row count of every table (virtual-table shadow tables such as the full-text index's are left out), the `PRAGMA integrity_check` result of the **copy**, and the Trellis version and commit that wrote it. The JSON printed by `--format json` is the same document plus `output`.

**What is not copied, and how it is reported.** Nothing is skipped silently:

- A store on a backend other than SQLite or Postgres (for example `neo4j`, `arcadedb`) has status `skipped`. Use that backend's own tool: `neo4j-admin database dump` for Neo4j, ArcadeDB's `BACKUP DATABASE` command. A `null` event log has nothing to copy and is `not_applicable`, not a gap.
- A local blob directory with files in it is `skipped`: this command does not copy the tree. Copy `stores/blobs/` with your file tooling, or rely on S3 bucket versioning for the `s3` backend.
- `not_copied` lists every other entry under the stores directory, such as the JSON state files (`settings.json`, `advisories.json`, `schedule.json`) and any other directory. They are not copied, only named. `config.yaml` and `learning_params.yaml` live in the config directory, outside it, and are never copied: back them up yourself, because the restore below needs the `data_dir` line in `config.yaml`.

**Postgres stores (`postgres` and `pgvector` backends).** Each distinct database is dumped once with `pg_dump --format=custom` to `OUTPUT/postgres/postgres-<planes>.dump`, where `<planes>` names the planes whose stores share that DSN (so the knowledge plane's document, graph and vector stores are one `postgres-knowledge.dump`, and a separate operational database is `postgres-operational.dump`). Restore a dump with `pg_restore` (see below), not by copying it into the data directory. `pg_dump` must be on `PATH` and at least as new as the server.

- **The connection string never appears on a command line, in the output, in a log line or in the manifest.** It is read from the store's `dsn` or its plane's environment variable (`TRELLIS_KNOWLEDGE_PG_DSN`, `TRELLIS_OPERATIONAL_PG_DSN`), split into the libpq environment variables (`PGHOST`, `PGPORT`, `PGUSER`, `PGDATABASE`, `PGPASSWORD`, and the others a URL or keyword string can carry) and handed to `pg_dump` through its environment; the process arguments hold only the tool, `--format=custom`, `--no-password` and `--file`. Error text from `pg_dump` is stripped of the password before it is shown. A DSN that carries a parameter the command does not translate is refused by parameter name, never by value.
- **The DSN is read by libpq's own parser** (`psycopg.conninfo.conninfo_to_dict`), so it means to the dump what it means to a connection: an unencoded `?` or `#` in a password, quoting and escapes in a `key=value` list and a multi-host URI all resolve the same way. This needs `psycopg` (`pip install "trellis-ai[cloud]"`), which the Postgres stores need anyway; without it the dump is `failed` with that reason. libpq's own parse errors quote part of the string, so none of that text is shown. A parameter libpq does not recognise is reported without its name: libpq splits a `key=value` list at every space, so a password with an unquoted space reads as an unknown option, and its name would be a piece of the password. Only a real libpq keyword that `pg_dump` cannot take (for example `keepalives`) is named. Every secret-bearing parameter (`password`, `sslpassword`) is removed from `pg_dump`'s error text; a secret shorter than 4 characters is removed only where it stands alone (`password=a`, `"a"`), so a one-character password does not turn every `a` in the error into `[redacted]`.
- **The child's environment holds no inherited `PG*` variable.** It is this process's environment minus every variable starting `PG`, plus the ones the DSN names, so a stray `PGHOSTADDR`, `PGSERVICE`, `PGPASSFILE` or `PGOPTIONS` cannot redirect or reconfigure the dump. This process's own environment is not changed.
- **A dump is bounded.** One that runs past an hour is killed, its partial file removed, and the store is `failed` with reason `timeout`.
- **A missing `pg_dump` is its own status, `tool_missing`,** reported per store with the install hint. It is not `skipped` and it is not folded into `failed`, so a host that simply lacks the tool reads differently from a dump that broke. A Postgres store with no DSN configured, or whose dump fails (server unreachable, bad credentials, version mismatch), is `failed`; a partial file is removed.
- The dump is `pg_dump`'s own single-transaction snapshot of that database, so a database is consistent with itself; two databases are dumped one after the other, as the SQLite stores are.
- A backup run from a host that lacks the SQLite files (for example one that only reaches the Postgres server) reports those stores as `absent`; it is not an error to omit them there.

**Exit codes.** `0` only when every configured store was copied or dumped and its SQLite copy passed `integrity_check`. `5` when a store failed (`status: error`), when a dump tool is missing (`status: error`), when something was skipped (`status: incomplete`), or when no store file or dump was produced at all (a wrong data directory looks like this; `--skip-postgres` turns that last check off, as the option table says). `2` when `--output` is refused. A backup that left data out never exits `0`.

**The stores are copied one after another**, so the set is not a single instant. Each store is internally consistent; documents and events written between the first and last copy may not line up across stores. Stop the writers (the API, the MCP server, the capture sweep) first if the stores must agree with each other.

**The output holds every memory and the API-key hashes.** The directory is created `0700` and each file `0600`. Keep it that way, and keep it off shared storage.

#### Restoring a backup

There is no restore command: a restore is placing files while nothing is writing to them. A Postgres dump is loaded with `pg_restore` instead, against the server that is to hold the data, for example `pg_restore --clean --if-exists --no-owner -d <database> OUTPUT/postgres/postgres-knowledge.dump` (put the connection through `PG*` environment variables from your secret store, not on the command line).

1. **Stop every process that opens the stores:** the API, the MCP server (including the HTTP container), the capture sweep and any scheduled job. A running server keeps the old files open and goes on writing to them.
2. **Choose the target data directory** and make sure `OUTPUT/stores/` goes to `<data_dir>/stores/`. For an in-place restore, move the damaged `stores/` aside first rather than deleting it.
3. **Copy `OUTPUT/stores/*` into `<data_dir>/stores/`**, then delete any `*.db-wal` and `*.db-shm` left beside a store you replaced: a stale `-wal` belongs to the old file and must not be applied to the restored one. If `config.yaml` gives a store an explicit `db_path`, copy that store's `.db` to that path instead, since the registry reads that path and not `stores/`.
4. **Point Trellis at the target through `config.yaml`.** `trellis admin init` writes the data directory into `config.yaml` as `data_dir`, and a `data_dir` in `config.yaml` beats `$TRELLIS_DATA_DIR`: `StoreRegistry.from_config_dir` takes the environment variable first, then overwrites it with the config value when one is set. So exporting `TRELLIS_DATA_DIR=/restore/target` on a host whose `config.yaml` already names a `data_dir` changes nothing: every surface keeps opening, and writing to, the original stores, and the restored copy sits unread. Edit `data_dir` in `config.yaml` to the target (or remove the line and use the environment variable), and confirm with the drill below: `admin stats` must show the restored counts, not the old store's.
5. **Start the writers** once the drill below passes.

#### Restore drill

Run this against a scratch directory before you need it, and again after changing the backup job. It touches only the scratch directory.

```bash
SCRATCH=$(mktemp -d)
export TRELLIS_CONFIG_DIR="$SCRATCH/config"   # a scratch config, not the real one
unset TRELLIS_DATA_DIR
trellis admin init --data-dir "$SCRATCH/data"
cp -r OUTPUT/stores/. "$SCRATCH/data/stores/"
trellis admin stats --format json
trellis retrieve search "<a word you know is stored>" --format json
```

Compare `admin stats` with the table counts in `OUTPUT/manifest.json`. `traces` is the `traces` table of `traces.db`, `events` the `events` table of `events.db` and `document_rows` the `documents` table of `documents.db`: each must be equal. `nodes` and `edges` count only the current version of each row, while the manifest counts every row of the `nodes` and `edges` tables, superseded versions included, so they may be lower than the manifest and never higher. The search must return a document you know was stored. A restore that opens but is short of rows, or answers from an empty store, is a failed drill.

### `GET /api/v1/loops`

Is each curation / learning loop actually doing anything? Admin scope,
REST-only — no CLI wrapper. Reads existing events only
(`trellis.ops.loop_health.summarize_loop_health`), plus one documented
live read of `TunerStateStore.list_proposals(status="pending")` for the
tuner row's backlog size.

Seven rows, in nightly-cycle order: `noise_demotion`,
`advisory_generation`, `advisory_fitness`, `learning_candidate_scoring`,
`precedent_promotion`, `tuner`, `feedback_intake`. Each carries
`actuates: bool` and a one-line `what_it_changes`, so a caller can tell
"writes automatically" apart from "sensing only, a human still approves
every change" without reading source.

**Never-run vs ran-and-counted-zero**, the one load-bearing distinction:
a loop with no visible event reports `last_run_at` / `last_status` /
`counters` all `null` — "never run (or ran before this build)". A loop
that ran and found nothing to do reports a real `last_run_at` and a
`counters` dict whose values are legitimately `0`. The two must never
render the same; collapsing them is exactly the failure AGENTS.md's
health-signal rule exists to prevent.

```json
{
  "generated_at": "2026-10-10T23:00:00+00:00",
  "loops": [
    {
      "name": "tuner",
      "description": "Runs a RuleTuner pass over outcomes. The scheduled run always passes --dry-run, so the schedule itself never auto-promotes; learning.auto_promote.enabled only takes effect on a manual `trellis worker tune` run made without --dry-run.",
      "actuates": true,
      "what_it_changes": "The scheduled run writes nothing but pending proposals. Auto-promoting a proposal needs both learning.auto_promote.enabled set AND a manual run without --dry-run; until both hold, every proposal stays pending for a human to run `trellis metrics promote --commit`.",
      "job_name": "tune",
      "last_run_at": null,
      "last_status": null,
      "counters": {"pending_count": 3, "auto_promoted_total": 0}
    }
  ]
}
```

The nightly cycle makes this durable by emitting `CURATE_CYCLE_COMPLETED`
(end of every live `trellis worker curate` run) and `TUNE_CYCLE_COMPLETED`
(end of every live `trellis worker tune` run) — never on a `--dry-run`
pass, which must still write nothing to the EventLog. Both emits are
wrapped whole (AGENTS.md's advisory-step rule): a broken EventLog write
logs a warning but never fails the cycle it is reporting on.

The operator UI's **Loops** tab (`src/trellis_api/static/index.html`)
renders this report: `last_run_at` labelled UTC with relative age, a row
flagged `stale` when that age exceeds 36h regardless of its own
`last_status`, `null` rendered as "Not measured", and a fetch failure
rendered as a visible error rather than a silent empty list.

**Review backlog.** `review_backlog` sizes each kind the Review tab lists,
one row per kind in a fixed order. Each row reads the same source as its
Review section, over a different window: `scan_limit` is the most rows the
count read.

| `kind` | `actionable` | `pending_count` counts | `scan_limit` |
|---|---|---|---|
| `tuner_proposal` | yes | pending tuner proposals | 2,000 proposals |
| `learning_candidate` | yes | promotable candidates in the current artifact with no recorded promote or decline | 5,000 decision events (the artifact itself is read whole) |
| `schema_evolution` | no | distinct candidate ids drafted, in the scanned window (`WELL_KNOWN_CANDIDATE` events; the view lists the newest 200) | 5,000 events |
| `code_proposal` | no | distinct proposal ids drafted, in the scanned window (`PROPOSAL_DRAFTED` events; the view lists the newest 50) | 5,000 events |

`actionable` is true only for the kinds a reviewer resolves in the Review
view. The other two have no resolving action, so their count never
drains. Each row also carries `oldest_pending_at` and
`oldest_pending_age_seconds`, plus `truncated: true` when the read hit
`scan_limit`, which makes the count a floor. On the learning row the cap is
on the newest review decisions read, so `truncated` there means older
decisions were not read and a candidate only they decided counts as
pending: the count is not exact, though the badge still shows it as `N+`.
The learning row's age is the
artifact's `generated_at_utc`, because a candidate carries no timestamp of
its own. A kind with nothing pending reads `0` and a `null` age. A kind
whose count is unknown reads `pending_count: null`, never `0`, and `status`
says why. `not_written` means no learning artifact exists yet, and `reason`
is the artifact code. `unreadable` means the source could not be read;
`reason` is the artifact code or `source_unreadable:<ExceptionType>`.
Tag-rule candidates are not counted, and `trellis analyze health` does not
report these counts.

`GET /api/v1/review/backlog` (admin scope) returns the two actionable rows
alone as `{generated_at, review_backlog}`. It runs no loop report and no
schema-evolution or code-proposal scan. The Review nav badge reads it and
shows the sum of the two counts. A `not_written` row adds 0. An
`unreadable` or `truncated` row turns the total into `N+`.

### `trellis admin migrate`

Report, and explicitly apply, the schema version of each store.

```bash
trellis admin migrate [--apply] [--format text|json] [--no-meta-trace]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--apply` | off | Record the baseline for each store that has no record and run its pending steps. Without it the command only reads. |
| `--format` | `text` | Output format. The exit code does not depend on it. |
| `--no-meta-trace` | off | With `--apply`, skip the meta-Activity that records the run. |

**Explicit only.** Opening a store never records a version or runs a step, in the CLI, the API server or the MCP server: stores still create and upgrade their own tables when they open, as before, and the schema-fingerprint check in `stores/_trellis_meta.json` is unchanged. This command is the only writer of the version record, so a new image started against a database cannot change its schema by itself. `tests/unit/ops/test_schema_migrate_not_on_open.py` pins that on every surface that opens stores, and scans `src/` so nothing else may name the migrator.

**The record.** A table `trellis_schema_migrations` (columns `store`, `version`, `description`, `applied_at`; primary key `(store, version)`) is created in the store's own database by the first `--apply`, and each step's DDL and its version row commit in one transaction, so a failed step leaves the store at the version it had. It lives in the database, so it travels with a backup. A store without a record is read from its table shape: if it has the baseline tables it is version 1, shown as "from shape" (`recorded: false`). A shape that matches no known version is `unrecognized`, refused and never stamped.

**Which stores.** Every SQLite store and every Postgres store (`postgres`, `pgvector`, and the Postgres key, trace, document, graph and event-log stores) in the resolved config. A backend this command does not version (a local blob directory, `neo4j`, `arcadedb`, `s3`) is `unsupported` and is not a failure. A SQLite store with no file yet is `absent`: the report creates no file, and neither does `--apply`. A store is `absent` when none of the tables it creates exist; the stores of one plane share a database, so another store's tables do not count against it. Any table of its own without all of its baseline tables is `unrecognized`, including a leftover that is not a baseline table (a graph database holding only `entity_aliases`, for example). The Postgres inspect reads `pg_catalog.pg_tables` for the current schema, so a view with a store's table name is not mistaken for the store, and a role that lacks privileges on a table still sees it. A Postgres report runs in a read-only transaction, so even a bug in the report cannot write.

**What a run states, per store.** `current` (at the target), `pending` (report mode: steps would run; listed by version), `stamped` (the baseline was recorded), `applied` (one or more steps ran), `absent`, `unsupported`, `unrecognized` and `failed` (the store could not be read, or a step raised; the reason is shown with credentials removed). A build with no step beyond the baseline has nothing `pending`; `--apply` then only stamps the baseline. A second `--apply` changes nothing.

```json
{
  "status": "ok",
  "mode": "report",
  "baseline_version": 1,
  "run_at": "2026-01-01T00:00:00+00:00",
  "stores": [
    {"store": "document", "status": "current", "backend": "postgres",
     "current_version": 1, "target_version": 1, "recorded": false,
     "pending": [], "applied": []}
  ]
}
```

**Exit codes** (the same under both formats): `0` when every store is readable and, with `--apply`, at its target (a pending step in a report is not a failure); `5` when a store could not be read, matched no known shape, or a step failed.

**Governance.** A run with `--apply` records a meta-Activity (analyzer `cli.admin.migrate`) in the graph the way `migrate-graph` does, unless `--no-meta-trace`; a report records nothing. There is no `--dry-run`: the report is the default.

**How it relates to the other two.** `migrate-graph` copies graph *rows* from one backend to another and `migrate-provenance` backfills edge provenance in place; both move data. `admin migrate` versions the *schema* of the store where it already is, and moves no rows. On a Postgres deployment, run it from a host or container that has `psycopg` (`pip install "trellis-ai[cloud]"`); without it the Postgres stores read as `failed` with that reason.

### `trellis admin migrate-graph`

Copy the **current** graph rows (nodes, edges, aliases) from one graph store to another.

```bash
trellis admin migrate-graph --from-config FROM.yaml --to-config TO.yaml \
  [--dry-run] [--max-nodes N] [--continue-on-error] [--format text|json] [--no-meta-trace]
```

Each YAML file holds a single `graph:` block in the shape `recommended-config.yaml` uses. A destination row that already exists is skipped. A re-run therefore adds the rows the destination lacks and nothing else: it does not update a row that changed on the source and does not remove one deleted there, and when nothing is missing it exits `0` with `current_rows_copied` all `0` while the destination keeps its old values. Use a re-run to finish an interrupted copy, not to catch up a destination while the source keeps taking writes.

**What it does not copy.** A clean run is a copy of some current graph rows, not of the store:

- **Closed history is not copied.** Only current rows (`valid_to IS NULL`) are read. A node with three versions arrives with one, so `as_of` reads and `get_node_history` on the destination start at the copy. The run counts the closed rows it left behind (nodes, edges and aliases) with `compact_versions(dry_run=True)` on the source, which deletes nothing. If the source store cannot report that count, `source_version_rows_counted` is `false` and the count is `null`: it is never printed as `0`.
- **Timestamps are not preserved.** `upsert_node`, `upsert_edge` and `upsert_alias` take no clock, so the destination sets each row's timestamps (for example `created_at` and `valid_from`) when it writes the row. Edge and alias ids are new; node ids are kept.
- **Edges and aliases are read through the current nodes.** An edge whose source id, or an alias whose owner id, has no current node is never read, so a run can finish with `status: ok`, `errors: []` and fewer current rows on the destination than the source holds. The stores accept such rows; this page does not say which write paths produce them. The run counts the edges it did not reach (`current_edges_not_reached`: the source's current edge count less the edges the run read, `null` when the source cannot report it). Aliases have no count. An edge whose source is a current node is copied even when its target is not one.
- **Only the graph moves.** Documents, traces, the event log, vectors, blobs and feedback are not moved by this command, and none of them has a migration tool, nor does the policy file (`policies.json`). `trellis admin backup` copies SQLite stores, the policy file and the feedback log to a directory; it does not load them into another backend. `trellis admin reconcile-feedback` replays `pack_feedback.jsonl` rows the configured event log lacks; it writes events and does not move the feedback store. To keep a SQLite store's history intact, leave it on SQLite.

**Source and destination.** The migration writes no rows to the source. Opening a SQLite source still runs its schema setup and sets the journal mode, so a read-only snapshot cannot be the source (the run exits `1` with a traceback). `--dry-run` writes no rows to the destination but does create its database file and schema.

**What a run states.** A run that finishes, in either `--format`, states these limits beside its counts, whether or not anything was lost. `--format json` adds one key, `copy_scope`, and keeps every existing key; `status` is `ok` on a clean copy:

```json
{
  "status": "ok",
  "nodes_read": 4, "nodes_written": 4,
  "copy_scope": {
    "copies": "current graph rows only (nodes, edges, aliases)",
    "current_rows_copied": {"nodes": 4, "edges": 3, "aliases": 2},
    "source_version_rows_counted": true,
    "source_version_rows_not_copied": {"nodes": 3, "edges": 2, "aliases": 1},
    "current_edges_not_reached_counted": true,
    "current_edges_not_reached": 0,
    "unreached_note": "edges and aliases are read through the current nodes, so an edge whose source id, or an alias whose owner id, has no current node is not copied; the edges are counted, the aliases are not",
    "timestamps_preserved": false,
    "timestamps_note": "the destination sets each row's timestamps (for example created_at and valid_from) when it writes the row, and edge and alias ids are new; the source's values are not carried over",
    "not_moved": ["documents", "traces", "event_log", "vectors", "blobs", "feedback"]
  }
}
```

Under `--dry-run`, `current_rows_copied` counts what would be written, as `nodes_written` does, and the text says "Would copy". A run that finishes with errors (`--continue-on-error`) carries `copy_scope` beside `status: "error"`.

**A run that aborts states nothing.** Without `--continue-on-error`, a store error ends the run (exit `5`). Text prints a `Migration aborted: ...` line and a hint to re-run with `--continue-on-error`; `--format json` prints one `{"status": "error", "message": "Migration aborted: ...", "hint": "..."}` object. Neither carries `copy_scope`, so a caller that pipes `--format json` into `jq .copy_scope` gets `null` and must read `status` or the exit code first. The destination may hold a partial copy. A source with more current nodes than `--max-nodes` is refused before anything is written, with one line of text or one `{"status": "error", "message": ...}` object, and exit `2`. The `--from-config` / `--to-config` refusals answer in the same two shapes.

**Exit codes** (the same under both formats, as observed through the installed `trellis` entry point):

- `0`: a clean copy.
- `5`: a step failed (`errors` is non-empty, or a store write aborted the run), or the config named a backend that does not exist, a key the backend does not accept, or a backend that is not installed (a `CONFIG_ERROR` or `BACKEND_NOT_INSTALLED` line, or a JSON error object under `--format json`).
- `2`: a `--from-config` or `--to-config` file that is missing, unreadable, invalid YAML or lacking a `graph:` block with a `backend` key, a source over `--max-nodes` (re-run with a larger value; this exited `1` before), and an unknown option (`--from` and `--to` are not options).
- `1`: two cases the command does not handle and that end in a Python traceback: a `db_path` under a regular file, and a SQLite source that is read-only.

### `trellis admin show-prompt`

Print the retrieve, record, grade loop as text for a consumer that reads no skill: a model called with an API key, a framework's system message, or a dispatched subagent.

```bash
trellis admin show-prompt [--variant system|claude-md|agent-rule] [--format text|json]
```

| Variant | For |
|---|---|
| `system` (default) | the system message of a model that has the Trellis tools |
| `claude-md` | a section of `CLAUDE.md`, `AGENTS.md` or a Cursor rule |
| `agent-rule` | one paragraph for every agent definition that gets dispatched |

The text is the packaged file in `trellis_cli/prompts/`, printed byte for byte (no Rich markup, no wrapping), so it can be piped straight into a config file. Where to paste each variant is in [`docs/getting-started/system-prompt.md`](../getting-started/system-prompt.md).

**JSON output** (one variant per call):

```json
{
  "variant": "system",
  "text": "You have Trellis memory tools. ..."
}
```

An unknown `--variant` exits `EXIT_VALIDATION` (2) under both formats. `trellis admin install-skills` and `trellis admin quickstart --with-skills` end their text output with the `agent-rule` paragraph and a pointer to this command, and their `--format json` payload carries the same paragraph as an additive `agent_rule` key.

### `trellis admin install-hooks`

Install the packaged Claude Code hooks into a `settings.json`. An agent retrieves from Trellis only when its harness tells it to; the hooks are that telling, done by the harness instead of by a prompt. Which hook does what is in [`docs/getting-started/integrate-your-agent.md`](../getting-started/integrate-your-agent.md#hooks-that-keep-the-loop-closed-claude-code).

```bash
trellis admin install-hooks [--scope user|project | --settings PATH]
                            [--grading-threshold N] [--edit-deny subagents|all|off]
                            [--uninstall] [--dry-run] [--format text|json]
```

| Option | Meaning |
|---|---|
| `--scope` | `user` (default) is `~/.claude/settings.json`; `project` is `./.claude/settings.json`. |
| `--settings PATH` | Edit this file instead. Not with `--scope`. |
| `--grading-threshold N` | Tool uses a session must reach before it is asked to grade a served pack (default 10). |
| `--edit-deny` | Where the first-edit soft deny applies: `subagents` (default), `all` sessions, or `off` (no edit hook). |
| `--uninstall` | Remove exactly the entries this command added. |
| `--dry-run` | Print the resulting settings JSON and write nothing. |

The merge reads the file, adds five entries (`UserPromptSubmit` and `SubagentStart` run `trellis-hook prework`, `PreToolUse` on `Edit|Write|MultiEdit|NotebookEdit` runs `trellis-hook edit-guard`, `Stop` and `SubagentStop` run `trellis-hook grade`) and writes it back.

- **Idempotent.** A re-run changes nothing and writes nothing. Changing an option updates the entry in place; turning the edit hook `off` removes only that entry.
- **Preserving.** Every other key and every foreign hook stays, in order. An entry is ours when its command starts `trellis-hook <name>`, which is how `--uninstall` finds exactly what it added. The file's detected indent and final newline (or the lack of one) are kept.
- **Round trip.** An install followed by an uninstall preserves the file's content: every other key, value and hook comes back, in order. It restores the bytes only for a file already in the layout the installer writes, which is `json.dumps` with the file's detected indent (the first indented line decides it) and non-ASCII characters unescaped. The first install re-renders the whole file in that layout, so a compact file or one with `\uXXXX` escapes is laid out differently from then on. An empty container that existed before the install (`"hooks": {}`, or `"hooks": {"<Event>": []}`) is dropped by the round trip. `<file>.trellis-bak` holds the previous write only: after an uninstall it is the file as the install left it, not the original, so copy a file you must restore byte for byte before the first install.
- **Safe to run.** A file that is not a JSON object, or whose `hooks` section has the wrong type, is refused with exit 2 and left as it was. A write goes to a temp file beside the target and is renamed over it (a symlinked settings file stays a link), and the content it replaced is kept as `<file>.trellis-bak` (each write overwrites the last backup).
- **Where `trellis-hook` must be found.** Claude Code runs a hook through the shell, so the `trellis-hook` console script (shipped by this package, standard library only apart from the hook text) has to be on that shell's `PATH`. The command says so when it is not.

The hooks decide from the transcript Claude Code names on stdin and nothing else: no store, no network, no Trellis config. Each finishes in well under a second, and each **fails open**: any error, unreadable input, a missing, oversized or slow-to-read transcript exits 0 with no output, because a hook that breaks a session is worse than a loop that stays open. One case of "missing" is not unknown: at `UserPromptSubmit`, a transcript path that is named but whose file does not exist yet is a session that has retrieved nothing, so the first prompt of a fresh session is nudged. A file that exists but cannot be read (permissions, a symlink loop, a parent that is a file, I/O) stays unknown, and so does a missing file at any other event. A scan is bounded in time and memory within one line as well as across lines: a transcript line longer than 1 MiB is skipped without being parsed (and counted), and the clock is read at least every 4 MiB, so one huge tool result cannot outrun the 0.8 s deadline. A `Stop` hook that is already running its second pass (`stop_hook_active`) stays silent so the model is never blocked twice in a row; Claude Code sends a bool, and the string `"true"` (any case) is read the same way as the fail-safe choice. One-time state ("already said it") is an empty marker file per session under `$TRELLIS_HOOK_STATE_DIR`, or `trellis-hooks-<uid>` in the temp directory; nothing is written under `~/.trellis`. `TRELLIS_HOOKS_DISABLED=1` makes every hook a no-op without editing the settings.

**Which tools count as a retrieval.** The tools whose reply can print a `**pack_id:**` line: `get_context`, `search`, `get_objective_context`, `get_task_context`, `get_sectioned_context`, `get_lessons` (its footer is printed only with `TRELLIS_GET_LESSONS_PACK_EVENT` on; with it off the call still counts as a retrieval and there is no pack to grade) and `get_items` (it echoes the `pack_id` it was given). The hook keeps the names as a literal, because it must start without importing the MCP server. The server tags each such tool (`PACK_TOOL_TAG`, `returns-pack`, in `trellis.mcp.app`), and `tests/unit/mcp/test_hook_text_claims.py` fails when the hook's set and the tagged tools differ, so a new pack-returning tool must carry the tag and be added to `PACK_TOOLS` in `trellis_cli/hooks.py`. The tag is a claim, so the same test also calls every registered tool through the in-memory client and fails when one whose reply prints a `**pack_id:**` line is untagged. Session capture keeps its own literal (`_PACK_TOOLS` in `trellis_workers/session_capture/transcripts.py`), pinned to the tagged set less `get_lessons`: capture does not read its footer, and recognising its replies would change the `retrieval_results` and `pack_ids_unparsed` counts a session join carries into `analyze holdout`.

**A grade on a line too long to parse.** A transcript line over `MAX_LINE_BYTES` (1 MiB) is skipped unparsed and counted in `skipped_lines`, so a `record_feedback` call with a very long `notes` would leave its pack looking ungraded and the Stop hook would ask again. The first bytes of such a line, already in memory, are checked for a Trellis `record_feedback` call: when one is there it grades the pack its `pack_id` names, or whatever was served so far when that argument lies past the bytes read (`skipped_feedback_calls` counts these). It is taken as an attributed grade without reading its result, so an over-long grade that errored is taken as made. A sidechain entry counts only for a scan that keeps sidechains. Memory stays bounded by the cap.

**Which server names count.** A hook sees a retrieval by the MCP server in the tool name (`mcp__<server>__get_context`), and only when the server's registered name contains `trellis`, in any case: `mcp__trellis__`, `mcp__plugin_trellis_trellis__`, `mcp__claude_ai_Trellis__` and `mcp__trellis-http__` all count. A Trellis server registered under another name (`memory`, say) is never recognised, so every session reads as one that has not retrieved: the edit deny fires on a subagent's first edit even after it retrieved, the nudge fires, and the grade ask never fires. Register the server under a name that contains `trellis`.

**The hooks raise retrieval rates.** A deployment that runs a holdout or any other measurement of retrieval and grading should install them at a window boundary, not in the middle of one: a session that would not have retrieved now does, and the population changes. The hooks change no pack and no served item.

**JSON output:**

```json
{
  "status": "ok",
  "action": "install",
  "dry_run": false,
  "settings_path": "/work/.claude/settings.json",
  "changed": true,
  "written": true,
  "backup_path": "/work/.claude/settings.json.trellis-bak",
  "hooks": [{"event": "Stop", "hook": "grade", "status": "added"}],
  "command_on_path": true
}
```

`hooks[].status` is `added`, `updated`, `unchanged` or `removed`. With `--dry-run` the payload also carries the resulting file as `settings`; in text mode the resulting JSON is the only thing on stdout and the summary goes to stderr. Exit codes, the same under both formats: `0` done or nothing to do; `2` a bad option or a malformed settings file; `1` the file could not be read or written.

### `trellis admin install-agent-rule`

Add the agent rule (`trellis admin show-prompt --variant agent-rule`) to every agent definition in a directory, so a dispatched subagent is told to retrieve and to grade.

```bash
trellis admin install-agent-rule --agents-dir DIR [--dry-run] [--uninstall] [--format text|json]
```

The rule is appended to the end of each `*.md` file directly under `DIR`, inside a block delimited by `<!-- trellis-agent-rule:begin -->` and `<!-- trellis-agent-rule:end -->`, so the frontmatter is never touched. A file that already carries the rule, as one of these blocks or pasted by hand, is left alone (`present`), so a re-run changes nothing. `--uninstall` removes exactly the blocks this command added, byte for byte, and leaves a hand-pasted copy. One file that cannot be read is reported `failed` and the rest are still done. Per-file `status` is `added`, `present`, `removed`, `absent` or `failed`. Exit codes, the same under both formats: `0`; `2` the directory does not exist; `1` a file failed (the payload `status` is `partial`).

### `trellis admin serve`

Start the REST API server.

```bash
trellis admin serve [--port PORT] [--host HOST]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--port` | `8420` | Port to listen on. Falls back to `TRELLIS_API_PORT` |
| `--host` | `127.0.0.1` | Host to bind to. Falls back to `TRELLIS_API_HOST` |

A flag beats its variable, and an empty variable counts as unset. A variable
changes only the address: the bind check below runs on it like on a flag.

Both `trellis admin serve` and `trellis serve` refuse to bind a
non-loopback host (`0.0.0.0`, `::`, a LAN address, …) unless
`TRELLIS_AUTH_MODE=required` — `off` and `optional` both grant every
caller full scopes when no credential is presented, so exposing either
of those off loopback serves the whole memory system unauthenticated
(#189). The refusal is a `ConfigError` (`EXIT_STORE`) naming both ways
out: set `TRELLIS_AUTH_MODE=required` and mint a key with `trellis admin
api-keys create`, or set `TRELLIS_API_ALLOW_INSECURE_BIND=1` when the
listener is genuinely on a trusted interface (a sidecar proxy
terminating auth, a private network with no other tenants).

### Schedule registry + job runs

`schedule.json` (`<data_dir>/stores/schedule.json`) is the pieces a **host-side
dispatcher cron** needs so schedules can be edited from a UI without the
container ever touching crontab. The REST routes, CLI parity and UI tab
that edit it are documented below, under
["Admin job schedules: REST, CLI and UI"](#admin-job-schedules-rest-cli-and-ui).

**The command boundary.** `schedule.json` holds only operator-tunable state —
it never holds a command. Each row is a `ScheduledJob`: `name` (must be a key
in `trellis.schedule.catalog.JOB_CATALOG`, validated on every read and write —
an unknown name degrades the row, it is never treated as a job to run),
`cadence` (a 5-field cron expression, or `null` for manual-only — triggered
later by setting `run_requested_at`), `enabled`, an optional `timeout_seconds`
override (bounded `1..86400`; `null` defers to the catalog default), and
`run_requested_at`. The command, operator-facing description, and `host_only`
flag all come from [`trellis.schedule.catalog`](../../src/trellis/schedule/catalog.py)
under that same `name` — the **only** source of what a job runs. A
Trellis-native job carries its argv fixed in source; a host-only job
(`capture-nightly`, `curate-nightly`, `backup-nightly`, `roadmap-nightly` —
they need the host's project directories, the docker socket, or `gh` auth,
none of which the API container has) carries no argv at all — its executable
is `$TRELLIS_HOST_JOBS_DIR/<name>`, placed there by the operator outside the
shared data mount, resolved by the host dispatcher itself after checking
`name` against `^[a-z0-9-]+$` (`trellis.schedule.catalog.validate_host_job_name`).
Because the model is `extra="forbid"`, a legacy or tampered row still
carrying the old `command` field fails validation the same way an unknown
`name` does — it degrades, it does not run. So editing `schedule.json`, by
hand or over the PR 6 API below, can change only *whether* and *when* a
catalog job runs, never *what* runs; see
[`catalog.py`](../../src/trellis/schedule/catalog.py)'s module docstring and
[`schedule_store.py`](../../src/trellis/stores/schedule_store.py)'s for the
full argument. The one thing that execs a job is the reference dispatcher at
[`docs/ops/job-dispatcher.sh.example`](../ops/job-dispatcher.sh.example) —
documentation, not installed by this repo — which reads the command from
`due-jobs`' catalog-joined output (never from `schedule.json`), builds it as
a bash array, and execs it directly, never through `sh -c` or `eval`.

`ScheduleStore` is a third [`DegradableJsonStore`](#if-the-file-is-damaged)
subclass, alongside `PolicyStore` and `AdvisoryStore`: **reads degrade,
writes refuse.** A duplicate `name` degrades the file (`list()`/`due-jobs`
still serve what parsed) rather than silently collapsing two rows to one.

#### `trellis admin init-schedule`

Seed the registry from the catalog's defaults: the nightly
capture/curate/backup/roadmap sweeps, the tuner dry-run, and the manual-only
commands from the UI gap inventory (`trellis_cli.schedule_seed`, which builds
one minimal row per `trellis.schedule.catalog.JOB_CATALOG` entry). Adds only
jobs whose `name` is not already present — never overwrites an
operator-edited row, so it is safe to re-run. `trellis admin migrate-graph`
is deliberately not in the catalog: its whole shape is a pair of
`--from-config` / `--to-config` YAML paths chosen per migration, so there is
no stable default command to seed.

```bash
trellis admin init-schedule [--format text|json]
```

```json
{"status": "ok", "added": ["capture-nightly", "curate-nightly", "..."], "skipped": []}
```

Exits `EXIT_STORE` (5) on an already-degraded file, under both formats.

Seeding a row here does not itself make a job wait: a job that has never
completed a run is always due (`is_job_due`, below), so the very first time
a dispatcher polls `due-jobs` after `init-schedule`, every freshly-seeded
enabled job reports due — there is no grace period before the first tick.

#### `trellis admin due-jobs`

List registry jobs due to run now. Combines, per job
(`trellis.core.cron.is_job_due`): `enabled` (false always wins),
`run_requested_at` (newer than the last completed run is always due — the
only way a `cadence: null` job ever becomes due), and `cadence` against the
most recent `JOB_RUN_COMPLETED` for that job name in the EventLog. A job
that has never completed is always due.

```bash
trellis admin due-jobs [--format text|json]
```

```json
{"status": "ok", "count": 2, "due_jobs": [{"name": "tune", "command": ["trellis", "worker", "tune", "--dry-run", "--format", "json"], "host_only": false, "cadence": "0 4 * * *", "timeout_seconds": 3600, "last_completed_at": null, "run_requested_at": null}, {"name": "backup-nightly", "command": null, "host_only": true, "cadence": "30 4 * * *", "timeout_seconds": 3600, "last_completed_at": null, "run_requested_at": null}], "schedule_file": "/path/to/schedule.json", "schedule_file_present": true, "store_degradation": null}
```

`command` is joined from `trellis.schedule.catalog.JOB_CATALOG` by `name`,
never read from `schedule.json`. A host-only row reports `command: null` — a
marker, not a path — so the dispatcher resolves
`$TRELLIS_HOST_JOBS_DIR/<name>` itself; see "The command boundary" above.

Works on a degraded file — jobs that parsed are still checked — but reports
`"status": "degraded"` and exits `EXIT_STORE` (5) under both formats, same
posture as `trellis policy list`: a partial due-jobs answer must not reach a
dispatcher looking like a complete one.

#### `trellis admin record-job-run`

Record one job execution as a `JOB_RUN_STARTED` / `JOB_RUN_COMPLETED` event
pair, modeled on `CAPTURE_SWEEP_COMPLETED`: plain EventLog telemetry, not a
governed mutation — there is no state these events gate. Call once,
immediately after the job process exits.

```bash
trellis admin record-job-run --job NAME --duration-ms MS --exit-code N [--status STR] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--job` | — (required) | Job name (schedule registry key). |
| `--duration-ms` | — (required) | Wall-clock duration of the run, in ms. |
| `--exit-code` | — (required) | The job process's own exit code. |
| `--status` | derived | Free-form label; defaults to `ok` / `failed` from `--exit-code`. Use e.g. `skipped_overlap` when the dispatcher's `flock` meant the job never ran. |
| `--format` | `text` | `text` or `json`. |

`started_at` is derived as `now - duration_ms`, not taken as a second
argument — the dispatcher already measured the duration, so there is no
second number that could disagree with it.

```json
{"status": "ok", "job": "tune", "run_id": "01M...", "exit_code": 0, "job_status": "ok", "recorded": true}
```

**Recording a *failed* job's run is itself a successful call and exits 0** —
"the dispatcher ran this job and it failed" is exactly the fact this command
exists to durably record. Only a failure to write the EventLog pair itself
(store unavailable) is this command's own failure, and exits `EXIT_STORE`
(5) under both formats.

### Admin job schedules: REST, CLI and UI

The write surface onto `schedule.json` promised above: `GET`/`PATCH
/api/v1/admin/jobs`, `POST /api/v1/admin/jobs/{name}/run`
(`src/trellis_api/routes/admin.py`), CLI parity (`trellis admin schedule set`
/ `run`, `src/trellis_cli/admin_schedule.py`), and the web UI's **Schedules**
tab. All three REST routes require admin scope. **The writable surface is
exactly `enabled`, `cadence` (cron-validated) and `timeout_seconds` (bounded
`1..86400`) via the PATCH, and `run_requested_at` via the run route — the
same fields `ScheduledJob` exposes, and only for a `name` already present in
`JOB_CATALOG`.** No route creates, deletes, or can ever carry a `command`,
`argv`, `path` or environment variable: `AdminJobPatchRequest` has no such
field, and `extra="forbid"` refuses any other field name outright (422).
Both writes refuse with 409 and the schedule store's own error text (never a
generic message) while it is degraded or stale; both emit an audit event
(`SCHEDULE_UPDATED` / `JOB_RUN_REQUESTED`) carrying `old`/`new` dicts with
only the fields that actually changed, plus the caller's identity
(`key_id`/`key_name` over REST, `cli:<os user>` from the CLI).

**Both writes route through `MutationExecutor`.** The PATCH and run routes,
and the two CLI subcommands below, submit `Operation.SCHEDULE_UPDATE` /
`Operation.JOB_RUN_REQUEST` `Command`s (stamped `target_type="schedule"`,
`target_id=<job name>`) to `trellis.mutate.build_schedule_executor` — a
sibling of `build_curate_executor` with the same `policy_gate`, but a
disjoint handler dict. `ScheduleUpdateHandler` / `JobRunRequestHandler`
(`src/trellis/mutate/schedule_handlers.py`) are the only code that calls
`ScheduleStore.put`; every boundary described above (field allowlist,
catalog membership, degraded/stale refusal) is enforced there, before the
store write. These two operations are deliberately absent from
`create_curate_handlers`, so neither `POST /api/v1/commands/batch` nor MCP
`execute_mutation` can reach them — a `mutate`-scoped credential cannot
edit a schedule or request a run; that is admin-scoped only, via a
separate authorization axis. A policy with `entity_type="schedule"` denies
the PATCH/run routes and the CLI the same way it denies any other governed
mutation. `changed_by` is always the authenticated principal; no request
body or CLI flag can set it.

#### `GET /api/v1/admin/jobs`

Lists every `JOB_CATALOG` job, joined with its `schedule.json` row
(materialized with catalog defaults if the row doesn't exist yet — this
route never creates one) and its last-run status. `last_run` is derived from
the EventLog's own `JOB_RUN_STARTED`/`JOB_RUN_COMPLETED` pair for that job
name — `null` means no record at all, never a hardcoded placeholder; an
in-flight start newer than the last completion reports that start with every
other field `null`, rather than falling back to an older finished run.
Each row's `stored` is `false` for a materialized catalog default (no row in
`schedule.json` yet, or one that failed to parse out of a degraded store) —
such a row's `enabled`/`cadence` are catalog defaults, never the operator's
own choice, and `next_due_at` is unconditionally `null` for it, because
`due-jobs` only ever evaluates a *stored* row. `default_cadence` is always
the catalog's own default, shown alongside the effective `cadence` so an
operator can tell "customized" from "still the default". `store_degradation`
is `null` on a clean read and otherwise the same shape `GET /api/v1/policies`
and `GET /api/v1/advisories` already use — a caller must not read catalog
defaults as the operator's own stored choices with no signal the file
behind them is damaged.

`dispatcher_seen` (and `dispatcher_last_seen_at`) reflects only whether any
job has actually *run* recently — the most recent `JOB_RUN_STARTED` across
every job, `occurred_at` (when the EventLog recorded it, not necessarily
the payload's own `started_at`) — never "is any host dispatcher polling
`due-jobs` at all": a dispatcher can poll and find nothing due, which
leaves no event and reads identically to no dispatcher running (gate
#860b, follow-up 3; this is why the UI banner hedges rather than claiming
"nothing will pick it up"). The staleness window is **not** a fixed 15
minutes: a missing poll record is not evidence of a dead dispatcher, and a flat window
false-positives against any cadence slower than it (a daily job's
dispatcher would read "not reporting" ~23 hours a day). The window is the
longest enabled, stored cadence's own tick interval plus two hours of
slack, falling back to a 15-minute floor only when no enabled cadenced job
exists. Serves catalog defaults even when `schedule.json` is degraded (200,
not 409 — a read is never refused, only a write).

```json
{"count": 1, "jobs": [{"name": "tune", "description": "...", "host_only": false, "spends_llm": true, "heavy": false, "enabled": true, "cadence": "0 4 * * *", "default_cadence": "0 4 * * *", "timeout_seconds": 3600, "run_requested_at": null, "last_run": {"run_id": "01M...", "started_at": "...", "finished_at": "...", "duration_ms": 12000, "exit_code": 0, "status": "ok"}, "next_due_at": "2026-10-12T04:00:00+00:00", "stored": true}], "dispatcher_last_seen_at": "2026-10-11T02:55:00+00:00", "dispatcher_seen": true, "store_degradation": null}
```

#### `PATCH /api/v1/admin/jobs/{name}`

Edits `enabled`/`cadence`/`timeout_seconds`. 404 for a name not in
`JOB_CATALOG` — this never creates a job. Only fields present in the body
(`model_fields_set`) are changed; an empty body `{}` is a no-op that writes
nothing and emits no event. A bad cron expression or an out-of-range
timeout is 422. `cadence: null` clears it to manual-only (triggered only by
the run route below).

```bash
curl -X PATCH https://host/api/v1/admin/jobs/tune -H "Authorization: Bearer $KEY" -d '{"enabled": false, "timeout_seconds": 60}'
```

#### `POST /api/v1/admin/jobs/{name}/run`

Requests an out-of-band run ("Run now"). **Writes only `run_requested_at` —
this route never executes the job inline and never claims to.**
`is_job_due` treats a `run_requested_at` newer than the job's last completed
run as always due, so a host dispatcher polling `due-jobs` on its own
cadence is what actually picks it up from there — typically within ~5
minutes, if one is installed at all. The response's `dispatcher_hint` field
states exactly that; it is never worded as "started" or "completed".
`run_requested_at` in the response is exactly what the handler wrote to
`schedule.json` — re-read after the write, never a timestamp computed by
this route — so it is `null` in the (expected-unreachable) case the row
didn't stick.

Refuses rather than runs for two cases, on both REST and the CLI (same
handler, `trellis.mutate.schedule_handlers.JobRunRequestHandler`): a
**disabled** job ("enable it first") and a job with **no stored row yet**
(run `init-schedule` first). `job_disabled`/`not_scheduled` are the
handler's internal `rejection_reason`, visible only in the audit trail's
`MUTATION_REJECTED.reason` — neither reaches the caller as a response
`code`. REST answers 422 with a bare string `detail` (no `code` field;
`_schedule_result_http_error` reads this case as plain caller-input
rejection, same as a bad cadence). The CLI answers exit 2 with JSON
`{"code": "validation_error", ...}` (`_cli_result_failure`'s single code
for "the request you typed was bad"); the message text still names which
case it was. Neither silently writes the catalog's default cadence into
`schedule.json` just because "Run now" was clicked — a deferred run of an
LLM-spending job would otherwise be a surprise spend the operator never
asked for.

```json
{"status": "ok", "name": "tune", "run_requested_at": "2026-10-11T03:00:00+00:00", "dispatcher_hint": "Accepted. A host dispatcher polling 'due-jobs' picks this up, typically within ~5 minutes, if one is installed."}
```

#### `trellis admin schedule set` / `trellis admin schedule run`

CLI parity for the two writes above — same validation, same refusal
posture, same audit events — for an operator at a terminal rather than a
browser or the REST API.

```bash
trellis admin schedule set <name> [--enabled | --disabled] [--cadence CRON | --cadence none] [--timeout SECONDS] [--format text|json]
trellis admin schedule run <name> [--format text|json]
```

`set` requires at least one of `--enabled`/`--disabled`, `--cadence` or
`--timeout` (exits `EXIT_VALIDATION` otherwise, "no_fields") — omitting a
flag leaves that field unchanged, it is never read as "clear it". Passing
the literal `--cadence none` is how an operator clears cadence to
manual-only; there is no other way to spell `null` on a command line. Both
subcommands exit `EXIT_STORE` (5) under both formats on a degraded or stale
schedule store, matching the REST routes' 409.

#### The Schedules tab

The operator UI's **Schedules** tab (`src/trellis_api/static/index.html`)
renders `GET /admin/jobs`: cadence shown both as its raw cron expression and
as hand-formatted text (explicitly labelled **UTC** — `trellis.core.cron`
evaluates every production caller's `utc_now()`, never the dispatcher
host's local clock), an enable toggle (disabled, with its own label, while
the store reads degraded), inline cadence/timeout editing that reads the
current cadence from a data attribute rather than the rendered cell's text
(so saving with no changes round-trips instead of clobbering it with
whatever the display happened to show) with client-side bounds validation
before the PATCH, a two-step "Run now" confirmation (with an extra warning
when the job is flagged `spends_llm` or `heavy`), last-run times rendered in
UTC, a banner for a degraded schedule store (`store_degradation`), and a
dispatcher-activity banner that states only what the EventLog actually
shows rather than asserting "nothing will pick this up" — a missing poll
record is not proof the dispatcher is dead. A row with no stored
`schedule.json` entry (`stored: false`) is labelled "not scheduled, no
stored row" rather than shown as an enabled, catalog-default job. A job
that has never completed a run is due at the dispatcher's very first tick
after being scheduled (see `due-jobs` above); the next-due cell's tooltip
says so rather than implying a wait.

---

## Ingest Commands

### `trellis ingest trace`

Ingest a trace from a JSON file or stdin.

```bash
trellis ingest trace <file> [--format text|json]
```

| Argument | Required | Description |
|----------|----------|-------------|
| `file` | No | Path to trace JSON file. Use `-` or omit for stdin. |

**From file:**

```bash
trellis ingest trace /tmp/my-trace.json --format json
```

**From stdin:**

```bash
cat <<'EOF' | trellis ingest trace - --format json
{
  "source": "agent",
  "intent": "Refactored database connection pooling",
  "steps": [
    {
      "step_type": "tool_call",
      "name": "edit_file",
      "args": {"file": "src/db/pool.py"},
      "result": {"status": "applied"},
      "duration_ms": 200
    }
  ],
  "outcome": {"status": "success", "summary": "Replaced manual connections with pool"},
  "context": {"agent_id": "code-orchestrator", "domain": "orders-api"}
}
EOF
```

**JSON output (success):**

```json
{"status": "ingested", "trace_id": "01JRK5N7QF8GHTM2XVZP3CWD9E", "source": "agent", "intent": "Refactored database connection pooling", "already_ingested": false}
```

A `trace_id` the store already holds is not stored again, because traces are immutable. The command still exits `0` with `status` `"ingested"`, but `already_ingested` is `true` and nothing is extracted. `source` and `intent` echo the submitted trace, not the stored one.

**JSON output (validation error):**

```json
{"status": "error", "error_type": "ValidationError", "message": "1 validation error for Trace\nsource\n  Field required [type=missing, input_value={'intent': 'Refactored da...', 'domain': 'orders-api'}}, input_type=dict]\n    For further information visit https://errors.pydantic.dev/2.13/v/missing"}
```

**Error cases:**
- A path that does not exist, a directory, an unreadable file, invalid JSON or a schema failure: exit code `2`, JSON `{"status": "error", "error_type": …, "message": …}`.
- A policy refusal (`deny` or `require_approval`): exit code `3`. Any other refusal: `2`. A failed write: `5`. JSON `{"status": "error", "message": …}`.
- Each case exits with the same code in both formats.

#### Trace → graph extraction (opt-in)

By default trace ingestion is write-only to the TraceStore — the trace is stored but no graph nodes/edges are created. Set the environment variable `TRELLIS_ENABLE_TRACE_EXTRACTION=1` (also accepts `true`/`yes`/`on`) to turn on a **post-ingest** deterministic extraction stage that mines the trace's structured fields into the knowledge graph through the governed `MutationExecutor`.

The flag applies identically across all three trace-ingest paths: the CLI `trellis ingest trace`, the REST `POST /api/v1/traces`, and the MCP `save_experience` tool. Extraction always runs *after* the trace is durably stored, only ever *reads* the trace (traces stay immutable), and is fully fail-soft — a broken extraction is logged and swallowed, never failing the ingest. A submission whose `trace_id` is already stored is not extracted on any of the three paths, since its fields would land on the stored trace's node: REST answers `"already_ingested": true` and `save_experience` replies `Trace already ingested: <id>`. Re-extract a stored trace with `trellis extract traces`.

What gets extracted (deterministic, structured fields only) is documented in [trace-format.md → Graph Extraction](trace-format.md#graph-extraction-opt-in). Every emitted node and edge carries property-based provenance: `source_trace_id`, `agent_id`, `extractor_tier`, and `extraction_confidence`.

A second, separately opt-in variable gates weak drafts: `TRELLIS_TRACE_EXTRACTION_MIN_CONFIDENCE=<0.0-1.0>` drops drafts scoring below the floor, plus any edge left pointing at a dropped entity. Unset (the default) means no gate — enabling extraction never also enables a silent drop. It applies to both the live hook and `trellis extract traces`, and the reported entity/edge counts are counted *after* the gate.

When the flag is on, the CLI JSON output for a trace this call stored gains an `extraction` block:

```json
{"status": "ingested", "trace_id": "01JRK5...", "source": "agent", "intent": "...", "already_ingested": false, "extraction": {"entities": 5, "edges": 4, "failed": 0, "executed": true}}
```

`entities` / `edges` count the commands *submitted*; `failed` counts those that came back `rejected` or `failed`. The batch runs `CONTINUE_ON_ERROR`, so a non-zero `failed` is not an error for the ingest — the trace is stored either way — but it does mean some drafts did not land. Persistent non-zero `failed` is worth investigating; the `trace_extraction_commands_failed` log line carries the executor messages.

### `trellis extract traces` (backfill)

Backfill the graph from traces that were already ingested before the flag was enabled (or that need re-extraction). Iterates the TraceStore and runs the same `TraceExtractor` + governed-batch path the live hook uses.

```bash
trellis extract traces [--since <days>] [--domain <name>] [--limit <n>] [--dry-run] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--since` | `7` | Backfill traces ingested within the last N days. |
| `--domain` | (none) | Optional `TraceContext.domain` filter. |
| `--limit` | `1000` | Max traces to scan. |
| `--dry-run` | off | Tally and print per-trace draft counts without executing the mutation batch. |
| `--format` | `text` | `text` or `json`. |

This command does **not** require the `TRELLIS_ENABLE_TRACE_EXTRACTION` flag — it is the explicit, operator-driven backfill path. `--dry-run` previews the graph a real run would create without writing anything.

**JSON output:**

```json
{"status": "backfilled", "traces_scanned": 12, "total_entities": 58, "total_edges": 44, "succeeded": 102, "failed": 0, "rejected": 0, "duplicates": 0, "dry_run": false, "per_trace": [{"trace_id": "01JRK5...", "domain": "orders-api", "entities": 5, "edges": 4}]}
```

`total_entities`, `total_edges` and the `per_trace` counts are drafts, the commands submitted; text output labels them `Drafts`. `succeeded`, `failed`, `rejected` and `duplicates` count what the executor answered, one key per status as `POST /api/v1/extract/drafts` reports them. So `failed` here is store failures alone, where the ingest hook's `failed` above sums both. A dry run executes nothing and omits the four keys. When every command is refused or fails, `status` is `"error"` with the first failure's sanitized `message`, and the command exits by that result: `3` for a policy refusal, `2` for any other refusal, `5` for a failure. A run that wrote anything stays `"backfilled"` and exits `0`, as `trellis ingest dbt-manifest` does; text output then names the failure count and the first failure's message, and JSON carries that message, sanitized, as `message`.

#### Document → vector embedding (opt-in)

By default document ingestion is write-only to the DocumentStore — the document is retrievable by keyword FTS but invisible to `SemanticSearch`, because nothing embeds it. Set `TRELLIS_ENABLE_EMBED_ON_INGEST=1` (also accepts `true`/`yes`/`on`) to turn on a **post-ingest** embedding stage that runs the stored content through the registry's configured `embedding_fn` and upserts a vector keyed by the document's `doc_id`.

The flag applies identically across every document-ingest path: the corpus / conversation / session-capture seam (parents *and* chunks), MCP `save_memory`, `trellis ingest dbt-manifest` (#568), and the governed `evidence.ingest` command — which is what the REST `POST /api/v1/documents`, the REST `POST /api/v1/evidence` and the evidence document MCP `save_knowledge` creates all submit. That is the same set of surfaces `TRELLIS_ENABLE_CLASSIFY_ON_INGEST` covers, and the one document-writing ingest command outside both is `trellis ingest evidence` (see "Document → content tags" below). The two flags are nonetheless read independently, so a deployment can run either, both or neither. It requires an `embeddings:` block in `config.yaml` (or `TRELLIS_EMBEDDING_FN`) *and* a configured vector store — when either is missing the hook logs a warning and no-ops. Embedding always runs *after* the document is durably stored and is fully fail-soft: a broken or unreachable embedder is logged and swallowed, never failing the ingest.

The vector row's metadata carries a `content` excerpt (500 chars — what `SemanticSearch` renders as the pack excerpt), the document metadata, `doc_id`, and a `created_at` recency stamp.

**That metadata is a snapshot taken at embed time.** A metadata-only re-put to the document store does not re-embed, so anything written to a document *after* it was embedded is invisible to `SemanticSearch` unless something mirrors it across. Two writers now do: retention's archive/restore mirrors the `lifecycle` stamp (#337), and the classify layer — `apply_noise_tags` and `reclassify_item` — mirrors `content_tags` / `auto_importance` (#338), both through `trellis.core.vector_metadata.sync_vector_metadata`, a metadata-only re-upsert that re-embeds nothing. Rows that diverged **before** those writers existed are repaired by `trellis admin resync-vector-metadata` (below), not by `reindex-vectors --force`, which would pay one embedding call per document to fix metadata already sitting in the document store for free.

That stored excerpt is produced by `truncate_excerpt` **at embed time**, not at retrieval time (#310): `build_vector_row` is the last point on the semantic path that still holds the full document, so it is the only point where the cut can break on a boundary and can name how much it dropped (`… [+12.4k chars]`). Retrieval re-runs `truncate_excerpt` over the stored string, which is a no-op for rows this hook wrote. Rows embedded before #310 hold a raw `content[:500]` slice and keep their mid-word cut until re-embedded — `trellis admin reindex-vectors --force` rewrites them through the same shared builder.

On the retrieval side, embedded documents are visible to every `SemanticSearch`/`PackBuilder` consumer. Since #262 the MCP `get_context` and `search` macro tools route through `PackBuilder`, which fuses the keyword, graph and **semantic** axes with Reciprocal Rank Fusion (deduplicated by `item_id`): when the embedder + vector store pair is configured, the query is embedded and vector hits join the fusion. The semantic axis is additive and degrades gracefully — a down embedder means keyword + graph results only, never a failed tool call. A single row whose metadata cannot be read is skipped, on all three axes (a vector row on the semantic axis, a document on the keyword axis, a node on the graph axis), with a `semantic_row_skipped_malformed_metadata` / `keyword_row_skipped_malformed_metadata` / `graph_row_skipped_malformed_metadata` warning naming the item id and field, never the value, and the rest of the axis is still served. A row is malformed when its `auto_importance` is not a number (a non-numeric string, a list, `null`, or a `bool`), is not finite (`nan`, `inf`, `"1e400"`), or is above the decay threshold with an `importance_scored_at` that is missing or is not a timestamp (`"garbage"`, `""`, `0`); on the semantic axis also when `content` or `excerpt` is not a string. A numeric string such as `"0.9"` is not malformed and is coerced. What stays loud, failing the axis into `strategy_failures`: a registry importance parameter that is not a number, and a store score or rank that is not a number. The skip is also recorded: a flat pack's `rejected_items` carries the row with `reason: malformed_metadata` (`strategy_source` the axis; `item_type` `vector`, `document` or `entity`), the Withheld note says `malformed_metadata N`, `PACK_ASSEMBLED.malformed_row_skips` counts it per strategy, and `trellis analyze health` turns `warn` while a pack in the window skipped one. A row whose successor was skipped does not lose a supersession verdict to it: the loser is still served.

#### `save_memory` fuzzy dedup — seeding the MinHash index (opt-in)

`save_memory` dedups in two stages: an exact content-hash match, then a
MinHash/LSH near-duplicate check that catches typos, casing and punctuation
variants. **Stage 2 only sees documents the index holds**, and by default the
index is seeded with nothing — so it holds only the memories written by that
same server process. A fresh MCP server cannot detect a fuzzy duplicate of
anything already in your store. Before #402 that was a defect (the seed read
`search("")`, which returns zero rows on every backend); it is now the
documented default, with a switch.

**Stage 1 ignores archived documents (#1389).** An exact match counts only when
the holder is not archived (`Lifecycle.state == "archived"`, the same
`trellis.retrieve.lifecycle.is_archived` test retrieval withholds on). A text
held only by archived rows is stored as a new, served row instead of answering
`Memory already exists: <archived id>`; where an archived and a live row both
hold it, the live one is the answer. The lookup steps past every archived
holder, with no bound: archived holders are usually older than the live one,
so a walk that gave up early would store a fresh duplicate on every save.
The same rule applies to the reconcile-on-write tier's exact checks, to
`save_knowledge`'s evidence document (`ensure_evidence_document`) and to the
`supersedes=` plan that predicts it, so `supersedes=` on an entity whose
archived evidence document holds the same text now writes fresh evidence and
leaves the archived document as it is, where it used to be refused with "an
entity cannot supersede itself". The built-in document stores return the
oldest holder of a hash (`created_at`, then `doc_id`), so the answer does not
depend on the query plan.

**Stage 2 ignores archived and deleted documents too (#1391).** The MinHash
index lives in the server process, and archiving runs from the CLI in another
one, so the index cannot be told when a row is archived. Each near-match is
therefore read back when it is found, best first: an archived one (the same
`is_archived` test) or one that no longer exists is no match, is dropped from
the index, and the next candidate above the threshold is tried. The first live
one answers `Fuzzy duplicate`, as the top match did before. A store error on
that read fails the save loudly (`fuzzy dedup query failed`), as a store error
in stage 1 does. The seed walk in `trellis/mcp/wiring.py` skips archived rows.
A document evicted from the index stays out of it if it is later restored,
until the server restarts (and is re-seeded), exactly like any row this process
did not write.

With `TRELLIS_ENABLE_RECONCILE_ON_WRITE` on, the reconcile tier walks the same
candidates but hands the judge only a `current` one (#1402). A superseded or
deprecated row is passed over and left in the index, so stage 2 still dedups
against it; the judge sees the best `current` match below it, and with none
the save is stored as a plain ADD. A verdict against a non-`current` row was
always downgraded to an ADD, so judging one spent the call for nothing. The
session-capture reconcile pass (`trellis-session-capture`) leaves archived
captures out of the stored captures it compares against, so a NOOP verdict can
no longer drop a capture whose only near-duplicate is archived. Its
exact-duplicate check still sees archived rows: a capture's id is derived from
its text, and re-putting it would un-archive the row.

Restoring an archived document beside a live holder of the same text is not
refused, unless the document is a correction successor (see
[Restore re-stamps](#restore-re-stamps)), but the result carries a warning.
Save X (row A), archive A, save X again (row B), restore A: two live rows hold
X, and the restore's `warnings` says B already holds the text (named at
`restricted`, counted below; a holder above the caller's clearance is ignored
and gets no warning). `get_context` serves one of them (B; A is withheld under
`semantic_dedup`), and a later save of X answers `Memory already exists: <A>`,
the oldest live holder.

`TRELLIS_MINHASH_SEED_MAX_DOCS=<n>` loads the newest `n` whole documents into
the index the first time it is built. Chunk rows are excluded — a chunk is not
in fact a near-duplicate of its parent (measured over the reference
deployment's 740 chunk rows: median Jaccard 0.294, max 0.641, zero pairs over
the 0.85 threshold), but a `Fuzzy duplicate: <parent>#chunk-3` verdict names a
fragment when the whole document is in the index too.

The number is both the switch and the bound, because the cost is the point:

- Seeding is O(corpus). A MinHash signature costs roughly **32 ms per
  document**, so a 735-document corpus takes about **24 seconds of blocking
  CPU** on the first `save_memory` of a process, growing linearly. Under the
  `stdio` transport that is once per session, in every repository the server
  is wired into. Under `http` the prewarm pays it once at boot.
- What it buys, measured on the same deployment over eight weeks: a complete
  seed would have rejected **13 of 735** whole-document writes (1.8%), every
  one verified a genuine near-duplicate. Roughly 1.6 rejections a week.
- Newest-first ordering means a bound below your corpus size misses *old*
  duplicates. On that corpus a bound of 500 covers 68% of it and misses 8 of
  its 17 near-duplicate pairs.

Unset, `0`, negative and unparseable all mean **seed nothing** — a typo must
not switch on a rejection path, nor an unbounded walk. `trellis admin
write-config --format json` reports the effective value; the server logs
`minhash_index_initialized` at INFO with `size`, `rows_read` and `seconds`,
warns `minhash_index_seed_disabled` when a stocked store is running unseeded,
and warns `minhash_index_seed_empty` when a seed read rows but indexed none.

The same index backs the reconcile-on-write verdict tier
(`TRELLIS_ENABLE_RECONCILE_ON_WRITE`), which adjudicates near — not exact —
matches with a model. That tier is equally blind across process boundaries
without a seed.

### `trellis admin reindex-vectors` (backfill)

Backfill embeddings for documents that were ingested before the flag was enabled (or that need re-embedding). Pages through the DocumentStore and builds the same vector rows the live hook writes.

```bash
trellis admin reindex-vectors [--batch-size <n>] [--limit <n>] [--force] [--dry-run] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--batch-size` | `100` | Documents per page / vectors per bulk upsert. |
| `--limit` | `0` (all) | Stop after scanning this many documents. |
| `--force` | off | Re-embed documents that already have a vector. |
| `--dry-run` | off | Count what would be embedded without calling the embedder. |
| `--format` | `text` | `text` or `json`. |

This command does **not** require the `TRELLIS_ENABLE_EMBED_ON_INGEST` flag — it is the explicit, operator-driven backfill path. It **does** require the embedder and vector store to be configured, and exits non-zero when they are not. Content-less documents are skipped; per-document embed failures are counted and logged, never fatal. Rerunning is always safe (rows are keyed by `doc_id`). A document under the `trace-summary:` prefix that has no vector row is left alone and counted in `skipped_reserved` (dry run too): the trace-embed worker owns the first vector at those ids, because a vector row there makes it skip that trace for good. The worker reaches only traces at or after its watermark, so a skipped row for an older trace stays unembedded until `trellis worker embed-traces --reset-watermark` runs. With `--force`, a reserved id that already has a vector is re-embedded like any other, after the same egress screen as the worker: the trace behind the summary is loaded and judged by the documents its `evidence_used` cites (a trace that cannot be loaded is `unreadable`; see [Embedding](#embedding)). It applies the worker's precedence, a withheld own label over an unreadable citation, because both call the same `EgressGate.summary_verdict`. A citation-withheld summary the worker stored with no vector is the same kind of `skipped_reserved` row, so this command never gives it a vector. A summary the worker stamped is withheld by that label alone, without loading its trace.

**JSON output:**

```json
{"status": "ok", "scanned": 240, "embedded": 198, "skipped_existing": 30, "skipped_empty": 12, "skipped_reserved": 0, "errors": 0, "dry_run": false}
```

### `trellis admin resync-vector-metadata` (divergence repair)

Re-sync stale vector-row metadata from the document store. Pages the DocumentStore, compares each document against its vector row on `content_tags` / `auto_importance`, and metadata-only re-upserts the ones that disagree — **calling no embedder and needing none configured**.

```bash
trellis admin resync-vector-metadata [--batch-size <n>] [--limit <n>] [--dry-run] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--batch-size` | `500` | Documents per `list_documents` page. |
| `--limit` | `0` (all) | Stop after scanning this many documents. |
| `--dry-run` | off | Count divergent rows without rewriting any. |
| `--format` | `text` | `text` or `json`. |

This is the one-time repair for rows written before the write-through shipped (#338 measured 45 noise-tagged documents in production, none of whose vector rows agreed — so the default `signal_quality="noise"` exclusion could not hold for any of them on the semantic axis). Documents with no vector row are counted under `no_vector_row`, not as errors — embed-on-ingest is opt-in. Per-row failures are counted and logged, never fatal.

It is **idempotent**: a row already in agreement is not rewritten, so a second run reports `repaired: 0`. That makes it safe to schedule and turns "is the write-through holding?" into a question with an answer — a steady-state run reporting non-zero means some writer is still bypassing it.

**JSON output:**

```json
{"status": "ok", "scanned": 1019, "divergent": 45, "repaired": 45, "no_vector_row": 109, "errors": 0, "keys": ["content_tags", "auto_importance"], "dry_run": false}
```

### `trellis admin backfill-name-aliases`

Bind normalized entity display names into the indexed `name` alias namespace for
nodes created before write-time binding shipped.

```bash
trellis admin backfill-name-aliases [--max-nodes <n>] [--format text|json]
```

The default bound is the current node count plus one. The command reads one row
beyond the bound before writing; if that extra row exists, it binds nothing and
exits with validation code `2`. Rerun with a larger bound to resume. Unique
normalized names are idempotent, exact duplicate names are reported as
contested, and blank names are skipped.

Every binding is an `alias.upsert` command with `if_absent=true`, so validation,
policy, idempotency, execution, and audit emission run for each bounded batch.
Concurrent contenders are serialized by `GraphStore.bind_alias_if_absent`;
losers report a live existing winner and never replace it. If that winner's
current node no longer has the normalized name, the same atomic operation closes
the stale alias version and rebinds it; the report counts this as `rebound`.
Policy denials exit `3`; lookup, query, or alias-store failures are reported
separately from genuine skips and exit `5`. JSON failure details identify only
the stage, reason, and entity id — they never echo entity names.

Entity create/update binds the final merged name inside its already-governed
command. An explicitly supplied name is checked even when it equals the stored
value, so retrying after a transient alias failure repairs the index. Alias
maintenance remains fail-soft for that primary entity write; the backfill is
strict and never reports `status: ok` when alias maintenance fails.

### `trellis admin reextract-memories` (lost-extraction repair)

Re-run entity extraction for memories `trellis analyze health` reports as lost (`memory_extraction.lost_document_ids`): stored, but with no entity extracted because the extraction call failed. Saving the memory again cannot repair it, because the exact-hash dedup answers "already exists". **Dry run by default**: without `--apply` no extractor is built, no LLM is called and nothing is written.

```bash
trellis admin reextract-memories [--doc-id <id> ...] [--lost] [--days <n>] [--limit <n>] [--apply] [--force] [--graph-scan-limit <n>] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--doc-id` | — | A document to re-extract. Repeatable. |
| `--lost` | off | Select what `analyze health` reports as lost, read through the same function (`lost_memory_documents`), uncapped and newest loss first. One of `--doc-id` / `--lost` is required (exit `2`). |
| `--days` | `7` | The health window for `--lost`, as in `analyze health --days`. |
| `--limit` | all | Consider at most this many documents (`--lost` ones first). |
| `--apply` | off | Re-extract. Needs `TRELLIS_ENABLE_MEMORY_EXTRACTION` and an LLM route, as every save path does. |
| `--force` | off | Re-extract a document that is not lost: one whose extraction already succeeded, or one an entity already links to. Can mint duplicates of the entities an earlier pass created. |
| `--graph-scan-limit` | `20000` | Doc-linked graph nodes read for the already-extracted check. |

Each document goes through `run_memory_extraction`, the function MCP `save_memory`, corpus sync and conversation ingest call, so the draft policy, the governed `MutationExecutor` batch and the `extraction.failed` telemetry are the save path's own. The audit identifier is `cli:admin-reextract-memories`; a conversation gets the conversation reader's participant names. The document row is only read: content, hash, tags, lifecycle and `updated_at` are untouched. Every pass that writes something, here and on each save path, adds one `extraction.succeeded` event naming the document (counts and labels only); that row is what health and this command read as "done".

**Eligible documents**, checked in this order, each refusal with its reason: `refused_not_found`, `refused_chunk` (a corpus chunk id), `refused_capture` (a `capture:` id; capture never extracts), `refused_not_a_memory` (no `memory.stored` event names the id), `refused_archived`, `refused_superseded`, `refused_labelled` (above what an undeclared route may carry, the skip every save path makes).

**What is skipped** turns first on the document's own extraction record, read without a window:

- **Lost** (a loss row with no strictly newer `extraction.succeeded` row): eligible, whatever links to it. The pass that lost it wrote nothing, so an entity linked to it came from another writer (`save_knowledge` evidence, a caller `entity.create`, another memory's reply) and proves nothing. One exception, from history: a loss recorded by a build that wrote no `extraction.succeeded` rows, followed by a successful pass on that same older build, still reads as lost, and re-extracting it mints its entities a second time. Every document row carries `linked_entities` (`true` for a lost document some graph entity already links to), and text mode marks those rows: inspect them in the dry run before `--apply`, and pass `--doc-id` for the ones you mean.
- **Succeeded** (an `extraction.succeeded` row and no loss at or after it): `skipped_not_lost`. This makes a second run a no-op, including a run whose only write upserted an entity that already existed.
- **Neither row** (a memory saved with extraction off, before success rows existed, or a corpus document synced without `--extract`, which `--doc-id` reaches): `skipped_has_entities` when a node's id is the document id (the document-anchor node), that node has an edge, or a current node's `document_ids` names it; `refused_link_check_truncated` when that link read came back full without finding it (raise `--graph-scan-limit`); eligible otherwise.

**A partial earlier pass** (some commands of its batch succeeded, others failed) wrote an `extraction.succeeded` row and no loss row, so health does not list it and the command reports `skipped_not_lost`. To complete it, re-run it with `--doc-id <id> --apply --force`; the drafts it mints again get new ids, so check for duplicates of the entities the first pass wrote.

**Run one at a time.** Concurrent `--apply` runs are not locked against each other and both send a document they both select.

**Statuses** (closed set): `would_reextract` (dry run), `reextracted`, `skipped_not_lost`, `skipped_has_entities`, `refused_<reason>` (`not_found`, `chunk`, `capture`, `not_a_memory`, `archived`, `superseded`, `labelled`, `link_check_truncated`), and `failed_<kind>`: `failed_extraction_disabled`, `failed_extractor_unavailable`, `failed_extractor_raised`, `failed_no_drafts`, or the `failure_kind` of the `extraction.failed` row the pass wrote (for example `failed_parse_error`, `failed_max_tokens_reached`, `failed_model_error` for an LLM call that raised, `failed_entities_not_written`, or `failed_policy_violation` when a policy gate refused every command). `failed_extractor_raised` is the status of a pass that raised outside its LLM call, which now writes an `extractor_raised` row of that name, and of a raise whose row did not land. A failure does not stop the run; any `failed_*` makes `status: partial` and exit `5`, in both formats.

**Spend basis.** `totals.eligible_documents` and `totals.eligible_characters` are the documents a dry run would send, one extraction call each, and their characters. On `--apply`, `totals.sent_documents` and `totals.sent_characters` count only the documents handed to the extractor, so a document that failed before the send (`failed_extraction_disabled`, `failed_extractor_unavailable`) is not in them; the text output's "Extraction sent" line reads them. No price is assumed.

**Health.** A document stops counting as lost only once an `extraction.succeeded` row for it is strictly newer than its newest loss row, so a successful repair clears it from `lost_document_ids` and `memory_extraction.repaired_documents` counts it. A row at the same instant leaves it lost, and a later loss counts again. An `entity.created` row linked to the document clears nothing, since any writer can link an entity to any document. Two outcomes are counted beside the losses and are never selected by `--lost`: `memory_extraction.partial_extractions` (kind `entities_partially_written`: some commands of the batch landed and some did not, and the pass also wrote `extraction.succeeded`) and `memory_extraction.policy_denied_extractions` (kind `policy_violation`: a policy gate refused every command, which is a decision rather than a loss). A batch that mixes a denial with any other failure stays `entities_not_written`, a loss.

**JSON output:**

```json
{"status": "ok", "dry_run": true, "documents": [{"doc_id": "01EXAMPLE", "status": "would_reextract", "entities_written": 0, "edges_written": 0, "characters": 412, "linked_entities": false}], "totals": {"selected": 1, "not_considered": 0, "by_status": {"would_reextract": 1}, "eligible_documents": 1, "eligible_characters": 412, "sent_documents": 0, "sent_characters": 0, "entities_written": 0, "edges_written": 0, "failed": 0}, "lost_scan_truncated": false}
```

#### Document → content tags (opt-in)

By default document ingestion writes no retrieval-shaping tags — the document is retrievable, but `PackBuilder`'s `tag_filters`, the `signal_quality="noise"` exclusion and the tag-derived importance boost have nothing to work with. Set `TRELLIS_ENABLE_CLASSIFY_ON_INGEST=1` (also accepts `true`/`yes`/`on`) to turn on **classify-on-write**: an inline, deterministic pass (structural + keyword-domain + source-system classifiers, no LLM, microseconds) that stamps `metadata.content_tags` and `metadata.auto_importance` as the document is written.

One flag, six write seams:

| Surface | Seam |
|---------|------|
| `trellis ingest corpus`, `trellis ingest conversations`, the session-capture sweep | `ingest_corpus.sync.sync_records` — parents *and* chunks (the chunk is the retrievable unit, so it inherits the parent's tags) |
| MCP `save_memory` | after both dedup stages, before the put — including every reconcile-on-write verdict that stores a document |
| MCP `save_knowledge` | the evidence document it auto-creates (`mutate.evidence.ensure_evidence_document`) |
| REST `POST /api/v1/documents` | before the store put |
| REST `POST /api/v1/evidence` | before the store put |
| `trellis ingest dbt-manifest` | each model/source description, before the store put (#590) — one call per description, so it takes the single-document seam's guarantees rather than the bulk one's |

The five single-document seams call one helper, `trellis.classify.ingest.classify_metadata_on_write`, so the persisted tag shape does not drift: flag-gated (off returns the caller's metadata untouched), fill-if-absent (existing `content_tags` — an earlier write, or the LLM enrichment pass — are never clobbered), fail-soft on *any* error including a `metadata` that is not a mapping, no auto-`domain` (see below), and a no-op on empty or whitespace-only content, matching the embed-on-ingest skip. The bulk seam calls the same `classify_for_ingest` core inline and shares the flag gate, fill-if-absent and no-auto-`domain`; it has neither the empty-content skip nor the non-mapping guard, because it classifies against metadata already merged with the stored document's.

**Not covered.** `trellis ingest evidence` puts its document straight to the store with no classify hook and no embed, so it stays untagged and keyword-only whatever either flag says. Note the asymmetry with its own REST twin: `POST /api/v1/evidence` submits the governed `evidence.ingest` command and is covered by both flags, while the CLI command of the same name bypasses it. `trellis classify backfill` and `trellis admin reindex-vectors` are the fixes for it, exactly as for pre-flag rows. (`trellis ingest dbt-manifest` was in this paragraph until #590 tagged it and #568 routed it through the embed hook.)

One deliberate omission: the classifier-derived **`domain` facet is dropped** before persisting. `domain` is the only facet that *hard-excludes* a document from a domain-scoped query on mismatch, and the deterministic keyword / source-system classifiers will confidently assign a code-flavoured domain to personal content. The operator-set scalar `metadata['domain']` (the `--domain` flag) is a separate key and is untouched. Every facet that *is* persisted only shapes ranking, sectioning, or noise exclusion — a wrong value degrades ranking at worst, it never hides content.

The drop is persisted as `content_tags.domain: []`, not as a missing key — so **an empty list facet default-passes a tag filter exactly like an absent one** (both document stores, since #282). This is load-bearing rather than incidental: the stores originally default-passed only a `NULL` facet, so `[]` read as a value and every classify-on-write-tagged document was hard-excluded from every domain-scoped query. Turning tagging on would have hidden content. The rule now is *empty carries no value, and no value cannot exclude*; it also repairs rows already written with `domain: []` without a backfill. See [schemas.md → ContentTags](schemas.md#contenttags).

### `trellis classify backfill`

Backfill tags for documents ingested before the flag was enabled, and refresh tags that have drifted (the keyword vocabulary grew, the graph around a document changed). Pages the DocumentStore and re-runs the deterministic tagging pipeline over every item whose `content_tags.classified_at` is missing or older than `--max-age-days`, through the same `reclassify_item` core the programmatic path uses.

```bash
trellis classify backfill [--max-age-days <n>] [--limit <n>] [--page-size <n>] [--include-domain] [--dry-run] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--max-age-days` | `30` | Re-tag items whose tags are older than this. `0` re-tags every scanned item. |
| `--limit` | `0` (all) | Stop after scanning this many documents. |
| `--page-size` | `100` | Documents fetched per store round-trip. |
| `--include-domain` | off | **Dangerous** — let the classifiers (re)assign the hard-excluding `domain` facet. See below. |
| `--dry-run` | off | Report what would change without writing tags or emitting events. |
| `--format` | `text` | `text` or `json`. |

Tag writes pass `preserve_updated_at=True`: re-tagging is derived metadata and does not make a document's information fresher, while `updated_at` drives the recency decay in `retrieve.strategies`. Without it a first backfill over an untagged corpus would rewrite every row and flatten recency ordering across the whole store.

Like the two backfills above, this command does **not** require the `TRELLIS_ENABLE_CLASSIFY_ON_INGEST` flag — invoking it *is* the opt-in. It never deletes tags: an item the pipeline produces no signal for keeps whatever it had, and is counted under `skipped_no_signal`. Each write emits a `TAGS_REFRESHED` event carrying the before/after tag diff; a dry run emits nothing.

Every scanned document lands in exactly one bucket: `refreshed`, `skipped_fresh` (stamp newer than `--max-age-days`), `skipped_unchanged` (stale stamp, but re-running the pipeline produces the same tags — so nothing is written and no event is emitted), `skipped_no_signal`, `skipped_missing_content`, `skipped_precedent` (a promoted precedent's row, whose lifecycle and tags belong to the precedent handlers), or `errors`. That means **`--dry-run` previews what would *change*, not what is merely stale**, and the two runs agree. An unchanged document keeps its old `classified_at` and is re-scanned (never rewritten) by the next backfill.

The scan is fail-soft per document: a row that fails to process — a hand-edited `auto_importance`, a `content_tags` value of the wrong shape — is logged with a traceback, counted in `errors`, and skipped; the rest of the store is still backfilled. `status` is then `"partial"` rather than `"ok"`. The exit code stays `0` (matching `admin reindex-vectors`) — read `errors` / `status`, not the exit code, to detect a partial run. A malformed `classify:` block in `config.yaml` is a different failure: the command exits `1` with `{"status": "error", ...}` before scanning anything.

`--include-domain` re-enables the facet classify-on-write deliberately drops, with the same hazard: a deterministic keyword match that assigns the wrong `domain` will hide the document from domain-scoped retrieval rather than merely mis-rank it. Leave it off for a backfill over mixed content; use it only with a vocabulary you trust (`classify.domain_keywords` in `config.yaml`) or an enrichment-mode pipeline.

Two things to know about how this differs from classify-on-write:

- **The backfill honours `classify.domain_keywords`; classify-on-write does not.** The write path uses built-in defaults because it drops the `domain` facet anyway. Here a keyword hit still contributes `retrieval_affinity`, adds the classifier to `classified_by`, and raises that classifier's confidence (which drives per-facet merge precedence) — so a backfilled document can carry slightly different tags than the same document tagged at ingest, even with `--include-domain` off. That is intentional: a backfill is an explicit operator action, and reading the operator's configured vocabulary is the point of writing it.
- **Tag writes are a sanctioned exception to the governed-mutation pipeline.** Both this command and classify-on-write write `metadata.content_tags` / `metadata.auto_importance` straight to the DocumentStore and emit `TAGS_REFRESHED` by hand rather than routing through `MutationExecutor`. A refresh rewrites derived metadata on an existing row — no entity created, no content changed, fully reconstructible by re-running the pipeline — while per-row validate/policy/idempotency stages are uneconomical at whole-store scale. The `TAGS_REFRESHED` event preserves the audit trail. See the module docstring of `trellis/classify/refresh.py`.

**JSON output:**

```json
{"status": "ok", "scanned": 240, "refreshed": 31, "skipped_fresh": 200, "skipped_unchanged": 0, "skipped_no_signal": 6, "skipped_missing_content": 3, "skipped_precedent": 0, "errors": 0, "dry_run": false, "include_domain": false, "item_ids_refreshed": ["doc-1", "doc-2"]}
```

### `trellis classify shadow`

Record what an LLM says about stored documents **without serving it** — the precondition for teaching the deterministic classifier a vocabulary it has never observed ([#321](https://github.com/ronsse/trellis-ai/issues/321) Phase 1).

```bash
trellis classify shadow [--limit <n>] [--max-age-days <n>] [--page-size <n>] [--model-id <label>] [--dry-run] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--limit` | `0` (all) | Stop after scanning this many documents. |
| `--max-age-days` | `-1` | Re-judge shadow records older than this. The default judges only documents with **no** shadow record — each one costs a model call. |
| `--page-size` | `100` | Documents fetched per store round-trip. |
| `--model-id` | `""` | Label recorded on each record and event (e.g. `hermes3:8b`). Defaults to the classifier's name. |
| `--dry-run` | off | Compute records without writing them or emitting events. |

Requires an `llm:` block in `config.yaml`; without one the command exits `1` naming what is missing rather than silently shadowing nothing. A **local** model is the intended configuration — the pass is ~1.6 s per document against a whole corpus, which is free and private on-host and expensive anywhere else.

**Labelled documents are not sent to a route that is not declared local.** A document labelled above `internal` (`confidential` or `restricted`), or whose label cannot be read, is skipped and counted: `skipped_egress_withheld` in the JSON report, and an `egress_withheld:` line in the text report when the count is non-zero. It is never an error and does not change the exit code. Declare the `classify_shadow` route local with `local: true` in the `llm:` block (or its tier) to classify them. Unlike `worker enrich`, shadow counts a withheld document as scanned. See [Keeping labelled content off a hosted model](#keeping-labelled-content-off-a-hosted-model).

**Why a separate key.** Verdicts are written to `metadata.content_tags_shadow`, never to `content_tags`. Two things follow, and both are the point:

- **Retrieval does not move.** No pack ranking changes while the corpus accrues, so this is safe to run against a production store. The guarantee is enforced in two independent places: tag filters address the JSON path `$.content_tags.<facet>`, so a sibling top-level key is structurally unaddressable; and `trellis.retrieve.servable.strip_non_servable` runs where `PackBuilder` collects every strategy's results, so it covers strategies added later and out of tree, not just the built-ins. Note the scope of that claim — shadow tags never reach a *pack*; they are not confidential. `GET /api/v1/documents` returns them to a read-scoped caller, correctly, since that is the same access path as the content they describe.
- **It avoids destroying data on a vocabulary collision.** The deterministic path emits `ContentType` values (`error-resolution` / `procedure` / `code`); the enrichment path emits `DEFAULT_CLASSIFICATIONS` (`reference` / `research` / `notes` / …). The two overlap in exactly one value, `documentation`. Writing LLM output into `content_tags` would replace one taxonomy with another — and would in fact raise `ValidationError`, since `ContentTags.content_type` is a closed `Literal`. The shadow record stores the LLM's vocabulary verbatim, because the disagreement is the measurement Phase 2 mines.

Each judged document also emits a leak-safe `MEMORY_OP_JUDGED` event ([#264](https://github.com/ronsse/trellis-ai/issues/264)'s substrate — this is its classify-layer instance, not a parallel channel): digest, `content_type` verdict label, confidence, and a subject pointer. The open-vocabulary `domain` tags stay **off** the event — a value like `yellowstone-national-park` reveals subject matter, and the event log has a different access/retention profile than the doc store. A document that produces no tags still emits a verdict of `unclassified`: "the model looked and produced nothing" is the coverage signal the pass exists to measure.

This is a batch pass only, never an ingest hook. Classify-on-write is deterministic and inline for a reason (microseconds, no network); a model call there would spend the write path's latency budget on a measurement. Documents written since the last pass are covered by re-running it.

**JSON output:**

```json
{"status": "ok", "scanned": 999, "written": 964, "skipped_fresh": 0, "skipped_no_signal": 31, "skipped_missing_content": 4, "skipped_redacted": 0, "errors": 0, "stale_snapshot": 0, "dry_run": false, "item_ids_written": ["doc-1", "doc-2"]}
```

`stale_snapshot` ([#421](https://github.com/ronsse/trellis-ai/issues/421)) counts documents another writer changed while the model was judging them. The model call sits between the row's read and its write, so the write re-reads and overlays only the shadow key — the record still lands, on the current content, and every live tag written in the meantime survives. It is a **subset of `written`**, not a failure bucket, so it does not move `status`. A row deleted inside that window is not re-inserted and is counted in `errors`.

`skipped_redacted` counts documents redacted inside the same window. The verdict was derived from text that no longer exists, so it is dropped rather than written onto the blank tombstone: no shadow record, no `MEMORY_OP_JUDGED` event, and not an `error`, so `status` and the exit code do not move. Every scanned document still lands in exactly one bucket. The text summary prints a line for it only when it is non-zero.

### `trellis classify shadow-report`

Compare shadow tags against live tags, per facet and per document. Read-only.

```bash
trellis classify shadow-report [--limit <n>] [--page-size <n>] [--per-document] [--format text|json]
```

Answers the two questions that decide whether a shadow corpus is worth promoting from: where does the LLM produce a facet the deterministic pipeline leaves empty (`live_missing` — the coverage gain), and where do the two disagree outright (`disagreed`).

`agreement_rate` is `null` when nothing is comparable, rather than `0.0` or `1.0`. A rate over an empty denominator is not a measurement, and reporting one as a number is how a metric ends up wired to a constant.

An empty `domain` list counts as **absent**, not as a value. Every document classify-on-write tags stores `domain: []` deliberately, so counting it as "live said something different" would report near-total disagreement on the one facet where the live side has, by design, said nothing.

`out_of_vocabulary_content_types` counts shadow `content_type` values outside the live `ContentType` vocabulary — the collision above, made countable. A non-empty map means promoting shadow `content_type` wholesale would mean *adopting a different taxonomy*, not refining the current one.

**JSON output:**

```json
{"status": "ok", "scanned": 999, "with_shadow": 964, "facets": {"content_type": {"agreed": 88, "disagreed": 42, "live_missing": 780, "shadow_missing": 12, "both_missing": 42, "agreement_rate": 0.677}}, "out_of_vocabulary_content_types": {"reference": 310, "notes": 204}}
```

### `trellis classify tag-candidates`

Mine the shadow corpus for keyword rules the deterministic classifier could own, so the LLM can be switched off for what has been learned ([#321](https://github.com/ronsse/trellis-ai/issues/321) Phase 2) — "documents containing `todoist` were tagged `task-management` in 40 of 41 cases; propose that keyword".

```bash
trellis classify tag-candidates [--facet <name>] [--limit <n>] [--emit/--no-emit] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--facet` | `domain` | Shadow facet to mine. `domain` is the only facet with a config write target. |
| `--limit` | `50000` | Cap on documents scanned. |
| `--emit / --no-emit` | emit | Emit a `TAG_KEYWORD_CANDIDATE` event per candidate. `--no-emit` is a dry run and does not advance the cooldown. |

**Surface-only, never auto-applied.** The command proposes; it never writes `config.yaml`. The text output ends with a ready `trellis classify apply-rule tag_keyword <keyword> <tag> --source-event-id <event-id>` line per candidate — not a `config.yaml` fragment to hand-paste. The event id is looked up via `GET /api/v1/classify/candidates` (or the Tag Rules UI tab); promoting (or undoing) then goes through the governed Apply/Revoke review below. That is not a missing feature: `domain` is the one facet that *hard-excludes* a document from a domain-scoped query, so a wrong promoted keyword **hides** content rather than merely mis-ranking it (the #282 failure mode). A human approves every domain promotion.

Thresholds come from the `ParameterRegistry` under component `learning.tag_evolution`. The **analyzer** never substitutes a default — a missing key raises, naming it and its recommended seed. The **command** seeds the recommended values for that run and warns on stderr, matching `trellis analyze schema-evolution`; nothing seeds this component automatically, so hard-failing would mean failing on every deployment. Seed them for real (making runs reproducible) from `trellis.learning.tag_evolution.RECOMMENDED_SEED_VALUES`:

| Key | Seed | Gate |
|-----|------|------|
| `tag_keyword_min_support` | `30` | Documents containing the keyword **and** carrying the tag. |
| `tag_keyword_min_precision` | `0.75` | `support / keyword_documents` — how reliably the keyword predicts. |
| `tag_keyword_min_lift` | `0.25` | Minimum `lift - 1` over the tag's base rate. |
| `tag_keyword_min_corpus` | `30` | Shadow-corpus floor; below it, nothing is surfaced at all. |
| `tag_keyword_cooldown_days` | `7` | Days before an unchanged candidate re-surfaces. |

`min_support` and `min_lift` follow the precedent in `learning/tuners/auto_promote.py` (30 samples / 0.25 effect) rather than inventing a second statistical convention.

An out-of-range threshold (`min_precision` outside `(0, 1]`, a negative `min_lift`) or a malformed `classify.domain_keywords` block exits `1` with the message, not a traceback.

**Lift is the load-bearing gate.** In a corpus where one tag is on most documents, *every* keyword has high precision for it — precision alone would surface the whole vocabulary as "perfectly predictive". Lift measures how much better than the tag's own base rate the keyword does, so a keyword that only matches the base rate dies.

The analyzer shares the four constraints of the well-known promotion loop it is modelled on: read-only against the corpus (the only write is the event), thresholds-or-raise, idempotent across runs (a candidate re-surfaces only on ≥20% support growth or an elapsed cooldown — shared with `schema_evolution` via `trellis.learning.cooldown`), and it **filters its own writes** — a keyword the live classifier already owns is excluded before counting, so a promoted keyword can neither be re-proposed nor read its own prior promotion as fresh evidence.

Two properties of `KeywordDomainClassifier` shape the safety story. It matches keywords as *substrings* while the analyzer mines whole *tokens*, so a mined keyword always fires (the mining is strictly more conservative than the matching). And a domain needs **two** distinct keyword hits before it is assigned — so promoting a single keyword cannot by itself make the classifier assign a domain, and one bad promotion cannot hide a document on its own.

**What this does not measure.** Promotion is gated on *agreement with the LLM*, not on retrieval outcome. Agreement shows the deterministic rule imitates the model; it does not show either was useful. Closing that requires joining promoted tags back to pack feedback — the same attribution machinery `learning/pack_observations.py` runs. Until that join exists this is a distillation step with a human gate, not a closed learning loop, and every candidate's `notes` say so.

**JSON output:**

```json
{"status": "ok", "facet": "domain", "emitted": true, "candidates": [{"candidate_id": "3f2a...", "facet": "domain", "keyword": "todoist", "tag": "task-management", "support": 40, "keyword_documents": 41, "tag_documents": 44, "corpus_documents": 964, "precision": 0.976, "recall": 0.909, "lift": 21.4, "has_write_target": true, "example_item_ids": ["doc-1"], "recurrence_count": 0, "notes": ["gated on agreement with the LLM, not on retrieval outcome — this shows the rule imitates the model, not that either helped", "domain hard-excludes on mismatch: a wrong keyword hides documents from domain-scoped queries rather than re-ranking them — human approval required"]}], "domain_keywords_fragment": {"task-management": ["todoist"]}}
```

### `trellis classify label-candidates`

Point a person at documents they may want to label. A read-only scan counts how
often four plain patterns match in each document's text and reports **which
document, which rule, how many times**. Nothing in the store sets a sensitivity
label for you, and in a large store nobody finds every sensitive document by
reading; this narrows the search.

```bash
trellis classify label-candidates [--limit <n>] [--page-size <n>] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--limit` | `5000` | Cap on documents read. The report says whether the scan stopped at it. |
| `--page-size` | `100` | Documents fetched per page. |

| Rule | Fires on |
|------|----------|
| `email_address` | an email-address shape (`local@domain.tld`) |
| `phone_number` | a US/Canada phone number with separators, such as `(212) 555-0123` |
| `us_ssn_shape` | a US SSN or ITIN shape (3-2-4 digits); shape only, not a validity check |
| `card_number_luhn` | a 13-19 digit run, optionally split by spaces or hyphens, that passes the Luhn check |

The rules live in `LABEL_RULES` in `trellis/classify/label_proposer.py`, the one
place to read or change them. Each has a match test and a near-miss test.

**It never prints the value it matched.** A finding is a document id, a rule
name and a count. There is no excerpt, no text around the match and no matched
string, in JSON, in text or in logs (the scan logs counts only). A report that
quoted the value would be a copy of what the label protects, with no label on
it.

**It writes nothing.** No label, no tag, no event, no queue row. Applying a
label is the owner's decision, made through the existing route:

```bash
trellis curate classify-sensitivity <doc_id> --sensitivity <level>
```

The Memories tab of the UI (`/ui/`) shows the same label and relabels through
`POST /api/v1/documents/{id}/sensitivity`; `GET /documents` rows and
`GET /documents/{id}` carry it as `label` (`sensitivity`, `stored`, `corrupt`,
`external_readable`). Its "readable by" lines hold when auth is required: with
auth off every caller holds every scope and reads every label.

This is a `classify` command, beside the other propose-for-a-human commands
(`tag-candidates`, `domain-candidates`), rather than a `curate` command, because
`curate` is where governed writes happen and this one makes none. The group's
other commands tag *content*; the label this command points at is the access
label (`DataClassification`), a different schema, so a finding is a prompt to run
`classify-sensitivity`, not a content tag. The command does not touch
`regulatory_tags` and implies no floor for any finding.

**A miss proves nothing, and this is not a PII guarantee.** The rules are four
fixed shapes. They do not read medical, financial or other content that has no
fixed shape, and they do not read names. They also over-report: an asset named
`icon@2x.png` reads as an email address, and a 13-digit millisecond timestamp
passes a Luhn check about one time in ten. A card number followed by a space and
a three-digit code can be missed, and an address with a non-ASCII local part is
not matched. Precision on a real store has not been
measured. Both the text and the JSON output carry this notice.

**What it reads and skips.** Chunk rows are not read: a chunk takes its parent's
label and the parent holds the same text. A document that already carries a
`data_classification` record, of any value and including a malformed one, is
skipped and counted in `skipped_labelled`, since a person has decided about it.
The exception is a record whose `classified_by` is exactly `["regulatory-tag"]`:
`curate tag-regulatory` created it on an unlabelled document, nobody chose its
level, so the document is still scanned. Any relabel, `internal` included, adds
`caller` and makes it a label. A document with no text is counted in `skipped_unscannable`. `documents_read`
counts every row fetched, which is what `--limit` caps.

**A scan that stopped at `--limit`** reports `stopped_at_limit: true` and
`status: "partial"` and still exits `0`, as `classify backfill` does; the text
output says the result is not the whole store. `stopped_at_limit` is `false`
only when nothing followed the last document read. The exit code is the same for
`--format text` and `--format json`.

**JSON output:**

```json
{"status": "ok", "limit": 5000, "stopped_at_limit": false, "documents_read": 3, "documents_scanned": 2, "skipped_labelled": 1, "skipped_unscannable": 0, "documents_flagged": 1, "rules": ["email_address", "phone_number", "us_ssn_shape", "card_number_luhn"], "findings": [{"doc_id": "doc-1", "rule": "email_address", "matches": 2}], "notice": "A miss proves nothing: ..."}
```

### Classify rule review — Apply / Revoke 

`tag-candidates` / `domain-candidates` (above) only *propose*: their text
output ends with a ready `apply-rule` invocation per candidate rather than a
`config.yaml` fragment to hand-paste (that path had no audit trail). This
section is the governed "approve" step that sits on top of mining — an
**operator overlay**, not a third mining command.

**Precedence.** `trellis.classify.factory.effective_domain_keywords()` /
`effective_domain_aliases()` merge three layers, lowest to highest: built-in
defaults < `config.yaml` < `classify_overrides.json` (`<data_dir>/stores/`,
a `DegradableJsonStore` subclass — reads degrade row-by-row, writes refuse
whole, same posture as `PolicyStore` / `AdvisoryStore`). An applied row
always wins over the same key in `config.yaml`: an operator approving a
mined candidate through this path is a more specific, more recent decision
than whatever is sitting in a host-local file Trellis never writes to
itself.

**Governed, not a direct write.** Apply and revoke route through
`Operation.CLASSIFY_RULE_APPLY` / `CLASSIFY_RULE_REVOKE`, via a dedicated
admin-only executor (`build_classify_rules_executor`) rather than the
general curate executor — this changes what the classifier does to every
future document, not one piece of content. Both the CLI and the admin-scoped
REST route submit the same `Command`, so a denying policy, a degraded
overlay store, or a malformed candidate is refused identically on either
surface (Stage 2 always runs, AGENTS.md).

```bash
trellis classify apply-rule <kind> <key> <target> --source-event-id <id> \
    [--support <n>] [--precision <f>] [--lift <f>] [--by <who>] [--format text|json]
trellis classify revoke-rule <kind> <key> [--by <who>] [--format text|json]
trellis classify effective-rules [--format text|json]
```

| Argument / option | Description |
|---|---|
| `kind` | `tag_keyword` or `domain_alias`. |
| `key` | Keyword (`tag_keyword`) or alias (`domain_alias`) to apply/revoke. |
| `target` (apply only) | Domain (`tag_keyword`) or canonical tag (`domain_alias`). |
| `--source-event-id` (apply, required) | The `TAG_KEYWORD_CANDIDATE` / `DOMAIN_ALIAS_CANDIDATE` event this rule was mined from. `tag-candidates` / `domain-candidates` print a `candidate_id`, not this id — read it from `GET /api/v1/classify/candidates`'s `source_event_id` field for the same candidate. Kept so the applied row traces back to the event that proposed it, without a reviewer having to join back to it by hand. |
| `--support` / `--precision` / `--lift` (apply) | The candidate's own mining metrics, carried onto the audit event. |

`revoke-rule` is **refused, not a no-op**, when `(kind, key)` has no overlay
row — including when the effective rule instead comes from `config.yaml`:
that row was never written by this store and cannot be un-applied through
it. `effective-rules` is read-only parity for `GET /api/v1/classify/rules`
(see below): both call `effective_classify_rule_rows()`, badging every
effective keyword/alias row by `source` (`default`, `config`, `overlay`).

**REST** (`src/trellis_api/routes/classify_rules.py`; admin scope
(`SCOPE_ADMIN`) on every write and on the candidate listing, read scope on `GET /classify/rules`, mirroring
`policies.py`'s mixed-scope mounting):

| Method & path | Scope | Description |
|---|---|---|
| `GET /classify/candidates` | admin | List mined candidates (`?limit=`). No `status` filter server-side — filter client-side on `status == "open"`. Admin because the keyword and alias text is mined from every document, hidden ones included, and carries no document ids to filter a read key by; a read key gets `403`. |
| `POST /classify/candidates/mine` | admin | Run the tag-keyword / domain-alias miners inline and emit candidate events — reuses the same analyzer functions `tag-candidates` / `domain-candidates` call, not a reimplementation. Body: `{"kinds": ["tag_keyword", "domain_alias"], "scan_limit": null, "use_recommended_defaults": true}`. |
| `POST /classify/candidates/{candidate_id}/dismiss` | admin | Mark one candidate dismissed (no body). `404` if no such candidate. |
| `POST /classify/rules` | admin | Apply one candidate. Body is `ClassifyRuleApplyRequest`: `kind`, `key`, `target`, `source_event_id` (required — the candidate's `source_event_id`, **not** its `candidate_id`), optional `support`/`precision`/`lift`. |
| `DELETE /classify/rules/{kind}/{key}` | admin | Revoke one applied (overlay-sourced) rule. |
| `GET /classify/rules` | read | Every effective rule, badged by `source`. |

**JSON shapes:**

```json
{"status": "ok", "tag_keyword_count": 2, "domain_alias_count": 0, "used_recommended_defaults": [], "candidates": [{"candidate_id": "3f2a...", "kind": "tag_keyword", "key": "todoist", "target": "task-management", "status": "open", "recurrence_count": 0, "example_count": 3, "notes": [], "metrics": {"support": 40, "precision": 0.976, "lift": 21.4}, "emitted_at": "2026-10-11T00:00:00Z", "source_event_id": "evt-9c1..."}]}
```

```json
{"count": 2, "rules": [{"kind": "tag_keyword", "key": "todoist", "target": "task-management", "source": "overlay", "applied_at": "2026-10-11T00:00:00Z", "applied_by": "cli:alice", "source_event_id": "evt-9c1..."}]}
```

**UI:** the "Tag rules" tab (`src/trellis_api/static/index.html`) lists open
candidates with Apply/Dismiss actions and the effective-rule table with
Revoke restricted to `source === "overlay"` rows — the same refusal the
`DELETE` route enforces, surfaced before the request rather than only after
it fails.

### `trellis ingest evidence`

Ingest evidence from a JSON file.

```bash
trellis ingest evidence <file> [--reingest-redacted] [--format text|json]
```

| Argument | Required | Description |
|----------|----------|-------------|
| `file` | **Yes** | Path to evidence JSON file |
| `--reingest-redacted` | No | Write over an `evidence_id` that was redacted. Without it a write to a redacted id exits `2` (`redaction_tombstone_overwrite`, in text and JSON alike) and the row stays blank; with it the row is written and stamped `reingested_after_redaction` (see `trellis curate redact`) |

An `evidence_id` starting `trace-summary:` exits `2` (`reserved_trace_summary_id`, in text and JSON alike) and nothing is written: that prefix belongs to the trace embed worker. An `evidence_id` starting `capture:` exits `2` the same way (`reserved_capture_id`): that prefix belongs to the session-capture sweep (#1448).

**Example:**

```bash
cat <<'EOF' > /tmp/evidence.json
{
  "evidence_type": "snippet",
  "content": "The connection pool should use a max of 20 connections per process.",
  "source_origin": "manual",
  "uri": "https://wiki.internal/db-guidelines"
}
EOF

trellis ingest evidence /tmp/evidence.json --format json
```

**JSON output (success):**

```json
{"status": "ingested", "evidence_id": "01JRK6M3QF8GHTM2XVZP3CWD9E", "evidence_type": "snippet"}
```

A path that does not exist, a directory, an unreadable file, invalid JSON or a schema failure exits `2`, with the same JSON shape as `ingest trace`'s.

The evidence's `uri`, when it has one, is stored in the document's metadata under `uri`. The file has no `summary` field, so this command cannot create a reference document (next section).

### Reference documents (`save_memory(summary=, uri=)`)

A long document is saved as **one row**: `content` is the full text, `metadata["summary"]` is a short summary the caller wrote, `metadata["uri"]` is a link to the original. Only the summary is embedded and shown in a pack; `get_items` returns the full text.

```text
save_memory(content=<full text>, summary=<your own short summary>, uri=<link to the original>)
```

Giving `summary` stamps `document_form: "reference"` when the metadata names no form. The parameter means "store a reference", so a `metadata` form other than `reference` (a `document_form`, or a flat `content_type` outside the ContentType vocabulary) is refused, naming the form found; a plain `summary` key on another form goes in `metadata`, not in the parameter. A parameter and a `metadata` key of the same name that disagree are refused too. Every one of these refusals, and an unusable `summary`, writes nothing and records a `WRITE_REJECTED` event, as an empty `content` does. Over REST or Python, write the same three keys flat: `{"document_form": "reference", "summary": "...", "uri": "..."}`.

**When it applies.** A row is *summary-served* only when all four hold: `document_form` is `reference`, `summary` is a non-empty string, the stripped summary is at most the embed cap (8,000 characters), and the row is not a chunk (it has no `parent_doc_id`). A summary over the cap is no summary here (the embedder would see only a cut of it), so such a row is read as any other document. The rule is about the row, not the writer: it also applies to a row already stored this way and to a corpus file whose frontmatter names both the reference form (`document_form: reference`, or `content_type: reference`, which sync renames) and a `summary:`. A row stored this way changes its keyword excerpt at deploy and its embedding at its next re-embed. A corpus file whose frontmatter has a `summary:` and does not also name the reference form is untouched, and so are the chunks of any file. Corpus sync chunks a file longer than the embed cap and then embeds its chunks, not its parent, so the parent of a chunked reference is summary-served for keyword reads only. `trellis.retrieve.reference.summary_of` is the one definition.

| Where | What a summary-served reference does |
|-------|---------------------------------------|
| Embedding (`build_vector_row`: the live hook, `EvidenceIngestHandler`, `trellis admin reindex-vectors`) | embeds the summary, not `content[:8000]`; the vector row's `content` excerpt is cut from the summary; the summary itself is not copied into the vector row's metadata |
| Pack excerpt | cut from the summary on the keyword, semantic and public-only reads. Keyword search still matches the body, so a hit on a body term is served as the summary. A document cannot reach the graph axis, whose excerpts come from node properties |
| Pack markdown | one line under the excerpt: ``Summary only. Source: `<uri>`. Full text: get_items.`` (no `Source:` without a `uri`). Index mode renders no such line |
| `get_items` | ``Source: `<uri>` `` above the full body |

A keyword pack item carries `metadata["excerpt_source"] = "summary"` in place of the summary, and the formatter reads only that marker. The key is reserved: a stored value is dropped and re-derived. `PACK_ASSEMBLED` rows are built from an allowlist of fields and never held the summary. The `MEMORY_STORED` event of a `save_memory` call carries the whole metadata, so it carries the summary.

A `POST /vectors` row for a stored document is built from the document (`shape_vector_row`, the rule `build_vector_row` applies too), so a caller can neither undo the summary excerpt nor stamp `excerpt_source` or a `uri` on a document that is not a summary-served reference; the row's `uri` is the document's.

**Write limits.** The evidence handler (both `save_memory` and `POST /evidence`) refuses a `reference` document, with nothing written, whose `summary` is not a string, is empty after stripping, or is longer than the embed cap (8,000 characters); the message states the length and the limit (`evidence_ingest_shape`). Corpus sync and the other document writers do not run this check, which is why the predicate holds the cap itself. The `uri` is untrusted: a pack and `get_items` render it on one line inside a code span with backticks escaped, and not at all when it is longer than 500 characters.

**Overwrites.** `evidence.ingest` at an id that already holds a document replaces the row, content and metadata alike, and stays allowed (re-sync, capture and repair re-put their own ids). When the replacement changes something, the `evidence.ingest` handler emits `document.overwritten` (`EventType.DOCUMENT_OVERWRITTEN`, #1319) beside `MUTATION_EXECUTED`, whose payload is unchanged. Its payload holds `doc_id`, `command_id`, `operation`, `requested_by` (and `requested_by_claim` when present), `diff_state`, `replaced_redaction_tombstone`, `content_changed`, `old_content_sha256` / `new_content_sha256`, and the sorted names of `metadata_keys_added`, `metadata_keys_removed` and `metadata_keys_changed`, each with a `_truncated` count: digests and key names, never text or values. Each list names at most 32 keys (the rest are counted in its `_truncated` field), and a name longer than 64 characters is recorded as `sha256:<digest>`; shorter names are recorded as written, without a secret scan. A re-put that changes nothing emits nothing; the classifier's `content_tags.classified_at` and `content_tags.importance_scored_at` stamps are ignored when comparing, and every other value, tag verdicts included, counts. A deliberate re-ingest over a redaction tombstone is recorded with `replaced_redaction_tombstone: true`. The record is advisory: a replaced row that cannot be compared is recorded as `diff_state: "unresolved"`, and a failure to emit is a result warning, never a failed write. Only the `evidence.ingest` handler records: doors that call `put_document` directly replace a row with no record, namely `trellis ingest evidence`, corpus re-sync and the session-capture sync, `trellis ingest dbt-manifest`, the `precedent.promote` handler's document write, and the metadata-only writers. `trellis analyze health` counts the window's overwrites in `write.overwrites` and on the `Writes:` line; they are never a warn reason, and they are not a subset of accepted writes, since a `strict`-embed write replaces the row before an embed failure fails the command.

**Known limits.**

- Saving the same body again with a different summary is deduplicated by content hash: the first live row is kept and the new summary is dropped. An archived row with the same body does not count (#1389).
- The vector row is an embed-time snapshot. A later metadata-only write that changes `summary` does not re-embed; run `trellis admin reindex-vectors --force` to re-embed from the new summary.
- `get_items` defaults to `max_tokens=4000` (about 16,000 characters). A longer body answers `over token budget` and names the id; re-fetch with a larger `max_tokens`.
- The public-only read path serves the summary excerpt but renders no link line.
- The summary is the caller's. Nothing here generates one or records who wrote it.

### `trellis ingest corpus`

Sync a directory of `.md`/`.markdown` files (e.g. a notes vault) into
the document store, idempotently. Any other file is reported as
`skipped_unsupported`, never converted — format conversion (PDF, audio,
per-tool exports) is the client's pre-step, per the normalization
boundary in [`adr-corpus-ingestion.md`](../design/adr-corpus-ingestion.md) §8.
Some paths never reach that report at all: paths `--include` does not
match, and dot-files, dot-directories (tool state such as `.obsidian/`)
and symlinked directories below the root (never followed). A directory
that cannot be read, the root included, is skipped and reported as an
`unreadable_directory` warning. A path that does not exist exits `2`.

```bash
trellis ingest corpus <path> [--source-system corpus] [--domain X] \
    [--tag k=v ...] [--include '*.md'] [--dry-run] [--prune] [--extract] [--format json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `path` | — | Directory (or single file) to ingest |
| `--source-system` | `corpus` | Corpus namespace — part of every `doc_id` (`corpus:<source_system>:<sha1(relpath)>`); the classification layer keys on it (e.g. `obsidian`) |
| `--domain` | — | Domain tag applied to every written document |
| `--tag k=v` | — | Extra metadata (repeatable). A reserved key is refused with exit `2` in either `--format`, and nothing is written: the frontmatter-reserved keys below, the governed pointer keys (`lifecycle`, `evidence_ref`, `correction_proposal_id`, `correction_of`, `correction_evidence_uri`, `domain_resolution`) and `content_tags` ([#1456](https://github.com/ronsse/trellis-ai/issues/1456)); the JSON names them in `refused` |
| `--include` | all files | Glob filter over relative paths (repeatable) |
| `--dry-run` | off | Report the full plan (files, chunk counts, skips) without writing |
| `--prune` | off | Delete documents whose source file is gone; one it cannot check is kept and the run exits `5` (see *Pruning fails closed*) |
| `--extract` | off | Mine entities/edges from prose into the graph (see below) |

Re-running over an unchanged tree performs zero writes (`content_hash`
comparison). Edited files re-put under the same `doc_id` and re-embed
changed chunks; moved files are re-keyed via `get_by_hash`, not
duplicated, and keep the sensitivity label and the lifecycle state (archived,
superseded) stored on the row they replace (see *What changes for a labelled
document* and *A moved file keeps its lifecycle state*). Documents longer than the 8,000-char embed cap are split
into paragraph-aware **chunk documents**
(`<parent_doc_id>#chunk-<i>`, metadata `{parent_doc_id, chunk_index,
chunk_count, source_path, char_span}`) — with
`TRELLIS_ENABLE_EMBED_ON_INGEST=1` the chunks are what gets embedded,
so long-document content is semantically retrievable. Markdown YAML
frontmatter becomes document metadata and `[[wikilinks]]` are collected
into `metadata.wikilinks` (candidates only — no graph writes). A frontmatter
key the sync layer or a governed writer owns is stored under `frontmatter_<key>`
instead: `source_path`, `source_system`, `chunk_count`, `parent_doc_id`,
`chunk_index`, `char_span`, `domain_resolution`, `lifecycle` and `evidence_ref`.
So a note cannot archive or supersede itself or name an evidence document by
frontmatter, and a re-sync keeps a `lifecycle` a governed path stored on the row.
A note that declares both a reserved key and its namespaced name (`lifecycle`
and `frontmatter_lifecycle`) keeps both, in either order: the reserved key's
value is at `frontmatter_lifecycle`, the literal one at
`frontmatter_frontmatter_lifecycle`, and the report carries a
`frontmatter_key_collision` warning
([#1456](https://github.com/ronsse/trellis-ai/issues/1456)). The same holds at
any depth: the declared names `lifecycle`, `frontmatter_lifecycle`, ... up to the
first depth the note does not declare each move one level out, a deeper one keeps
its own name, so no value is lost and the stored keys and warnings do not depend
on the order of the lines.
A re-sync merges the stored metadata under the new, so a top-level key a row
stored before a key was reserved stays until the row is rewritten without it.
**A sync never lifts a noise demotion** ([#1456](https://github.com/ronsse/trellis-ai/issues/1456)):
when the parent row a file replaces (its own on an edit, the old path's on a
move) stores `content_tags.signal_quality = "noise"`, the new row keeps it
whatever the frontmatter `content_tags`, the classifier or a move would have
written; the other facets are this run's. The stored `classified_at` and
`importance_scored_at` are kept exactly as stored (absent when absent), so
`trellis classify backfill` ages a kept row as it would an untouched one rather
than reading it as never classified. No stored record tells a demotion
`analyze apply-noise-tags` wrote from one a note's frontmatter once declared, so
both are kept. **Frontmatter `signal_quality: standard` does not override a
stored `noise`**: neither does removing the line, editing the note or moving it.
**Reusing a path inherits its demotion**: a different note written at a path
whose old note was deleted is an update of the same id unless a `--prune` run
removed the old row in between, so it keeps the old row's `noise`. The way out
is [`trellis curate lift-noise`](#trellis-curate-lift-noise), a governed write;
a write that changes the stored value away from `noise` is not undone by a
later sync, unless the note's own frontmatter then declares `noise`.
`counts.demotions_kept` reports how many parent rows a run kept (on
`--dry-run`, would keep). A chunk whose bytes change still takes its parent's
tags, and a moved file's chunks are rebuilt from the parent.
Cross-file near-duplicates are warned about in the report, never
skipped. Every new/changed file emits `MEMORY_STORED`; each run emits a
`CORPUS_SYNCED` summary event.

**Pruning fails closed** ([#633](https://github.com/ronsse/trellis-ai/issues/633)).
`--prune` deletes a document only when its source file is verifiably
gone. A source it cannot check — one under a directory that lost its
search (`x`) permission,
a path component that became a file, a symlink loop — is kept, listed
under `prune_withheld` with the OS's reason (text output:
`withheld <path>: <reason>`), and the run exits **`5`** with
`status: "partial"`. A `--dry-run` exits the same way, since its plan is
just as incomplete. The rest of the run still happens, including the
prune of files that are verifiably gone. To recover, fix the path or
permission (or move the blocker aside) and re-run; there is no CLI
document delete. A file replaced by a dangling symlink is kept with an
`unreadable_file` warning (a link is a declaration), and a single-file
path withholds every other document, because one file cannot vouch for
the rest of the corpus. Prune assumes **one root per
`--source-system`**: a document synced from another root under the same
namespace is checked against this root. `ingest conversations --prune`
assumes **a complete export**: if the reader could not read all of it,
nothing is pruned, and each conversation missing from what it did read
is withheld.

**Entity extraction (`--extract`)** is **double-gated**: the `--extract`
flag *and* the `TRELLIS_ENABLE_MEMORY_EXTRACTION` env flag must both be
set (at corpus scale it's a per-run LLM-cost decision). When on and an
LLM client is configured, each new/changed document's prose is mined for
entity/edge drafts (the same `build_save_memory_extractor` pipeline the
MCP `save_memory` path uses — deterministic alias-match + LLM residue)
and routed through the governed `MutationExecutor`; the run report gains
`entities_extracted` / `edges_extracted`. Fully fail-soft — a broken
extractor never fails the ingest. With either gate off (the default), no
extraction runs.

**Completion budgets.** `TRELLIS_MEMORY_EXTRACTION_COMPLETION_TOKENS`
(default `1000`) is the `max_tokens` the memory extractor sends, on this path
and on MCP `save_memory`; `TRELLIS_RECONCILE_COMPLETION_TOKENS` (default `200`)
is the reconcile judge's. A reasoning model can spend a small budget before it
writes any JSON: the extractor then reports `extraction.failed` with
`failure_kind: max_tokens_reached`, and the judge falls back with
`fallback_reason: max_tokens_reached`, but only when the provider reports the
cut-off as its stop reason (a reply's length is never read as one). A set value
that is not a whole number from 1 to 1000000 reads as `null` in `trellis admin write-config`
and `GET /api/version`, with a `completion_tokens_invalid` warning, and is never
replaced by the default: memory extraction is skipped (MCP records it as a
`build_failed` extraction state), a `save_memory` reconcile falls back to a
plain ADD as `model_unavailable` with `setting` naming the variable in the
`RECONCILE_DEGRADED` payload, and the capture sweep and `reconcile rejudge`
fail with a `ConfigError`. Both knobs take settings-store overrides; the
extraction one needs an MCP restart, because the server builds its extractor
once per process. `GET /api/v1/settings` reports an invalid value as
`effective_value: null` with a fixed `parse_error` reason.

**JSON output (abridged):**

```json
{"status": "synced", "counts": {"files_seen": 3, "ingested": 2, "updated": 1, "moved": 0, "skipped_unchanged": 0, "skipped_unsupported": 1, "pruned": 0, "prune_withheld": 0, "chunks_written": 6, "warnings": 0}, "files": [{"path": "runbooks/deploy.md", "doc_id": "corpus:obsidian:7417df…", "action": "new", "chunks": 6}]}
```

### `trellis ingest conversations`

Sync a **Claude conversation export** — the personal context in your
everyday Claude chat — into the document store as one document per
conversation. This is the capture path for real usage: the memories you
accumulate by talking to Claude, which the Claude Code / MCP path never
sees. Shares the idempotent sync core with `ingest corpus`. A path that
does not exist exits `2`.

```bash
trellis ingest conversations <path> [--source-system claude-ai] \
    [--domain X] [--tag k=v ...] [--dry-run] [--prune] [--extract] [--format json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `path` | — | A `conversations.json`, the `.zip` export containing it, or a directory holding it |
| `--source-system` | `claude-ai` | Corpus namespace — part of every `doc_id` |
| `--domain` / `--tag k=v` | — | Metadata applied to every written document; `--tag` refuses the reserved keys `ingest corpus` refuses, exit `2` |
| `--dry-run` | off | Report the plan without writing |
| `--prune` | off | Delete conversations no longer present in the export. If the export was not read whole, ones it cannot check are kept and listed as withheld, and the run exits `5` (see `ingest corpus`) |
| `--extract` | off | Mine entities/edges from conversation prose into the graph (double-gated with `TRELLIS_ENABLE_MEMORY_EXTRACTION`; see `ingest corpus`) |

**Getting the export:** in claude.ai, Settings → Privacy → *Export data*;
you'll be emailed a `.zip`. Point this command at the `.zip` (or the
unzipped `conversations.json`). Each conversation becomes a document with
`doc_id = conversation:<source_system>:<uuid>`, a speaker-labelled
transcript (`**You:**` / `**Claude:**`), and metadata `{conversation_id,
title, created_at, updated_at, message_count, document_form:
"conversation"}`. (`document_form` was a flat `content_type` key before
#288, which collided with the closed `ContentTags.content_type` facet;
read it with `document_form_of(metadata)`, which accepts both spellings —
stored documents are not migrated, only normalised when the ingest seam
next rewrites them. See [schemas.md → DocumentMetadata](schemas.md#documentmetadata).)
Long conversations are chunked and (with
`TRELLIS_ENABLE_EMBED_ON_INGEST=1`) embedded, so a topic buried deep in a
chat is retrievable. Re-exporting and re-syncing is idempotent:
unchanged conversations skip, conversations that grew new turns re-put and
re-embed. Identity is the conversation's own uuid, so re-imports never
duplicate. The reader tolerates both claude.ai message shapes (top-level
`text` and `content` block lists) and skips thinking / tool-use blocks and
empty turns. Mining entities (people, accounts, preferences) out of the
prose into the graph is the flag-gated `--extract` follow-up (ADR §5).

### `trellis ingest dbt-manifest`

Import a dbt manifest into the knowledge graph.

```bash
trellis ingest dbt-manifest <manifest-path> [--format text|json]
```

Creates entities for models, seeds, snapshots, sources, and tests. Creates `depends_on` edges from the manifest's dependency graph. Indexes every non-empty model/source description into the document store, tagged when `TRELLIS_ENABLE_CLASSIFY_ON_INGEST=1` (#590) and embedded when `TRELLIS_ENABLE_EMBED_ON_INGEST=1` (#568) — both flag-gated, both fail-soft, so the worst case is an untagged or keyword-only document rather than a failed ingest.

`embedded` is `null` when the embed flag is off, which is the default and is not a fault: a count cannot distinguish "embedded 0 of 12" from "the embed never ran", and those call for completely different actions (#410). The text arm prints the flag name instead of a number in that case.

**JSON output:**

```json
{"status": "ingested", "nodes": 12, "edges": 8, "documents": 9, "embedded": 9, "skipped_redacted": 0}
```

`skipped_redacted` is always present. It counts descriptions whose `dbt:<id>` document was redacted: a write over a redaction tombstone is refused (see `trellis curate redact`), so the description is skipped, not counted in `documents` and not embedded, and the run still exits `0` with the other descriptions indexed. A warning-level `dbt_description_skipped_redacted` log line names the document id, and the text arm prints `Skipped (redacted): N` only when `N` is non-zero.

An input that cannot be read or parsed as JSON exits `2`, and a typed store or configuration error exits by the exit-code map (e.g. a damaged `policies.json`, `5`). `nodes` and `edges` count only writes that succeeded. When every write is refused or fails, the command exits by the map for the first one (`3` for a policy refusal, `2` for any other refusal, `5` for a failure) with `"status": "error"` and its `message` beside the counts; descriptions are still indexed, so `documents` can be non-zero. A batch that wrote anything exits `0`.

### `trellis extract refresh --type unity-catalog`

Extract a Databricks Unity Catalog export into the graph, through the same `MutationExecutor` path as the dbt and OpenLineage extractors.

```bash
trellis extract refresh --type unity-catalog --path <export-file-or-dir> [--max-columns-per-table N] [--format text|json]
trellis extract refresh --source <name>          # sources.yaml entry with type: unity-catalog
```

`--path` is one JSON file (a document, an array, or one object per line) or a directory, whose `*.json` files are read in name order. The accepted documents are the catalogs, schemas and tables list responses, `system.access.table_lineage` / `column_lineage` rows and a lineage-tracking response; see [Recipe 5](source-modeling-cookbook.md#recipe-5-unity-catalog-databricks-metadata). A file that is not valid JSON, is empty, is nested too deeply to read, or holds nothing recognisable (a bare record with column or table fields is not read as a catalog) is refused with `{"status": "error", "message": ...}` (JSON) or a red line (text), naming the path and a position and never the content, and exits `1` on both formats. The output is the `extract refresh` summary: `new_entities`, `changed_entities`, `unchanged_entities` and the per-entity diffs, so a second run on an unchanged export reports every entity unchanged. The `system` catalogs are left out; the CLI has no flag to include them (`UnityCatalogExtractor(include_system=True)` in Python does). There is no `ingest unity-catalog` command.

**Skipped rows and the column cap are in the result.** The summary carries `skipped_rows`, a map of reason to count for every input row the extractor read and did not use (`lineage_without_two_tables`, `column_lineage_without_two_columns`, `lineage_item_without_tableInfo`, `self_lineage`, `column_lineage_with_columns_off`, `columns_over_cap`, `column_names_over_limit`, `volume_records`, `function_records`, `tables_without_columns`): always present in JSON (`{}` when nothing was skipped), and in text as a `Skipped rows:` line of per-reason counts, with no total, only when the count is non-zero. The exit code is the same on both formats. A table carries `column_names` (its column names in position order, for the DSL `contains` operator) and `column_count`. At most `--max-columns-per-table` column nodes are minted per table (default 200, at least 1, refused with another `--type`), in position order; the rest are counted as `columns_over_cap`, and `column_names` holds at most the larger of that and 1000 names (`column_names_over_limit`). A column that column lineage names is always minted, from its record when the table holds it past the cap, and it then leaves the `columns_over_cap` count. A Unity Catalog volume or function record (the `volumes` / `functions` list responses, wrapped or bare, told apart by `volume_id` / `volume_type` and `function_id` / `routine_body`) mints nothing and is counted as `volume_records` / `function_records`. A table record with no `columns` list (an export made with `omit_columns`) is still minted, without `column_count` or `column_names`, which replaces any stored values, and is counted as `tables_without_columns`; an empty `columns` list is not counted. The first rerun after upgrading reports every table as changed, because `column_names` is new. The dispatcher adds `skipped_rows` to its `EXTRACTION_DISPATCHED` event when it is non-empty; `trellis analyze health` does not read that event, so a scheduled refresh should read the JSON.

A table, column, schema or catalog that the export names but does not hold (a lineage endpoint, or the parent of a record) is written as a name-only `stub` placeholder with `if_absent`: created when missing, left alone when it exists. So a lineage-only or tables-only run never replaces what a fuller run wrote, and metadata that arrives later replaces the placeholder whole, in either run order. Placeholders count in `entities_scanned` and, the first time, in `new_entities`; on a rerun they read back unchanged. Every edge joins two nodes, so none is dangling. The write is conditional on the id still being absent, so a placeholder never replaces a real record another writer wrote in between (of concurrent first creates of one missing id exactly one writes on every backend: SQLite and Postgres insert atomically, and on the Bolt backends the first version id is derived from the id, so a uniqueness constraint admits one; a concurrent plain `upsert_node` of that id is not arbitrated there); with `TRELLIS_KNOWLEDGE_LINK_OR_MINT` on, the draft's alias binds still run after a skipped create; and where a Unity Catalog table and an OpenLineage dataset are one node, `physical_uri` and the other properties belong to whichever extractor wrote last. The namespace (`"namespace"` in the export, a trailing `/` dropped) is part of every entity id: choose it before the first run, because adding one later writes a second node per table. Table ids match `OpenLineageExtractor`'s only when the OpenLineage dataset name is lowercase and unquoted and its namespace string is identical (scheme, host, port); see Stable identity in [Recipe 5](source-modeling-cookbook.md#recipe-5-unity-catalog-databricks-metadata).

**`--unity-catalog-scope` belongs to `--type openlineage`.** `trellis extract refresh --type openlineage --path <events> --unity-catalog-scope <scope>` (or a `sources.yaml` entry of `type: openlineage` run with the flag) sets the scope the OpenLineage extractor gives a table named only by a `unity-catalog` symlink; the summary carries it as `unity_catalog_scope`, and the text output prints it. Any other `--type` refuses the flag, as it refuses `--max-columns-per-table` for a type that is not `unity-catalog`, with exit `1` on both formats. A blank or hostless value is refused the same way. The `skipped_rows` line also lists `uc_storage_redirected` and `uc_storage_ambiguous` for an OpenLineage batch. Those two count rows that were written to the table, not skipped, which is why the text line prints no total; see [Recipe 5](source-modeling-cookbook.md#stable-identity).

### `trellis ingest openlineage`

Import OpenLineage events into the knowledge graph.

```bash
trellis ingest openlineage <events-path> [--unity-catalog-scope <scope>] [--format text|json]
```

Reads a JSON array or newline-delimited JSON file of OpenLineage events. Creates dataset and job entities with `reads_from` and `writes_to` edges. Writes no documents, so neither ingest flag applies. A dataset that carries a Unity Catalog identity (a `unity-catalog` `TABLE` symlink, as openlineage-spark 1.51.0 or later emits on Databricks, or a `unitycatalog://` namespace) is written as a placeholder at the Unity Catalog table's id instead of its storage-path id; `--unity-catalog-scope` is the scope of the `unity-catalog` symlink, which carries no host: default `unity_catalog`, normalised the way the Unity Catalog export's `namespace` is, and refused (exit `2` on both formats) when blank or a bare `unitycatalog://`. Set it to the value you gave the export's `namespace`, or leave both unset (see [Recipe 5](source-modeling-cookbook.md#stable-identity), which also covers a storage path named without the table in the same batch, redirected to the table). Names that cannot be read as `catalog.schema.table`, a bare `unitycatalog://` namespace and those storage redirects are counted in the extraction result's `skipped_rows` (carried on the `EXTRACTION_DISPATCHED` event; `ingest openlineage` does not print them, `trellis extract refresh --type openlineage` does).

**JSON output:**

```json
{"status": "ingested", "nodes": 6, "edges": 4, "unity_catalog_scope": "unity_catalog"}
```

An input that cannot be read or parsed as JSON exits `2`, and a typed store or configuration error exits by the exit-code map (e.g. a damaged `policies.json`, `5`). `nodes` and `edges` count only writes that succeeded. When every write is refused or fails, the command exits by the map for the first one (`3` for a policy refusal, `2` for any other refusal, `5` for a failure) with `"status": "error"` and its `message` beside the counts. A batch that wrote anything exits `0`.

---

## Curate Commands

Every command in this section shows its warnings whether the write succeeds, is
refused or fails: a `Warning:` line each in text, and in JSON a `warnings` array
that is present on all three, `[]` when nothing warned. A warning is an
`Enforcement.WARN` policy's verdict, or the note that the command's audit event
was not recorded (it starts with `audit_event_not_recorded`).

### `trellis curate promote`

Promote a trace to a precedent (reusable institutional knowledge).

```bash
trellis curate promote <trace_id> --title <title> --description <description> [--by <who>] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `trace_id` | **Yes** | -- | Trace ID to promote |
| `--title` | **Yes** | -- | Title for the precedent |
| `--description` | **Yes** | -- | Description of the pattern |
| `--by` | No | `cli:promote` | Who is promoting |
| `--format` | No | `text` | Output format |

**Example:**

```bash
trellis curate promote 01JRK5N7QF8GHTM2XVZP3CWD9E \
  --title "Database pool configuration pattern" \
  --description "When configuring connection pools, use max 20 connections per process with 30s idle timeout" \
  --by code-orchestrator \
  --format json
```

**JSON output (success):**

```json
{
  "status": "success",
  "command_id": "01JRK7A3QF8GHTM2XVZP3CWD9E",
  "operation": "precedent.promote",
  "message": "Precedent promoted",
  "created_id": "01JRK7A4QF8GHTM2XVZP3CWD9E",
  "warnings": []
}
```

`label` and `feedback` share this output. All three exit `3` when a policy rejects the command, `2` when it is rejected for any other reason and `5` when it fails, with `status` set to `"rejected"` or `"failed"`. The code is the same in both formats.

### `trellis curate link`

Create a directed edge between two entities.

```bash
trellis curate link <source_id> <target_id> [--kind <edge_kind>] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `source_id` | **Yes** | -- | Source node ID |
| `target_id` | **Yes** | -- | Target node ID |
| `--kind` | No | `entity_related_to` | Edge kind (any string; well-known values below) |
| `--format` | No | `text` | Output format |

**Well-known EdgeKind values** (custom domain-specific values are also accepted):

| Value | Meaning |
|-------|---------|
| `trace_used_evidence` | Trace consumed this evidence |
| `trace_produced_artifact` | Trace created this artifact |
| `trace_touched_entity` | Trace interacted with this entity |
| `trace_promoted_to_precedent` | Trace was promoted to this precedent |
| `entity_related_to` | General entity relationship |
| `entity_part_of` | Entity is part of another |
| `entity_depends_on` | Entity depends on another |
| `evidence_attached_to` | Evidence is attached to a target |
| `evidence_supports` | Evidence supports a claim |
| `precedent_applies_to` | Precedent applies to this domain/entity |
| `precedent_derived_from` | Precedent was derived from this source |

**Example:**

```bash
trellis curate link 01JRK5N7QF auth_service --kind dependsOn --format json
```

**JSON output (success):**

```json
{
  "status": "ok",
  "edge_id": "01JRK8B3QF8GHTM2XVZP3CWD9E",
  "source_id": "01JRK5N7QF",
  "target_id": "auth_service",
  "edge_kind": "dependsOn",
  "warnings": []
}
```

A refused or failed link exits `3` (rejected by a policy), `2`
(rejected otherwise — e.g. a source or target that does not exist) or
`5` (failed), with
`{"status": "rejected"|"failed", "command_id": ..., "message": ..., "warnings": [...]}`.

### `trellis curate label`

Add a label to an entity.

```bash
trellis curate label <target_id> <label> [--format text|json]
```

| Argument | Required | Description |
|----------|----------|-------------|
| `target_id` | **Yes** | Entity ID to label |
| `label` | **Yes** | Label string to add |

**Example:**

```bash
trellis curate label 01JRK5N7QF critical-path --format json
```

**JSON output (success):**

```json
{
  "status": "success",
  "command_id": "01JRK9C1QF8GHTM2XVZP3CWD9E",
  "operation": "label.add",
  "message": "Label 'critical-path' added to 01JRK5N7QF",
  "created_id": "01JRK5N7QF",
  "warnings": []
}
```

A `target_id` that names no node, including one redacted while the command
runs, exits `2` with `"status": "rejected"` and the message
`Node not found: <target_id>`, and no label is written.

### `trellis curate classify-sensitivity`

Relabel a stored document's sensitivity (`public`, `internal`, `confidential`,
`restricted`). A metadata-only write through the governed `classification.set`
operation: the content and the row's `updated_at` are untouched, and the vector
row carries the new label, so the document is withheld from (or served to)
readers on the next pack, keyword and semantic alike. See
[Sensitivity clearance](#sensitivity-clearance).

```bash
trellis curate classify-sensitivity <doc_id> --sensitivity <level> [--by <who>] [--format text|json]
```

| Argument / option | Required | Description |
|-------------------|----------|-------------|
| `doc_id` | **Yes** | Document ID to relabel |
| `--sensitivity` | **Yes** | One of `public`, `internal`, `confidential`, `restricted` |
| `--by` | No | Caller recorded on the command (default `cli:classify-sensitivity`) |

**Example:**

```bash
trellis curate classify-sensitivity doc-1 --sensitivity restricted --format json
```

**JSON output (success):**

```json
{
  "status": "success",
  "command_id": "01JRK9C1QF8GHTM2XVZP3CWD9E",
  "operation": "classification.set",
  "message": "Classification set: doc-1 internal -> restricted",
  "created_id": null,
  "warnings": []
}
```

Re-applying the stored label answers `Classification unchanged: ...` and writes
nothing, but only a record that states the level counts. A record that cannot be
parsed (a string, an unknown level, no level) reads `restricted` without saying so,
so `restricted` over it replaces the record (`... restricted -> restricted
(unreadable record replaced)`), with `updated_at` preserved. Fields of the old record
that validate are kept; if one does not, the record is rebuilt from the level alone,
and what is dropped is not kept anywhere. Asking again is then the no-op. A document that does not exist, a chunk id (a chunk reads its parent's
label, so relabel the parent) and a value outside the vocabulary exit `2` with
`"status": "rejected"`.

**`public` writes the exact record an `external` key reads.** A document whose
record merely reads `public` (a corpus file's frontmatter is stored bare as
`{"sensitivity": "public"}`, and another classifier may have written
`classified_by: ["import"]`) is *rewritten*, never reported unchanged, because an
`external` key does not read it until it is. A record that carries regulatory tags,
a jurisdiction, another classification version or a field the schema does not know
is refused (exit `2`, reason `classification_public_discards`, naming those
fields, `Nothing was written.`) rather than cleared silently. A document that is
not yet `public` and carries tags is therefore refused a `public` relabel until
`trellis curate tag-regulatory <doc_id> --clear` removes them. One that already
reads `public` with tags cannot be cleared that way (`tag-regulatory` refuses a
`public` record, because clearing it would change what an `external` key reads). To
serve it again, relabel it `internal` (the tags are kept), clear them with
`tag-regulatory --clear`, then relabel it `public`. Only a stored record that already is the exact one answers `unchanged`. A relabel to `public` replaces
`classified_by` with the exact record's value (the refusal does not name it); a
target other than `public` keeps the prior fields and its message says nothing about
a rewrite, as it always did. The exit code is the same under `--format text` and
`--format json`. The CLI is a trusted-local surface and holds `restricted`
clearance; the REST route is the credentialed equivalent:

`POST /api/v1/documents/{doc_id}/sensitivity` with body `{"sensitivity": "restricted"}`
returns a `CommandResponse`. It needs the `mutate` scope, and the key's clearance
must cover both the document's current label and the requested one, otherwise
the answer is `400` and nothing is written.

### `trellis curate tag-regulatory`

Set the regulatory tags (`pii`, `phi`, any open-vocabulary word) of a stored
document's classification record. A metadata-only write through the governed
`classification.tag_regulatory` operation, built for one property: **it never
changes which documents a key can read.** The tags say what the content is; they
are not a limit on who reads it. It does not promise that every ranking is
byte-identical: like every metadata-only write (a relabel included), re-writing the
row can reorder documents whose ranks tie exactly (SQLite FTS deletes and inserts the
row, the vector store replaces it, and the ranking queries have no tiebreak), so a
pack sitting at a per-strategy fetch boundary can serve the other tied item.

```bash
trellis curate tag-regulatory <doc_id> --tag <tag> [--tag <tag> ...] [--by <who>] [--format text|json]
trellis curate tag-regulatory <doc_id> --clear
```

| Argument / option | Required | Description |
|-------------------|----------|-------------|
| `doc_id` | **Yes** | Document ID to tag |
| `--tag` | One of `--tag` / `--clear` | A tag; repeat for several. Lower-cased, stripped, de-duplicated and sorted. At most 32 tags of at most 64 printable characters |
| `--clear` | One of `--tag` / `--clear` | Remove the document's tags |
| `--by` | No | Caller recorded on the command (default `cli:tag-regulatory`) |

`--tag` replaces the stored set; it does not merge into it, and the message names
the tags it replaced (`Regulatory tags set: doc-1 pii -> phi, pii`). Re-applying the
stored set is a successful no-op that writes nothing (`Regulatory tags unchanged:
...`). Giving both `--tag` and `--clear`, or neither, is refused
(`regulatory_tags_shape`).

The write touches the `regulatory_tags` field and nothing else of the record:
`sensitivity`, `jurisdiction`, `classification_version`, `classified_by` and any other
key are carried forward byte for byte, the content and the row's `updated_at` are
untouched, and the vector row is re-mirrored by the same `put_document` call every
metadata write uses. A tag write never claims a person chose a sensitivity, so it
never adds `"caller"` to `classified_by`. A document with no record at all gets a new
one at `sensitivity: internal` (the label it already read as) holding the tags, with
`classified_by: ["regulatory-tag"]`. `trellis classify label-candidates` reads a record
whose `classified_by` is exactly that as unlabelled and still scans the document; any
other record is a label and is skipped, as before. The Memories tab `stored` flag
reads the new record as stored (it tests that a record exists, not who wrote it), and
that is left as it is. `--clear` leaves the record in place with an empty tag set.

**What it refuses, because it would change serving** (exit `2`, `"status":
"rejected"`, nothing written):

- **A `public` document** (`regulatory_tags_public`), `--clear` included. An
  `external` key reads a public document only while its record is *exactly* the one
  a public label writes, so a tag would withhold it from that key, and clearing the
  tags off an already-tagged public record would start serving it. Neither is a
  tagging decision; relabel with `classify-sensitivity` instead.
- **A record that cannot be read** (`regulatory_tags_corrupt_record`): metadata that
  is not an object, a classification record that is not an object, or one that names
  no valid level. Such a record reads `restricted` without anyone having chosen it;
  repair it with `classify-sensitivity` first.
- **A chunk id** (`regulatory_tags_chunk`): a chunk reads its parent's label, so tag
  the parent.
- **A document above the caller's clearance, or a missing one**, both as
  `target_not_found`, in the same words.

On every other label (`internal`, `confidential`, `restricted`, unlabelled) the
clearance computed for the document is identical before and after. The exit code is
the same under `--format text` and `--format json`.

`POST /api/v1/documents/{doc_id}/regulatory-tags` with body `{"tags": ["pii", "phi"]}`
(or `{"clear": true}`) is the credentialed equivalent and returns a
`CommandResponse`. It needs the `mutate` scope; a refusal is `400` and nothing is
written. The 32-tag cap counts distinct tags after normalisation on every surface, so
33 entries holding one duplicate are accepted and 33 distinct tags are refused.

**Other ways to reach it.** The operation is also available through MCP
`execute_mutation` and REST `POST /commands/batch`, run with the caller's clearance
exactly as `classification.set` is. There is still no dedicated MCP tool.

**Relabelling a tagged document.** `classification.set` does not discard tags on a
relabel to a level other than `public`: `_relabelled_record` keeps the record's
`regulatory_tags` and `jurisdiction` when they validate, and adds `"caller"` to
`classified_by`, because a person asked for that label. A relabel to `public` is
refused while the record carries tags (`classification_public_discards`, nothing
written). A tagged document therefore cannot be relabelled `public` until
`tag-regulatory --clear` has run.

### `trellis curate redact`

Redact (hard-purge) a graph entity through the governed pipeline. Irreversible:
removes **all** SCD-2 versions of the node, every edge touching it, its aliases,
and its vector entry. The `REDACTION_APPLIED` audit event records the shape of
what was removed (counts + id pointers), never the content.

Scope boundaries, stated plainly:

- **The target's own document is blanked, not deleted.** A node whose id is a
  document id (memory extraction mints one per document; a promoted precedent
  has one) stops serving its text through keyword search and `get_items`: the
  row keeps its id with empty content, no title, no other metadata and an
  archived stamp (`deprecation_reason: redacted`), because the document plane
  has no governed delete. A document's `<document>#chunk-N` chunks are blanked
  with it (a chunk target blanks only that chunk) and each blanked row's vector
  row is deleted. The ids ride the payload as `documents_tombstoned` (absent
  when none). This happens before the precedent scrub and the purge, so a
  failure leaves the target in place, every precedent unscrubbed and the
  redaction re-runnable.
- **A write over a redacted id is refused unless it says it means to (#1034).**
  `put_document` refuses a non-blank write to a document id whose row is a
  redaction tombstone (`redaction_tombstone_overwrite`), on every surface
  (`precedent.promote` refuses earlier, with `precedent_document_redacted`; see
  below); an
  unflagged write passes only if the row it writes is still a tombstone (a
  second redaction, or a metadata write that keeps the blank content and the
  lifecycle stamp), so a blank write that drops or replaces the stamp is refused
  too. The check reads the row and then writes it, so it is not atomic: a
  redaction that lands between the two can still be overwritten, and a read that
  fails stops the write. The
  deliberate way back is `reingest_redacted`: `trellis ingest evidence
  --reingest-redacted`, `evidence.reingest_redacted=true` on
  `evidence.ingest` (MCP `execute_mutation`, `POST /api/v1/commands/batch`), or
  a boolean `reingest_redacted` in the body of `POST /api/v1/evidence` or
  `POST /api/v1/documents` (a non-boolean is a 422, nothing written; the refusal
  without it is a 400 whose message names these ways). On the command door
  (`execute_mutation`, `POST /api/v1/commands/batch`) a flag that is present
  and not a boolean, `null`, `0` and `""` included, is refused the same way
  (`evidence_ingest_shape`, nothing written); only absent or `false` is the
  unflagged write (#1049). Each REST way needs the
  `mutate` scope: an `ingest`-only key that sets the flag on
  `POST /api/v1/evidence` is a 403 with nothing written. A reused
  `idempotency_key` answers as the write it first named, so a flagged retry
  needs a fresh one, and a chunk id never reaches the flag on either route (the
  reserved-shape check refuses it, 400, for every key). The flag is no way past
  the clearance rules: a key that may not read a labelled document, or a
  tombstoned chunk of one, still gets the overwrite refusal (409), and the write
  must still carry the document's label. A redaction blanks every metadata key
  but a class label, so a real tombstone carries no label of its own; the cases
  that remain are a label stamped on a tombstone afterwards and a chunk whose
  parent is labelled. Setting it on an id that was not redacted changes nothing
  and stamps nothing. A replay of an earlier write is refused the same way
  (#1049): the idempotency stage answers a key it has seen before the handler's
  guard runs, so an unflagged re-put whose derived key matches an earlier
  successful write to an id that was later redacted (same content, metadata and
  options) would have been answered as a duplicate while the row was a
  tombstone. The executor now asks the handler's optional `replay_refusal`
  on a hit, in the in-memory cache and the event log alike and never on a miss,
  and `evidence.ingest` answers with the guard's own predicate, read-only: the
  replay gets the first write's refusal (`redaction_tombstone_overwrite`, a 400
  on the two REST routes, `rejected` on the command door, one `mutation.rejected`
  event). A hook that raises, or answers with anything but nothing or a
  validation error, fails the command closed (`idempotency_check_failed`); the
  executor looks the hook up on the handler's type. Only a tombstone is asked: a
  replay over a live row or an id with no row is still a duplicate, even one
  whose metadata carries a re-ingest stamp. So is a flagged replay: the flagged key digests the flag,
  so it replays a write that already put content back, and a replay writes
  nothing; if the id was redacted again since, the tombstone stays, and putting
  content back again takes a fresh `idempotency_key`.
  A flagged write stamps the row `reingested_after_redaction` (an ISO time; a
  caller may not set that key, `reingest_stamp_reserved`), and promotion's
  re-ingest exemption (`refused_redacted`) reads the stamp, so a row put back
  by some other route is not mistaken for the owner's re-ingest. `corpus sync`
  never writes over a tombstone: it skips the row (or chunk) and reports a
  `{"kind": "redaction_tombstone", "path", "doc_id"}` warning, and a file that
  shrinks keeps a redacted chunk's row (with the same warning) rather than
  deleting it as an orphan. A move (a file renamed to a new path) and
  `--prune` do the same: they delete the document's other chunks and its
  parent row, keep a redacted chunk's row and report the warning, and
  `--dry-run --prune` predicts it. `--prune` also keeps a parent row that is a
  redaction tombstone, with a `redaction_tombstone` warning and no entry under
  `pruned` (#1067); `--dry-run --prune` predicts that too. A redaction does not
  follow the file. Renaming or copying a redacted corpus file re-ingests it live
  under the new path, so remove or edit the source file when you redact. A parent brought back with `reingest_redacted` gets its row
  back but not its chunks: their tombstones stay, sync reports each as a
  `redaction_tombstone` warning on every run, and corpus sync has no flag to
  re-ingest them (#1039). `trellis ingest dbt-manifest` skips a description whose
  `dbt:<id>` row is redacted and counts it as `skipped_redacted`.
  `worker embed-traces` reports a redacted trace
  summary as `skipped_redacted` and moves its watermark past it; `--dry-run`
  reads the summary row to report the same count (and the same `embedded`) the
  live pass will, and the text output prints a `redacted:` line when it is
  non-zero.
  A promoted precedent's row can be a tombstone too: `precedent.promote`
  over it is refused with `precedent_document_redacted` (re-run `redaction.apply`
  if the node still exists; promotion has no re-ingest flag), and
  `precedent.demote` / `precedent.reinstate` leave it alone, adding a result
  warning and `document_row: "skipped_redaction_tombstone"` on their event.
- **Linked documents are not cascaded** — documents the node merely links
  through `document_ids` are untouched (one may back many entities); the union
  of those links across all versions rides the audit payload for a follow-up
  document-level redaction.
- **Policy sees the precedents the scrub rewrites.** Before the command runs,
  the executor asks the handler which precedents sourced from the target it
  may rewrite and puts one `precedent` command per id to the policy gate, so a
  policy scoped to the `precedent` entity type is consulted; deny wins and
  nothing is written. This is a superset of the precedents actually rewritten.
  The set is read for this only when the gate holds an `entity_type` policy
  with a non-allow rule for the operation (`scopes_by_target_type`; a warn or
  audit-only rule counts); an empty gate is not asked, so it stays transparent.
  A gate without that method is asked every time. If the precedent set cannot
  be read, what happens depends on whether the gate could have refused for a
  precedent (`could_deny_by_target_type`: an `entity_type` policy with a `deny`
  or `require_approval` rule under `enforce`; a gate without that method counts
  as able to). If it could, the command is refused (`policy_scope_unresolved`,
  exit `5`). If it could only warn, the command proceeds, the event payload
  carries `policy_scope_unevaluated: "warn_only"` (key absent otherwise) to say
  the per-precedent warnings were not evaluated, and a `policy_scope_unevaluated`
  warning is logged. The result says it too: `CommandResult.warnings` (the CLI's
  `warnings` JSON key and its `Warning:` lines, and the REST response's
  `warnings`) gains one entry, after any gate warnings, that starts with
  `policy_scope_unevaluated:` and names the exception's type, never its message.
  The event's `policy_warnings` carries the same entry. A precedent promoted
  from the target between that check and the scrub is scrubbed without having
  been gated.
- **A scrubbed precedent reads as new.** The scrub purges and re-creates the
  node, and the graph API cannot set `valid_from`, so a recency window ranks it
  as just written. Its vector row is re-embedded from the scrubbed text when
  embed-on-ingest is on and the precedent has a document row; otherwise the id
  rides the payload as `precedent_vectors_to_reembed` (absent when none) and the
  `redaction.precedent_vector_not_reembedded` log line names it.
- **Precedents that copied the target's text are scrubbed.** A promoted
  precedent's description opens with an excerpt of its source document
  (`source_item_id`), and a precedent with no readable name takes the first
  line of that document as its name. When the target is that document or one
  of its `<document>#chunk-N` chunks (a chunk target matches only that chunk),
  the excerpt is removed from every version of the precedent, its
  `source_excerpt_status` becomes `source_redacted`, and a source-derived name
  becomes `Learning: <intent family> :: <precedent id>` with `name_source`
  `neutral`. The rest of the precedent stays; `get_lessons` serves the node's
  text, not the immutable promotion event's. Promotion records how the name
  was derived as `name_source` (`source_text`, `item_title`, `item_id`,
  `reviewer`) on the node and in the `PRECEDENT_PROMOTED` payload; a bare id and
  a reviewer's rewrite of either hold no source text and are kept. A name
  copied from the item's title is renamed like one copied from its text,
  because the redaction blanks the document row's title too. A name with no
  marker (promoted before it existed) fails closed: the scrub renames it
  unless it is already a bare-id name. The ids ride the payload as `scrubbed_precedent_ids`
  (absent when none). Only a graph node can be a target, so this reaches a
  document that has one; a document with none is refused like any missing
  target. The lookup reads every precedent, page by page, before anything is
  purged; if a page read fails the command fails with the target and every
  precedent untouched, so a redaction never succeeds on a partial scan. A
  scrub purges and re-creates the precedent: if the re-create fails the
  command fails with the target intact and the precedent gone, and
  `get_lessons` serves the promotion event's text with the excerpt cut out
  rather than the copy, and a neutral title when the event marks its title
  `source_text`; if a link fails to come back, the error and the
  `redaction.precedent_links_not_restored` log line name each edge and alias,
  because a re-run no longer matches the scrubbed precedent. A promotion title
  with no marker cannot be told from an ordinary title, so the listing serves
  it as promoted for a node that is missing or never scrubbed; only a node a
  scrub touched serves its own name. A reviewer's edit of a source-derived
  name keeps `source_text`, so the scrub still renames it.
- **Observation/Measurement nodes about the subject are not cascaded** — they
  are independent governed nodes and property-based queries
  (`query_observations`, `GET /measurements`) keep serving them after the
  purge. Their ids ride the payload (`linked_observation_ids` /
  `linked_measurement_ids`); redact each individually if needed.
- **Prior Operational-Plane events are immutable** — the original
  `entity.created` / `entity.updated` payloads (which include the name) remain
  readable via the explore API. Redaction clears the Knowledge-Plane serving
  path; it does not rewrite the audit log.

Prompts for confirmation unless `--yes` is passed (required for scripted use).
Exit codes follow the `exit_codes` map: `3` (rejected by a policy), `2`
(rejected otherwise — e.g. blank/over-long reason, or a missing target), `5`
(failed — e.g. a concurrent purge or a store error), `0` success.

```bash
trellis curate redact <target_id> --reason <text> [--yes] [--by <caller>] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `target_id` | **Yes** | -- | Entity/node ID to hard-purge |
| `--reason` | **Yes** | -- | Audit-trail justification (non-empty, ≤2000 chars, keep it content-free) |
| `--yes`, `-y` | No | `false` | Skip the interactive confirmation |
| `--by` | No | `cli:redact` | Audit-trail identifier for the caller |
| `--format` | No | `text` | Output format |

**Example:**

```bash
trellis curate redact 01JRK5N7QF --yes --reason "defect-minted entity (#299)" --format json
```

**JSON output (success):**

```json
{
  "status": "success",
  "command_id": "01JRK9C1QF8GHTM2XVZP3CWD9E",
  "target_id": "01JRK5N7QF",
  "message": "Entity redacted: 01JRK5N7QF (1 version(s), 0 edge(s), 0 alias(es), vector_deleted=False)",
  "warnings": []
}
```

On failure/rejection the JSON is `{"status": "failed"|"rejected", "command_id": ..., "message": ..., "warnings": [...]}` — `command_id` joins the attempt to its audit event.

A `target_id` that names no node, including one already redacted, exits `2`
with the message `Node not found: <target_id>` (`"status": "rejected"` in the
JSON).

### `trellis curate demote-precedent`

Demote a precedent, stamping its graph node `Lifecycle.state="demoted"`
through the governed pipeline. An SCD-2 rewrite, not a purge — contrast
`redact` above — so the pre-demotion version stays readable via
`get_node_history` / `as_of`. The reversal verb is
`trellis curate reinstate-precedent` (below), **not** `entity.update`:
`EntityUpdateHandler` refuses a write to `properties.lifecycle` on a
precedent node, naming `precedent.demote`/`precedent.reinstate` as the
way to change it, so a demotion can no longer be undone silently with no
reason recorded and no vector re-sync. Once demoted, the precedent stops
reaching `GET /precedents`, `trellis retrieve precedents` and
`get_lessons`, is withheld from packs at the collect seam —
`rejected_items` records it with reason `"demoted"`, and the pack's
withholding statement names it — and its vector row is re-synced in the
same call so a semantic hit stops carrying the pre-demotion snapshot.
Re-approving the demoted precedent's learning candidate from the Review
tab or the CLI is refused too, naming `reinstate-precedent` as the way
back, rather than silently rewriting the node back to `"current"` — see
`trellis.learning.scoring.submit_learning_promotion`.

Only a precedent promoted from a learning candidate has a graph node and
can be demoted. A trace- or miner-sourced precedent id — one with a
`PRECEDENT_PROMOTED` event but no graph entity — is refused with a message
naming that gap (`target_not_graph_backed`), not a generic "Node not
found".

Re-demoting an already-demoted precedent is an idempotent no-op: no new
SCD-2 version, no new event, the stored reason unchanged — the CLI prints
a message saying so and exits `0`. Demoting a precedent whose lifecycle
state is anything other than `"current"` (superseded, archived, or
anything else) is refused, naming the actual state.

This command is also the governed write
`trellis curate evaluate-precedent-demotion`'s `commit` mode uses, once
an operator has enabled that automatic path (see below) — both routes
end at the same handler. Who is demoting governs which precedents may
be demoted:

- A caller whose `--by` identity is the automatic requester identity
  (`auto:learning_candidate_demote`, `AUTO_DEMOTE_REQUESTED_BY` —
  `trellis curate evaluate-precedent-demotion`'s commit mode uses this
  automatically; a human never needs to pass it) may demote only a
  precedent whose own `precedent.promote` event was itself automatic —
  re-derived from the audit trail, never from a caller-supplied flag.
- Every other caller (a human, via CLI/MCP/API) may demote any
  graph-backed precedent that is currently `"current"`.

Exit codes follow the `exit_codes` map: `3` (rejected by a policy), `2`
(rejected otherwise — e.g. blank/over-long reason, a missing target, a
non-precedent target, a non-graph-backed precedent id, a non-`current`
lifecycle state, or an auto caller targeting a human-approved precedent),
`5` (failed), `0` success (including the already-demoted no-op).

```bash
trellis curate demote-precedent <target_id> --reason <text> [--by <caller>] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `target_id` | **Yes** | -- | Precedent entity ID to demote |
| `--reason` | **Yes** | -- | Audit-trail justification (non-empty, ≤2000 chars, keep it content-free) |
| `--by` | No | `cli:demote-precedent` | Audit-trail identifier for the caller |
| `--format` | No | `text` | Output format |

**Example:**

```bash
trellis curate demote-precedent 01JRK5N7QF --reason "superseded by a broader pattern" --format json
```

**JSON output (success):**

```json
{
  "status": "success",
  "command_id": "01JRK9C1QF8GHTM2XVZP3CWD9E",
  "operation": "precedent.demote",
  "message": "Precedent demoted: 01JRK5N7QF",
  "created_id": "01JRK5N7QF",
  "warnings": []
}
```

Also reachable via `POST /precedents/{target_id}/demote` (`{"reason": ...,
"requested_by"?}`, see REST Endpoints below) and MCP `execute_mutation`
(`operation="precedent.demote"`, `args={"target_id", "reason"}`).

### `trellis curate reinstate-precedent`

Reinstate a demoted precedent, stamping its graph node back to
`Lifecycle.state="current"` through the governed pipeline — the reversal
verb `demote-precedent` shipped without. An SCD-2 rewrite in the other
direction, so the demoted version stays readable via `get_node_history` /
`as_of` too. Only a precedent whose current state is `"demoted"` may be
reinstated: a target that is `"current"`, `"archived"`, not found, or not
graph-backed is refused legibly, naming its actual state rather than
quietly no-opping or re-demoting. The precedent's vector row is re-synced
in the same call, so a semantic hit stops carrying the demoted snapshot
and the pack collect seam serves the item again. Human-only: a caller
whose `--by` identity is the automatic demotion policy's own identity
(the same automatic-requester string `demote-precedent` recognizes) is
refused outright, since the automatic path has no legitimate reason to
reverse a demotion.

After a successful reinstate every reader serves the precedent again:
`get_lessons`, `GET /precedents`, `GET /precedents/domains`,
`trellis retrieve precedents`, and a flat pack at the collect seam.

The document and vector re-stamps are fail-soft once the node is current: a
store outage leaves the reinstatement standing and writes
`document_sync_failed` / `vector_sync_failed` on the `PRECEDENT_REINSTATED`
event (and a warning on the result). `trellis analyze health` reads those
events into `precedent_sync` and warns, naming the precedents, until the
latest lifecycle event for each is no longer a failed reinstatement: a later
clean reinstate repairs it (re-issuing this command re-stamps a withheld
document row and re-syncs the vector row too), and a later demotion
supersedes it. A tie at one microsecond resolves toward the failure. The
window bounds the read, so an unrepaired failure stops warning when its event
ages out. When the demote scan hit its cap the oldest demotes are dropped, so
a failed reinstate older than the oldest one kept is listed as `uncertain`
(a dropped demotion may have superseded it) rather than as unresolved. A
vector-only failure leaves the vector row's snapshot at `demoted`, which the
collect seam withholds, and it is refused on re-issue as `target_not_demoted`,
so the warning names no repair for it.

Exit codes follow the `exit_codes` map: `2` (rejected — e.g. blank/
over-long reason, a missing target, a non-precedent target, a
non-graph-backed precedent id, a non-`"demoted"` lifecycle state, or the
automatic-requester identity), `5` (failed), `0` success.

```bash
trellis curate reinstate-precedent <target_id> --reason <text> [--by <caller>] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `target_id` | **Yes** | -- | Precedent entity ID to reinstate |
| `--reason` | **Yes** | -- | Audit-trail justification (non-empty, ≤2000 chars, keep it content-free) |
| `--by` | No | `cli:reinstate-precedent` | Audit-trail identifier for the caller |
| `--format` | No | `text` | Output format |

**Example:**

```bash
trellis curate reinstate-precedent 01JRK5N7QF --reason "demotion was a mistake" --format json
```

**JSON output (success):**

```json
{
  "status": "success",
  "command_id": "01JRK9C1QF8GHTM2XVZP3CWD9E",
  "operation": "precedent.reinstate",
  "message": "Precedent reinstated: 01JRK5N7QF",
  "created_id": "01JRK5N7QF",
  "warnings": []
}
```

Also reachable via `POST /precedents/{target_id}/reinstate` (`{"reason":
..., "requested_by"?}`, see REST Endpoints below) and MCP
`execute_mutation` (`operation="precedent.reinstate"`,
`args={"target_id", "reason"}`).

### `trellis curate promote-learning`

Promote the learning candidates a human approved in a decisions file into
`precedent` nodes, through the governed pipeline (`ENTITY_CREATE`, a
`precedent_applies_to` `LINK_CREATE` per target, then `PRECEDENT_PROMOTE`),
with `requested_by="cli:promote-learning"`.

```bash
trellis curate promote-learning --candidates PATH --decisions PATH \
  [--dry-run] [--format text|json]
```

Only rows with `approved: true` are acted on; a row left unapproved is not
an outcome and never affects the verdict. Each approved row that names a
candidate gets one entry in `results`:

| Entry `status` | Class | Meaning |
|---|---|---|
| `promoted` | landed | the entity, every edge and the `PRECEDENT_PROMOTE` event all landed |
| `promoted_incomplete` | failed | the entity was written but an edge or the event was not; `get_lessons` may not show it |
| `entity_failed` | failed | the entity write did not land; no edge was tried |
| `refused_demoted`, `refused_archived`, `refused_not_current` | refused | a precedent already exists in that lifecycle state; re-approval would erase it, so nothing is written |
| `refused_redacted` | refused | a redaction already took this precedent id (its document row is a redaction tombstone, or a `REDACTION_APPLIED` event names the id); re-promoting it would serve the redacted text again, so nothing is written. A redaction is final: promote a new candidate under a new id if the lesson is still wanted. It is also the answer when the precedent's *source document* was redacted (the precedent survives, scrubbed: neutral name, `source_excerpt_status` `source_redacted`; the source counts as redacted by a tombstone or a `REDACTION_APPLIED` event on the row's `source_item_id` or its chunk parent) and the name may hold that source's text (the source text or the item's title): a candidate captured before the redaction, or a decisions file's `promotion_name` kept from before it (the review template pre-fills the derived name) or edited from it (a name that contains the earlier name's distinctive text is refused too), would write the old name back. Regenerate the candidate **and** the decisions file, or clear the decision's `promotion_name`, and promote that; a new title you write still goes through. If the source id was then written again with new content, a name derived from that content and a reviewer's title promote; only a name the precedent carried at or before the redaction stays refused. The message names the precedent id and never the name |
| `missing_candidate` | refused | the approved id is not in `--candidates` |
| `skipped_non_promotable` | refused | the candidate's `recommendation_type` is not `promote_precedent` or `promote_guidance` |

The exit code and the payload's top-level `status` come from one reading of
those entries, taken before either format renders, so neither depends on
`--format`; the text form ends with a `Verdict: <status> (exit N)` line naming
the same status and code. `review-ready --approve` reads its outcomes the same
way and prints the same line.

| Exit | `status` | When |
|---|---|---|
| `0` | `ok` | every approved row landed, or none was approved |
| `2` | `refused` | at least one row was refused, or an approved row has a blank `candidate_id`, and no write failed |
| `5` | `failed` | at least one write did not land, whether or not another row was refused |

`promoted_count` counts the rows this run fully wrote. A row whose precedent
is already current, complete and unchanged (same values bar `approved_at`,
every named edge with its properties, the precedent's document row, a non-miner
`PRECEDENT_PROMOTED` event) is reported
`already_promoted`, writes no new version and no second event, counts as
satisfied for the verdict, and is carried in `already_promoted_count`
instead; this is what makes re-running a refused file after fixing its bad
row safe. A half-landed (`promoted_incomplete`) row is not skipped, so the
same re-run repairs it. `approved_count` counts
the rows marked `approved: true`, including a row with a blank
`candidate_id`; such a row names nothing to promote, so it is skipped without
a result, **and it refuses the run**: an approved row that names nothing is an
error, not a no-op, so a decisions file whose only approved rows are blank
exits `2` / `refused` in both formats. `named_count` counts the approved rows
that do name a candidate, which is exactly the rows `results` answers; the
rows skipped for want of an id are `approved_count - named_count`, and the
text form says how many. A run where some rows promoted and some approved rows
were blank is `refused` too: the rows that promoted still landed and stay
(`promoted_count` counts them; nothing is undone), and a write that did not
land still outranks the refusal (`failed`, exit `5`). A blank row that is not
approved is ignored. The text header reads `promoted/named_count` (the rows
that could run, as the REST response and the Review toast count them), plus
`, N already promoted` when any were skipped. `POST /learning/promotions`
states the same `status` (HTTP stays 200) and `already_promoted_count`;
`review-ready --approve` refuses a blank id as `refused_not_ready`, and a
precedent that already exists as `refused_already_promoted`, not as a skip.

`--dry-run` submits nothing, so it has no outcome to read: it **always exits
`0`** and reports `ok`, whatever it previews. It adds a preview of the verdict
a real run would reach, named so it cannot be read as one:

| Field | Meaning |
|---|---|
| `would_verdict`, `would_exit_code` | the `status` and exit code a real run would give if every ready write landed, a blank-id approved row included (text form: a `Would-be verdict:` line, never `Verdict:`) |
| `results[].would_status` | the status a real run would give that row: `promoted`, or its refusal |

The preview reads, and never writes. It sees a refusal the planner decides
(`missing_candidate`, `skipped_non_promotable`) and one an existing
precedent's lifecycle state decides (`refused_demoted`, `refused_archived`,
`refused_not_current`), or a redaction decides (`refused_redacted`, either kind). It cannot see a policy-gate refusal or a write that
fails, so a preview of `ok` can still become `refused` or `failed`. A row it would refuse is printed without
its `entity_payload.name`, which may be the text a redaction removed.

### `trellis curate review-ready`

Review the promotion-ready learning candidates and approve the ones you
name, in one command. It is the human path beside `promote-learning`: no
decisions file, and the candidate's own content on screen.

```bash
trellis curate review-ready [--candidates PATH] [--limit N] \
  [--approve ID ...] [--rationale TEXT] [--force-contradicted] \
  [--format text|json]
```

**Without `--approve` it only reads.** It lists the candidates the
promotion-ready digest counts (`is_promotion_ready`, the one predicate the
digest and this command share), up to `--limit` (default 20; `ready_count`
is always the full count). `--candidates` defaults to the
learning-artifacts directory the Review queue reads. Each row carries:

- `candidate_id`, `intent_family`, the source `item_id`, and a
  `source_excerpt` of at most 300 characters, resolved as a promotion
  resolves it. `source_excerpt_status` is `included` or the reason there is
  none, including `source_withheld` for a noise or archived source and `source_labelled` for one labelled above `internal`;
- `helpful_count`, `unhelpful_count`, `distinct_helpful_sessions` and
  `sessionless_helpful_count` (`null` when an older artifact never wrote the
  field), and `target_entity_count`;
- `cross_family_noise`, with `noise_intent_families`: the same `item_id` is
  an `investigate_noise` candidate under another intent family;
- `already_promoted`: a successful `precedent.promote` event or a
  `precedent` node already exists for the candidate.

Candidates the digest would rank first can still sort last: clean
candidates come first, then contradicted ones, then already-promoted ones,
each group in digest order.

**With `--approve ID`** (repeat the flag for several) each id is promoted
through `prepare_learning_promotions` and `submit_learning_promotion` with
`requested_by="cli:review-ready"`, exactly as `promote-learning` would,
with `--rationale` stored as `approved_rationale` on each precedent. An id
is refused, and nothing is written for it, when it is:

| Outcome | Meaning |
|---|---|
| `refused_not_ready` | not in the ready set: unknown id, not `promote_guidance`, no helpful citation, or an unhelpful one |
| `refused_already_promoted` | a precedent already exists for it |
| `refused_contradicted` | cross-family noise; `--force-contradicted` lifts this refusal and no other |

A precedent in any lifecycle state (demoted, archived, superseded) answers
`refused_already_promoted`; bring one back with `trellis curate
reinstate-precedent` or the `retention.restore` operation.
`promoted_incomplete` means the entity was written but an edge or the
`PRECEDENT_PROMOTE` event was not; a re-run here then answers
`refused_already_promoted`, so retry it with `trellis curate
promote-learning`. Every id gets its own entry in `results`.

The exit code does not depend on `--format`, and the payload's `status`
comes from the same reading: `0` / `ok` when every named id landed, `2` /
`refused` when any was refused and none failed, `5` / `failed` when a write
did not land. With `--approve` the text form ends with the same
`Verdict: <status> (exit N)` line `promote-learning` prints. Listing (no
`--approve`) always exits `0` and prints no verdict: nothing was promoted, so
there is no outcome to judge.

### `trellis curate auto-promote-candidates`

Evaluate learning candidates for automatic promotion to a precedent —
default-off, report-only unless an operator enables commit mode. Every
candidate gets a disposition: `would_promote`, `already_promoted` (a
precedent already exists for it, whether a human approved it on the
Review tab or an earlier automatic run created it), or
`ineligible:<reason>` (not-promotable recommendation type, unhelpful
citations when `require_zero_unhelpful`, or below the
`min_helpful_count`/`min_distinct_sessions` floors). Evaluation order
checks already-promoted first, so a candidate past the finish line is
never re-counted toward `max_promotions_per_run`.

`learning.candidate_auto_promote.mode` can only be set to `commit` once
`learning.precedent_auto_demote.enabled` is also true —
`evaluate-precedent-demotion` below is commit mode's safety rollback,
so running one loop's commit mode without the other enabled would leave
a wrong unattended promotion with no automatic undo.
`LearningCandidateAutoPromotePolicy.__post_init__` raises
`ConfigError` at construction if `mode="commit"` is requested without
that sibling policy enabled; `--dry-run` sidesteps this by forcing the
run's `effective_mode` to `report_only` *before* construction, so a
stored or env-configured `commit` never reaches the check — the run
still truthfully reports the pre-`--dry-run` value as `configured_mode`,
distinct from the `mode` that actually ran, in the CLI output, the
emitted event, and the Loop Health row. In `commit` mode each
`would_promote` candidate is promoted through the same governed path a
human Review-queue approval uses (`submit_learning_promotion`), capped
by `max_promotions_per_run`.

This command only ever reads the sibling demotion policy's `enabled`
flag, never its `mode`. A refused stored or env value for
`learning.precedent_auto_demote.mode` (a hand-edited `settings.json`,
or an env override the setting's `refused_values` rejects) still blocks
a non-`--dry-run` run of this command with the same `ConfigError` it
would raise against `evaluate-precedent-demotion` itself — resolving
the sibling policy's settings is all-or-nothing, so a refused `mode`
has nowhere to go but up, even though `mode` itself plays no part in
this command's own check. `--dry-run` holds that refusal back the same
way it holds back this command's own.

Every run — including one that fails before evaluating a single
candidate — emits exactly one `LEARNING_AUTO_PROMOTE_EVALUATED` event.
For a completed run, `outcome` (and the matching `--format json`
`status`) is one of `"ok"` / `"degraded"` / `"failed"`, shared with the
demotion command below: `"failed"` means every candidate this run
actually attempted to submit failed submission (and at least one was
attempted — a run with nothing to attempt is never `"failed"`);
`"degraded"` means some, but not all, attempted submissions failed, or
a candidate was skipped for having no usable id; otherwise `"ok"`. A
candidate that was never attempted (`would_promote`,
`already_promoted`, `ineligible:run_cap_reached`, ...) affects neither
count. For a run that never reached evaluation at all, `outcome` is
instead `"refused"` (the `ConfigError` case, exit 5) or `"failed"` (a
malformed `--candidates` file or similar, exit 2 or 1) — never zero
events, so a silent exit cannot read as "this job never ran" to
`trellis.ops.loop_health`.

Both policies ship `enabled=False` by default: nothing commits
unattended until an operator turns both on.

This command builds a real governed `MutationExecutor` (via
`build_curate_executor`) on every run, including a `report_only` or
`--dry-run` one: the executor supplies the fail-closed behavior (Stage
2's policy gate, idempotency, audit emission), not a conditionally
constructed one. `report_only` means the policy never issues a
`precedent.promote` command — the executor that would run it is built
regardless.

```bash
trellis curate auto-promote-candidates [--candidates <path>] [--dry-run] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `--candidates` | No | `resolve_learning_artifacts_dir()`'s `intent_learning_candidates.json` | Path to the candidates file the Review queue also reads |
| `--dry-run` | No | off | Force this run's effective mode to `report_only`, regardless of configured mode |
| `--format` | No | `text` | Output format |

**Example:**

```bash
trellis curate auto-promote-candidates --dry-run --format json
```

Catalog job `auto-promote-candidates` runs this on a daily cadence (see
[Schedule registry + job runs](#schedule-registry--job-runs) below); the job's own stored mode governs
whether that scheduled run can commit.

### `trellis curate evaluate-precedent-demotion`

Evaluate current precedents for demotion against the evidence they have
accumulated since promotion — default-off, report-only unless an
operator enables commit mode. This is `auto-promote-candidates`'
safety rollback: joining `PACK_ASSEMBLED.injected_items` to
`FEEDBACK_RECORDED` by pack id, a precedent demotes only on a floor of
unhelpful citations (`--min-unhelpful-citations`, provisional — borrowed
from `trellis.classify.demotion_gate`, measured for noise documents, not
for precedents) — never on the absence of helpful ones — and any
precedent cited helpful at least as often as unhelpful is refused
regardless of the unhelpful count. An already-demoted or archived
precedent, a human-promoted one (`ineligible:not_auto_promoted` /
`refused:not_auto_promoted` — pre-filtered via the same
`_was_auto_promoted` derivation the handler itself checks, so it is
never listed `would_demote` and commit mode never submits a command
for it), or one otherwise not in the current lifecycle state, is
reported `already_demoted` or `ineligible:<reason>` /
`refused:<reason>` without being judged.

Each precedent's evidence window starts at the later of its last
successful `precedent.promote` and its last successful
`precedent.reinstate`, so citations from before a human reinstatement
never count toward demoting it again — a reinstated precedent with no
new citations since reports `ineligible:no_evidence_supplied` /
`refused:no_evidence_supplied`, not `would_demote`. When the citation
join is truncated, a precedent demotes (or is reported `would_demote`)
only if its evidence window start is at or after the scan's
`covered_since`; every other current precedent whose window falls
outside what was actually read is reported
`skipped_incomplete_evidence` instead, and counted via
`skipped_incomplete_evidence_count` — never silently dropped and never
demoted on a partial read.

Only a precedent served through a `get_context` or sectioned pack can
accumulate evidence this way: `get_lessons` emits no per-item
attribution by default (see "`get_lessons` pack event (opt-in)"; nor does a sectioned pack assembled before #958), so a precedent reachable only through those
surfaces always refuses for want of evidence, regardless of how useful
it actually is — `attribution_caveat` in this command's own output
(every format) says so.

`learning.precedent_auto_demote.mode` only commits once
`learning.precedent_auto_demote.enabled` is also true
(`effective_mode`). Unlike the promotion policy above, this policy
carries no construction-time gate on a sibling — demotion is itself the
rollback a safe commit mode needs. In `commit` mode each `would_demote`
precedent is demoted through the same governed path
`trellis curate demote-precedent` uses, capped by
`max_demotions_per_run` and rate-limited per run
(`skipped_rate_limited`). The submitted command carries an
`idempotency_key` derived from the precedent id and its evidence
window start, so two overlapping runs cannot both count a demotion or
spend rate-limit cap on the same no-op; the losing run reports that
precedent `deduplicated` (`PrecedentAutoDemoteReport.deduplicated_count`)
rather than `demoted`. A hand-edited `settings.json` cannot set
`learning.precedent_auto_demote.mode` (or its promotion twin) to
`commit`: resolving a stored value against the setting's
`refused_values` raises `ConfigError` naming the setting, the same as
the environment-variable path; only the environment variable can
select `commit`.

Every run — including one that fails before evaluating a single
precedent — emits exactly one `LEARNING_AUTO_DEMOTE_EVALUATED` event,
mirroring the promotion event's `outcome`/`configured_mode`/
`policy_snapshot` shape, including the completed-run `"ok"` /
`"degraded"` / `"failed"` vocabulary described above:
`"failed"` means every demotion this run actually attempted was
refused (and at least one was attempted); `"degraded"` means some,
but not all, attempted demotions were refused — a precedent that was
never attempted (`would_demote` in report-only mode,
`skipped_rate_limited`, `deduplicated`, `already_demoted`,
`ineligible:*`, `skipped_incomplete_evidence`) affects neither count,
and this gate never folds a dropped-silently case into `"degraded"`
the way the promotion job's skipped-id count does, because this scan
never drops a precedent silently — see `skipped_incomplete_evidence`
above. Both this report and the promotion report's
JSON carry a top-level `status` key derived from the same flag that
drives the exit code.

Like `auto-promote-candidates` above, this command builds a real
governed `MutationExecutor` on every run, `report_only` included: the
executor is the fail-closed mechanism, not a stand-in that is skipped
until commit mode is reached.

```bash
trellis curate evaluate-precedent-demotion [--min-unhelpful-citations <n>] [--dry-run] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `--min-unhelpful-citations` | No | `MIN_UNHELPFUL_CITATIONS` | Per-precedent unhelpful-citation floor |
| `--dry-run` | No | off | Force this run's effective mode to `report_only`, regardless of configured mode |
| `--format` | No | `text` | Output format |

**Example:**

```bash
trellis curate evaluate-precedent-demotion --dry-run --format json
```

Catalog job `evaluate-precedent-demotion` runs this on a daily cadence
(see [Schedule registry + job runs](#schedule-registry--job-runs) below); the job's own stored mode
governs whether that scheduled run can commit.

### `trellis curate feedback`

Record feedback (rating and optional comment) on a trace or precedent.

```bash
trellis curate feedback <target_id> <rating> [--comment <text>] [--pack-id <id>] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `target_id` | **Yes** | -- | Trace or precedent ID |
| `rating` | **Yes** | -- | Rating, 0.0 to 1.0 inclusive. Anything else, NaN included, exits 2 and records nothing |
| `--comment` | No | `null` | Optional text comment |
| `--pack-id` | No | `null` | Context pack the feedback is about — the join key |
| `--format` | No | `text` | Output format |

`--pack-id` is what lets the learning loop see the event at all:
`join_pack_feedback` matches `FEEDBACK_RECORDED` to `PACK_ASSEMBLED` strictly
on `payload.pack_id` and skips events without it. This command still records a
**pack-level grade only** — the per-item `helpful_item_ids` /
`unhelpful_item_ids` attribution the promote half consumes comes from the MCP
`record_feedback` tool or `POST /packs/{pack_id}/feedback`.

**Example:**

```bash
trellis curate feedback 01JRK5N7QF 0.9 --comment "Solid pattern, well-documented" --format json
```

**JSON output (success):**

```json
{
  "status": "success",
  "command_id": "01JRKAB1QF8GHTM2XVZP3CWD9E",
  "operation": "feedback.record",
  "message": "Feedback recorded",
  "created_id": null,
  "warnings": []
}
```

### `trellis curate entity`

Create an entity node in the knowledge graph. The Neo4j deployment guides run
it as their smoke check.

```bash
trellis curate entity <entity_type> <name> [--properties <json>] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `entity_type` | **Yes** | -- | Entity type (any string; prefer a canonical type, e.g. `Concept`, `Person`, `SoftwareApplication`) |
| `name` | **Yes** | -- | Entity name |
| `--properties`, `-p` | No | `null` | JSON object of properties |
| `--format` | No | `text` | Output format |

**JSON output (success):**

```json
{
  "status": "ok",
  "node_id": "01JRKAC1QF8GHTM2XVZP3CWD9E",
  "entity_type": "concept",
  "name": "smoke-check",
  "properties": {"name": "smoke-check"},
  "warnings": []
}
```

It exits `3` when a policy rejects the command, `2` when it is rejected
for any other reason and `5` when it fails, with
`{"status": "rejected"|"failed", "command_id": ..., "message": ..., "warnings": [...]}`
and no `node_id`. Invalid `--properties` JSON exits `2` with `"status": "error"`
and no `warnings` key, because nothing was submitted.

### `trellis curate advisory restore`

Undo an advisory suppression: flip the row back to `active`, clear
`suppressed_at` / `suppression_reason`, and clear the keys a rule retirement
wrote to its metadata (`retired_by`, `retired_rule`, `retired_ceiling`). The
way back for a QUERY advisory the generator retired under the
document-frequency rule, which un-retires on its own only when the generator
emits that word again (it must clear `min_sample_size`, `min_effect_size` and
the comparison-arm floor, which a word whose share has fallen may no longer do).

```bash
trellis curate advisory restore <advisory_id> [--reason <text>] [--dry-run] [--format text|json]
trellis curate advisory restore --rule <rule> --all [--reason <text>] [--dry-run] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `advisory_id` | One of this or `--rule --all` | -- | Restore this row, however it was suppressed (retirement or fitness loop) |
| `--rule` | With `--all` | -- | `stop_list`, `document_frequency` or `unnormalised_keyword`: the `retired_rule` metadata value to restore |
| `--all` | With `--rule` | off | Restore every suppressed row that rule retired, in one file write |
| `--dry-run` | No | off | List what would be restored; write nothing and emit no event |
| `--reason` | No | -- | Audit-trail justification, recorded in each event payload |
| `--format` | No | `text` | Output format |

`--all` without `--rule` is refused, so a bulk restore cannot reverse the fitness
loop's evidence-based suppressions; `--rule` without `--all`, an id together with
`--all`, nothing named, and an unknown rule are refused too. A bulk restore
matches on `retired_rule`, so a row the fitness loop suppressed (it carries no
`retired_rule`) is only restored by naming its id.

Each restored row emits an `ADVISORY_RESTORED` event (`source="cli:curate"`,
`entity_type="advisory"`; payload `advisory_id`, `restored_via`,
`previous_suppression_reason`, `previous_retired_rule` and `reason` when given,
and no `new_confidence`, which the fitness-loop events carry and the dashboard
averages). The write is not routed through `MutationExecutor`: no advisory write
is, and `AdvisoryStore`'s own degraded and stale guards are what protect the
file. The event follows the same posture as suppression's: the store write is
the source of truth, the event is emitted after it and fail-soft, and a miss is
reported in `audit_events_failed` (a `Warning:` line in text) with the restore
still landed and the exit unchanged.

A restore is not a pardon. The next `generate-advisories` run retires a
restored row again while the rule that retired it still excludes the word (a
stop-list word stays retired; a frequency retirement holds only while
`--max-keyword-df` is set and the word's share stays over it), and the fitness
loop scores the row again as it does any active one.

Exit codes, the same in both formats (the exit sits below the format branch):

| Exit | Meaning |
|------|---------|
| `0` | Restored, previewed, or nothing to do: an already-active id (`"status": "noop"`) or a rule with no suppressed rows (`"count": 0`) |
| `2` | A refused argument combination or unknown rule (`"status": "invalid"`), or an unknown advisory id (`"status": "not_found"`) |
| `5` | The advisory file is degraded (`"status": "degraded"`, with `store_degradation`) or another process rewrote it since this command read it (`"status": "refused"`, `"code": "STALE_STORE_WRITE"`, re-run); nothing is written. `--dry-run` refuses on a degraded file too, since it would preview a set missing the rows that failed to parse |

**Example:**

```bash
trellis curate advisory restore --rule document_frequency --all --dry-run --format json
```

**JSON output:**

```json
{
  "status": "dry_run",
  "dry_run": true,
  "advisory_id": null,
  "rule": "document_frequency",
  "count": 1,
  "audit_events_failed": 0,
  "advisories": [
    {
      "advisory_id": "01JRK5N7QF",
      "category": "query",
      "scope": "global",
      "message": "Include 'deploy' in your context query",
      "previous_suppression_reason": "query keyword excluded by document_frequency: 'deploy'",
      "previous_retired_rule": "document_frequency"
    }
  ]
}
```

`status` is `restored` on a real run, and `advisories[]` lists the rows restored,
each as it was before the restore (a dry run lists the same shape). This command
has no `warnings` array, unlike the rest of this section, because it submits no
`Command`.

### `trellis curate archive`

Archive one document by id: the governed `retention.archive` command, which
writes the same `Lifecycle(state="archived")` stamp as `retention.prune`, so
retrieval stops serving the document and `trellis curate restore --item-id`
un-archives it. Restore also puts back each superseded stamp this command
cleared (below), so the target this document replaced is withheld again, as
long as nothing has moved since; see [Restore re-stamps](#restore-re-stamps).

```bash
trellis curate archive <doc_id> --reason <text> [--by <caller>] [--format json]
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--reason` | required | Audit-trail justification, non-empty, at most 2,000 characters |
| `--by` | `cli:archive` | `requested_by` on the command and the audit event |

Any document stamped `state="superseded"` with `superseded_by` naming **this
exact id** has its lifecycle record removed in the same command, so it is served
again and a new correction of it is no longer refused as `target_superseded`.
The record is removed rather than set to `current`, which `retention.prune`
reads as an explicit "keep". A stamp naming any other successor is left alone,
and graph-node stamps are not touched. The scan pages up to 20,000 documents,
skipping chunk rows, because no supersession writer stamps a chunk row:
`supersede_document` (behind `save_memory`/`save_knowledge` `supersedes=` and
`curate corrections apply`) refuses a chunked target, and
`mark_document_superseded` (behind reconcile-on-write, the session-capture
reconcile pass and the re-judge sweep) is never offered a chunk row as a
candidate. Past the cap it says so in `warnings`. Rows above the caller's clearance
are not checked, and a caller below `restricted` gets the fixed warning "stamps
on documents above your clearance were not checked".

A document already archived is not rewritten: the command succeeds with
`outcome: "already_archived"` and still clears any stamp naming it, so a re-run
repairs a stamp an earlier direct archival left behind.

```json
{"status": "success", "command_id": "...", "doc_id": "doc-a", "message": "retention.archive: archived doc-a; cleared the superseded stamp naming it on doc-old, which is served again", "warnings": [], "outcome": "archived", "unsuperseded_target_ids": ["doc-old"], "cleared_stamps": [{"target_id": "doc-old", "lifecycle": {"state": "superseded", "superseded_by": "doc-a", "...": "..."}, "content_sha256": "..."}]}
```

A refusal prints `status` `rejected` or `failed` with the message and the same
three keys, each `null` when no audit event records it (a rejected command
emits none; one that failed part-way reports what its event recorded). Exits
are the same in text and JSON output:

| Exit | Meaning |
|------|---------|
| 0 | Archived, or already archived |
| 2 | No such document (or one above the caller's clearance, reported the same way), a blank or over-long `--reason`, a promoted precedent's row (use `curate demote-precedent`), or a `null` event log |
| 3 | A policy denied the command; nothing was written |
| 5 | A store write failed. `RETENTION_ARCHIVED` is still emitted, with `outcome: "not_written"` unless the archive write itself succeeded, the targets already un-superseded, and `error` naming the exception class |

Emits `RETENTION_ARCHIVED` (`doc_id`, `reason`, `outcome`,
`unsuperseded_target_ids`, `cleared_stamps` as `[{"target_id", "lifecycle",
"content_sha256"}]` (digests only, never text),
`documents_scanned`, `scan_truncated`, and `error` on a part-way failure) for
every command that passes those checks, a no-op included. There is no dedicated REST
or MCP route, as for `curate prune` and `curate restore`; `retention.archive` is
destructive, so `POST /commands/batch` and MCP `execute_mutation` accept it
only from an `admin` caller.

#### Restore re-stamps

`trellis curate restore --item-id <doc_id>` of an archived document reads the
`cleared_stamps` of every `RETENTION_ARCHIVED` event for it since the archival
it undoes, and writes each stamp back through the same governed
`evidence.ingest` write supersession uses (metadata only: content, `updated_at`
and the embedding are kept; the vector row's lifecycle follows). There is no
flag: restore exists to walk the archive back, and the archive is what removed
the stamps. A target is re-stamped only when the restored document reads live
and the target exists, is not archived, carries no lifecycle record, and has
not been rewritten since the stamp was cleared. Anything else is skipped with a
reason in the `RETENTION_RESTORED` payload's `restamp_skipped`, and named in
`warnings` unless the reason is `already_stamped`; the restore still succeeds:

| Reason | Meaning |
|--------|---------|
| `target_missing` | The target is gone, or above the caller's clearance (reported the same way). Below `restricted` clearance these are counted per successor (`{"successor_id", "reason", "count"}`) and the warning names no target, as are `successor_not_live`, `malformed_record` and `restamp_failed` |
| `target_archived` | The target was archived since |
| `already_stamped` | The target already carries this stamp; nothing is written, and no warning |
| `stamped_by_other` | The target is now stamped superseded by another document |
| `lifecycle_changed` | The target carries another lifecycle record written since, such as an explicit `current` |
| `target_rewritten` | The target's content no longer matches the `content_sha256` the archive recorded. That digest decides alone: a re-put of the same body that moved `updated_at` is still re-stamped. An archive event from before the digest was recorded has none, and then a target whose `updated_at` is later than the event counts as rewritten. The stamp would withhold content the supersession never judged |
| `target_protected` / `target_redacted` | A promoted precedent's row, or a redaction's blank row |
| `successor_not_live` | The restored document does not read live after the restore |
| `malformed_record` | The recorded stamp does not name the restored document |
| `restamp_failed` | The governed write was refused or failed, or a store read raised before the target was judged; below `restricted` it is counted, never named, because the fault can fire before the target's visibility is known |

Restore refuses a correction successor by three rules, with no override flag.
The first two are read from the correction's own events (`CORRECTION_APPLY_STARTED`
naming the document, and the proposal's `CORRECTION_APPLIED` or
`CORRECTION_REJECTED`), so both hold whether or not an apply stamped the target:

- `retention_restore_superseded_successor`: the document is a successor of an
  applied proposal, and `CORRECTION_APPLIED` names another successor. It is
  refused always, whether or not that other successor is live, archived or
  gone: restoring it would serve a second copy of the corrected text, or, with
  the finishing one archived, serve the corrected text beside the target it
  never superseded. The message says what serves the corrected text instead:
  with the finishing successor live, nothing needs restoring; with it
  archived, restore it (named at `restricted`, "the proposal's finishing
  successor" below), which also puts back the superseded stamp its archival
  cleared; only with it gone (a redaction's blank row counts as gone, since
  its restore is refused) does it advise
  `save_memory(content=<the text>, supersedes=<the document it replaces>)`.
- `retention_restore_sibling_successor_live`: any other successor of the same
  proposal is live. This covers the successor `apply` finished with (archive
  the live sibling first, then restore it) and the successors of a proposal
  still pending, such as one a second, interrupted apply replaced (settle the
  proposal instead: `trellis curate corrections apply` finishes it with the
  live successor, and `reject` leaves this one archived), or rejected. A
  rejected proposal marks no successor as replacing the target, so once no
  sibling is live its successor restores and is served beside the target;
  archive the live sibling first to serve it instead.
- `retention_restore_successor_text_live`: the document is a successor of any
  proposal, in any role, and another live document the caller may read holds
  the same text (`content_hash`), such as one `save_memory(supersedes=)` wrote
  after the successor was archived. Restoring it would serve the corrected
  text twice; leave it archived. A holder above the caller's clearance is
  ignored, as `save_memory` dedup ignores it, so it neither refuses the
  restore nor is counted. A store whose `get_by_hash` takes no `exclude_ids`
  shows only the first holder; the rule then judges that one and, if it lets
  the restore through, says in the result's `warnings` that it could not see
  further. Only a correction successor is refused: a document no correction
  wrote restores beside a live copy of its text, with a warning that names
  the readable live holders at `restricted` and counts them below, and says
  pack-level `semantic_dedup` withholds all but one copy from each pack. A
  live holder here is any unarchived one, including one stamped superseded,
  so the warning says the text is held twice, not that it is served twice.
  The warning walks at most 50 other holders of the text that the caller may
  read, archived ones included (the `content_exists` bound). One restore
  command shares its `get_by_hash` answers across its items and both walks,
  refreshing a row the batch itself restores, so each answer is asked for
  once per command: restoring many plain copies of one text asks the store
  about it at most 52 times in all, plus once per holder the caller may not
  read, and a successor's unbounded walk adds only the answers past those; a
  second command asks afresh. Those hidden holders
  are skipped before the count, so the output reveals nothing about them;
  only the run time grows with them, now by a per-item check of each cached
  row rather than a store call. Past the
  bound the count is a lower bound ("more than 50 other documents hold the
  same text, at least N of them live"; at `restricted` the named form ends
  "..., among more than 50 other documents holding it"); when none of the 50
  checked is live,
  the warning says a live copy past them may exist unchecked. A named list
  names at most 5 ids and counts the rest. If the check itself fails (a
  store error), the restore still succeeds and `warnings` says the check
  could not run for that id. The
  successor rule walks every holder, so how many archived or hidden copies
  sit before a readable live one never changes whether it refuses; its named
  list also stops at 5 ids.

Each rule is applied per item, against the store as the earlier items of the
same batch left it. Order never lets a batch leave two successors of one
proposal live, but it can decide which item restores and how many do:

- Of two successors of one pending proposal, each refused while the other is
  live, the earlier in `item_ids` restores and the later is refused.
- `retention_restore_successor_text_live` judges a successor only at the
  moment it is restored. A plain copy of its text restored after it, in the
  same batch or a later one, still restores, with the duplicate-text warning.
  So for a correction successor S and a plain document D holding the same
  text, both archived: `[S, D]` ends with S live beside D, and D's restore
  warns naming S; `[D, S]` ends with D live alone, S refused under that rule.

All three are judged after the archived-state check: a successor that is not
archived is skipped, not refused. The id is listed in `refused_items` with its
code, and nothing is written. At `restricted` the first two rules' messages
name the proposal and the other documents, and the third names the other
documents (it never names a proposal); below `restricted` none names either,
since they carry the target's label. The second and third rules count the
other documents instead (per #1381 and #1385); the first gives no count. Restoring
the finishing successor while no sibling is live restores and re-stamps as
before.

An operator at `restricted` finds a target that was counted rather than named in
two places. The `RETENTION_ARCHIVED` event of the archive being undone lists every
stamp it cleared in `cleared_stamps` (`target_id`, the old `lifecycle`,
`content_sha256`), so the counted targets are the entries for that successor
that do not appear in the restore's `restamped` list or by name in
`restamp_skipped`. A `restamp_failed` target is also named, with the successor,
in the process log: `retention_restore_restamp_failed` (a read or write raised,
with the traceback) or `retention_restore_restamp_not_written` (the governed
write returned a non-success status). Both are `warning`, so the default log
level prints them. The other counted reasons log nothing.

A restored document with no `RETENTION_ARCHIVED` event (archived by
`curate prune`), or whose event predates `cleared_stamps`, re-stamps nothing and
is named in `restamp_notes` (`no_archive_event`, `no_cleared_stamps_record`,
`no_archive_time` when its archived record has no `valid_until` to bound the
event read, or `restamp_check_failed` when the events could not be read).

Restoring a successor and the target it had superseded in the same batch does
not withhold the target: whichever is restored first, the target ends up
`current` and serves. Restoring the target first leaves it `current`, which
the successor's re-stamp skips as `lifecycle_changed`; restoring the successor
first skips the still-archived target as `target_archived`, and the target's
own restore then makes it `current`. Re-stamp it by hand if it should stay
withheld.

With `--format json` the result always carries all three lists, also when the
command failed: each is `null` when no audit event records it (a rejected
command, or an event that could not be read back). Exits are unchanged:

```json
{"status": "success", "command_id": "...", "message": "retention.restore: restored 1 item(s); re-stamped doc-old superseded again, so withheld again", "warnings": [], "restamped": [{"target_id": "doc-old", "successor_id": "doc-a"}], "restamp_skipped": [], "restamp_notes": []}
```

### `trellis curate lift-noise`

Lift one document's noise demotion: the governed `content_tags.lift_noise`
command ([#1456](https://github.com/ronsse/trellis-ai/issues/1456)). A corpus
re-sync never lifts a stored `content_tags.signal_quality = "noise"`, and
frontmatter `signal_quality: standard` does not override one (see
[`trellis ingest corpus`](#trellis-ingest-corpus)); this is the way out, for a
demotion `analyze apply-noise-tags` wrote, a note's own frontmatter once
declared, or a reused path inherited.

```bash
trellis curate lift-noise <doc_id> --reason <text> [--by <caller>] [--format json]
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--reason` | required | Audit-trail justification, non-empty, at most 2,000 characters |
| `--by` | `cli:lift-noise` | `requested_by` on the command and the audit event |

It sets `signal_quality` to `standard` and stamps `classified_at` and
`importance_scored_at` with the lift's time, the three keys `apply_noise_tags`
writes, in the other direction; every other facet and metadata key is the
row's own. The write is metadata-only (`put_document` with
`preserve_updated_at=True`, so `updated_at` and the content are kept) and
mirrors `content_tags` onto the document's vector row. Naming a parent also
lifts each of its chunk rows (`<doc_id>#chunk-<i>` up to its `chunk_count`)
that reads `noise`, because a re-sync rewrites only a chunk whose bytes
changed; naming a chunk id lifts that chunk alone. After a lift the next
re-sync leaves the document lifted (the stored value is no longer `noise`),
unless the note's own frontmatter declares `signal_quality: noise`. The
feedback loop does not demote it again on the citations it had when lifted:
the demotion gate ignores every unhelpful citation of a lifted item dated at or
before its latest lift (see [`trellis analyze context-effectiveness`](#trellis-analyze-context-effectiveness)),
and may demote it again on new evidence after the lift. A parent that no longer
reads `noise` but still has `noise` chunks has those lifted, so naming the
parent again finishes a lift that failed part-way.

Refused with exit `2` in either format and nothing written: a document where
neither it nor any of its chunks reads `noise` (`lift_noise_not_noise`, so a
second lift is refused), a redaction tombstone (`lift_noise_redacted`: there is
nothing to serve; a tombstoned chunk is skipped), a missing document or one
above the caller's clearance (`lift_noise_not_found`, indistinguishable), an
empty or over-long reason, and a `null` event log.
Emits `CONTENT_TAGS_NOISE_LIFTED` (payload `doc_id`, `reason`, `command_id`,
`requested_by`, `previous_signal_quality`, `signal_quality`, `doc_lifted`,
`lifted_chunk_ids`, `vector_mirror` (the named document's, `null` when it was
not written), `vector_mirror_failed_ids`); a vector row that could not be
updated is named in `warnings`. A write that raises part-way leaves what it
wrote, still emits the event with `unfinished_ids` (what was not lifted) and
`error` (the exception's class name), and the command then fails. That event
is the demotion gate's only record of the lift: when it cannot be written the
write stands, but the lift is not recorded and the next effectiveness run can
demote the item again on its existing evidence, so `warnings` carries a
`noise_lift_not_recorded: ...` line, the text output says so, the JSON reads
`status: "not_recorded"` and `lift_recorded: false`, and the command exits `5`
in either format. The JSON
carries `status`, `lift_recorded`, `command_id`, `doc_id`, `message`, `warnings`,
`signal_quality`, `doc_lifted`, `lifted_chunk_ids`, `vector_mirror` and
`unfinished_ids`, each event key `null` when no event records it. Destructive: the generic surfaces (`execute_mutation`,
`POST /commands/batch`) require the `admin` scope, so an agent cannot lift the
verdict on its own content.

### `trellis curate corrections`

Review the corrections agents filed with MCP `propose_correction`. A proposal is
a `CORRECTION_PROPOSED` event and nothing else; only these commands decide it.
They read at `restricted` clearance, and each exit code is the same with or
without `--format json`.

```bash
trellis curate corrections list [--status pending|applied|rejected] [--limit N] --format json
trellis curate corrections show PROPOSAL_ID --format json
trellis curate corrections apply PROPOSAL_ID [--reason TEXT] --format json
trellis curate corrections reject PROPOSAL_ID --reason TEXT --format json
```

- `apply` re-runs every check `propose_correction` ran, stores the corrected
  text as a new memory (`evidence.ingest`) carrying the target's label,
  `title`, `uri` and `domain` (the top-level key and `content_tags.domain`),
  stamps the target superseded by it, then records `CORRECTION_APPLIED`. The
  successor's other `content_tags` facets, its `classified_*` and
  `importance_scored_at` stamps and its `auto_importance` are never the
  target's: they come from the corrected text, through the classify-on-write
  call a new `save_memory` gets, so with `TRELLIS_ENABLE_CLASSIFY_ON_INGEST`
  off (the default) the successor's `content_tags` hold only the target's
  domain. `uri` still cites the target's source; a proposal's `evidence_uri`
  is recorded as `correction_evidence_uri`, absent when the proposal has none.
  Its `correction_of` and `correction_proposal_id` keys name the target and
  the proposal. It prints
  `{"status": "ok", "proposal_id", "target_id", "successor_id", "proposal_status": "applied", "live_successor_ids"}`,
  where `live_successor_ids` lists every successor applies of the proposal
  wrote that is not archived, `successor_id` included, oldest first. When an
  earlier, interrupted apply left another one served beside the superseded
  target, a `warning` names it and says to archive it directly in the document
  store (also printed in text output).
- An `apply` that wrote and stamped but did not record its verdict is finished
  by running `apply` again. That re-run applies the same checks as a first
  apply, less the superseded stamp the earlier run left, so a target that has
  since been archived, chunked or changed, or text the secret scan now matches,
  is refused as on a first apply and the proposal stays pending. The earlier
  run's writes stay in place, so that refusal also carries `target_id`,
  `successor_id`, `successor_archived` and `live_successor_ids`; see
  [Recovering a refused resume](#recovering-a-refused-resume).
- `reject` records `CORRECTION_REJECTED` and writes nothing else. It always
  prints `live_successor_ids`: the documents an earlier `apply` of the proposal
  wrote that exist and are not archived. When that list is not empty it adds a
  `warning` naming them and saying what is served (also printed in text
  output): rejecting does not withdraw a successor, which stays served until it
  is archived with [`trellis curate archive`](#trellis-curate-archive), once
  per id. Archiving a successor also clears a superseded stamp that names it,
  so the target it replaced is served again. `reject` reads the
  successors before it writes its verdict, so a failed read leaves the
  proposal pending and is refused as `successor_read_failed` (exit 5 for a
  store error; see the table). `apply` reads them again just before its
  verdict and refuses the same way.

A refusal prints `{"status": "error", "message": ..., "refusal": ..., ...}`; the
`refusal` key is present wherever a code names the cause. A refusal from a check
or the lock (every exit-2 row, and `apply_in_progress`) writes nothing in that
run, but one that follows an earlier, interrupted apply of the same proposal
still leaves what that run wrote. A refusal
from a governed write (the exit-3 and exit-5 rows, and a duplicate at exit 4)
can come after this run's own writes. Wherever a successor already exists,
`successor_id` names it, except after an interrupted apply where no successor
is the proposal's own (see
[Recovering a refused resume](#recovering-a-refused-resume)):

| Exit | `refusal` | Meaning |
|------|-----------|---------|
| 2 | absent | No such proposal, a blank `--reason` on `reject`, or `list --status` with a value other than `pending`, `applied` or `rejected`. |
| 2 | a `propose_correction` reason (`target_archived`, `target_superseded`, `secret_detected`, ...) | A check the proposal passed no longer holds, and no earlier apply of it left a document; nothing was written. |
| 2 | a `propose_correction` reason, plus `target_id`, `successor_id`, `successor_archived` and `live_successor_ids` | A check now fails and an earlier, interrupted apply left a successor: either a resume (it wrote and stamped the target) or an apply after one that wrote but did not stamp, or whose stamp an archive of the target replaced. `successor_id` is the own successor finishing would stamp, or null when there is none or the target is missing. `live_successor_ids` lists every successor earlier applies left that is not archived, oldest first; all of them stay served. See [Recovering a refused resume](#recovering-a-refused-resume). |
| 2 | `content_exists`, plus `existing_id`, `existing_archived`, `holders` and `holders_truncated` | Another document already holds the corrected text; `existing_id` names a live holder when there is one (found even past the 50-row bound), else an archived one, and `existing_archived` says whether it is archived. `holders` lists every document holding it, live ones first (`[{doc_id, archived}]`, at most 50; `holders_truncated` is true when there were more, or when the store's `get_by_hash` takes no `exclude_ids` and the walk stopped after the first). An archived one refuses too, and archiving a holder does not clear the refusal: an archived document still holds the text, and restoring it later would serve a second copy. Reject the proposal. If a live holder should replace the target, call `save_memory(content=<the corrected text>, supersedes=<target_id>)`, which reuses the live holder as the successor (exact dedup skips archived holders) and stamps the target; with several live, archive the others first; archived holders stay archived. Only when none is live is restoring one advised: restore exactly one archived holder first. A successor an earlier apply of this proposal wrote that holds the text under a label below the target's and has been archived since is not counted. |
| 2 | `successor_label_mismatch`, plus `target_id`, `target_classification`, `mismatched_successor_ids`, `successor_classifications`, `successor_id` (null) and `live_successor_ids` | No successor is own, and a live successor an earlier apply of this proposal wrote still holds the corrected text under a label below the target's: its label was lowered, or the target was relabelled higher, after the apply. `mismatched_successor_ids` names each such successor, oldest first, and `successor_classifications` maps each to its sensitivity; `target_classification` is the target's. Apply neither finishes with it nor raises its label, which would be an access-policy write hiding it from lower-clearance readers. Archive each with `trellis curate archive <id> --reason ...` and re-run `apply`, which then writes a new successor under the target's label (or finishes with an own successor, when the stamp named a mismatched one beside it; when that own successor is archived, the message says to archive the mismatched ones and then restore it, since otherwise the re-run refuses as `successor_archived` and restore refuses it while they are live); or reject the proposal and archive every id in `live_successor_ids`. When the target is stamped superseded by such a successor this refusal comes before the re-run checks, since only archiving it clears that stamp; otherwise a failed check is named first. See [Recovering a refused resume](#recovering-a-refused-resume). |
| 2 | `successor_archived`, plus `target_id`, `successor_id` and `live_successor_ids` | Every re-run check passes, but the successor `apply` would finish with (on a resume, the one the target is stamped superseded by; otherwise this proposal's newest own successor, which a successor whose text or label changed since is not) has been archived; `successor_id` names it. `live_successor_ids` lists every other successor earlier applies left that is not archived, oldest first; each is served beside the target. Reject and archive every id in `live_successor_ids`, or archive them, then restore `successor_id` and re-run `apply` (restore refuses a successor while another is live). |
| 3 | absent | A policy rejected the apply intent, the corrected memory or the verdict. A rejected verdict carries `successor_id`: the successor was written and the target stamped. |
| 4 | absent | The proposal is already applied or rejected; `proposal_status` says which. |
| 4 | absent | The executor answered a write as a duplicate. There is no `proposal_status`; a duplicate verdict carries `successor_id`. |
| 4 | `apply_in_progress` | Another `apply` or `reject` of the same proposal holds its lock. Re-run after it finishes. |
| 5 | `lock_unavailable` | The lock file under `<stores dir>/locks/` could not be opened. |
| 5 | `successor_read_failed`, plus `error_class` and `retryable` for a wrapped driver error, and `successor_id` from `apply` | `reject` could not read the successors an earlier apply may have written. Nothing was written and the proposal stays pending; re-run `reject` once the store answers, or, when `retryable` is false, fix the cause first. `apply` refuses the same way when its read of the proposal's successors fails just before its verdict: `successor_id` was written and the target stamped superseded by it, but no verdict was recorded and the proposal stays pending; re-running `apply` reuses that successor and records the verdict. A `TrellisError` other than a store or config error keeps the exit the CLI gives it everywhere (`ValidationError` 2, `PolicyViolationError` 3, `IdempotencyError` 4, any other 1), with the same `refusal`. The message names the error class once; at exit 2 to 4 it says the read was refused and to fix the cause before re-running `reject`, and at exit 1 that the error is unexpected and to file a bug naming that class. |
| 5 | absent | A write failed partway, or stamping the target superseded failed for any reason, a policy rejection included; `successor_id` names anything already written, and re-running `apply` finishes it. |

The `apply_in_progress` refusal comes before anything is read:

```json
{"status": "error", "message": "another apply or reject of corr-... is running; nothing was written. Re-run after it finishes", "refusal": "apply_in_progress"}
```

#### Recovering a refused resume

An apply refused by a re-run check after an earlier, interrupted apply of the
same proposal names the check in `refusal`. `successor_id` is the own
successor finishing would stamp. On a resume it is the one the target is
stamped superseded by; otherwise it is this proposal's newest own successor:
one an apply of it named, still holding the reviewed text at a label not below
the target's, archived or not. A successor whose text or label was changed
since is not own. `successor_id` is null for one of two causes:

- No successor is own. Finishing then writes a new one, unless a live
  successor still holds the corrected text under a label below the target's
  (its label was lowered, or the target relabelled above it), when the re-run
  `apply` is refused as `successor_label_mismatch` naming it instead. The
  message therefore says to archive each such successor with
  `trellis curate archive` before running `apply` again, not after finishing:
  an archived label-mismatched successor no longer blocks the new one.
  `trellis curate restore` does not take the proposal's apply lock, so do not
  restore one of those successors while that `apply` runs: a restore landing
  between its read of the archived successors and its write leaves two
  documents holding the corrected text served.
  Once `apply` has finished with a new successor, `trellis curate restore` of
  the earlier, archived one is always refused
  (`retention_restore_superseded_successor`), and before then it is refused
  while another successor is live (`retention_restore_sibling_successor_live`)
  or another live document holds its text
  (`retention_restore_successor_text_live`, see
  [Restore re-stamps](#restore-re-stamps)). Every apply message that says
  to restore a successor therefore says to archive the live ones first.
- The target is missing, so ownership, which compares labels with the
  target's, cannot be judged. The message then says only to restore the target
  and run `apply` again, and the archive rule below does not apply yet: which
  successor finishing uses can be told only once the target is back, and the
  finishing `apply` names any other live successor in its `warning`.

With `successor_id` null, `successor_archived` is false. `live_successor_ids`
lists every document earlier applies of the proposal wrote that is not archived,
oldest first: more than one when several applies were interrupted. Each of them
is served, although the proposal reads pending, and the message names them all
and says how: in the target's place for the one the target is stamped
superseded by, beside the target for any other, or alone if the target has
been archived since. Either finish the correction or withdraw it:

- To finish it, remove the cause the message names (and restore
  `successor_id` if `successor_archived` is true) and run `apply` again, then
  archive every id in `live_successor_ids` other than a non-null
  `successor_id` with `trellis curate archive` (a label-mismatched one, which
  the message names in the finish route, is archived before running `apply`
  instead, since the re-run refuses while it is live); with the target missing,
  restore it and archive what the finishing `apply` names in its `warning`
  instead. Finishing stamps the target superseded by `successor_id`, or by a
  new successor it writes when no successor is own (or reports
  `successor_label_mismatch` as above), and leaves every other live successor served
  beside it. Never restore an archived successor that is not `successor_id`:
  finishing would not use it, so it would be served beside the one it stamps.
  The message names the ids to archive and says to restore only the own one.
- To withdraw it, run `reject`, then archive every id in `live_successor_ids`
  with `trellis curate archive <id> --reason ...`, once per id; `reject` names
  them in its `warning`. Archiving only `successor_id` leaves any other live
  successor served. Archiving the successor the target is stamped superseded
  by also clears that stamp in the same command, so the target is served again
  and a new correction of it is accepted rather than refused as
  `target_superseded`.

With `successor_archived: true` the successor is not served: the target is
served again, beside any id in `live_successor_ids`, unless the refusal is
`target_archived`, when the target is not. Reject the proposal to withdraw the
correction, archiving any id in `live_successor_ids`, or remove the cause,
restore the successor and run `apply` again to finish it, then archive any id
in `live_successor_ids`. A failing check is reported before an archived
successor, so `successor_archived` as the `refusal` means every check passed.

One `apply` or `reject` of a proposal runs at a time: each holds an exclusive,
non-blocking `flock` on a per-proposal file under `<stores dir>/locks/` for its
whole run and releases it when it returns, whether it applied, refused or
raised; the kernel releases it if the process dies. It serialises processes
that share a stores directory, not hosts that share only a remote operational
database.

---

## Settings Store

`<data_dir>/stores/settings.json` holds per-deployment overrides for the
write-behaviour knobs reported by `trellis admin write-config` and
`GET /api/version`, plus the other registered tunables
(`src/trellis/core/settings_registry.py`'s `SETTINGS_REGISTRY`: every
`WriteBehaviourConfig` field, plus the entries
`tests/unit/core/test_settings_registry.py` lists beside them).

**The write surface**: `trellis admin settings set <name> <value>` /
`settings unset <name>` and `PUT`/`POST /api/v1/settings/{name}` (admin
scope) both submit `Operation.SETTINGS_UPDATE` through the same narrow
`build_settings_executor` — a denying policy, a degraded store or an
out-of-range value is refused identically on either surface, and nothing
is silently clamped. These two are the *only* surfaces that can reach
this operation at all: the generic `POST /commands/batch` route and
MCP's `execute_mutation` build `build_curate_executor` instead, which
never registers `Operation.SETTINGS_UPDATE`, so a `settings.update`
command submitted there fails — `status: "failed"`, not `"rejected"`,
because nothing was evaluated and no `MUTATION_REJECTED` event exists
to name a reason — rather than being evaluated and refused by policy;
there is no shared refusal path to be "identical" to from those two.
Both surfaces rewrite the message (not the status) through
`redirect_unreachable_settings_update`, so the failure names where the
write *is* reachable (`PUT`/`POST /api/v1/settings/{name}`, or
`trellis admin settings set`/`unset`) instead of a bare "no handler
registered for: settings.update".
`value: null` (CLI: `settings unset`) removes the
override; there is no separate reset operation. A write for a setting
whose environment variable is currently set still stores the override —
the REST response says `accepted: true` plus the env value actually in
force, rather than claiming the write just took effect. `GET
/api/v1/settings` lists every registry entry's metadata, resolved value
and provenance; **no CLI equivalent ships yet** — `trellis admin
settings list` is not a real subcommand today even though
`SettingsStore`'s stale-write recovery text below still names it (#854),
so follow that text's advice with the REST route, or `trellis admin
write-config` for the `WriteBehaviourConfig` fields, until one is
added.

### Precedence: env > settings > default

Each knob resolves through `WriteBehaviourConfig.from_env_and_settings()` in
that order: a real (non-blank) environment variable always wins; a settings
override applies only where the environment is unset or blank; the shipped
default applies when neither is set. `resolve_overridden_by()` answers the
same question per field independently, as `"env"` / `"settings"` /
`"default"` — `describe(overridden_by=...)` carries it into
`trellis admin write-config --format json`'s `knobs[].overridden_by` and
into `GET /api/version`'s `write_behaviour_settings[].overridden_by`.
Callers that omit `overridden_by` keep the older two-valued behaviour
(`describe()` falls back to `"env"` / `"default"` from the `overridden`
flag), so this is additive, not a breaking change to `describe()`'s shape.

**`settings_live` tells you whether an override does anything yet.** The
registry catalogs every tunable `write_config.py` knows about plus
retrieval-side knobs resolved outside it (`graph_seeding`,
`graph_seed_namespaces`, `graph_recency_fallback`, `filter_legacy_advisories`, `class_prior_mode`,
`authority_rank_mode`, `get_lessons_pack_event`);
`graph_seeding` gates only
seeds *inferred* from the intent, never a sectioned pack's `entity_ids` or an
explicit `seed_ids`, which are instructions; `graph_recency_fallback`
(`TRELLIS_GRAPH_RECENCY_FALLBACK`, default **off**, #961) is the opposite
default and gates only the graph axis's *unseeded* branch — see "The graph
axis's unseeded window" below; it
is not a claim that each one has a settings-aware enforcement site, only
that this one does. Every registered knob now resolves env > settings >
default at its real enforcement site — each per-knob reader
(`classify/ingest.py`, `extract/memory_ingest_hook.py`,
`extract/trace_ingest_hook.py`, `retrieve/embed_ingest_hook.py`,
`mcp/reconcile.py`, `mcp/wiring.py`) delegates to
`write_config.resolve_write_behaviour()`, `graph_seeding` /
`graph_recency_fallback` / `filter_legacy_advisories` each carry their own settings-aware read in
`builder_factory.py` / `pack_builder.py`, and `class_prior_mode`
resolves the same way through
`trellis.retrieve.class_prior.resolve_class_prior_config`, wired in by
`builder_factory.py` (as does `authority_rank_mode`, through
`trellis.retrieve.authority_rank.resolve_authority_rank_config`) — so a
settings override reaches runtime the moment you set one. The lone exception is
`minhash_seed_max_docs`: it is read once, lazily, at an MCP process's first
`save_memory` call and cached for that process's lifetime, so a settings
write after that first call has no effect until the next process starts.
`SettingSpec.settings_live` is `False` only for that one knob, which
instead carries `restart_required=True`.

### Pack provenance line (`TRELLIS_PACK_PROVENANCE_LINE`)

| Setting | Env var | Values | Default | What it changes |
|---|---|---|---|---|
| `pack_provenance_line` | `TRELLIS_PACK_PROVENANCE_LINE` | `off` / `on` | `off` | `on` adds one line under each item the MCP pack replies (`get_context` and the other flat and sectioned pack tools) show with a body. One-line disclosure pointers and index mode get none. Resolved `env > settings > default`; an unrecognised env value logs `pack_provenance_line_env_unrecognised` and reads `off` whatever the stored setting says. |

The line reads `Provenance: <origin>; <age> old (<clock> clock); via <axis>`,
for example `Provenance: reference document; 12 days old (source clock); via keyword`.
Each clause is left out when its value is not on the served item, and an item
with none gets no line. `<origin>` is the first of: the document form, `from
<source_system>`, `session capture`, `curated graph node`. The age is the one
recency scoring read, and only when that stamp came from the item's own
metadata (`recency_clock` is `source`); a `row`-clock stamp is a store column
that is not on the item, so the clause is left out rather than adding a store
read. An item the semantic axis served gets no age either: its metadata is
the vector row's snapshot, whose `created_at` is the embed time when the
document carried none, and the item cannot tell that apart from a source
stamp. The line states where an item came from and how it was reached, not
that it is correct, and carries no score. Every value is reduced to letters,
digits and `. - _ / : @ +` and cut to 40 characters, so a stored value cannot
add a line, a code span or a clause (`trellis_wire.provenance`).

The line sits inside the item block the formatter prices against the reply's
`max_tokens`, so the reply stays within budget and, with the line on, can show
fewer items than the pack selected. The builder's `budget_trace` does not
price it, so `PACK_ASSEMBLED` is unchanged either way; reply-size telemetry
(`token.tracked`'s `response_tokens`) reflects the longer reply. Off, every
reply is byte-identical to a build without the setting
(`tests/unit/retrieve/test_formatters_provenance.py`). The SDK's
`format_pack_as_markdown` does not render the line: REST items carry neither
the normalised form nor the age.

### Pack-size and excerpt knobs

Seven `group="retrieval"` tunables, all `settings_live=True`, cover the
pack-size and excerpt defaults each surface previously hardcoded. Every one
resolves `env > settings > default` at its real enforcement site, and an
explicit caller argument (where a surface accepts one) always wins over
both:

| Setting | Env var | Default | What it bounds |
|---|---|---|---|
| `get_context_max_tokens` | `TRELLIS_GET_CONTEXT_MAX_TOKENS` | 2000 | mcp `get_context`'s flat-layout token budget when the caller omits `max_tokens`. Does **not** affect `get_context`'s `sections=` layout, which keeps resolving its budget from `config.yaml`'s `retrieval.budgets` via `registry.budget_config` — the two are deliberately decoupled. |
| `get_context_max_items` | `TRELLIS_GET_CONTEXT_MAX_ITEMS` | 50 | mcp `get_context`'s flat-layout candidate-item ceiling. `get_context` exposes no caller-facing `max_items`, so this setting is the only way to change it without an env var. |
| `search_max_tokens` | `TRELLIS_SEARCH_MAX_TOKENS` | 2000 | mcp `search`'s token budget when the caller omits `max_tokens`. Resolved independently of `get_context_max_tokens` — the shared 2000 default is coincidence, not unification. `search`'s item ceiling is always the caller's `limit` argument; there is no settings knob for it. |
| `rest_pack_max_items` | `TRELLIS_REST_PACK_MAX_ITEMS` | 50 | `POST /api/v1/packs`'s `max_items` when the request body omits the field. Resolved from the request's own `model_fields_set`, not from `PackRequest`'s field default, so `PackRequest`'s OpenAPI schema is untouched and a caller that supplies `max_items` — even the value 50 — always wins. |
| `rest_pack_max_tokens` | `TRELLIS_REST_PACK_MAX_TOKENS` | 8000 | `POST /api/v1/packs`'s `max_tokens` when the request body omits the field. Same `model_fields_set` resolution as `rest_pack_max_items`. |
| `disclosure_body_items` | `TRELLIS_DISCLOSURE_BODY_ITEMS` | 12 | How many ranked pack items get a full-body excerpt before graduated disclosure demotes the rest to a summary instead of dropping them. Applies to every surface that assembles a pack through `build_pack_builder` (mcp, REST, CLI). |
| `excerpt_max_chars` | `TRELLIS_EXCERPT_MAX_CHARS` | 500 | Character cap on each retrieved item's excerpt (keyword, semantic and graph axes) before it enters a pack. Applies to every surface through `build_pack_builder`. |

**The three `max_tokens` defaults (2000 / 2000 / 8000) and the two
`max_items` defaults (50 / 50) are deliberately not unified across
surfaces** — each was tuned for its own caller independently, and this PR
only made the existing values operator-tunable; it did not reconcile them.

All seven are resolved by public functions in `trellis/core/knobs.py`
(`resolve_get_context_max_tokens`, `resolve_get_context_max_items`,
`resolve_search_max_tokens`, `resolve_rest_pack_max_items`,
`resolve_rest_pack_max_tokens`, `resolve_body_items`,
`resolve_excerpt_max_chars`), which sit on the shared `resolve_int_knob`
(env, then stored setting, then default, with the value coerced and
bounds-checked through `validate_value`). The MCP server, the REST retrieve
route, `build_pack_builder` and the settings route all import them from there,
so a REST module never reaches into `trellis.mcp.server` for one
(`tests/unit/test_api_mcp_private_import_rule.py`). Each keeps the warning-event
prefix of the module it came from (`mcp_server.`, `retrieve_route.`,
`builder_factory.`).

### Failure posture: degrades, never raises

Unlike `policies.json` below, a damaged `settings.json` **does not fail a
read.** `SettingsStore` (`src/trellis/stores/settings_store.py`, built on
the shared `DegradableJsonStore`) degrades per row: rows that parsed are
served, a row that didn't parse is simply absent from the override set,
which makes that one knob fall back through the same
`env > settings > default` chain as if it had never been overridden — not a
`ConfigError`. A corrupt settings file silently reverting one tunable to its
environment value or default is no worse than that tunable never having
been overridden, so nothing here needs to fail closed the way a damaged
`policies.json` does. The degradation is still visible, not silent: a
`settings_load_degraded` **error**-level log line names the path and reason,
because a reverted override an operator can't see is still a surprise, just
not an access-control one. Every write (once a write surface ships) is
refused while degraded or stale, for the same whole-file-rewrite reason
`policies.json` refuses writes: replacing the file from a partial view would
make the damaged file *valid* and erase whatever didn't parse, for good.
Recovery: `trellis admin settings list`.

---

## Policy Commands

Stage 2 of the [governed mutation pipeline](#python-only-mutation-api) evaluates
governance policies against every command. These commands declare them.

**Default posture: Trellis ships zero policies, and a deployment with none
behaves exactly as if no gate existed.** An empty gate allows every command and
adds nothing to the audit payload. You have to write a policy for anything here
to have an effect. Wiring the gate is not itself a restriction.

### Where policies live

`<data_dir>/stores/policies.json` — written by `trellis policy add` and by
`POST /policies`, read by the mutation pipeline. All three are resolved through
one helper (`trellis.mutate.resolve_policy_path`) so the file you write is the
file that gets enforced.

A file at the pre-unification CLI path `<data_dir>/policies.json` is still
honoured, with a warning naming both paths; the canonical path wins if both
exist. Move it when you see the warning.

The file is **loaded strictly**: if it exists but is corrupt, unparseable, has
no `"policies"` key, or contains an invalid policy, mutation surfaces raise
`ConfigError` rather than degrading to zero policies. Silently falling back
would mean a damaged access-control file disables access control while the
caller believes it is governed. A deployment with *no* policy file is
unaffected — strictness only begins once you have declared something.

Policies are read per call, so an edit takes effect without a restart.

### If the file is damaged

The CRUD store (`trellis policy`, `/api/policies`) and the enforcement reader
treat a damaged file differently, on purpose:

* **Enforcement fails closed.** Every mutation surface raises `ConfigError`
  naming the file. The pipeline stops; it does not run ungoverned.
* **`trellis policy list` still works**, showing whatever parsed — that is the
  point of a separate CRUD reader — but it prints a `POLICY STORE DEGRADED`
  banner above the listing and **exits 5**, because a partial view of an
  access-control file must not be scriptable as the whole ruleset. `--format
  json` carries a `store_degradation` object with the same detail.
* **Every write is refused**, on the CLI (exit 5) and over REST (HTTP 409),
  including `remove`. A store that could not read its own file has no business
  rewriting it: the rewrite would produce a *valid* file containing only what
  parsed, which enforcement would then accept as the truth (#413).
* Recovery is yours to run, and every surface prints it:
  `mv <path> <path>.corrupt`. Nothing moves the file for you — the readers here
  include pack assembly, and a read must not mutate your filesystem. After the
  `mv` the path is absent, which is a legitimate transparent zero-policy
  deployment, so **re-declare your policies**.

### How you find out that the file is damaged

Failing closed is right; failing closed *invisibly* was the gap (#425). The
raise happens at gate-build time, **before** a `MutationExecutor` exists, so
there is no `MUTATION_REJECTED`; every surface builds its executor outside its
`WRITE_REJECTED` boundary, so there was no boundary rejection either. Both are
what `trellis analyze health` and the capture-health banner count, so the one
failure that darkens *every* write surface at once was the one they could not
see.

A gate that will not load now emits a `WRITE_REJECTED` event under the surface
label **`config:policy_file`** before the `ConfigError` propagates, and an
`error`-level `policy_gate_load_failed` log line naming the path. So:

* `trellis analyze health` reports it under `by_tool["config:policy_file"]`,
  with `boundary_kinds` showing `config_unreadable@policies.json` and the
  `ConfigError` text — including its recovery command — in the event's
  `rejections[0].msg`.
* The **capture-health banner** fires on the pack-serving surfaces once the
  threshold is crossed, so an agent is told memory capture is down rather than
  inferring greenfield from an empty pack.

The label is not an MCP tool and does not get an `mcp:` prefix, because the
failure is not a property of any one surface — it is every surface at once.
For the same reason it clears differently: no accepted write can ever carry
that `requested_by`, so the banner clears on the first accepted write from
*any* surface after the last rejection, which is exactly what a loaded gate
produces.

Note this is **latent on a deployment that has declared no policies** — there
is no file to damage. It becomes live the moment you declare your first policy.

### If another process wrote the file first

Two processes write `policies.json` on a typical deployment — `trellis
policy add` on the host and `POST /api/policies` in a container, against
the same data dir. Both stores whole-file-rewrite, so a write from a view
that predates the other's write would silently delete it.

A write is therefore refused when the file changed after the store read it:
exit **5** on the CLI, HTTP **409** with `"code": "stale_store_write"` over
REST. Unlike the damaged case this one is **transient** — re-read and redo
the operation. It is a compare-and-swap rather than a lock, so it closes
the wide window and narrows the tiny one; last-writer-wins is still the
model for two writes that genuinely race.

### `--format json` shapes

`trellis policy list` and `show` carry the house `status` key (`"ok"` /
`"degraded"`), plus `store_degradation` when degraded. `list` also reports
`policy_file` and `policy_file_present`.

**`show` returns an envelope** — `{"status", "policy"}` — not a bare
`Policy` dump. Every Trellis schema is `extra="forbid"`, so a dump with a
`store_degradation` key alongside it is a payload `Policy.model_validate`
rejects; the envelope is what lets the degradation ride along. Read the
policy from `.policy`.

`trellis policy list` also distinguishes the two ways of getting an empty
answer: an absent file (the shipped default) says nothing extra, while a file
containing `{"policies": []}` says so and notes that Stage 2 is transparent.
Enforcement deliberately does not make that distinction — every *dangerous*
route to zero policies raises, so what is left is you having declared zero.

### Scope levels — which commands a policy matches

| Level | Matches when |
|-------|--------------|
| `global` | always |
| `domain` | `command.metadata["domain"]` equals the scope value |
| `team` | `command.metadata["team"]` equals the scope value |
| `entity_type` | `command.target_type` equals the scope value |

**Deny wins.** Every matching policy is evaluated, broadest first, and the first
blocking rule stops the command. Specificity orders evaluation; it is **not** an
override mechanism — a narrow `allow` cannot carve an exception out of a broad
`deny`, because the broad policy is evaluated first and returns. This is the
explicit-deny-wins posture of an IAM policy, and it is deliberate: for access
control, the conservative resolution is the safe one. Express an exception by
narrowing the `deny` rule's `operation` pattern or its scope.

`allow` rules are therefore inert — a command matching no policy is already
allowed, so an `allow` documents intent without granting anything.

### Enforcement levels — what a matching rule does

| `rule.action` | `--enforcement enforce` | `--enforcement warn` | `--enforcement audit_only` |
|---|---|---|---|
| `allow` | pass | pass | pass |
| `deny` | **block** | warn | log only |
| `require_approval` | **block** | warn | log only |
| `warn` | warn | warn | log only |

"Warn" means the command **succeeds** and the warning is returned on
`CommandResult.warnings` and recorded as `policy_warnings` on the
`MUTATION_EXECUTED` audit event. "Log only" is silent to the caller and leaves
only a structlog record. Use `warn` to stage a policy before enforcing it.

### `trellis policy add`

```bash
trellis policy add --operation <pattern> [--action ...] [--scope ...] [--enforcement ...]
```

| Option | Required | Default | Description |
|--------|----------|---------|-------------|
| `--operation` | **Yes** | -- | Operation pattern: `entity.create`, `entity.*`, or `*` |
| `--action` | No | `deny` | `allow`, `deny`, `require_approval`, `warn` |
| `--scope` | No | `global` | `global`, `domain`, `team`, `entity_type` |
| `--scope-value` | No | `null` | Required for non-global scopes |
| `--type` | No | `mutation` | `mutation`, `access`, `retention`, `redaction` |
| `--condition` | No | `always` | Human-readable label; echoed in the rejection message |
| `--enforcement` | No | `enforce` | `enforce`, `warn`, `audit_only` |
| `--format` | No | `text` | Output format |

`--condition` is a **label, not a predicate** — it is not evaluated. It exists
so the rejection message explains itself to whoever hits it. Write it for that
reader.

**Example — freeze entity creation, warning first:**

```bash
trellis policy add --operation entity.create --action deny \
  --enforcement warn --condition "entity freeze pending schema review" --format json
```

Promote to blocking by removing that policy and re-adding it with
`--enforcement enforce`.

### `trellis policy list` / `show` / `remove`

```bash
trellis policy list [--format text|json]
trellis policy show <policy_id_or_prefix> [--format text|json]
trellis policy remove <policy_id_or_prefix> [--format text|json]
```

`show` and `remove` accept an ID prefix.

### What a blocked command looks like

A denied command returns a `CommandResult` with `status="rejected"` and a
message naming the condition, and emits a `MUTATION_REJECTED` event with
`payload.reason="policy_violation"`. The handler is never reached, so there is
no partial write.

That rejection is **loud by design**: it lands in the same channel
`trellis analyze health` counts (`executor_reasons.policy_violation`) and that
the MCP capture-health banner reads. A policy that blocks every write on a
surface will therefore trip the banner — that is correct, not a false positive.
A policy silently dropping writes is the failure mode this observability exists
to prevent, so check `trellis analyze health` after adding an enforcing policy.

---

## Retrieve Commands

### `trellis retrieve trace`

Retrieve a specific trace by ID.

```bash
trellis retrieve trace <trace_id> [--format text|json]
```

**JSON output (found):** Full trace JSON as defined in [trace-format.md](trace-format.md).

**JSON output (not found):**

```json
{"status": "not_found", "trace_id": "01JRK5N7QF8GHTM2XVZP3CWD9E"}
```

Exit code 1 when not found.

### `trellis retrieve traces`

List recent traces.

```bash
trellis retrieve traces [--domain DOMAIN] [--limit N] [--fields FIELDS] [--truncate N] [--quiet] [--format text|json|jsonl|tsv]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--domain` | `null` | Domain filter |
| `--limit` | `20` | Maximum results |
| `--fields` | all | Comma-separated field list |
| `--truncate` | `null` | Max chars per text field |
| `--quiet` | `false` | Suppress Rich formatting on the **text** branch. A no-op under `--format json` / `jsonl` / `tsv`, which never reach Rich (#403) |
| `--format` | `text` | Output format |

### `trellis retrieve search`

Full-text search across the document store.

```bash
trellis retrieve search <query> [--limit N] [--domain DOMAIN] [--include-chunks] [--format text|json]
```

| Argument/Option | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `query` | **Yes** | -- | Search query string |
| `--limit` | No | `20` | Maximum results |
| `--domain` | No | `null` | Domain scope filter |
| `--include-chunks` | No | `false` | Include `<parent>#chunk-N` fragment rows. Excluded by default (#396): they are slices of documents the same search already ranks. Pushed into the store, so the row cap refills with whole documents rather than the list simply getting shorter |
| `--format` | No | `text` | Output format |

> **`--format json` is safe on its own; `--quiet` is no longer needed for it.**
> It used to be. The payload printed through Rich, which rewrites `:name:` emoji
> shortcodes inside string values — `corpus:notes:<sha>` came back naming a
> document that exists in no store — and line-wraps at the console width, folding
> literal newlines into JSON strings so a wide payload did not parse at all.
> Whether `--format json` parsed depended on the terminal it ran in
> ([#403](https://github.com/ronsse/trellis-ai/issues/403)). Every machine-output
> path now writes straight to stdout, and `tests/unit/test_machine_output_rule.py`
> fails the build if a serialized payload is handed back to Rich. `--quiet` still
> does what it says for the **text** branch.

> **The text branch is safe now too** ([#492](https://github.com/ronsse/trellis-ai/issues/492)).
> It was not: `dataset:snowflake://db/schema/table` printed as `dataset❄//…`
> and a `[document]` in the same line was read as a style tag and **deleted**.
> A mangled id is not cosmetic — it is not the id, so copying it into
> `trellis retrieve get` or `get_items` fails for a reason nothing on screen
> shows. Every CLI console is now built by `trellis_cli.output.build_console`
> with `emoji=False`, and every identifier or path reaching a Rich renderer is
> wrapped in `rich.markup.escape`. `tests/unit/test_rich_id_markup_rule.py`
> derives both halves from the AST and fails the build on a new bare
> `Console()` or a new unescaped id. An error line that prints the exception
> it caught escapes that text the same way, because pydantic's
> `[type=missing, …]` and an install hint's `".[cloud]"` were deleted and a
> quoted `[/x]` raised `MarkupError`;
> `tests/unit/test_rich_exception_markup_rule.py` fails the build on a new one.
>
> Note **where the two corruptions sat in that one line**, because the fixes
> differ: the emoji was in the id and the eaten `[document]` was in the
> *preview* — document content, which is where a markdown link or a `[TODO]`
> actually lives. Escaping the id does nothing for the body text, so this
> command's result line passes `markup=False` outright, as `retrieve pack`'s
> item line already did. The AST rule polices handles; a line whose whole
> content is untrusted wants the flag.

**Example:**

```bash
trellis retrieve search "connection pool configuration" --limit 5 --format json
```

**JSON output:**

```json
{
  "status": "ok",
  "query": "connection pool configuration",
  "count": 3,
  "results": [
    {"doc_id": "01JRK5N7QF", "content": "...", "snippet": "...", "metadata": {}}
  ]
}
```

### `trellis retrieve entity`

Retrieve a specific entity by ID.

```bash
trellis retrieve entity <entity_id> [--format text|json]
```

**JSON output (found):**

```json
{
  "node_id": "01JRK5N7QF",
  "node_type": "SoftwareApplication",
  "properties": {"name": "auth-service", "domain": "accounts-portal"}
}
```

**JSON output (not found):**

```json
{"status": "not_found", "entity_id": "01JRK5N7QF"}
```

### `trellis retrieve precedents`

List precedents, optionally filtered by domain. Excludes any precedent
whose graph node is stamped `Lifecycle.state="demoted"` or `"archived"`.
The filter applies before `--limit`, not after: a page is never shorter
than `--limit` while that many servable (non-demoted, non-archived)
precedents exist, even when demoted/archived rows sit inside the
underlying scan window.

Below `restricted` (a key with a lower clearance, over REST or MCP; the trusted
local CLI reads at `restricted`, so nothing here changes it) the listing
withholds a precedent whose own document row the caller may not read, and one
whose source (`payload.source_item_id`, else the node's
`properties.source_item_id`) it may not read. A row that holds nothing of its
source is exempt from the second rule and served: the node reads
`source_excerpt_status` `source_labelled`, the node's `description` equals the
event's (a node vouches only for the event whose text it holds, so an older
event of a precedent promoted again is judged on its own), and the source id is
in neither the served title nor description. Withholding drops the row, never
rewrites its text, and happens before `--limit`, so a page stays full while
readable precedents remain. A document store that cannot answer, or no document
store at all, withholds every row that needs a verdict. MCP `get_lessons` applies
the same rule with the caller's clearance.

A third rule withholds a promotion with nothing left to judge it by (#1080). The
event log is immutable, so an event outlives its node (a redaction purges it, and
a failed re-create leaves none), its document row and a source id its payload may
never have carried. A learning promotion (`precedent://learning/`) whose document
row the store answered with none, whose event and node name no source, and whose
node is gone has no label to read, and an id with no row reads as readable, so it
was served at `internal` for want of anything to say no. It is now withheld below
`restricted` under the unreadable reason, as a lookup that fails is. A row that
still has a node, a named source or its own document row is judged as before; a
trace precedent (no row, no source, by construction) is served; a `restricted`
caller reads nothing and is served the row. The rule runs on the listings only
(`list_precedents`, so `GET /precedents` and MCP `get_lessons`, and `GET
/precedents/domains`): a by-id read, a search hit or a pack item holds a node or a
row to judge, and no pack changes.

The same judgement, one predicate
(`trellis.retrieve.precedents.PrecedentClearance`), runs where a promoted
precedent is served by id or by query, because the precedent's own row and node
hold the excerpt and carry no label (#1080):

| Route | A precedent the caller may not read |
|-------|-------------------------------------|
| `GET /entities/{id}` | 404 for the entity; absent from `subgraph.nodes`, with the edges that touch it, and so is a node it alone joined to the entity within `depth` (#1264) |
| `GET /documents/{id}` | 404, as a missing document |
| `GET /search` | left out of `results` |
| `GET /documents` (list, and the `q` search) | left out of `documents`, and not counted in `count` or `total` |
| `GET /graph/search` (the entity listing) | left out of `results` and not counted in `total`; not counted in `GET /graph/search/facets` either |
| `GET /graph/history` (a node's versions) | 404, as a missing entity; every version is judged, and one barred version bars the history |
| MCP `get_items` | reported `not found`, as a missing id |
| MCP `get_graph` | `entity not found` for the root; a withheld neighbour is left out with the edges that touch it, and so is a node it alone joined to the root within `depth` (#1264) |
| MCP `find_entity` | left out of the list and not counted, by the same predicate as `GET /graph/search` |
| MCP `get_file_context` | left out of the path's documents and entities |
| MCP `search` | left out; counted on the pack's `Withheld` line |
| `POST /packs`, `POST /packs/sectioned` | withheld at the collect seam, so every strategy is covered, and recorded in `rejected_items` and the pack's withheld line under reason `sensitivity`; a builder wired with no document store withholds it as `sensitivity_unreadable` |
| `GET /precedents/domains` | not counted; nor is a promotion with nothing left to judge it by (third rule above) |

A lookup that fails (the source's document row or the precedent's graph node
cannot be read) withholds too, failing closed. A pack counts it under its own
reason, `sensitivity_unreadable`, apart from `sensitivity` (a label that said
no); the other routes log `precedent_source_lookup_failed`. Nothing is
rewritten. A store where no document carries a label serves every route above as
it did before the judgement. The reads it adds are bounded: per distinct
promoted precedent a request meets, at most one graph-node read and two document
reads (the precedent's own row and its source), each id judged once per request;
a request that meets no precedent adds none, and a `restricted` caller adds none.
The exception is `GET /graph/search` and `GET /graph/search/facets`. For any
caller below `restricted` they walk every node matching `q` (and `node_type`),
500 at a time in the requested sort order, and serve and count only the rows the
caller may read: a withheld precedent and a node labelled above the caller
(#1264) are left out of the page, `total` and the per-type counts alike. A
node's label is read from the row in hand; only a node under
`precedent://learning/` costs the reads above. Nothing reports what was left
out. `offset` counts readable matches too, so a withheld match shortens no page
and cannot be located by paging, and stepping `offset` by `limit` until
`offset` reaches `total` serves every readable match once while the graph does
not change (a write between requests can repeat or skip a row, as on any offset
paging). The cost is one walk
of every match of `q` per request (`ceil(matches/500)` store calls), whatever
`limit` is; a `restricted` caller and auth off read the stored page with one
call. A node under `precedent://learning/` stored as another type is judged the
same way and, when withheld, is now left out of the counts as well as the page;
`entity.create` and
`entity.update` no longer produce one, but one stored earlier is still there. Not covered: a
precedent's chunks (judged on their own row only, as on `GET /search`).

A withheld precedent's id named in another node (`document_ids`, `evidence_ref`,
`lifecycle.superseded_by`) is concealed on the graph reads by the same judgement
(see "A graph node names a document id" below). That adds no read for a precedent
the request already judged, and for one it did not, one graph-node read and one
document read (the source's; the precedent's own row is replaced by the judgement,
not added to it) per distinct precedent named, however many nodes name it.

```bash
trellis retrieve precedents [--domain DOMAIN] [--limit N] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--domain` | `null` | Filter by domain |
| `--limit` | `20` | Maximum results |
| `--format` | `text` | Output format |

**JSON output:**

```json
{
  "status": "ok",
  "count": 2,
  "items": [
    {
      "event_id": "01JRKBC1QF",
      "entity_id": "01JRKBC2QF",
      "payload": {"title": "Database pool configuration pattern", "domain": "orders-api"}
    }
  ]
}
```

### `trellis retrieve file-context`

Show what memory already holds about specific files — the shell-callable surface behind read-time file context (#307). Matches stored `metadata.source_path` values (exact, or a `/`-boundary suffix match in either direction where the suffix spans at least one directory, so an absolute path finds the relpath corpus ingest stored) and adds the graph entities doc-linked to those documents.

A **single-segment** stored value matches by equality only. `README.md` / `TODO.md` sit at the root of the vault and of every repo, so treating a bare basename as a suffix would answer a read of one project's file with another's notes.

**Two keys are matched, and each entry says which one hit** (#549). `source_path` is a self-description — *this is that file*. A trace summary's is `trace/<id>`, a namespace rather than a repo path, so no path rule could ever reach the records of work done *on* a file; `metadata.files_touched` — the repo paths a trace's tool calls demonstrably modified — is therefore matched too, by the same rule per member. Every document entry carries `matched_via` (`"source_path"` | `"files_touched"`), unconditionally and on both branches, and `source_path` wins when a document satisfies both. The text renderer annotates a `files_touched` hit as *record of changing this file*; parse the key, not the sentence.

Only the attested key is read. `files_touched` is the evidence-only half of #308's deterministic override, so a model's *claim* about what it edited lives under `files_touched_unverified` and is deliberately never matched — a file join is where an unattested claim would do the most damage.

```bash
trellis retrieve file-context <path> [<path>...] [--include-unconfirmed] [--format text|json|jsonl] [--quiet]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--include-unconfirmed` | `false` | Also surface unconfirmed extraction mints (#301) |
| `--format` | `text` | `text`, `json`, or `jsonl` (one object per path). `tsv` is refused with exit 2 — a path entry carries nested document and entity lists, and flattening them into cells would emit Python reprs |
| `--quiet` / `-q` | `false` | Write raw lines instead of Rich output. Use this from a hook: Rich hard-wraps at 80 columns when stdout is a pipe, splitting long absolute paths across two lines |

Batch the paths into one call — the lookup scans the document store once per call, regardless of how many paths it is given.

**JSON output:**

```json
{
  "status": "ok",
  "count": 1,
  "paths": [
    {
      "path": "src/trellis/retrieve/pack_builder.py",
      "documents": [
        {
          "doc_id": "corpus:vault:9f2c",
          "source_path": "src/trellis/retrieve/pack_builder.py",
          "source_system": "vault",
          "title": "Pack builder notes",
          "excerpt": "Gotcha: the two-stage budget truncates before scoring.",
          "created_at": "2026-08-01T09:12:00+00:00",
          "updated_at": "2026-08-14T10:00:00+00:00",
          "matched_via": "source_path"
        }
      ],
      "entities": [
        {
          "entity_id": "01JRK5N7QF",
          "name": "PackBuilder",
          "entity_type": "concept",
          "node_role": "semantic",
          "description": "Assembles token-budgeted packs",
          "document_ids": ["corpus:vault:9f2c"],
          "created_at": "2026-08-02T00:00:00+00:00",
          "updated_at": "2026-08-03T00:00:00+00:00"
        }
      ],
      "newest_item_at": "2026-08-14T10:00:00+00:00"
    }
  ],
  "graph_scan_truncated": false
}
```

`newest_item_at` is the newest stamp across a path's documents and entities, or `null` when nothing matched. It is what a client staleness gate compares against the file's mtime: an mtime newer than `newest_item_at` means the stored context describes an older version of the file.

`graph_scan_truncated` is `true` when the graph carries more doc-linked nodes than the scan cap, i.e. the entity lists may be short. It exists so "no entities" and "couldn't look" don't read the same. The scan is narrowed store-side to doc-linked nodes (`FilterClause("document_ids", "exists")`), so unlinked nodes — the bulk of a mature graph — never consume the cap.

### `trellis retrieve pack`

Assemble a retrieval pack for a given intent — the same `PackBuilder` that MCP `get_context` and `POST /api/v1/packs` run, so this is an operator-facing preview of what an agent is actually served.

That was not true until [#410](https://github.com/ronsse/trellis-ai/issues/410). The command called `DocumentStore.search` directly: one keyword axis, no graph or semantic axis, no RRF fusion, no recency/importance decay, no advisories, no token budget, and no `PACK_ASSEMBLED` event — therefore no `pack_id`, so its output could never be graded and never reached the learning loop. It returned a materially different result set from every surface an agent uses, under the same name.

```bash
trellis retrieve pack --intent <text> [--domain DOMAIN] [--agent AGENT_ID] [--max-items N] [--max-tokens N] [--format text|json]
```

| Option | Required | Default | Description |
|--------|----------|---------|-------------|
| `--intent` | **Yes** | -- | Intent for context assembly |
| `--domain` | No | `null` | Domain scope. Default-pass: a memory carrying no domain is never hard-excluded |
| `--agent` | No | `null` | Agent ID recorded on the pack and its `PACK_ASSEMBLED` event |
| `--max-items` | No | `50` | Item ceiling (first budget stage) |
| `--max-tokens` | No | `8000` | Token ceiling (second budget stage) |
| `--format` | No | `text` | Output format |

**`--include-chunks` was removed by #410, not inverted.** #396 classified this command as a whole-row surface *because* it bypassed `PackBuilder`; on a pack surface the `<parent>#chunk-N` row is the retrievable unit and its excerpt is what the token budget prices, so suppressing chunks here would make the preview diverge from the agent-facing path in the opposite direction. `retrieve search` keeps the flag and its default.

**What `--quiet` actually prints, measured ([#494](https://github.com/ronsse/trellis-ai/issues/494)).** One `item_id` per line for every item in the pack — and since #410 that population is the *pack's*, not the document store's. Before #410 this command called `DocumentStore.search(..., include_chunks=False)` and `--quiet` printed whole-document ids only. The shape did not change and the contents did. Replayed over the 85 distinct intents this deployment has assembled packs for, with the shipped `build_pack_builder` wiring and the command's own defaults (4,250 lines, every pack saturating `--max-items 50`, all three axes running on all 85):

| Property | Measured |
|---|---|
| `item_type` | `vector` 42.7%, `document` 37.9%, `entity` 19.5% |
| `<parent>#chunk-N` fragments | **18.5%** of lines, in **75 of 85 packs** (median 20% of a pack, max 46%) |
| Resolves in the document store | 80.5% |
| Resolves in the knowledge graph | 19.5% |
| Resolves nowhere | 1 line of 4,250 |

**The stream is two id namespaces interleaved, and no prefix rule separates them.** `item_type` is not a namespace label — `vector` is the semantic axis's name for its own rows, and all 1,813 of them resolve in the *document* store. What actually splits is document-vs-graph, and the two prefix vocabularies overlap: document ids ran `capture:` 522, `conversation:` 424, bare 113, `corpus:` 14, `kb:` 1, while graph ids ran bare 7 and `trace:` 7. A bare id can be either. The consumers disagree about whether that matters: MCP `get_items` is type-agnostic and resolves ids against the document store, the graph and the trace store in one call, while REST is type-split (`GET /api/v1/documents/{doc_id:path}` vs `GET /api/v1/entities/{entity_id:path}`) and needs the caller to know which. **No CLI command consumes a document id at all** — an AST sweep of every `typer` command parameter in `src/trellis_cli/` finds `trace_id`, `entity_id`/`source_id`/`target_id` (entity or node, never a document), archived `item_id` from the `RETENTION_PRUNED` payload, plus `key_id` / `policy_id` / `proposal_id` / `candidate_id` / `component_id`, and nothing that takes a `doc_id`. The only command that can consume a `--quiet` line is `trellis retrieve entity`, which takes exactly the 19.5% entity minority.

**A chunk id is not URL-safe, and the failure is silent.** `#` appears in 18.5% of lines and is a URL fragment delimiter, so an unencoded id pasted into `GET /api/v1/documents/…` is truncated at the `#` by the *client* before the request leaves. Verified against this deployment: the raw form returned **HTTP 200 with the parent document** — a different document, reported as success — and only `%23` returned the chunk. Percent-encode the id, or use MCP `get_items`, which takes ids as JSON values and never routes them through a URL. `:` appears in 78.9% of lines and is safe in a path segment; `/` and whitespace appear in none.

**`--quiet` means a different population on `retrieve search`.** Same flag, same one-id-per-line shape, and `search` excludes `<parent>#chunk-N` rows by pushing the exclusion into the store — so its line count refills with whole documents rather than shrinking. Pipelines that consume both surfaces cannot assume one id vocabulary.

**The semantic axis is reported, not assumed.** `build_strategies` adds it only when an embedder resolves, and drops it with an `info` log line the CLI's `WARNING` default never prints — except when resolving the embedder itself raises (Q5-A, #838), which logs `semantic_search_embedder_resolve_failed` at `WARNING`, once per distinct cause per process, so it prints at the default level. The `axes` block says which of five things happened:

| `axes.semantic` | Meaning |
|---|---|
| `ran` | The axis exists and ran |
| `not_configured` | No `embeddings:` provider and no `TRELLIS_EMBEDDING_FN` — this pack is keyword + graph only |
| `misconfigured` | An embedder resolved but the vector backend failed to initialise |
| `embedder_failed` | `registry.embedding_fn` raised instead of resolving — keyword and graph still run; `axes.embedder_error_type` names the exception type and, for a `ConfigError`, `axes.embedder_setting` names the setting, never the message |
| `failed` | The axis exists and raised during *this* build; see `PACK_ASSEMBLED.strategy_failures` |

Text output prints a sentence for every state but `ran`.

**The graph axis's unseeded window is off by default** (#961). When nothing seeds the graph axis, neither an entity the intent names nor a section's `entity_ids`, it used to serve the newest ~80 nodes whatever the intent was (`metadata["graph_selection"] == "recency_window"`). It now serves nothing unless `TRELLIS_GRAPH_RECENCY_FALLBACK` is truthy (`1`/`true`/`yes`/`on`) or the `graph_recency_fallback` setting is `true`; env > settings > default off, and an unrecognised env value warns and reads as off, whatever the setting says. Seeded and caller-seeded searches are unchanged. The reason is in the pack's `axes` block, on every surface that returns one (`POST /api/v1/packs`, `/packs/sectioned`, `trellis retrieve pack --format json`). MCP returns markdown only, so it has no `axes` block and renders no line for this state; an MCP caller sees a withheld graph axis only as the absence of graph items:

| `axes.graph` | Meaning |
|---|---|
| `ran` | The axis ran (it may still have found nothing) |
| `unseeded_fallback_off` | The axis ran and served nothing because no seed resolved and the recency window is off. It is also in `axes.ran`: it did not fail |
| `failed` | The axis raised during this build |
| `absent` | The builder has no graph strategy at all (#985), so a pack with no graph items cannot be read as an empty graph. It is in neither `axes.ran` nor `axes.failed`. No shipped surface builds one, since every surface goes through `builder_factory`, which always includes the graph strategy |

There is no markdown note for `unseeded_fallback_off`: it follows from what the intent named, not from a deployment fault, and a line on every such pack would be one that always prints. A held-out pack carries the same value, so it stays indistinguishable from a served one. Historical `PACK_ASSEMBLED` events keep their `graph_selection` stamps, so `trellis analyze replay --graph-selection recency_window` and `analyze value`'s `by_graph_selection` still read them. The event records the state too, as `graph_axis_state` (same value, same `trellis.retrieve.strategies.resolve_graph_axis_state`), on flat, sectioned and held-out rows; an event from before that key shipped has none, and a withheld pack in one shows only by the absence of graph items.

**Which namespaces the extractor probes** is `TRELLIS_GRAPH_SEED_NAMESPACES` (setting `graph_seed_namespaces`, env > settings > default), a comma-separated subset of `domain,team,artifact,agent,tool`. Unset, the extractor is built exactly as before and probes all five. Names are stripped, lower-cased, de-duplicated and put back in that order, so `tool,domain` and `Domain, TOOL` are one value, and the full list in any spelling is the default. An unknown name, an empty list (`,`) or a non-string stored value is refused where it is written: `trellis admin settings set` and `PUT /api/v1/settings/graph_seed_namespaces` reject it. Where it is read, at pack build, it does not fail retrieval. The pack is built with the default list, the process logs `graph_seed_namespaces_invalid_fallback_default` at warning once per distinct value (naming the setting, never the value), and every pack built that way carries `axes.graph_seed_namespaces_state` and `PACK_ASSEMBLED.graph_seed_namespaces_state` = `invalid_fallback_default`. `trellis retrieve pack` prints one line above the items when its pack carries the marker, and `trellis analyze value` counts the window's packs that did in `graph_seed_namespaces_fallback_packs` (held-out packs excepted), printing one line when it is not zero. `GET /api/v1/settings` reports the default as effective with the parse error `unusable value; packs are built with the default roster`. This is a retrieval-tuning knob, not access enforcement, and the default list is the behaviour that shipped before it, so availability wins over strictness here. With `TRELLIS_GRAPH_SEEDING` off the list is not read at all. Name aliases are not a namespace: the alias probe runs for every intent word whatever the list says, and an alias binding still seeds, because an alias is a governed binding to one entity rather than a guess at an id shape; turning seeding off is `TRELLIS_GRAPH_SEEDING`'s job, which still wins over this list. A non-default list is stated on the pack as `axes.graph_seed_namespaces` and on the event as `graph_seed_namespaces`. A default build writes neither key on the event; the REST `axes` object carries both keys as `null`. A public-only caller gets neither key. Narrowing the list changes which graph candidates exist, which `trellis analyze replay` cannot price, and nothing randomises seeding, so measure a roster change before and after in `trellis analyze value`'s `by_graph_seed_namespace` block.

Each item the graph axis serves from a seed carries `metadata["graph_seed_namespace"]`, beside `graph_selection`: the namespace that reached it (`domain`, `tool`, ...) or the path, `alias`, `caller` (a sectioned pack's `entity_ids`), `seed_ids` (an explicit `filters["seed_ids"]`), `bare_id` (the empty-string namespace member) or `unattributed` (an extractor that names no path, or no returned edge joins the item to a seed). It holds a path name only, never an id, word or entity name, and a stored node property cannot set it. When two seeds reach an item, the nearest one over the returned edges, read undirected, wins; a tie goes to the seed that comes first, caller-named seeds before derived ones and derived ones in the order the intent names them. A recency-window item carries no key.

**Example:**

```bash
trellis retrieve pack --intent "deploy checklist for staging" --domain storefront-web --max-items 10 --format json
```

`--domain` names a project or system, and an item tagged with another domain is dropped from the pack (one with no domain is kept); leave it off to search across projects.

**JSON output** (same shape as `POST /api/v1/packs`, plus `intent_family` and `budget`):

```json
{
  "status": "ok",
  "pack_id": "01M1JRS7FABTXV96WKFT76GR0R",
  "intent": "deploy checklist for staging",
  "domain": "storefront-web",
  "agent_id": null,
  "intent_family": "general_context",
  "count": 5,
  "items": [
    {
      "item_id": "01JRK5N7QF",
      "item_type": "document",
      "excerpt": "# Deployment Guide ...",
      "relevance_score": 0.0164,
      "rank": 1,
      "strategy_source": "keyword",
      "estimated_tokens": 100,
      "score_breakdown": {"rrf_keyword": 0.0164, "rrf_total": 0.0164},
      "metadata": {"recency_clock": "row"}
    }
  ],
  "advisories": [],
  "retrieval_report": {"strategies_used": ["keyword", "graph"], "candidates_found": 55, "items_selected": 5, "rejected_items": [], "budget_trace": []},
  "budget": {"max_items": 10, "max_tokens": 8000},
  "withholding": {"total": 5, "by_reason": {"max_items": 5}, "withheld_item_ids": ["01JRKA…"], "non_absence_reasons": [], "section_filtered": 0, "served_count": 5, "class_prior_detail": []},
  "axes": {"available": ["keyword", "graph"], "ran": ["keyword", "graph"], "failed": [], "semantic": "not_configured", "graph": "ran", "embedder_error_type": null, "embedder_setting": null}
}
```

`withholding` is the builder's stamped summary verbatim, so it carries `withheld_item_ids` as well as the counts — #404's counts-and-reasons-only rule scopes the *rendered note* an agent reads, not this payload, whose reader already holds the stores. `retrieval_report` is abbreviated above; it also carries `queries_run`, `duration_ms` and `schema_version`, and its `rejected_items` / `budget_trace` are populated on any pack that hit a budget. `class_prior_detail` breaks the `class_prior` row in `by_reason` (when present) down by document form and retrieval axis — `[{"form": "conversation", "axis": "keyword", "count": 2}]` — and is always present (empty list when the gate withheld nothing, or on a pack it never ran against); the rendered note (`format_withholding_note`) uses it to name the form and axis instead of printing the bare reason code.

**`POST /api/v1/packs/sectioned` carries the same `axes` block** (#783). `SectionedPackResponse.axes` is the identical `{available, ran, failed, semantic, graph, embedder_error_type, embedder_setting}` shape, read off the first section's `strategies_used` — `build_sectioned` runs every strategy once and gives every section that one list, so the first stands for all. `sections=[]` is refused before any build with `422` and `detail: "sections must not be empty"`, the reason MCP's `get_context` / `get_sectioned_context` give for the same input, so every `200` has a section to read `axes` off.

**MCP renders a markdown line, not a JSON block.** `get_context`, `search`, and — since #789 — `get_context(sections=...)`, `get_objective_context`, `get_task_context` and `get_sectioned_context` all add one line naming any axis in `axes.failed`, to both a populated and an empty reply:

```
**Retrieval axis failed:** <names>.
```

Axis names only, never the exception text — that stays in `PACK_ASSEMBLED.strategy_failures`. A reply with no failed axis has no such line.

A `misconfigured` semantic axis (an embedder resolved but the vector backend never initialised) never lands in `axes.failed` — it's absent from `axes.available` entirely, so the line above says nothing about it. The same tools add a second, independent line for that state:

```
**Semantic retrieval misconfigured:** the vector store did not initialise, so this pack has no semantic results.
```

Same facts as the CLI's `misconfigured` sentence (`SEMANTIC_AXIS_NOTES`), never the exception text. A failed axis and a misconfigured semantic axis are independent states a single build can hit together, so both lines render when both apply; a reply with neither has no such line.

An `embedder_failed` semantic axis (Q5-A, #838 — `registry.embedding_fn` itself raised, before any strategy was built) adds a third, independent line:

```
**Semantic retrieval unavailable:** the embedder failed to resolve (<error_type>[: <setting>]), so this pack has no semantic results. Fix the setting, then run `trellis admin reindex-vectors`.
```

`<error_type>` and, for a `ConfigError`, `<setting>` name the cause, never the exception message. All three lines are independent and render together when more than one applies.

**The Python SDK renders the same three lines from the response's `axes` block.** `TrellisClient.get_objective_context` / `get_task_context`, sync and async, pass it to `trellis_wire.axes.axis_note_from_payload`, which renders MCP's wording through the same three formatters (`format_failed_axes_note`, `format_misconfigured_semantic_note`, `format_embedder_failed_note` — defined in `trellis_wire.axes`, the first two re-exported from `trellis.retrieve.builder_factory`). A response without `axes`, or with `axes: null`, renders no line.

> **This is a CLI contract change.** Before #410 the payload was
> `{"status", "intent", "domain", "agent_id", "count", "include_chunks", "items"}`
> with `items` a flat list of **doc-id strings**. `items` is now a list of
> **pack-item objects**; scripts reading ids want `[i["item_id"] for i in items]`,
> or `--quiet` without `--format json`, which still prints one id per line.
> **`--quiet`'s shape survived that change and its population did not** — the
> ids are now the pack's items, so chunk fragments and entity ids appear where
> only whole-document ids used to. See *What `--quiet` actually prints* above
> before treating an existing pipeline as unaffected.

> **`--format json` is safe on its own** — the Rich mangling described under
> `retrieve search` above is fixed ([#403](https://github.com/ronsse/trellis-ai/issues/403)),
> so `--quiet` is no longer required to parse the output. The text renderer is
> safe too: this command's item line disables Rich markup and emoji outright,
> and since [#492](https://github.com/ronsse/trellis-ai/issues/492) the same
> guarantee holds for every id-bearing line in the CLI — an `item_id` like
> `dataset:snowflake://…` is printed, not emojified.

#### `PACK_ASSEMBLED` event payload

Every `PackBuilder` build with an `event_log` configured emits one `PACK_ASSEMBLED` event with `entity_id` = `pack_id`. It is the read side of three loops — `trellis analyze pack-telemetry` reads the rejection/budget/strategy keys, the learning join in `learning/pack_observations.py` joins it to `FEEDBACK_RECORDED` on `pack_id`, and `trellis analyze health` reads `strategy_failures[]` for its failed-strategy count, per-strategy breakdown and latest-occurrence timestamp. It also groups the window's served packs (the holdout dropped, so the groups sum to `serve.packs`) by the `(version, commit)` in each row's `metadata["write_provenance"]` into `serve.serving_builds`, and warns `mixed builds` when two builds served concurrently: the newest build (the group whose first pack is latest, not the one that served the last pack) began at some instant, and another group assembled a pack at or after it, so an old build kept serving once a newer one had started. A clean redeploy, where the old build's last pack precedes the new build's first, does not warn however many days of both the window holds. `serve.serving_builds.packs_from_other_builds` counts only those concurrent packs. A row with no stamp or a null commit is its own labelled group, never dropped, and follows the same rule.

**Two payload shapes, told apart by `entity_type`.** `build()` emits `"pack"`; `build_sectioned()` — behind `get_objective_context` / `get_task_context` / `get_sectioned_context` — emits `"sectioned_pack"` with a *different* key set (below). Branch on `entity_type`, or read with `.get()`. `_emit_telemetry` / `_emit_sectioned_telemetry` in `retrieve/pack_builder.py` are the exhaustive key lists; the table covers the flat payload's non-obvious semantics.

| Key | Notes |
|-----|-------|
| `run_id` | **Request-scoped attribution.** The unit of work the pack was served to — narrower than `session_id`. The learning join prefers the feedback payload's `run_id` and falls back to this one; when both are absent the observation buckets under `unknown-run`. |
| `project` | The MCP server's project, by the rule in [trace-format.md § Project stamp](trace-format.md#project-stamp); a stdio server resolves it once per process. Always present; `null` when unknown and on the REST and CLI surfaces. Filter with `get_events(payload_filters={"project": ...})`. |
| `intent_family` | Canonical intent bucket, read by the metrics `group_by=intent_family` axis. Never null on a `PackBuilder`-assembled pack: when the caller supplies none it is derived via `normalize_intent_family(intent=...)`, which falls back to `general_context` rather than an empty value. |
| `injected_item_ids` | The served set — and the **fallback** source for the `reference_rate` metric, not the first one: `compute_timeseries` reads the feedback payload's `items_served` and only uses this when that is empty. `PackFeedback.from_agent_signal` deliberately leaves `items_served` empty (cited ids are what the agent *referenced*, not what the pack contained), so agent-graded packs do land here. |
| `injected_item_hashes` | `{item_id: hash}` of each item's **excerpt**, so a later build in the same session can re-serve an item whose content changed rather than suppressing it as already-seen (#258). Additive — older events without the key fall back to id-only suppression. For an item served as a graduated-disclosure pointer the hash is of the excerpt the pointer replaced, not of the pointer text (#1426), and the reader takes the served form from the same row's `disclosure.pointer_item_ids`. Session dedup then suppresses an unchanged item the session saw with a body; one it saw only as a pointer may return once, with a body, and is withheld as `session_dedup_pointer_repeat` if disclosure would make it a pointer again (the freed slot is not refilled). A row written before #1426 hashed the pointer text, never matches, and re-serves the item once, as it did then. `refresh=True` bypasses all of this. |
| `injected_items[]` | Per-item detail — `item_id`, `item_type`, `rank`, `selection_reason`, `score_breakdown`, `document_form` (`trellis.schemas.document_metadata.document_form_of`, omitted when absent), `estimated_tokens`, `strategy_source`, `injected_advisory_ids`, plus the **attribution fields** below. This is the per-item row the learning join reads, and `trellis.retrieve.pack_replay.replay_class_prior` reads `document_form` off it to grade the class-prior gate counterfactually over already-served items — it does not re-run the budget walk, since `budget_trace[]` carries no form for non-served candidates. Under `TRELLIS_CLASS_PRIOR_SCOPE=parents_and_chunks` a chunk's row carries no form (nor does any historical row), so replay resolves it through the document store as it is *now*: for a chunk id on a configured axis (any `item_type`, `vector` included), the stored row's `parent_doc_id` (else the id's prefix, as serving reads it), then that parent's `document_form`, memoized (one `get` per distinct id and parent); a non-chunk id is never looked up; the report adds `matched_via_parent`, `parent_lookups`, `parent_form_resolved` and `parent_form_unresolved`, and an unresolvable row counts as not matched. Price it with `TRELLIS_CLASS_PRIOR_MODE=withhold TRELLIS_CLASS_PRIOR_SCOPE=parents_and_chunks trellis analyze replay --class-prior --format json` (add `TRELLIS_CLASS_PRIOR_AXES=keyword,semantic,graph` for every axis). The gate is axis-scoped, so a matched row for which the off pack has a dedup row for a copy of the same id on an axis outside `config.axes` (see `rejected_items[]` below) is counted under `still_served_by_other_axis`, not as removed: withhold would let that other copy win the pack instead. |
| `rejected_items[]` | `{item_id, item_type, relevance_score, reason, strategy_source, estimated_tokens}`. `estimated_tokens` is the budget walk's charge for the item and is set only on the two budget cuts, `max_items` and `token_budget`, and on `session_dedup_pointer_repeat`, which the walk charged before withholding; it is `null` on every other reason and absent from an event written before the field existed (read both as unpriced, never zero). A `max_items` row never reaches the walk, so `budget_trace[]` lists it nowhere and this is the only record of its cost; it is priced as the walk would have charged it (the excerpt, or the index line in `index_mode`), not as a graduated-disclosure pointer, since disclosure runs after the cut. A sectioned pack emits no `rejected_items[]` payload. Known `reason` values: `dedup`, `archived`, `noise`, `structural_filter`, `meta_activity_filter`, `max_items`, `token_budget`, `session_dedup`, `session_dedup_pointer_repeat`, `semantic_dedup`, `content_floor`, `superseded`, `class_prior` — `session_dedup_pointer_repeat` is the second pointer for an unchanged item the session has seen only as one (#1426), recorded after disclosure; the walk had already charged it, so its `budget_trace[]` step stays, marked `withheld`; `archived` and `noise` are the collect-seam gates #404 started recording; `superseded` is the pairwise gate below; `class_prior` is `class_prior_mode="withhold"` dropping an imported-conversation-document candidate, a class-level prior rather than a per-item judgment (`trellis.retrieve.class_prior`), off by default. Withholds conversation parent documents; their chunks are untouched unless `TRELLIS_CLASS_PRIOR_SCOPE=parents_and_chunks` (env-only, default `parents`; an unrecognised value degrades to `parents` with a `class_prior_scope_env_unrecognised` warning), which also withholds a chunk whose *parent* carries a configured form. Only a chunk id (`<parent>#chunk-N`) resolves through a parent, by the same `ParentVerdictCache.resolve` call the archived and noise gates make (the item's `parent_doc_id`, else the id's own prefix for a vector snapshot that predates that key), so it adds no document-store read and a plain item that merely names a parent is not withheld; an unresolvable parent serves the item. The rejection reason and the `withholding` summary are the same, and the summary does not tell a chunk from a parent. On a sectioned pack this gate's rejections have no single section to be blamed on, so they are not copied into any `PackSection.retrieval_report` — they land in `SectionedPack.metadata["withholding"]` instead, same as the other pool-level gates. Rows are per **(strategy, item)**, so one id retrieved by two axes and gated on both appears twice; the `withholding` summary counts distinct ids and is the per-item number. |
| `class_prior` | `{mode, forms, axes}`, plus `scope` only when it is not the default `parents` (absent reads as `parents`, which covers every row written before #986) (`trellis.retrieve.class_prior.class_prior_telemetry`) — the gate's own *configuration*, not its outcome; the outcome is the `class_prior` rows above and in `withholding`. `forms`/`axes` are sorted lists (JSON has no frozenset). Emitted on every flat and sectioned build, including `mode: "off"`, so a reader can tell whether the gate was on for this pack without re-deriving it from env/settings state that may have since changed. |
| `authority_rank` | `{mode, weights, boosted_count}`, present **only** when `authority_rank_mode` is `on` (`trellis.retrieve.authority_rank`); an off build, the default, writes no such key and no item carries `score_breakdown["authority_boost"]`, so its event is byte-identical to one written before the knob existed. When on, each boosted item's `score_breakdown["authority_boost"]` is its multiplier, `1 +` the largest weight among the signals it carries. Two signals carry a default weight of `0.15`: `precedent_form` (`document_form` `precedent` *and* an id in the reserved `precedent://learning/` namespace) and `curated_node` (`node_role` `curated`, which any entity create reaches by naming that role with a non-null `generation_spec`, so it too is writer-reachable through the empty policy gate). `reference_form` and `high_signal` (`signal_quality` `high`) are recognised but weigh `0` by default; only a config built in code can weight them, and nothing reads weights from env or settings. An item whose signals all weigh `0`, or whose score is not above `0`, is left untouched: no multiply, no key, not counted. It is applied after rank fusion and before the sort, on flat, sectioned and public-only builds, and never lowers a score; the public-only projection strips `authority_boost` with `original_score`. `boosted_count` counts candidates touched at that seam, served or not. A held-out pack's telemetry is replaced wholesale, so it carries no block. With the flag on, a held-out pack's `withheld_from` rows record the boosted would-be pack, so turning it on during a holdout changes what the holdout records. Emitted on both pack kinds. |
| `feedback_prior` | `{mode, state, window_days, strength, k, fetch_weight, evidence_items, adjusted_count, promoted_count, demoted_count}`, present **only** when `feedback_prior_mode` is `shadow` or `on` (`trellis.retrieve.feedback_prior`); an off build, the default, reads no evidence and writes no such key, so its event is byte-identical to one written before the knob existed. Evidence per `item_id` is counted in distinct packs over the last `window_days` (90): `helpful`, `unhelpful` and `fetched` (a `PACK_ITEMS_FETCHED` served id), once per `(pack, item)`, helpful winning over unhelpful and a graded item's fetch not counted again; only items the named pack served count, and held-out packs and the feedback naming them are dropped. The multiplier is `1 + strength*(pos - unhelpful)/(pos + unhelpful + k)` with `pos = helpful + fetch_weight*fetched` (code defaults `0.5`, `2.0`, `1.0`), so it lies strictly between `1 - strength` and `1 + strength`, is exactly `1.0` with no evidence, and an item whose factor is exactly `1.0` (no evidence, or `pos == unhelpful`) is untouched, carries no key and is not counted in `adjusted_count`. It falls below `1.0` only when `unhelpful >= 2` (the code constant `MIN_UNHELPFUL_CITATIONS`, never the demotion gate's env-tunable threshold) **and** `unhelpful > pos`, a rule stricter than the demotion gate's (`trellis.classify.demotion_gate`), since `pos` counts weighted fetches as well as helpful citations. A would-be demotion short of that is exactly `1.0` and the item is untouched (no keys), so one unhelpful grade never demotes; promotion has no such floor. A score not above `0` is never scaled. Each adjusted item carries `score_breakdown` `feedback_prior_helpful` / `_unhelpful` / `_fetched`, plus `feedback_prior` (the applied multiplier) when `on` or `feedback_prior_shadow` (recorded, not applied: no score or order changes) when `shadow`. It is applied after rank fusion beside the authority boost, on flat and sectioned builds only. A public-only pack is never adjusted, in any mode: that path reads no evidence and changes no score, order or key, and `PUBLIC_PACK_SERVED` carries no block, because the evidence is how non-public callers graded items and the served order alone would disclose it. The public-only projection still strips the five keys as defence in depth. Evidence is read in process from a bounded EventLog scan cached for 600 s; a failed read gives `state` `evidence_unavailable`, a scan that hit its cap `evidence_truncated`, an unexpected failure `error`, and in each case the pack serves unadjusted. A held-out pack's telemetry is replaced wholesale, so it carries no block. Emitted on both pack kinds. |
| `content_floor` | `{mode, min_distinct_words, penalty, exempt_item_types, penalized_count, penalized_item_ids, excluded_count, excluded_item_ids}`. Emitted even when nothing tripped, so "floor ran, nothing thin" is distinguishable from "floor never ran". |
| `index_mode` | `true` when the pack was assembled for the one-line-per-item index rendering (`get_context(index=True)` / `search(index=True)`, #305) instead of excerpt bodies. Always present on packs built after #305; read it with a `False` default. **Branch on it before aggregating token numbers** — see the two rows below. |
| `retrieval_phase` | `"pre_work"`, `"mid_task"`, `"post_hoc"`, or `null` when the caller stated none. Always present on packs built after this field was added; `null` is not "unknown", it is "not stated". A `post_hoc` pack — most often a stop hook retrieving after the work is already done — is a hindsight relevance check, not a pack that could have changed the outcome; exclude it before grading retrieval against a holdout. |
| `refresh` | `true` when the caller bypassed session dedup for this call (`get_context(refresh=True)`, #258). Always present, `false` by default — so an unchanged re-serve (`refresh=false`, same content) is distinguishable from a dedup miss (`refresh=true` forcing re-injection). |
| `budget_trace[]` | One `{item_id, item_tokens, running_total, included}` row per candidate the token stage weighed, against the `budget_max_items` / `budget_max_tokens` alongside it. `item_tokens` is whichever cost was *paid*: the item's excerpt normally, its rendered index line when `index_mode` is `true`, and a one-line pointer for a row graduated disclosure demoted (disclosure runs after the walk and the builder re-prices the served steps to what the pack carries). `walk_tokens` is the charge the **walk** made, written only on a pack where disclosure demoted something (on every included step of it); when the key is absent, `item_tokens` is the walk's charge, which is also how every event written before the field reads. `withheld` names the reason a gate after the walk withheld an item the walk had admitted (only `session_dedup_pointer_repeat`, #1426): the step is `included: false` at its walk charge, and its `running_total` is the served total, which it does not move. The key is absent on every other step. The replays spend that charge and serve nothing for it; the authority and feedback-prior re-ranks refuse such a pack (`pointer_repeat_withheld`), because whether it is withheld depends on its position. `trellis analyze replay` re-runs the walk over the walk's charges: a `max_items`-cut row (`rejected_items[].estimated_tokens`) is priced at the walk's charge, never a pointer's, so summing pointer prices against it would free more budget than the pack ever paid. The graph-selection replay refuses an older event whose `disclosure.pointer_item_ids` names an included step with no `walk_tokens` (counted unmodelled as `disclosure_repriced`), and refuses a step whose `item_tokens` or `walk_tokens` is missing, fractional, `nan` or `inf` (`trace_unreadable`). |
| `token_*` | `token_counter`, `token_budget_safety_margin`, `token_budget_effective`, `token_total_estimated` always. `token_counter_validator`, `token_total_validated`, `token_count_delta`, `token_count_delta_pct` **only when a `token_budget_validator` is configured** — check before reading. `token_total_estimated` sums the same charge `budget_trace[].item_tokens` records, so on an `index_mode` pack it is index-line tokens, not excerpt tokens — averaging it across a mixed corpus mixes two units. The per-item excerpt read cost stays on `injected_items[].estimated_tokens` in both modes. |
| `strategy_failures[]` | Strategies that raised but did not block the build (a sibling succeeded). Empty on a clean build. Each row's `message` is sanitized, bounded, and never a raw `str(exc)` that could echo a DSN or credential into this stored event — but the exact derivation differs by caller: most rows (a strategy's own init or search raising) are `summarize_exception(exc)["message"]`, computed by the `_audit_message` helper, which falls back to the suppression marker if summarizing itself raises; the one in-tree exception is the embedder-resolve row (`EmbedderResolveFailure`, #838), whose `message` is `<ErrorType>[: <setting>]` — a type name and a config key, never driver text. |
| `malformed_row_skips` | `{strategy: rows}`: stored rows a strategy skipped because their metadata could not be read, each one also listed in `rejected_items` as `malformed_metadata` on a flat pack (a sectioned pack has no `rejected_items`; its withholding summary counts the skip). `{}` on a clean build, and present on a held-out row, which still ran its strategies. `trellis analyze health` tallies it over every scanned pack under `serve.malformed_rows` (packs, per-strategy counts, latest) and adds a `warn` reason while it is nonzero; counts and strategy names only, never a row id or value. |
| `graph_axis_state` | `ran`, `failed`, `unseeded_fallback_off` (#961) or `absent` (#985): the same value as the response's `axes.graph`, on both pack shapes and on a held-out row, which carries the build's state, not the empty pack the caller received. `unseeded_fallback_off` means the graph axis ran and served nothing because no seed resolved and `TRELLIS_GRAPH_RECENCY_FALLBACK` is off, so a pack with no graph items can be told from a graph with nothing in it. `absent` means the builder had no graph strategy at all, which no shipped surface builds. Additive; the key is missing from events written before it shipped, so read it with `.get`. |
| `graph_seed_namespaces` / `graph_seed_namespaces_state` | The graph seed extractor's namespace list, present **only** when `TRELLIS_GRAPH_SEED_NAMESPACES` (or its setting) narrows it from the default; and `invalid_fallback_default`, present **only** when the configured list was unusable and the default list was used. A default build writes neither key. On both pack shapes. |
| `meta_filtered_count` | Graph nodes dropped by the default meta-`Activity` filter — the same drops `rejected_items` records under `meta_activity_filter`. **Not a count of meta-Activities suppressed.** Since #375/#436 the recorder mints them `node_role="structural"` and `GraphSearch` drops them *inside the strategy*, before the candidate slice, so they never become candidates and this field reads `0` while suppression happens on every pack. It counts only what reached `PackBuilder`: pre-#436 `semantic` rows, and any meta-Activity reached by a non-graph axis. |
| `holdout` / `holdout_rate` | The pack holdout (`TRELLIS_PACK_HOLDOUT_RATE`, default `0`): whether this pack was withheld from its caller, and the rate in force when it was drawn. On every build of both pack kinds, flag off included, so a served row (`false`) is told apart from one an older build wrote (key absent). Read it as `payload.get("holdout") is True`. See [the exception to stated withholding](#withholding-is-stated-not-implied-404). |
| `variants` | `{experiment: arm}`: which arm of each running serving experiment assembled this pack, on **both** payload shapes (`pack` and `sectioned_pack`) and on a held-out row. Today the only experiment is the pack holdout, `{"pack_holdout": "held_out"}` or `{"pack_holdout": "served"}` while `TRELLIS_PACK_HOLDOUT_RATE` is above `0`; at `0` the mapping is `{}`, so a row from a build that predates the key and a row with no experiment running both read as no arm (read it with `.get("pack_holdout")`, never by the key's presence alone). It restates the draw `holdout` already records and takes none of its own, so it never changes what a pack serves. Later serving flags register in `trellis.core.variants.active_variants`. |
| `holdout_items[]` / `holdout_sections[]` / `holdout_advisory_ids` | Only on a withheld pack: the would-be pack, its items in the `injected_items[]` row shape (sectioned: `holdout_sections[]` in the `sections[]` shape), and its advisory ids. Every other key describes the empty pack the caller received, so `injected_items`, `injected_item_ids` and `advisory_ids` are empty and no reader counts a withheld item as served. |

Plus the scope keys `intent` / `domain` / `agent_id` / `session_id`, the roll-ups `items_count` / `strategies_used` / `candidates_found`, and `advisory_ids` / `reranker` / `semantic_dedup_enabled` / `semantic_dedup_rejected`, all as named.

`advisories_matched` (#392) is how many advisories matched the pack's scope **before** the delivery cap cut them; `advisory_ids` is what actually rode the pack, at most `PackBuilder._ADVISORY_MAX_COUNT` (5). Equal whenever the cap did not bind, so a widening gap between the two is the signal that the advisory corpus is outgrowing what a pack can carry. Emitted on both pack kinds.

`advisories_filtered_legacy` (decision-ledger D-4, option B) is how many scope-matching advisories were withheld for predating the #394 generator repair — rows with no `evidence_confidence`, dropped before ranking and the cap, so a legacy row can never occupy a slot a post-repair row would have won. `advisories_matched` is counted *after* this filter. Controlled by `TRELLIS_FILTER_LEGACY_ADVISORIES` (default on, same accepted/rejected-value vocabulary as `TRELLIS_GRAPH_SEEDING`); `0` when the knob is off. Emitted on both pack kinds.

**The sectioned payload is not a superset.** It carries `section_count`, `total_items` and `sections[]` (`{name, items_count, item_ids, injected_advisory_ids}`) *instead of* `items_count`, `injected_item_ids`, `strategies_used`, `candidates_found`, `budget_max_items`, `budget_max_tokens`, `budget_trace[]` and `rejected_items[]` — none of which it emits. It does emit `injected_items[]` (#958): one row per served item across every section, each carrying `section` and a section-local `rank`, so the learning join reads a sectioned pack's items as it reads a flat pack's. Everything else above is shared, `variants` included. One consequence to know before reading the numbers: `trellis analyze pack-telemetry` counts a sectioned pack as a **0-item pack**: it skips the rows, because a sectioned pack carries no `rejected_items` or `budget_trace` to set them against, but still counts the pack in `total_packs`, and the report's note says how many such packs diluted the per-pack rates.

**Reading the served rows and the feedback rows.** Read `injected_items[]` and `FEEDBACK_RECORDED` payloads through `trellis.feedback.pack_rows`, not with a hand-written `payload.get("injected_items")` loop. `iter_served_rows(event, include_sectioned=..., include_holdout=...)` (or `served_rows_from_payload(pack_id, payload, ...)` for a payload already in hand, as the `join_pack_feedback` family returns it) yields one `ServedRow` per mapping row in payload order, with `item_id`, `item_type`, `rank`, `section`, `strategy_source` and `estimated_tokens` typed (`None` on a wrong type) and the verbatim row on `.row` for any other field. Both keyword arguments are required, because each hand-written reader used to answer them separately and some forgot one. `include_sectioned=False` yields nothing for a sectioned pack, for a reader built over one flat budget; `True` reads its rows as a flat pack's, which is right for a per-item join on `(pack_id, item_id)`. `include_holdout=False` yields nothing for a held-out pack; `True` reads `injected_items[]` as written, which is empty on a held-out pack (the would-be rows ride `holdout_items[]`, which the module never reads), so pass `True` only when the pack source has already gone through `drop_holdout`. `has_served_rows(payload)` is the "attributable" test. `feedback_row(event)` / `iter_feedback_rows(events)` normalise both feedback families into a `FeedbackRow` (`family`, `pack_id`, `rating`, `success`, `intent_family`, `target_id`, and the three attribution tuples): the governed family (`trellis curate feedback`, `POST /feedback`) carries no item attribution, so its tuples are empty and its `feedback_id` is `None`, and `FeedbackRow.pack_id` is the payload's own, never the event's `entity_id`. `tests/unit/test_injected_items_reader_rule.py` lists the few reads that stay hand-written, each with its reason.

**One form for a feedback `pack_id`.** Both feedback families record the id stripped: `PackFeedback.from_agent_signal` and `feedback.recording.record_feedback` apply `normalize_pack_id` (a blank id is an absent one: no `pack_id` key, no `entity_id`), as the `FEEDBACK_RECORD` handler already did. Rows written before that keep a padded id, so a reader that joins feedback to `PACK_ASSEMBLED` on `pack_id` reads it with `event_pack_id(event)` (the payload's `pack_id`, else the event's `entity_id`, each stripped), never with `payload.get("pack_id") or event.entity_id` compared raw.

**Attribution fields (`title` / `category` / `domain_system`).** Added in #285 because the promotion candidates written to `intent_learning_candidates.json` previously carried only opaque `item_id`s. All three are derived from metadata the strategies already attach — nothing new is computed. `title` reads `title`, then `capture_title` (what the session-capture ingest writes), then `name`. `category` is the `ContentTags.content_type` facet and **only** that: a flat `metadata["content_type"]` is deliberately not read as a fallback, because ingest handlers stamp their own vocabulary there (`"conversation"`, `"entity_summary"`), and mixing the taxonomies would make the column ambiguous. An empty value is omitted rather than emitted as `null`, so thin items keep the pre-existing payload shape.

**Graph-row fields (`node_type` / `node_role`).** Added in #375 (gate 4). Items sourced from a graph node — the `graph` and `observation` axes — also carry the row's stored `node_type` and its `node_role` (`structural` / `semantic` / `curated`). **Only graph-sourced items carry them, and absence is recorded by omitting the key**, the same convention the fields above use: a document has no `node_role`, and filling one in as `"semantic"` would make a per-role split a statement about the default rather than about the corpus. Before this, splitting the graph axis's citations by type or role required joining every served `item_id` back to `nodes WHERE valid_to IS NULL` — a mutable table being asked to describe a past serving, which answers for a different row once a node is deleted, re-typed or re-minted. The graph axis's value is sharply concentrated by type (see `docs/design/plan-375-graph-candidates.md` §2.1), so that split is a standing question, not a one-off. `graph_selection` (`seeded` / `caller_seeded` / `recency_window`, #371, #950) sits alongside them and answers who chose the candidates: `caller_seeded` means a sectioned pack's `entity_ids` named an entity the graph holds, and only a sectioned pack can carry it. Since #958 a sectioned pack's `injected_items[]` forwards it like a flat one's, each row adding `section` (the section's name) and a `rank` that is 1-based within that section, so read the two together; rows run sections in request order, then served order, and an `item_id` appears once per pack. A sectioned row carries no `injected_item_ids` beside it, so readers of that key (`analyze_effectiveness`, advisory entity correlation, the MCP feedback gate) still see no membership for a sectioned pack. A separate key, `graph_slice_prioritised: true` (#949), is set on the items of a seeded search whose neighbourhood was larger than the axis limit and whose kept slice changed because seeds and the `precedent_applies_to` precedents that apply to them (demoted or archived ones excepted) were ordered ahead of the rest; it is absent otherwise, never `false`, and it sits on the item's metadata rather than in `injected_items[]`. It applies to either seeded value, so a caller-named hub gets the same precedent partition as a derived one, and it is never a third `graph_selection` value. Read the pair beside `strategy_source` rather than instead of it: a vector row written from a graph node (the Neo4j shape-#2 layout, where the vector `item_id` *is* the `node_id`) carries them onto a `semantic` item legitimately.

**Seed path (`graph_seed_namespace`).** A graph item's `metadata["graph_seed_namespace"]` (see the graph-axis section above) is copied to its `injected_items[]` row when it is a non-empty string, on flat and sectioned packs; the key is omitted otherwise, and rows written before it shipped have none. `trellis analyze value` reads it into `by_graph_seed_namespace`, where a graph row with no key counts as `unrecorded`, and a recency-window row counts as `(recency window)` and a non-graph row as `(not graph axis)` whatever key they carry; no row is dropped, and held-out packs are dropped first through `drop_holdout`.

**Recency clock (`recency_clock`).** Added in #465. Items from the two document-backed axes (`keyword`, `semantic`) carry which clock recency decay actually read for them: `source` (the metadata bag's stamp — the content's own clock, propagated by an ingest path that knew the content predates its write), `row` (the store row's write-clock column), or `none` (no usable candidate, so the item was scored **undecayed** — the *maximum* multiplier, not a neutral one). The three are far apart: `source` vs `row` was a median 2.20x (max 3.17x) in the resulting multiplier across the 148 rows #417 measured, and `none` fails open at `1 / floor` = 3.3x, so an item's rank can be dominated by which branch fired. `none` is the value worth querying — it is how the semantic-axis residual #462 left open (`VectorStore.query` returns no columns, so a document whose own `created_at` is malformed or in the future has nothing to fall through to, while the keyword axis floors the same row off its column) shows up as a property of served records rather than as a code-reading finding. **Only those two axes carry it, and absence is recorded by omitting the key** — the same convention as `node_role` above; a graph or observation item labelled `row` would describe the filler rather than the corpus. It reveals nothing about content: three enum values naming a mechanism.

#### Pack excerpts and the content floor

Excerpts are cut at a **sentence boundary, else a word boundary, else hard** — never mid-word — and the cut is marked `… [+2.3k chars]`, naming how much was dropped so a consumer can judge whether fetching the full source is worth the tokens (#310). A boundary is only honoured if it retains at least half the budget, so a leading `"Note. "` cannot gut an excerpt. The 500-character cap (`EXCERPT_MAX_CHARS`) matches the raw slice this replaced, so per-item token estimates did not shift.

Three things to know about the size note. It is charged **against** the cap, not added on top of it — a truncated excerpt gives up ~14 characters of body to carry it, and is still never longer than the raw `text[:500]` slice it replaces. Its count is exact: the truncator reserves the widest possible note before choosing the cut, so what it quotes is what was actually dropped. And `count_substance_words` strips it before measuring, so it can never lift a name-only stub over the content floor below. Limits under 100 characters (`ELISION_NOTE_MIN_LIMIT`) get the bare `…` instead — at those budgets the note would crowd out the text it annotates.

The **content floor** handles substance-free items — the name-only graph stubs whose "excerpt" is a three-word entity name. An item with fewer than `min_distinct_words` (default `5`) distinct words in its excerpt is, by default, **demoted, not dropped**: its `relevance_score` is multiplied by `0.35`.

| Knob | Default | Notes |
|------|---------|-------|
| `mode` | `penalize` | `penalize` \| `exclude` \| `off`. Set via `PackBuilder(content_floor=ContentFloorConfig(mode=...))`; there is no env var or config key. |
| `min_distinct_words` | `5` | Sits in the gap between a name-shaped stub (1–4 tokens) and the tersest real memory (a full clause, ~9 words). |
| `penalty` | `0.35` | Multiplier in `penalize` mode. |
| `exempt_item_types` | `{"observation"}` | Item types whose excerpt is structured rather than prose — a Measurement excerpt is `"row_count = 41823"`, complete and two words by construction. |

Why the default demotes rather than excludes: the shortest genuinely useful memory this system serves — a one-line gotcha, a two-clause procedure — is exactly the shape a hard length filter would silently delete. A multiplicative penalty pushes a stub behind anything substantive while leaving it eligible when the candidate pool is thin. Either way the decision is observable — `PACK_ASSEMBLED.payload["content_floor"]` above, plus `content_floor_penalty` / `content_floor_substance_words` on the item's `score_breakdown`; `mode="exclude"` additionally emits a `rejected_items` row with reason `content_floor`.

#### Withholding is stated, not implied (#404)

A pack that withheld candidates now says so, in one line **in its header**:

```
**Withheld:** 3 items matched this intent but were not served (noise 2, archived 1). Counts only — no ids or content.
```

It renders on every pack surface a caller reads — `get_context` (full and `index=True`), `search`, `get_task_context` / `get_objective_context` / `get_sectioned_context` — and, most importantly, on the **empty** pack, where `No context found for: …` is otherwise identical whether the corpus was empty or every match was demoted.

Three properties worth knowing:

- **Withheld means absent, computed as `{rejected ids} − {served ids}`.** A rejection is not an absence: the losing copy of a dedup, or a row one axis gated and another served, is *on screen* and is never reported as withheld. Reasons seen only on such rejections are recorded under `non_absence_reasons` in telemetry, so a `total` of zero reads as "nothing was withheld", not "nothing was rejected". An id removed by more than one gate is attributed to the **first** one.
- **Counts and reasons only — never ids, never excerpts.** Naming the ids would invite a re-fetch of exactly what a gate decided not to serve. The ids stay in `PACK_ASSEMBLED.payload["withholding"]["withheld_item_ids"]`, which is an operator surface with a different access path.
- **Graduated disclosure (#359) contributes nothing here.** A pointer is a *served* item — ranked, cited, fetchable via `get_items` — and calling it withheld would blur the distinction that change was careful to make.

**One deliberate exception: the pack holdout.** `TRELLIS_PACK_HOLDOUT_RATE` (default `0`, off) withholds a whole built pack, items and advisories, from a random share of retrieval calls, so pack effect can be measured against a control arm. A pack is held out when a SHA-256 draw on its `pack_id` falls below the rate, so its arm is fixed by the id and is the same in every process. The caller receives an ordinary empty pack with its `pack_id` and no `Withheld:` line, because an agent that can tell it is in the control arm is no longer a control; a held-out pack reads exactly like a greenfield one. The record is complete on the operator path: see the `holdout` keys in the [`PACK_ASSEMBLED` payload table](#pack_assembled-event-payload). `GET /api/v1/events`, `GET /api/v1/events/{event_id}`, `GET /api/v1/packs` and `GET /api/v1/packs/{pack_id}` require the `admin` scope to call at all, so the would-be pack they return is never blinded — every caller who reaches these routes already has `admin`. The aggregate readers of `PACK_ASSEMBLED` (promotion, effectiveness and advisory fitness, advisory generation, pack telemetry and sections, serve attribution) drop held-out packs and the feedback naming them, so they report the served arm. At every rate, including the default `0`, `get_context` (full and `index=True`) and `search` render every empty pack with its `pack_id` header and feedback footer rather than a bare `No context found for: …` (or `No results found for: …`) line, so a genuinely empty pack can be graded, the capture join reads both kinds of empty pack alike, and a held-out pack and a greenfield one still look the same. Each serving process reads the rate from its own environment on every build, so set it where the MCP server and the API run. `trellis admin write-config --format json` and `GET /api/version` report it, and an unparseable or out-of-range value means `0` with a warning (`pack_holdout_rate_unparseable` / `pack_holdout_rate_out_of_range`). A [settings-store](#settings-store) override reaches it at runtime (`SettingSpec.settings_live`, true for this knob and every other registered one — see "Precedence: env > settings > default" above); both surfaces' `overridden_by` names whether `env`, `settings` or `default` is in force. Why the exception: [`claude-md-rationale.md`](../design/claude-md-rationale.md).

`PACK_ASSEMBLED.payload["withholding"]` is emitted on both pack kinds **even when nothing was withheld** (`{"total": 0, "by_reason": {}, ...}`), so an analyzer can tell "the summary ran and found nothing" from "the summary never ran". The two collect-seam gates — `signal_quality="noise"` and `Lifecycle.state="archived"` — now write `rejected_items` rows (reasons `noise` and `archived`) where previously their only observable was a `logger.debug` line that fires under **no shipped default** (`configure_stderr_logging` pins INFO, the CLI pins WARNING). `trellis -vv` or `TRELLIS_LOG_LEVEL=DEBUG` does enable it — which is precisely the point: the signal existed only for someone who already suspected the problem and went looking.

A third gate runs **after** collection, over the whole pool (#613): an item whose `Lifecycle` is `superseded` is withheld under reason `superseded` only when the `superseded_by` it names is itself a candidate — by `item_id`, or as a graph node whose `evidence_ref` property is that document id. With the successor absent the loser is served as before (recency-demoted, fetchable); a malformed stamp never hides; a supersession cycle is served whole with one `supersession_cycle_kept` warning. The gate runs before the budget walk, so a successor that is a candidate but is then cut by `max_items` / `max_tokens` (or by the rendered pack's own token budget) leaves neither version served; the withholding note still counts the loser under `superseded`.

The stamp's first deterministic producer is an explicit declaration by the agent that wrote the replacement (#613). `save_memory(content, supersedes=T)` marks document `T` superseded by the memory it stores — or, on an exact-content hit, by the document that already holds that content. `save_knowledge(name, content=… or evidence_ref=…, supersedes=N)` marks entity `N` **and** `N`'s evidence document superseded by the *new entity's evidence document*, because that document id is what a pack carries for the new version and what the gate matches. Both stamps are governed writes: `evidence.ingest` for a document (metadata-only — the content goes back unchanged, the write clock is kept, nothing is re-embedded, and the lifecycle is mirrored onto the vector row) and `entity.update` for a node, each with `requested_by` set to the calling surface (`mcp:save_memory` / `mcp:save_knowledge`). Every check runs before the first write, and a refusal writes nothing and says so: an id that is not a document (`save_memory`) or not an entity (`save_knowledge`), an archived target (the stamp replaces the whole `lifecycle` value, so stamping would un-archive it), a target already superseded by something else, a self-reference, a revert that would close a cycle the gate keeps whole, and — for `save_memory` only — a target that is part of a chunked document (its chunks are separate rows the gate would keep serving) or content that near-duplicates a memory other than the target. A `save_memory` target under the `trace-summary:` prefix is refused on the id alone, before any lookup, so the answer is the same whether or not the row exists: that namespace belongs to the trace embed worker (#1076). `save_knowledge` does not refuse over `N`'s evidence document: one that is missing, chunked, archived, already superseded by something else, or under the `trace-summary:` prefix (read on the id alone, so the trace embed worker's summary is left whether or not the row exists; the write guard still refuses a caller's stamp on it, #1076) is left unchanged and named in the reply, and `N` is still stamped. On `save_knowledge` the stamps go on once the new evidence document exists and before the entity is created, so a failure never leaves a new entity beside an old version that is still served. The stamps carry no idempotency key and check state instead: re-sending a call writes nothing already in place, finishes a call that failed partway, and re-applies a stamp an operator has undone. An explicit `supersedes=` bypasses the reconcile-on-write judge (`TRELLIS_ENABLE_RECONCILE_ON_WRITE`), since the caller has already said what the write replaces. The parameter is MCP-only; REST, the CLI and the SDK have no equivalent yet. `supersedes=` is the only way a caller replaces a document through `save_memory`: its `metadata` argument may not carry `lifecycle` or `evidence_ref`, whatever the value, because the pack builder withholds items by id and either key would act on an item other than the memory (a `lifecycle` withholds every item under the document's id, a graph node's included; an `evidence_ref` makes the document the successor another item's `superseded_by` resolves to), nor `correction_proposal_id`, `correction_of` or `correction_evidence_uri`, which only `trellis curate corrections apply` writes. Nor `domain_resolution` (#1448), the project record demotion reads, which only the session-capture sweep and `trellis worker backfill-project-records` write. That is an `INVALID_PARAMS` before anything is read or written (the same strict rule as `POST /documents`), with `data.field` naming the key, and it is judged on the caller's metadata alone: the stamp `supersedes=` writes, the `reconciliation`, `updates_doc_id` and `supersedes_doc_id` keys a reconcile verdict adds, and `save_knowledge`'s `evidence_ref` on its own node are not the caller's `metadata` and are untouched.

Undoing a stamp:

- **Entity:** `execute_mutation("entity.update", {"entity_id": N, "properties": {"lifecycle": {"state": "current"}}})` — the same operation and top-level property merge as the stamp. It leaves `lifecycle` set to `current` rather than removing the key, which the gate reads exactly as an unstamped node. **Not for a precedent node**: `entity.update` refuses any write to `properties.lifecycle` where the current node type is `"precedent"`, naming `precedent.demote`/`precedent.reinstate` as the way to change it instead — those are the only path for a precedent, supersession stamp or not.
- **Document (operator-only):** read the metadata bag with `GET /api/v1/documents/{doc_id}`, set its `lifecycle` to `{"state": "current"}`, and submit `execute_mutation("evidence.ingest", {"evidence": {"doc_id": …, "content": <unchanged>, "metadata": <bag>, "preserve_updated_at": true}}, idempotency_key=<fresh>)`, adding `"uri": <the bag's uri>` when the content is empty (the handler refuses empty content without one). `current` is the only `lifecycle` a caller may write through `execute_mutation` or `POST /commands/batch` (with no `superseded_by` or `valid_until`), and the bag's `evidence_ref` and `domain_resolution`, when it has them, must go back unchanged (`domain_resolution` compared type-strictly: `v: 2.0` is not `v: 2`, `true` is not `1`): any other `lifecycle`, or a new or changed `evidence_ref` or `domain_resolution`, is refused before anything is written. `execute_mutation` runs the default `soft` executor, so with `TRELLIS_ENABLE_EMBED_ON_INGEST=1` this re-embeds the document and restamps its vector row's `created_at`. There is no restore tool. On a session capture the bag must go back exactly as stored: `GET /documents/{id}` hides a `supersedes_doc_id` or `updates_doc_id` that names a document the reader may not see, and a bag read that way no longer matches, so the undo is refused (before #1448 it went through and dropped those keys). Read the bag with a credential cleared for both documents.

On a `capture:` row the rest of the bag must also go back exactly as read, with the content unchanged: that is the one caller write the capture namespace accepts (below).

#### Reserved capture ids

A caller may neither create nor rewrite a document whose id starts `capture:` (#1448): `trellis worker backfill-project-records` selects rows by that prefix and joins each to a transcript by its `metadata.session_id`, so a row filed there naming another session's id would have that session's project stamped onto it, and demotion reads the record. `EvidenceIngestHandler`, which every REST and MCP document door ends in, refuses such a write with `reserved_capture_id` and nothing written, whether or not a row exists, unless it is a change to the row's `lifecycle` alone: the row exists at the caller's clearance, the write carries a `lifecycle`, the content is the stored content and every other metadata key is the stored one (type-strict). That is the write `save_memory(supersedes=<capture id>)`, the reconcile verdicts, `retention.restore`'s re-stamp and `trellis curate corrections apply` make on a target, and the undo above; which `lifecycle` a caller may send is still each door's rule. So `POST /documents` (which refuses any `lifecycle`), `POST /evidence` and `trellis ingest evidence` refuse every `capture:` id, and a `save_memory(doc_id="capture:...")` fails with the same message. **Behaviour change:** a re-put of a capture row with any other change (a new `session_id`, a dropped `lifecycle`, `reingest_redacted` over a redacted capture) is refused where it was accepted. The sweep writes through `sync_records`, never the handler, and the internal metadata writers (archive, noise tags, label writes, redaction, the backfill, `admin resync-vector-metadata`) write past it, so none of them is affected. No corpus or conversation sync can name the prefix: their ids are `corpus:<source>:` and `conversation:<source>:`, and no option chooses another.

**Record audit, before `TRELLIS_DEMOTION_CITATION_SCOPE=own_project`.** This change rewrites no stored row. `trellis analyze domains --format json` reports `domain_resolution_audit`: `non_capture_rows_with_record` (parent rows outside `capture:` carrying a top-level `domain_resolution`) and `captures_not_sweep_shaped` (`capture:` parent rows without the sweep's marks, of which `with_record` carry a record). Redaction tombstones are not counted (a redaction strips the sweep's marks and is a sanctioned write). Both should be `0`; a row either counts was not left that way by a sanctioned writer, most likely a caller write before #1448, and its record is not evidence of a project. One case keeps a caller-chosen record alive by design: a corpus row written before #1448 from a note whose frontmatter named `domain_resolution` carries it at the top level, and a re-sync keeps it, because sync merges the stored bag under the new one (`{**stored, **metadata}`); the note's value now lands under `frontmatter_domain_resolution` and the old top-level key stays until the row is rewritten without it. It is counted under `non_capture_rows_with_record`. The sweep-shape marks are not proof of authorship (a caller who copied them before #1448 passes), so the audit is a floor, not a guarantee.

---

## Python-Only Mutation API

The following operations exist in the `MutationExecutor` and `OperationRegistry` but are not yet exposed as CLI commands. Use them via the Python API.

### Operations

All operations go through the governed mutation pipeline: validate, policy check, idempotency check, execute, emit event.

```python
from trellis.mutate.commands import Command, Operation
from trellis.mutate.executor import MutationExecutor

executor = MutationExecutor(event_log=event_log)
result = executor.execute(command)
```

### Trace Operations

| Operation | Required Args | Description |
|-----------|---------------|-------------|
| `trace.ingest` | `trace` (dict) | Ingest a full trace via the mutation pipeline |
| `trace.append_step` | `trace_id`, `step` (dict) | Append a step to an existing trace |
| `trace.record_outcome` | `trace_id`, `outcome` (dict) | Record the outcome of a trace |

**Example -- append step:**

```python
cmd = Command(
    operation=Operation.TRACE_APPEND_STEP,
    args={
        "trace_id": "01JRK5N7QF8GHTM2XVZP3CWD9E",
        "step": {
            "step_type": "tool_call",
            "name": "run_tests",
            "result": {"passed": 42, "failed": 0},
            "duration_ms": 15000,
        },
    },
    target_id="01JRK5N7QF8GHTM2XVZP3CWD9E",
    target_type="trace",
    requested_by="code-orchestrator",
)
result = executor.execute(cmd)
```

### Evidence Operations

| Operation | Required Args | Description |
|-----------|---------------|-------------|
| `evidence.ingest` | `evidence` (dict) | Ingest evidence via the mutation pipeline. A write at an `evidence.doc_id` under `capture:` is refused (`reserved_capture_id`) unless it changes the row's `lifecycle` alone ([Reserved capture ids](#reserved-capture-ids)). A caller-chosen `evidence.doc_id` may not start with `trace-summary:` (the trace embed worker's namespace: a row there makes the trace it names look already embedded, so its real summary is never written; code `reserved_trace_summary_id`), may not sit in the `precedent://learning/` namespace, and may not be a minted `<x>#chunk-<digits>` chunk id (both `reserved_document_id`). The prefix is exact and case-sensitive. `POST /api/v1/evidence`, `POST /api/v1/documents`, MCP `save_memory` and `trellis ingest evidence` refuse it the same way |
| `classification.set` | `doc_id`, `sensitivity` | Relabel a document's `DataClassification.sensitivity` (metadata only; `updated_at` preserved, vector row re-mirrored). A document above the caller's clearance is `target_not_found`, as a missing one is; a requested label above the caller's clearance is refused (`policy_violation`, nothing written); a chunk id is `classification_set_chunk`; an id that is not a live document (a graph node, a trace, a deleted document) is `target_not_found`, as a missing one is; a malformed `doc_id`/`sensitivity` is `classification_set_shape`. Re-applying the stored label is a successful no-op, with two exceptions. `restricted` over a record that cannot be parsed, which reads `restricted` without stating it, replaces the record: fields that validate are kept, and anything else is dropped and not kept anywhere. `public` writes the exact record an `external` key reads, so a record that only reads `public` is rewritten, and one carrying regulatory tags, a jurisdiction, another version or an unknown field is refused (`classification_public_discards`, nothing written). A row whose `metadata` is not an object fails with `Execution failed: <class>` and is not repaired. Also available via `trellis curate classify-sensitivity` and `POST /api/v1/documents/{doc_id}/sensitivity` |
| `classification.tag_regulatory` | `doc_id`, `tags` (list of strings) or `clear` (bool) | Set a document's `DataClassification.regulatory_tags` without changing which documents a key can read (metadata only; `updated_at` preserved, vector row re-mirrored). `tags` replaces the set (lower-cased, de-duplicated, sorted; at most 32 distinct tags of at most 64 characters, counted after normalisation); `clear: true` with no `tags` removes it. Writes only that field and leaves `classified_by` alone; a document with no record gets one at `internal` with `classified_by: ["regulatory-tag"]`, which `classify label-candidates` still scans. A `public` document, a record that cannot be read and a chunk id are refused with nothing written (`regulatory_tags_public`, `regulatory_tags_corrupt_record`, `regulatory_tags_chunk`); a document above the caller's clearance, and an id that is not a live document, is `target_not_found`; both or neither of `tags`/`clear` is `regulatory_tags_shape`. Also available via `trellis curate tag-regulatory` and `POST /api/v1/documents/{doc_id}/regulatory-tags`, and through MCP `execute_mutation` and REST `POST /commands/batch` with the caller's clearance (no dedicated MCP tool) |
| `evidence.attach` | `evidence_id`, `target_id`, `target_type` | Attach evidence to a trace, entity, or precedent |

### Entity Operations

| Operation | Required Args | Description |
|-----------|---------------|-------------|
| `entity.create` | `entity_type`, `name` | Create a new entity. Upserting over an existing precedent is refused unless the precedent is current *and* the supplied `entity_type` is `"precedent"`. A non-current precedent is refused (`entity_create_over_existing_precedent`): an unconditional property replace would drop its lifecycle, silently coming back `"current"` with no reason recorded and no `PRECEDENT_REINSTATED` event -- use `precedent.reinstate`, or `entity.update` for a non-lifecycle edit. Any other `entity_type` is refused regardless of lifecycle state (`entity_create_retypes_existing_precedent`), mirroring the `entity.update` retype guard below. A **current** precedent is upserted normally -- this is what lets re-approving an already-promoted learning candidate succeed. With `if_absent: true` (and a caller-supplied `entity_id`; without one it is refused, `entity_create_if_absent_needs_id`) the create is a create-if-absent: an existing node is left alone, with no write, alias or `ENTITY_CREATED` event, and the reply says so. It exists so an extractor can write a name-only placeholder that never replaces a real record, including one another writer commits between the check and the write. The write replaces only the version that was read: if the node changed in between (an `entity.update` that set a first `evidence_ref`, a real create racing a placeholder), the node is re-read and every check runs again on the new version, five attempts at most (then the command fails). `properties.source_excerpt_status` is the promotion's own stamp, so `entity.create` refuses it from any other command on an existing precedent, on a `precedent` entity and at an id under `precedent://learning/` (`precedent_excerpt_status_via_entity_create`), the way `entity.update` does; the reviewed promotion's command carries the reserved `learning_promotion` metadata key, which `POST /commands/batch` refuses from a caller and `execute_mutation` has no way to send. Any `entity_type` other than `precedent` at an id under `precedent://learning/` is refused the same way (`precedent_namespace_type_via_entity_create`): the serve-time precedent check keys on the type, so a node stored there as another type would sit outside it. Any other `entity.create` at an id under `precedent://learning/` (a `precedent`, with or without an existing node, `if_absent` over an absent id included) is refused too, `precedent_namespace_via_entity_create`, unless the command carries the `learning_promotion` mark: the namespace is the reviewed promotion's alone. When one command breaks several rules the most specific code answers: an existing precedent's `entity_create_retypes_existing_precedent` / `entity_create_over_existing_precedent`, then `precedent_excerpt_status_via_entity_create`, then `precedent_namespace_type_via_entity_create`, then `precedent_namespace_via_entity_create`. `if_absent` over an existing node still writes nothing, and `entity.update` of an existing precedent needs no mark. **Node labels.** A `data_classification` record in `properties` is the node's label. A label above the caller's clearance is refused with nothing written (the sensitivity floor's rejection; the message names the entity and neither label), judged after the `if_absent` skip. A stored label stricter than the supplied one, or one the command leaves out, is kept: any writer the label covers may raise it, none may lower or erase it, and at equal rank the supplied record wins. Only the sensitivity level decides which record wins, but the winner keeps what the other record says about the content, as `classification.set` keeps a document's (#1265): when both records name a level, the winning record carries the union of both records' `regulatory_tags` (the stored record's first, then the supplied record's new ones, each once) and, when it names no `jurisdiction`, the other record's; when both name a jurisdiction the winner's stands. `classified_by` and every other field are the winner's, so a refresh can still update `classified_by`. A supplied record that wins or ties but holds `regulatory_tags` or `jurisdiction` as something other than a list of strings (`null`, a string, a list holding a non-string) cannot carry the stored value, so over a stored record that holds that field non-empty, with a different value, it is refused with nothing written (`node_label_discards`, the message naming the field, the same `MUTATION_REJECTED` the level-less refusal emits; #1287); when the stored record holds nothing there it is written as supplied, the malformed value included, and when the stored record wins it is kept as before. A supplied record that leaves the field out takes a stored list of strings; a stored value that is not a list of strings is not carried and is dropped without refusal, as before. A write that leaves a malformed stored value as it stands (`entity.update` without the key, an identical re-create) is not refused. Two limits remain: a stored value that is not a list of strings is not unioned, so a supplied winner with a well-formed list replaces it, and no governed write removes a tag from a node whose stored record names a level above `internal`, because a record with fewer tags is unioned back. A supplied record that names no level (`null`, a non-object, an unknown level) reads `restricted` and always wins, but it cannot hold tags: over a stored record that names a level and holds `regulatory_tags` or a `jurisdiction` it is refused with nothing written (`node_label_discards`, the message naming those fields); over one that holds neither it is written as before. A command that leaves the key out merges nothing: `entity.create`, `observation.record` and `measurement.record` without it keep a stored record only when it is stricter than `internal` and otherwise drop it, tags included, as before (`entity.update` merges the stored record back in). A stored malformed record reads `restricted` and is carried unchanged. A node that never held the key gets none. `observation.record` and `measurement.record` carry a stricter stored label forward the same way. |
| `entity.update` | `entity_id` | Update entity properties (merged, not replaced; `properties` may be a dict or an iterable of `(key, value)` pairs -- both are normalised to a dict before either guard below runs, so neither shape bypasses them). An `entity_id` that names no node, including one redacted while the command runs, is rejected (`target_not_found`). A precedent's `node_type` may never be changed away from `"precedent"` (`precedent_entity_type_change_refused`), lifecycle write or not -- this closes a two-step bypass (retype away with no lifecycle payload, then retype back with one). A write to `properties.lifecycle` is refused when the node's current type is `"precedent"`, *or* when the supplied `entity_type` names `"precedent"` in the same call (`precedent_lifecycle_via_entity_update`) -- use `precedent.demote`/`precedent.reinstate` instead, which keep the audit trail and the vector row in sync. A write to `properties.source_excerpt_status` on a precedent (an existing one, a node in the `precedent://learning/` namespace, or `entity_type="precedent"` in the same call) is refused with `precedent_excerpt_status_via_entity_update`: only a promotion states it, and serving trusts it to exempt a precedent from its source's label. Two more refusals close the same gap from the other side, both exempting only the promotion's command (the reserved `learning_promotion` metadata key): a retype to `"precedent"` of a node that already holds `properties.source_excerpt_status` (it is an ordinary property on a non-precedent node) is refused with `precedent_retype_excerpt_status_via_entity_update`, judged on the version the write replaces; and a write that would leave a node under `precedent://learning/` with a type other than `precedent` is refused with `precedent_namespace_type_via_entity_update` (retyping such a node to `"precedent"` is allowed, but it is not a cleanup: it leaves a precedent with no promotion event and no document row). A supplied `properties.data_classification` above the caller's clearance is refused with nothing written, and a stricter stored label survives a merge that supplies a weaker one, as for `entity.create`. |
| `entity.merge` | `source_id`, `target_id` | Merge two entities |

**Example -- create entity:**

```python
cmd = Command(
    operation=Operation.ENTITY_CREATE,
    args={
        "entity_type": "SoftwareApplication",
        "name": "auth-service",
        "properties": {"language": "python", "team": "platform"},
    },
    requested_by="code-orchestrator",
)
result = executor.execute(cmd)
# result.created_id contains the new entity ID
```

### Precedent Operations

| Operation | Required Args | Description |
|-----------|---------------|-------------|
| `precedent.promote` | `trace_id`, `title`, `description` | Promote a trace to a precedent (also available via CLI) |
| `precedent.demote` | `target_id`, `reason` | Demote a precedent (also available via CLI and REST) |
| `precedent.reinstate` | `target_id`, `reason` | Reinstate a demoted precedent, human-only (also available via CLI and REST) |

### Link Operations

| Operation | Required Args | Description |
|-----------|---------------|-------------|
| `link.create` | `source_id`, `target_id`, `edge_kind` | Create a directed edge (also available via CLI) |
| `link.remove` | `edge_id` | Remove an edge |

### Label Operations

| Operation | Required Args | Description |
|-----------|---------------|-------------|
| `label.add` | `target_id`, `label` | Add a label (also available via CLI). A `target_id` that names no node, including one redacted while the command runs, is rejected (`target_not_found`). |
| `label.remove` | `target_id`, `label` | Remove a label. A `target_id` that names no node, including one redacted while the command runs, is rejected (`target_not_found`). |

### Feedback Operations

| Operation | Required Args | Description |
|-----------|---------------|-------------|
| `feedback.record` | `target_id`, `rating` | Record feedback (also available via CLI). A `rating` that is not a number from 0.0 to 1.0 inclusive, NaN included, is rejected (`validate`). |

### Maintenance Operations

| Operation | Required Args | Description |
|-----------|---------------|-------------|
| `redaction.apply` | `target_id`, `reason` | Hard-purge a graph entity: all SCD-2 versions, its edges, aliases, and vector entry. Emits `REDACTION_APPLIED` (counts + id pointers, never content). Also available via `trellis curate redact`. |
| `retention.prune` | `criteria`, `reason` | Archive low-value derived items. **Phase one is archival, not deletion**: candidates are stamped `Lifecycle.state="archived"` and retrieval stops serving them; content stays in the store, so a wrong prune is walked back by re-stamping. **`dry_run` defaults to `true`** — a run writes nothing unless it is passed `false` (CLI: `--apply`). `criteria` selects `noise_documents` / `unconfirmed_mints` / `lifecycle_states`, with `older_than_days` gating the age-based two only. `lifecycle_states` accepts the whole vocabulary but phase one **cannot select `archived` or `current`** — the first is already archived, the second is an explicit assertion that the item belongs in service — so naming either returns zero by construction. Those states are reported back on `unselectable_lifecycle_states` (in the `RETENTION_PRUNED` payload and the operator message) and skip the scan entirely, so an inert criterion never reads as an empty corpus ([#419](https://github.com/ronsse/trellis-ai/issues/419)). Traces and event-log rows are never candidates (the resolver cannot reach them); confirmed entities are never candidates at any age, and neither is a promoted precedent: a document row or graph node whose id is in the `precedent://learning/` namespace is skipped before any criterion is read and counted in `skipped_precedent` (a node already archived counts in `skipped_already_archived` instead). A candidate that vanishes before it is written, including a node redacted while the run is in progress, is counted in `skipped`, not re-created. The entity scan depends on the criteria. A pass that names `unconfirmed_mints` first makes one store-side read of the unconfirmed mints, at most `MAX_ENTITIES_SCANNED` (20,000); on SQLite and Postgres plain nodes cost that read nothing. A pass that also names a selectable lifecycle state (`draft`, `deprecated`, `superseded`) and still has room under `max_items` then pages the graph (`search_nodes`, newest first, 500 per read) until it has `max_items` candidates or has read 20,000 distinct nodes, because the store cannot filter on lifecycle: archived, too-young and wrong-state rows count against that read budget but no longer shrink the window. A pass naming both criteria therefore keeps the mints' priority and reach, a row both reads reach is selected and counted once, and a pass naming a lifecycle state alone only pages. `current` or `archived` beside `unconfirmed_mints` selects no state, so that pass takes the mint read alone. The newest rows use the paging budget first, so a graph above the cap can stay truncated however often the pass is run. The walk steps back and re-reads after a deletion behind its cursor, so it can take more than the 40 reads a clean walk needs; it stops at a budget of `4 * MAX_ENTITIES_SCANNED // 500` (160) reads. Two narrow windows remain, each needing a concurrent write and each failing safe to the next pass: a deletion behind the cursor paired with an insert ahead of it between two reads, and a deletion between the count and the page select of one `search_nodes` call, which can miss a live row with `scan_truncated` false (reproduced on a fake store only). On the entity plane `scan_truncated: true` means rows may have been left unread (the cap, the read budget, or a store whose total contradicts its pages). A pass that names only `unconfirmed_mints` has read every mint when it is `false`, never the whole graph; a pass that pages and finds fewer candidates than `max_items` has read the whole graph only when it is `false`. The report names the capped plane in `scan_truncated_planes` (`document`, `entity`); the operator message says `scan capped at … documents` for the document plane and `entity scan stopped early` for the entity plane, naming its three causes (the cap, the read budget, store totals that disagreed); the candidate set is then a prefix of the population, newest first. The document plane can also read `true` when the corpus holds exactly `MAX_DOCUMENTS_SCANNED` (20,000) documents. `entities_scanned` is the number of distinct nodes read, once each even when the mint read and the walk both reach a row. On the Bolt backends `query` applies the property filter in Python, re-reading a growing newest-first window until `limit` rows match or it has read every node, so there too a pass naming `unconfirmed_mints` with `scan_truncated` false has read every mint; when fewer than `MAX_ENTITIES_SCANNED + 1` mints exist, the read covers the whole graph to establish that. Emits `RETENTION_PRUNED` in both modes, and also when an applied run fails part-way, counting what it archived before the failure. See [`adr-retention-prune.md`](../design/adr-retention-prune.md) §6. |
| `retention.restore` | `item_ids`, `reason` | Return archived items to `Lifecycle.state="current"`. The governed inverse of `retention.prune`, and what makes phase-one archival's reversibility real — direct store writes are forbidden and there is no governed document-update verb. Takes **explicit ids** (they ride the `RETENTION_PRUNED` payload), not criteria: re-deriving the set would re-run the selection that was wrong. Ids that are not archived or name no item, including a node redacted while the command runs, are skipped (`skipped_ids`), not errors; so is a document or graph node above the caller's clearance (a node by its `data_classification` property, as `get_graph` judges it), with the same result and events as a missing id. A graph-node restore also re-stamps the node's vector row with its restored lifecycle (a document restore gets this for free from `put_document`'s mirror); a sync failure does not undo the restore — it is logged and appended to the result's warnings, the same way a `precedent.demote`/`precedent.reinstate` sync failure is. Emits `RETENTION_RESTORED` unconditionally — also when the command fails part-way (listing what it restored before the failure) and when every id in the batch was refused or skipped — the same audit-completeness posture as `RETENTION_PRUNED`. A precedent is **not** unconditionally restored to `"current"`: it comes back to whatever lifecycle state it held immediately before that archival, read from SCD-2 history, so a precedent that was demoted and then pruned comes back demoted — prune-then-restore is not a second, unaudited way to undo a demotion. Only a precedent outside the `precedent://learning/` namespace, or one archived before promoted precedents were exempted from `retention.prune`, can have been pruned; a promoted precedent in the namespace is never a prune candidate. When that pre-archival state cannot be read from history, that one item is refused individually -- named in `refused_ids` / `refused_items` and a warning -- while the rest of the batch still restores or is skipped; the batch result is SUCCESS, with a partial count in the message, whenever at least one id was restored or the batch has no refusals at all (an all-skipped batch still succeeds). It is REJECTED only when at least one id was refused *and* none was restored, naming every refused id *and* every skipped id in the message; the rejection code is the refusal code when every refused id carries the same one (for example `retention_restore_history_unavailable`), and `retention_restore_nothing_restored` when the codes are mixed. Two more refusals cover a document row that holds nothing servable, each through the same path (named in `refused_items` and the warnings, the rest of the batch still restores). `retention_restore_precedent_node_missing`: a promoted precedent's document row is archived while its graph node no longer exists, so a `current` row would have no node behind it. `retention_restore_redaction_tombstone`: the row is the blank archived row `redaction.apply` leaves (`deprecation_reason` `redacted` *and* empty content, so an ordinary note archived with that free-text reason still restores), in or out of the `precedent://learning/` namespace. This includes a redaction whose purge failed after the row was blanked, where the node is still live; re-run `redaction.apply` on it. The node check runs first, so a redacted precedent reports the missing node. A restored document gets back the superseded stamps a `retention.archive` of it cleared (read from the `cleared_stamps` of its `RETENTION_ARCHIVED` events since that archival), written through `evidence.ingest` at the caller's clearance, only where the target still exists, is not archived, carries no lifecycle record and has not been rewritten since the clear; each target is in the payload's `restamped` or, with a reason, `restamp_skipped` and (except `already_stamped`) the warnings, and a document with no such event or no archival time is in `restamp_notes`. A skipped re-stamp never fails the restore. Three more refusals cover a correction successor, judged after the archived-state check: `retention_restore_superseded_successor` for a successor of an applied correction other than the one `apply` finished with, always, and `retention_restore_sibling_successor_live` for any successor while another of the same proposal is live; each is judged against the store as the batch's earlier items left it. Below `restricted` the first names neither the proposal nor the finishing successor and gives no count, and the second counts the other successors instead of naming them. A third, `retention_restore_successor_text_live`, refuses any correction successor while another live document the caller may read holds its text (one above the caller's clearance is ignored); below `restricted` it counts them. A document that is no correction successor restores beside a live copy of its text, with a warning naming the readable live holders at `restricted` (at most 5 ids) and counting them below. The warning walks at most 50 readable holders per item, so its count past that is a lower bound, and a store error inside it never fails the restore (the warnings say the check could not run); the successor rule walks every holder, and either names at most 5 ids. See [Restore re-stamps](#restore-re-stamps). |
| `retention.archive` | `doc_id`, `reason` | Archive one named document with the stamp `retention.prune` writes (CLI: `trellis curate archive`), and remove the lifecycle record of every visible document stamped superseded by exactly that id, so it is served again; a stamp naming another successor is untouched. An already-archived document is not rewritten (`outcome: already_archived`, result `outcome` `left_alone` when no stamp was cleared either). Refused: a missing or above-clearance document (`retention_archive_not_found`, indistinguishable), a promoted precedent's row (`retention_archive_precedent`), a `null` event log. Emits `RETENTION_ARCHIVED` with `unsuperseded_target_ids` and `cleared_stamps` (each removed record as `{"target_id", "lifecycle", "content_sha256"}`, the digest of the body it was removed from), also when the command fails part-way. `retention.restore` of the document re-stamps each cleared target that has not moved since. Chunk rows are not scanned: no supersession writer stamps one. Destructive: admin-only on the generic surfaces. |
| `content_tags.lift_noise` | `doc_id`, `reason` | Lift one document's noise demotion (CLI: `trellis curate lift-noise`): `content_tags.signal_quality` `noise` -> `standard` with fresh `classified_at` / `importance_scored_at`, metadata-only, vector row mirrored, and each of a parent's chunk rows that reads `noise` lifted with it. Refused: not `noise` (`lift_noise_not_noise`), missing or above clearance (`lift_noise_not_found`), a `null` event log. Emits `CONTENT_TAGS_NOISE_LIFTED` with the `reason`. Destructive: admin-only on the generic surfaces. |

### Batch Execution

Execute multiple commands as a batch:

```python
from trellis.mutate.commands import CommandBatch, BatchStrategy

batch = CommandBatch(
    commands=[cmd1, cmd2, cmd3],
    strategy=BatchStrategy.STOP_ON_ERROR,
    requested_by="code-orchestrator",
)
results = executor.execute_batch(batch)
```

| Strategy | Behavior |
|----------|----------|
| `sequential` | Execute all commands in order |
| `stop_on_error` | Stop on first failure or rejection |
| `continue_on_error` | Execute all, collect all results |

### CommandResult

Every mutation returns a `CommandResult`:

| Field | Type | Description |
|-------|------|-------------|
| `command_id` | `string` | ID of the executed command |
| `status` | `CommandStatus` | `success`, `rejected`, `failed`, or `duplicate` |
| `operation` | `string` | The operation that was executed |
| `target_id` | `string` or `null` | Target entity ID |
| `created_id` | `string` or `null` | ID of newly created object |
| `message` | `string` | Human-readable result message |
| `warnings` | `list[string]` | Policy warnings |
| `metadata` | `dict` | Additional metadata |
| `executed_at` | `datetime` | When the command was executed |

### Idempotency

Set `idempotency_key` on a `Command` to prevent duplicate execution:

```python
cmd = Command(
    operation=Operation.ENTITY_CREATE,
    args={"entity_type": "SoftwareApplication", "name": "auth-service"},
    idempotency_key="create_auth_service_20260310",
    requested_by="code-orchestrator",
)
```

If a command with the same key has already succeeded (in-memory or in the event log), the executor returns `CommandStatus.DUPLICATE` without re-executing. A command that was rejected or failed leaves its key free, so a corrected retry under the same key runs.

---

## Analyze Commands

### `GET /api/v1/analyze` and `GET /api/v1/analyze/{report}`

Gap G15: every `trellis analyze <report>` command had a CLI only — the UI
could not ask "are our learning loops performing or doing anything?" at
all. Requires the `admin` scope: every report replays other callers'
pack telemetry. Each report calls the *exact* library function its CLI
counterpart calls (never a subprocess, never a re-derivation), so a route
and its CLI command can disagree about transport but never about
arithmetic.

`GET /api/v1/analyze` lists every allowed report name, an operator-facing
description (what it measures, what a good vs. a bad value looks like,
which loop it informs), that report's default query params, and
`params_schema` — the params model as JSON Schema
(`params_model.model_json_schema()`), the same `minimum`/`maximum`/
`exclusiveMinimum`/`exclusiveMaximum` bounds, types, and (where a field
restricts to a fixed set, such as the holdout report's `outcome`) `enum`
that the run route below itself enforces, so a caller can render a typed
control instead of a plain text box per param. `GET
/api/v1/analyze/{report}` runs one. An unrecognized `{report}` is a 404
naming every allowed name (never a 500 from an unhandled import); an
unrecognized or out-of-range query param is a 422 (`extra="forbid"` on
every params model, so a typo'd param name is rejected rather than
silently ignored).

Thirteen reports: `holdout`, `judged-outcomes`, `advisory-effectiveness`,
`value`, `dimension-predictiveness`, `learning-candidates`, `domains`,
`extractor-fallbacks`, `pack-telemetry`, `token-usage`, `cost`, `trend`,
`intent-families`. Three
families are deliberately absent, not forgotten: `replay` takes a change
spec rather than bounded query params; `generate-advisories` and
`apply-noise-tags` are write paths and this router requires the `admin`
scope end to end regardless; `pack-quality` requires a `--scenarios` YAML file that must
already exist on the server's local disk, with no shipped default set —
there is no bounded query-param shape for "a path on the server's
filesystem," so it is a premise refutation rather than unfinished work.

**A sealed report.** `holdout` is the one report that reads a per-arm outcome.
While `TRELLIS_HOLDOUT_READOUT_AFTER` is set and in the future, `GET
/api/v1/analyze/holdout` answers `409` (`code: "holdout_readout_sealed"`, the
horizon in `message`) before the cache lookup and before any event is read, and
the other ten reports are unaffected. See [the readout seal](#readout-seal).

**Finite JSON, always.** Every response passes through a recursive
non-finite-float sanitizer before `JSONResponse`, which also sets
`allow_nan=False`: a latent `inf`/`nan` becomes `null` rather than
crashing the request or putting a non-JSON token on the wire. This is
defense in depth — every library report already types an unmeasured
quantity as `float | None`.

**Caching.** A per-process, 60s TTL cache covers every report (several
aggregate the whole requested window per request, at the same cost
report to report). Every response names `computed_at` (when the report
was actually computed) and `cached` (whether this response reused that
computation), so a caller can tell a stale read from a fresh one.

```json
{
  "report": "advisory-effectiveness",
  "params": {"days": 30, "min_presentations": 3},
  "computed_at": "2026-10-10T23:00:00+00:00",
  "cached": false,
  "data": {"status": "degraded", "store_degradation": {"reason": "..."}}
}
```

`advisory-effectiveness` can answer `{"status": "degraded", ...}` instead
of a scored report — the same gate the CLI's `advisory-effectiveness` and
`generate-advisories` commands use: a degraded advisory file scores a set
that is missing whatever failed to parse, so the route reports the
degradation itself rather than a silently-incomplete measurement.
`learning-candidates` answers the pure aggregator's output plus a `note`
field explaining what it deliberately does not do: no
candidates/decisions file is written (a GET route must not write, and
must not race the Review queue's own reader/writer over that directory),
so there is no `promotion_ready` field and candidate names fall back to
bare item ids rather than the document-store-backed readable name — both
are computed only by `trellis analyze learning-candidates` or the nightly
worker.

The operator UI's **Reports** tab (`src/trellis_api/static/index.html`)
renders this: a report picker populated from `GET /api/v1/analyze`, a
params form typed from each report's `params_schema` — an integer/number
field as a bounded number input, a boolean as a checkbox, an enum field
(`outcome` on the holdout report) as a select, seeded from each report's
defaults — client-side bounds validation before a run request leaves the
browser, `computed_at` and a `cached` badge, scalar fields as cards and
nested structures as collapsible JSON, a degraded-store payload rendered
as a visible refusal rather than folded into the generic card view, and a
fetch failure (including a 422 that still reaches the server, rendered as
its field-by-field message rather than a bare status line) as a visible
error rather than a silently empty panel. Opening the tab populates the
picker and the first report's param form but does not run one — the
operator picks a report and clicks Run.

### `trellis analyze context-effectiveness`

Analyze which context items correlate with task success.

```bash
trellis analyze context-effectiveness [--days N] [--min-appearances N] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--days` | `30` | Days of history to analyze |
| `--min-appearances` | `2` | Minimum item appearances to include |

Shows per-item success rates and flags noise candidates (items correlating with failure).

It is the read-only dry run of `apply-noise-tags`: it reads the event log and
the document store and writes nothing. Beside the demotion gate's verdict it
prints both **citation scopes** side by side, from
`demotion_screen.scope_comparison` in `--format json`:

| Field | Meaning |
|-------|---------|
| `demoted_under_all` / `demoted_under_own_project` | Item ids the gate admits under each scope |
| `demoted_only_under_all` / `demoted_only_under_own_project` | The set difference both ways (the second is empty by construction) |
| `unhelpful_citations` | Unhelpful citations on the screened candidates |
| `unhelpful_same_project` / `unhelpful_foreign_project` / `unhelpful_unknown_side` | The same citations split by side |

The scope is `noise_demotion_citation_scope` (`TRELLIS_DEMOTION_CITATION_SCOPE`,
settings key of the same name; `all` by default). Under `all` every unhelpful
citation is evidence, as before the setting existed. Under `own_project` a
citation is discounted only when the citing pack's
`domain_resolution.resolved` and the item's own
`metadata["domain_resolution"].resolved` are both names and differ. Names are
compared in normalised form (case, and space/underscore/hyphen runs), and two
records whose `raw` names normalise alike are the same project whatever each
resolved to, because the resolver spells a project differently before and
after its name is known. An alias approved between the two records, with
different raw names on each side, still reads as a different project. Either
side unrecorded or `none_*`, or a pack that named no domain, counts as under
`all`: unknown is not evidence of a wrong project, and history carries no
records. Helpful citations are never scoped. The item side is the item's own
document row: a chunk is not read through its parent, and a trace id has no
row, so both read as unknown. Since #1448 a caller can neither write the
item's record nor steer one onto a row: every caller document door refuses
`metadata.domain_resolution`, no caller door may create or rewrite a `capture:`
row (the backfill's selection), and the backfill reads only sweep-shaped rows.
Rows written before #1448 are not covered by that: run the
[record audit](#reserved-capture-ids) before switching `own_project` on.
Each `demotion_screen.decisions[]` row carries
`unhelpful_counted` (what the active scope counted), `unhelpful_foreign_project`
and `unhelpful_unknown_side` beside the raw `unhelpful_count`. An item cited
unhelpful whose every unhelpful citation the scope discounted is refused as
`all_unhelpful_citations_discounted`, not `no_unhelpful_citation` (which means
nobody cited it unhelpful); `all` never produces it. The report's
`citation_scope_reads_degraded` counts items whose own document row could not be
read (once per item); each reads as an unknown side, so it counts under both
scopes, and the text output prints the count when it is not zero. An unrecognised
env or stored value resolves to `all` with a warning naming the variable or
setting, never the value; `trellis admin settings set` refuses one.

**A lifted demotion is not re-demoted on the same evidence**
([#1456](https://github.com/ronsse/trellis-ai/issues/1456)). For an item named by
a `CONTENT_TAGS_NOISE_LIFTED` event ([`trellis curate lift-noise`](#trellis-curate-lift-noise)),
every unhelpful citation whose feedback event is dated at or before the item's
latest lift is not counted, under either scope; citations after the lift count
as any other, so new evidence can demote it again. A citation is dated by the
earlier of its event's `occurred_at` and the payload's own `timestamp_utc` (a
missing or unparseable stamp falls back to `occurred_at`), because
`admin reconcile-feedback` (and `worker curate --reconcile-first`) re-emits a
JSONL row the event log lacked with `occurred_at` set to the replay time, and
pre-lift feedback replayed after a lift must not read as new evidence. Only an
event that carries unhelpful ids dates a pack's citations, so a later re-grade
of the pack without them does not move the date. A parent's lift covers the
parent (unless its `doc_lifted` is `false`) and each id in its
`lifted_chunk_ids`; a chunk-id lift covers that chunk; a lift's `unfinished_ids`
are not covered. Held-out packs are dropped as before. The cut-off only ever
lowers the counted figure. Each decision carries `unhelpful_predate_noise_lift`
and `unhelpful_predate_foreign_project` (those also foreign-project, so under
`own_project` `unhelpful_counted` = `unhelpful_count` −
`unhelpful_predate_noise_lift` − (`unhelpful_foreign_project` −
`unhelpful_predate_foreign_project`)), and `scope_comparison` the pre-lift total; an item refused only because of the cut-off
(counting its pre-lift citations would have admitted it under the same scope,
or every unhelpful citation predates the lift) reads
`citations_predate_noise_lift` in `refused_by_reason`. The report's
`noise_lifts_read` counts the lift events read for the window, and
`noise_lift_scan_truncated` / `noise_lift_scan_covered_since` say when that read
hit its cap (5,000, newest first), in which case a lift before
`covered_since` may be missing and its item's earlier citations were counted;
the text output says so. With no lift event in the log the admitted list, the
writes and every pre-existing report field are what they were before.

Switching to `own_project` noise-tags fewer items from then on, so more are
served. It never un-tags an item already tagged `signal_quality="noise"`:
`apply_noise_tags` stays a dumb writer, and re-screening existing tags is a
separate action an operator would have to approve.

### `trellis analyze token-usage`

Analyze token usage across CLI, MCP, and SDK layers.

```bash
trellis analyze token-usage [--days N] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--days` | `7` | Days of history to analyze |

Shows total tokens, average per response, breakdown by layer and operation, and over-budget alerts.

### `trellis analyze cost`

Estimate **Trellis's cost overhead** — the dollar cost of the context
Trellis injects into agent turns. This is the "what does memory cost on
top of my agent bill?" number.

```bash
trellis analyze cost [--days N] [--model claude-opus] \
    [--price-per-mtok 3.0] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--days` | `7` | Days of history to analyze |
| `--model` | `claude-sonnet` (or `TRELLIS_COST_MODEL`) | Consuming model for input pricing; resolves to the longest matching key, so `claude-opus-4-8` → the `claude-opus` family while `claude-sonnet-4-6` → its own key (a family is no longer one price) |
| `--price-per-mtok` | model table (or `TRELLIS_COST_PRICE_PER_MTOK`) | Explicit input price override, USD per 1M tokens |

Prices the `response_tokens` of every `TOKEN_TRACKED` event (emitted by
`get_context` / `get_lessons` / the other MCP macro tools) at the
consuming model's **input** rate — those injected tokens land in the
agent's next prompt. The **token count is exact**; the **dollar figure is
an estimate** (the ~4-chars/token counter, and an operator-owned price —
`price_source` in the output says which input won: explicit / env /
model-table / default — an id matching no key prices at the
`claude-sonnet` default and says so as `default_fallback`, rather than
implying a match). Table prices were verified against Anthropic's published
list on **2026-09-04**; they drift, so treat the number as an operator-owned
assumption and override it when it matters. It reports the *absolute* overhead in tokens and
dollars, not a ratio: Trellis never sees the agent's own generation, so
compare `overhead_dollars` against your provider's input-token bill for
the same window to get the overhead fraction. Local models (Ollama) price
at `--model local` → $0.

**JSON output (abridged):**

```json
{"period_days": 7, "overhead_events": 28, "overhead_tokens": 34800, "model": "claude-opus", "price_per_mtok": 5.0, "price_source": "model_table", "overhead_dollars": 0.174, "by_operation": [{"operation": "get_context", "layer": "mcp", "calls": 20, "tokens": 30000, "dollars": 0.15}], "estimator": "estimate_4_chars_per_token"}
```

### `trellis analyze value`

Read-only value density of what was served: the share of injected tokens a caller
went on to cite, by strategy, item type, namespace, intent family and graph
selection. Also `GET /api/v1/analyze/value`.

```bash
trellis analyze value [--days N] [--model M] [--price-per-mtok P] [--format text|json]
```

`useful_token_fraction` is the pessimistic, explicit-only metric: tokens an agent
named in `record_feedback`, over every token injected into an attributed pack. It
is a lower bound, because feedback is voluntary and an uncited item is not an
unhelpful one. Two additive, report-only blocks sit beside it. Neither is merged
into that fraction, and no existing field changes when they are present.

**`implicit`** reads two signals that need no verdict:

- **Fetch.** `PACK_ITEMS_FETCHED` (written by the MCP `get_items` tool) joins to a
  served row by `(pack_id, item_id)`, using `served_item_ids` only, since
  `requested_item_ids` also holds ids that were omitted or not found.
  `fetched_items`, `fetched_tokens` and `fetched_token_fraction` (over every
  injected token in the window's flat packs, which is a wider population than the
  headline's attributed packs) say how much was fetched, and `fetched_unjudged_tokens`
  how much of that nobody graded: the part of the unjudged tail this signal reaches.
  `fetched_unjudged_token_share` is that over `unjudged_tokens`, which also counts
  every token of every flat pack nobody graded, so it is not a share of the
  headline's unjudged tokens and reads far lower than one would be.
  A fetch that cannot join is counted, never dropped: `fetch_unjoined` is the sum of
  `fetch_unjoined_no_pack`, `fetch_unjoined_pack_not_in_window` (a pack outside the
  window, or a held-out one) and `fetch_unjoined_item_not_served`. The fetch
  ratios are withheld below `min_attributed_packs` (`fetch_suppressed_reason`).
- **Agreement.** For items both fetched and graded, `p_helpful_given_fetched` sits
  beside the base `p_helpful` over all graded servings, with the counts that
  produced them (`fetched_graded_servings`, `graded_servings` and their helpful
  counts). Both are `null` below `min_fetch_overlap` (30) fetched-and-graded
  servings, with `agreement_suppressed_reason: "below_min_fetch_overlap"`.
- **Re-retrieval.** `re_retrieved_packs` counts packs followed by another
  `PACK_ASSEMBLED` in the same `session_id` within
  `re_retrieval_window_minutes` (30, inclusive; `RE_RETRIEVAL_WINDOW_MINUTES` in
  `trellis.retrieve.pack_value`). A pack with no `session_id` cannot be tested and is
  counted apart in `packs_without_session`. `get_lessons` rows are not context
  retrievals and are in neither count. This is a weak, pack-level hint: a
  second retrieval may mean the first was not enough, or that the task changed.

**`by_tier`** splits injected, helpful, unhelpful and unjudged tokens and item counts
by how the row was served: `body`, `pointer` or `unknown`. The tier is read off
the payload and never inferred from rank. A row is a `pointer` when its
`selection_reason` is `disclosure_pointer` or its pack has `index_mode: true`. It
is a `body` when the pack recorded that graduated disclosure ran (`disclosure.mode`)
with no index mode and the row carries no pointer stamp. Otherwise it is `unknown`:
a pack from before `disclosure` was recorded, or a sectioned or `get_lessons` pack,
whose payload has neither key. Sectioned and `get_lessons` rows are bodies by
construction (neither path applies disclosure), so a large `unknown` bucket from
them is unrecorded, not ambiguous, serving. Pointers still count as served tokens, so `by_tier` shows how much
of the unjudged tail is pointers.

A held-out pack is in none of this: every `PACK_ASSEMBLED` read goes through
`drop_holdout`, the withheld arm's outcome is never read, and nothing is split by
arm. A fetch that names a held-out pack lands in
`fetch_unjoined_pack_not_in_window`.

**These blocks are never demotion evidence.** A fetch is a positive hint about one
item, and the absence of a fetch is not evidence that the item was unhelpful;
demotion requires evidence of unhelpfulness, never the absence of evidence of
helpfulness. So nothing in `learning/`, the classifiers, `apply_noise_tags`, the
demotion gate, promotion or precedents reads them, and `analyze trend` does not
carry them. `tests/unit/retrieve/test_pack_value_implicit.py` pins this: only
`pack_value`, the CLI and the API route may name the new surface.

**The ignored verdict (report-only).** `record_feedback` can name a served item
in `ignored_item_ids`: read and not used, which is not a claim that it was
noise. It is counted *inside* the unjudged bucket, so no existing number moves:
`ignored_tokens` is the part of `unjudged_tokens` a grader named ignored, with
`ignored_token_fraction` (over injected tokens) beside it, `ignored_tokens` on
every `by_*` axis cell, `ignored_items` / `ignored_tokens` on each `by_tier` row
and `ignored_servings` / `ignored_per_serving` on each `by_graph_selection`
and `by_graph_seed_namespace` bucket (the text tables print it as "of which
ignored"). Verdicts are unioned
over every row naming the pack and ranked helpful > unhelpful > ignored >
unjudged, the rule the report already used for helpful against unhelpful, so
an id named helpful anywhere is never counted ignored. The population is the
headline's (attributed packs); a pack graded with ignored ids only is not
attributed and is counted in `pack_targeted_ignored_only`.
`useful_token_fraction_judged` keeps its `helpful / judged` denominator;
`useful_token_fraction_judged_with_ignored` is `helpful / (judged +
ignored)`, the conditional over every token a grader said anything about.
`feedback_rows_with_ignored_field` counts the rows whose payload carries the
key at all. The writer omits it when it has no ids, and no row from before
the field existed carries it, so a zero means "not recorded", not "none
ignored"; such a row reads as zero ignored and is otherwise read as before.
The ignored ids are read by a collector private to `pack_value`, never by
`collect_pack_verdicts`, so replay and the learning readers are unchanged, and
the demotion gate, noise tagging, promotion, advisories and replay do not read
it (`tests/unit/analyze/test_yield_reports_ignored.py`).

### `trellis analyze judged-outcomes`

Read-only join from each judged memory operation to what followed it.
`MEMORY_OP_JUDGED` records the system's own decision (a classification label, a
distillation `keep` or `discard`); this follows its `subject_ref.ref_id` into the
packs that later served that memory (`PACK_ASSEMBLED.injected_items[]`) and the
per-item verdicts graders gave those packs (`FEEDBACK_RECORDED`).

```bash
trellis analyze judged-outcomes [--days N] [--limit N] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--days` | `30` | Days of history to analyze, for all three event types |
| `--limit` | `5000` | Max events scanned per event type |

Each judged row lands on one rung — `never_served`, `served_ungraded`,
`graded_uncited`, `cited_unhelpful`, `cited_helpful`, or `unservable` for a
subject no pack can serve (a distillation `discard` refs a session) — reported
per `op_type` × `decision`. Only servings at or after the judgment count; the
`*_any_order` fields drop that constraint. A document subject also matches its
own `<id>#chunk-N` servings, while a chunk subject matches only itself.

**Ignored (report-only).** An id named in `ignored_item_ids` (read and not
used, not a verdict of noise) moves no rung, rollup or gate reading. Each cell
adds `named_ignored`: rows below cited whose subject a grader named ignored in
a pack that served it at or after the judgment, split as
`graded_uncited_ignored` and `served_ungraded_ignored` (a pack graded only with
ignored ids stays unattributed, so its servings stay `served_ungraded`). A
cited row is never counted ignored: helpful > unhelpful > ignored, the rule
`analyze value` applies. The report also gives
`feedback_rows_with_ignored_field` (rows carrying the key at all; the writer
omits it when it has no ids), `pack_targeted_ignored_only` and
`ignored_stray_citations` (ignored ids their pack never served). The text
output names a cell's ignored rows only when it has some.

The **Phase 1 gate** asks for more than 500 graded rows per 30 days, where graded
means joined to an outcome. `gate_verdict` is decided on rows cited after their
judgment; `gate_readings` lists every looser reading, so `fails_strict_reading`
means a looser count would have passed. When a scan truncates, rows older than
the evidence start are dropped and rates use the covered window.

### `trellis analyze memory-yield`

Read-only yield per **creation path**: of the documents created in the window,
how many were served, graded helpful or unhelpful, served but never graded, and
never served. It decides nothing; a path with many writes and few helpful
servings is where trimming would pay.

```bash
trellis analyze memory-yield [--days N] [--limit N] [--format text|json] [--no-meta-trace] \
    [--capture-breakdown [--capture-threshold F] [--capture-max-docs N]]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--days` | `30` | Window for document creation and for every event scan |
| `--limit` | `5000` | Max events scanned per event type; truncation is reported in `scan` |
| `--no-meta-trace` | off | Skip the meta-trace; the run then writes nothing |
| `--capture-breakdown` | off | Add the `capture_breakdown` block (below); off, the output is unchanged and the key is absent |
| `--capture-threshold` | `0.90` | Cosine floor of the breakdown's near-duplicate predicate |
| `--capture-max-docs` | `5000` | Most session-capture documents probed for duplication, newest first |

The universe is document-store parent rows whose `created_at` is in the window;
a `<parent>#chunk-N` serving is credited to its parent. The path is the
`requested_by` of the earliest `MEMORY_STORED` or successful creating
`MUTATION_EXECUTED` (`evidence.ingest`, `precedent.promote`, ...) for the
document id, else `source_system:<metadata.source_system>`, else `unknown`;
each row's `basis` says which. Servings are `PACK_ASSEMBLED.injected_items[]`
rows per `(pack_id, item_id)`, flat and sectioned; held-out packs and their
feedback are dropped and counted in `limits`. An item named both helpful and
unhelpful counts in both and in `mixed`. `limits` also counts feedback with no
item ids (so `served_ungraded` is not read as unhelpful), stray citations, and
servings of items not created in the window, by item type.

**Ignored (report-only).** An id named in `ignored_item_ids` (read and not
used, not a verdict of noise) is counted beside helpful and unhelpful and folded
into neither: `ignored_servings`, `graded_ignored` (items with at least one),
`tokens_ignored`, and `served_ungraded_ignored` (the part of `served_ungraded`
a grader named ignored), on every path, trace and capture row (`cross` cells
carry `ignored_servings` and `graded_ignored`). As helpful and unhelpful
already do here, each claim counts on its own: an id named helpful by one row
and ignored by another counts in both, and `mixed` stays helpful-and-unhelpful.
Ignored ids are unioned per pack over every row, an ignored-only row included;
that row still counts in `feedback_without_item_ids`, which is unchanged.
`limits.feedback_with_ignored_field` counts the rows that carry the key at all
(zero means not recorded, not none ignored) and
`limits.ignored_stray_citations` the ignored ids a pack did not serve, apart
from `stray_citations`. Nothing that acts on feedback reads these fields.

A trace's `trace-summary:<id>` document is a document row, counted under the
embed worker's path (`worker:embed-traces`, or `source_system:trellis-trace`
when its creation event fell outside the scan).

The `traces` block is a second view: traces whose `created_at` is in the window
(the newest `--limit` of them; `traces.truncated` says when more exist), how
many were served, graded helpful, unhelpful, mixed, served ungraded and never
served, overall and by `outcome.status` (`success`, `failure`, `other`). A
trace is credited only through the two forms whose id names it: its
`trace-summary:<id>` document or vector row (`servings_by_form.trace_summary`)
and its `trace:<id>` Activity node (`graph_activity`). Precedents and extracted
entity nodes are not credited to traces. The block is not added to `totals`:
`servings_counted_as_documents` counts the summary servings a document row
already owns, and only the rest leave `limits.unattributed_servings`. A trace
recorded before the window is out of scope even when its summary was written
inside it.

The opt-in `capture_breakdown` block is a second view of the
`worker:session-capture` row (its `totals` equal that row; a capture whose
creation event fell outside the scan sits under `source_system:claude-code` and
is not in it). It carries the per-path counts split two ways, plus the 3x3
`cross` (created, served, servings, helpful/unhelpful servings and grades):

- `by_session_kind`: `subagent`, `top_level`, `unknown`. Read from the capture
  worker's `metadata.subagent`; a document without it falls back to whether
  `metadata.session_id` begins `agent-` (the sub-agent transcript name);
  `session_kind_basis` counts which field decided. Document text is never read.
- `by_duplication`: `near_duplicate`, `singleton`, `unchecked`.
  `embedding_close_pairs` shares the pair predicate (`_candidate_pairs`:
  stored-embedding cosine at or above `--capture-threshold`, one top-20 `query`
  per document) with `trellis analyze near-duplicates`, but loads vectors in
  its own loop (one `get` per id, no archived/superseded/noise filter), so
  unlike near-duplicates the population includes archived, superseded and
  noise documents. It is restricted to the capture documents in the window, so
  a neighbour from another path never makes a capture a duplicate. The newest
  `--capture-max-docs` (at least 1) are probed. `unchecked` means the partners
  are unknown: no vector store, no usable embedding, the document's own
  neighbour query raised (`neighbor_queries_failed`), or beyond the bound. A
  document whose query raised is still `near_duplicate` when another
  document's probe paired it. `duplication` reports `probed`, `over_bound`
  (both 0 without a vector store), `no_embedding`, `neighbor_queries_failed`
  and `probes_saturated`. Counts are a lower bound: a `singleton` may have a
  missed partner because each probe is top-k, or because the partner is older
  than the newest `--capture-max-docs`. `--capture-threshold` must be finite
  with 0 < t <= 1; a bad value or bound exits 2 in either format.
  `duplication` also counts pairs and connected-component clusters whose
  members share one `metadata.session_id` (`same_session`), name several
  (`cross_session`), or include a member with none (`unknown_session`).

The block reads the vector store (`get` and `query` only) and emits counts and
fixed labels, never ids, titles or session ids.

### `trellis analyze pack-scenario`

Read-only export of served, graded packs as `EvaluationScenario` YAML for
`trellis analyze pack-quality --scenarios`; see
[pack-quality-evaluation.md § Scenarios from served packs](pack-quality-evaluation.md#scenarios-from-served-packs).

```bash
trellis analyze pack-scenario --pack-id <id> [--pack-id <id> ...] [--out FILE] [--force] \
    [--limit N] [--format text|json] [--no-meta-trace]
```

Unknown, held-out, intent-less and sectioned packs are refused, and an
existing `--out` is kept unless `--force`; either way nothing is written and
the exit is `2` in both formats.

### `trellis analyze unanswered-intents`

Read-only list of the **requests whose packs keep being graded as failures**:
what agents ask for that the memory does not hold. It decides nothing and
changes no serving.

```bash
trellis analyze unanswered-intents [--days N] [--limit N] [--top N] [--min-unanswered N] \
    [--examples N] [--redact-intents] [--group-by intent|domain|family] \
    [--format text|json] [--no-meta-trace]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--days` | `30` | Window for the pack and feedback scans |
| `--limit` | `5000` | Max events scanned per event type; truncation is reported in `scan` |
| `--top` | `20` | Most groups listed; the rest are counted in `limits.groups_beyond_top` |
| `--min-unanswered` | `2` | Hide groups with fewer unanswered packs; counted in `limits.groups_hidden_below_min` |
| `--examples` | `3` | Most recent unanswered pack ids listed per group |
| `--redact-intents` | off | Replace each intent key and label with `intent:<12 hex>`, a SHA-256 digest of the key; a domain or family key is left as is |
| `--group-by` | `intent` | Grouping key: `intent`, `domain` or `family` (see below); any other value exits 2 on every `--format` |
| `--no-meta-trace` | off | Skip the meta-trace; the run then writes nothing |

Each `PACK_ASSEMBLED` (held-out packs and their feedback dropped and counted)
is joined to the `FEEDBACK_RECORDED` rows naming it, from both feedback
families: by payload `pack_id`, or for a governed row without one by a
`target_id` that is a scanned pack. A row's verdict is its `success`, else
`rating >= SUCCESS_RATING_THRESHOLD`; the latest row with a verdict decides,
and packs graded more than once, or inconsistently, are counted in `limits`.
A pack is **unanswered** when that verdict fails; a pack no verdict names is
**ungraded**, never unanswered.

Packs group on their `intent` text case-folded, with punctuation and
whitespace collapsed, so `Rotate the widget?` and `rotate  the WIDGET` are one
line, while a paraphrase is a separate line (no embeddings, no model).
`intent_family` is not keyed on: it is a coarse keyword bucket. Packs with no
intent text group under `(no intent)`. Each group reports packs, graded,
unanswered, answered, ungraded, unanswered packs split into
`unanswered_empty` (served nothing), `unanswered_named_unhelpful` (a served
item was named unhelpful) and `unanswered_not_named_unhelpful`, mean rating
of the deciding rows, first and last seen, domains, intent families and
example pack ids. Groups sort by unanswered count, then recency.

A second split of the unanswered packs, which with `unanswered_empty` sums to
`unanswered` in every group and in `totals`, separates a precision problem from
a retrieval miss, as far as feedback can: `unanswered_helpful_cited` (at
least one served item is named helpful, the pack still graded below the
threshold; an upper bound on partly answered packs, not a count of them, since
a grader can name one tangential item helpful in an off-topic pack), with
`unanswered_helpful_cited_single` counting those that name exactly one served
item helpful, and
`unanswered_none_helpful` (items served, none named helpful). Helpful ids are
the union over every row naming the pack, as unhelpful ids are, so a later
governed grade, which carries no item ids, does not erase an earlier row's; an
id the pack did not serve never counts. Two `limits` counters flag
grading anomalies: `answered_without_helpful` (answered packs where no served
item is named helpful, including every pack graded only through the governed
family) and `decided_success_contradicts_rating` (deciding rows whose `success`
is not what their `rating` gives at the threshold, which
`PackFeedback.from_agent_signal` allows when a caller sends both, and when a
rating derived from an even split of cited ids is `0.5`). The verdict still
reads `success` first.

A third split, independent of both, counts the served unanswered packs where
a grader named a served item in `ignored_item_ids` (read and not used, not a
verdict of noise): `unanswered_named_ignored` and
`unanswered_not_named_ignored` per group, `totals.unanswered_named_ignored`.
Ignored ids are unioned over every row naming the pack, as helpful and
unhelpful ids are, and a pack can be in all three splits at once.
`limits.feedback_with_ignored_field` counts the rows that carry the key at all,
so zero reads as "not recorded". The fields are report-only.

Because agents rarely word a request the same way twice, intent grouping can
leave almost every group with one pack. `--group-by domain` keys on the
pack's recorded `domain` (a pack with none groups under `(no domain)`, counted
and never dropped); `--group-by family` keys on the intent family the
deterministic rule set assigns to the intent text, loaded exactly as
`trellis analyze intent-families` loads it (the shipped rules, or
`retrieval.intent_families` in `config.yaml`, where a malformed block is a
`ConfigError`); a pack with no intent takes the fallback family. The payload's
legacy `intent_family` field is never the key. In both modes the label is the
key itself, since a domain or family name is not user content, so no intent
text is printed, and each group adds `distinct_intents`, the number of
distinct normalised intents in it, so a reader can tell one need asked often
from many needs sharing a bucket. The report adds `group_by`. With the default
`--group-by intent` neither key appears, and the output is unchanged.

The label is the latest raw intent, cut to 80 characters. It is the asker's
own text, so share output only with `--redact-intents`; a digest of a short,
guessable intent can still be confirmed by hashing a guess.

JSON keys: `window_days`, `since`, `min_unanswered`, `top`, `redacted`,
`groups`, `totals`, `limits`, `scan`, plus `group_by` when it is `domain` or
`family`.

### `trellis analyze pack-judge`

Offline relevance judge for served pack items, and the report that measures it
against agent feedback. **Shadow only.** Nothing it writes feeds serving, tags,
demotion or promotion: AGENTS.md's rule is that demotion requires evidence of
unhelpfulness, so a judge's label is not evidence until a measured agreement floor
holds, and the calibrate phase is how that floor is measured. It lives under
`analyze` because both phases read the event log and the document store and write
nothing to either.

```bash
trellis analyze pack-judge --out judged.jsonl [--since DATE] [--until DATE] [--days N] \
    [--limit N] [--scan-limit N] [--model-id LABEL] [--format text|json]
trellis analyze pack-judge --judged judged.jsonl [--since DATE] [--until DATE] [--days N] \
    [--min-graded N] [--model-id LABEL] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--out` | (judge phase) | JSONL file to append to. Exactly one of `--out` and `--judged` is required |
| `--judged` | (calibrate phase) | JSONL a judge run wrote |
| `--since` / `--until` | | Window bounds, ISO-8601 (UTC if naive); `--until` is exclusive |
| `--days` | `30` | Window length when `--since` is not given |
| `--limit` | `0` | Judge phase: stop after this many attempts (`0` = no cap). Items an agent graded are judged first, so a cap spends calls where calibration can use them |
| `--scan-limit` | `5000` | Max events scanned per event type; the newest are kept, and the report states when a scan truncated |
| `--model-id` | route's model | Label written on each row and part of the resume key; required when the route names no model (exit `2`, under either format), so two unnamed endpoints never share a key. In the calibrate phase it selects which judge's rows to use |
| `--min-graded` | `30` | Calibrate phase: refuse below this many agent-graded items the judge answered |

**Judge phase.** Reads `PACK_ASSEMBLED` rows in the window, drops held-out packs
with `drop_holdout` (a held-out pack served nothing), loads each injected item from
the document store and asks the model one versioned question (`PROMPT_VERSION`,
`pack-judge/v1`): is this item relevant and useful for this intent? The reply is
parsed strictly as `helpful`, `unhelpful` or `unsure`; anything else is recorded as
`unparsed`, never coerced. One row per `(pack_id, item_id)` is appended and flushed
as it is judged:

| Field | Meaning |
|-------|---------|
| `pack_id`, `item_id` | The served pair |
| `label` | `helpful`, `unhelpful`, `unsure`, `unparsed` or `unjudgeable` |
| `reason` | For `unjudgeable`: `missing` (no stored row), `pack_egress_withheld` (a route not declared local, and the pack served a document labelled above `internal` or one the gate could not read), `egress_withheld`, `empty`, `no_intent`. Null otherwise |
| `model`, `reported_model` | The configured label, and the model name the endpoint answered with |
| `prompt_version`, `judged_at`, `item_tokens` | Version of the question, UTC instant, estimated tokens served |

No intent text, item text or excerpt is written to the file, to the report or to a
log. The command writes no event, no mutation and no document or vector row, and
the module takes no event log to write to. A rerun skips every pair already
answered in the file for the same `prompt_version` and `model`, so an interrupted
run resumes. An `unjudgeable` pair is not skipped: a missing document can appear
and a route can become local, so the next run asks about it again, after the pairs
never tried, and a changed outcome supersedes the old row (a reader keeps the last
row for a key; an unchanged outcome adds no row). A failed model call or document
read writes no row (the pair is retried next run) and exits `5`, logging the
exception's type and never its message; five consecutive failed calls abort the run
with the rows written so far kept.

**Egress is per pack.** The pack's intent goes to the model with every item, and it
names what the session was asked to do, so a pack that served a document labelled
above `internal` (or one the gate could not read) is withheld whole from a route not
declared local: every item in it is written `unjudgeable: pack_egress_withheld` and
none is sent. A declared-local route sends everything, as before.

**Calibrate phase.** Joins the judged rows to `FEEDBACK_RECORDED`
`helpful_item_ids` / `unhelpful_item_ids` through `trellis.feedback.pack_rows`, the
same typed reader every feedback surface uses (a helpful grade beats an unhelpful
one for the same pair). Over the agent-graded items the judge answered it reports:

- the confusion matrix (agent rows by judge columns, including `unsure`);
- overall agreement, where `unsure` counts against the judge;
- agreement on the unhelpful side, the share of agent-unhelpful items the judge also
  marked unhelpful. This is the harder target, because reflexive helpful grades make
  the helpful side cheap. It is withheld, with the reason, below 10 agent-unhelpful
  items;
- Cohen's kappa over the items the judge committed on (`unsure` is an abstention and
  is left out of kappa). Kappa has the same floor as `--min-graded`, counted over
  those committed items: below it `kappa` is null and `kappa_unavailable` says why,
  so 30 graded items of which 28 are `unsure` print no kappa;
- coverage, judged tokens over injected tokens;
- the token-weighted useful fraction the judge implies over **all** judged items,
  beside the agent-graded lower bound over the same judged-token denominator.

Fewer than `--min-graded` overlapping items (`insufficient_graded_overlap`), no
judged rows for the prompt version (`no_judged_rows`), or a file holding rows from
more than one model with no `--model-id` to choose (`ambiguous_judge`) returns a
typed refusal with no kappa and no agreement figures. A refusal exits `2`, and `--format` never changes an exit
code.

**Pointing it at a local model.** The client is built by the router, never by this
command. Give `pack_judge` its own tier and route it there, so the endpoint and the
`local` declaration apply to this one consumer and not to the other six:

```yaml
llm:
  provider: openai                     # the parent block: every other consumer keeps it
  model: gpt-4o-mini
  api_key_env: OPENAI_API_KEY
  tiers:
    local_judge:
      base_url: http://localhost:8000/v1   # any OpenAI-compatible server
      api_key_env: PACK_JUDGE_API_KEY      # a non-empty value; a local server ignores it
      model: my-local-model
      local: true                          # your statement that content stays on this host
  routes:
    pack_judge: local_judge
```

`local: true` and `base_url` sit on the tier because the same keys on the parent
`llm:` block would declare every consumer local and send them to that endpoint,
lifting the egress gate for every one of them.

Set `PACK_JUDGE_API_KEY` (or whatever `api_key_env` names) to any non-empty value.
`trellis admin llm-routes` shows the resolved route without building a client.
Without `local: true` the route is not local and a pack that served a document
labelled above `internal` is recorded as `unjudgeable: pack_egress_withheld` instead
of being sent. See "Keeping labelled content off a hosted model" below.

### `trellis analyze trend`

Read-only weekly series: one row per ISO week, oldest first, composed from the
analyze readers that already exist rather than re-derived. Each reader is run once
per week over that week's window (start inclusive, end exclusive: the readers'
`until` is inclusive, so each week is read up to one microsecond before the next
week starts and an event on a boundary counts once), so a
week-scale regression, such as subagent retrieval adoption falling across a few
days, shows up as a row instead of hiding inside a 30-day average. Builds are
carried alongside, so a change reads as a segment boundary.

```bash
trellis analyze trend [--weeks N] [--until YYYY-MM-DD] [--limit N] [--format text|json|markdown]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--weeks` | `8` | ISO weeks to report, `1` to `26` |
| `--until` | now | End of the window: an ISO date (taken as midnight UTC, exclusive) or timestamp |
| `--limit` | `5000` | Max events scanned per event type, per week |
| `--format` | `text` | `text` (compact table), `json` (a `TrendReport`), or `markdown` (a page with YAML `title:` frontmatter and GFM tables) |

The week holding `--until` is the current week and is marked `partial: true`;
every other row covers a full Monday-to-Monday week.

| Metric | Composed from |
|--------|---------------|
| Pack value (useful, unhelpful and unjudged token fractions) | `summarize_pack_value`; `null` below its floor of 5 attributed packs |
| Serve attribution (attribution rate, cited share) | `summarize_serve_attribution` |
| Judged outcomes (rung counts, `cited_share`) | `summarize_judged_outcomes`; the Phase 1 gate verdict is not restated per week |
| Capture rejection rate | `summarize_write_health`, restricted to capture surfaces (`is_capture_surface`); the same command-level definition as the headline rate |
| Retrieval adoption | `summarize_retrieval_adoption`; `null` below its floor of 10 sessions |
| Follow-up retrieval | new scan: sessions with at least two `PACK_ASSEMBLED` rows over sessions with at least one, plus the `retrieval_phase` distribution; rows with no `session_id` are counted in `packs_without_session`, never dropped |
| Precedents served | new scan: served items under `precedent://learning/`, and helpful over served among them; zero is reported as `0` |
| Builds | `write_provenance` on each served `PACK_ASSEMBLED`: per-build `version`, `commit`, `first_seen`, `last_seen`, and per week the commits that served; a null commit stays null |
| Graph shape | `analyze_graph_shape`, once, as of `generated_at`: semantic-edge share (every edge kind outside `PROVENANCE_EDGE_KINDS`) and isolated-node share |

Two omissions are stated in the report (`omitted[]`) rather than left silent:
`loop_health` is point-in-time (each loop's latest run and the tuner's live
pending-proposal count cannot be rebuilt for a past week), and tag coverage has no
reader in the library.

**The holdout outcome is sealed and is not read here.** Every `PACK_ASSEMBLED` read
goes through `drop_holdout` (via `join_pack_events_with_coverage` or the composed
readers), nothing is split by holdout arm, and the module imports nothing from
`trellis.analyze.holdout` and never touches `CAPTURE_SESSION_PACKS` outcome or
covariate fields (`tests/unit/analyze/test_trend.py` pins both). The markdown page
opens with a paragraph saying so. Treat the figures as leading indicators only.

**Edge effects.** A pack graded in a later week does not join in the earlier week's
window, so the most recent full week reads low on grading until feedback catches up.
A session that straddles midnight on a week boundary is counted in the week of each
of its packs. A scan that hits `--limit` marks that week `truncated: true` and lists
a note in `truncation_notes`; the report `status` becomes `truncated`.

**Exit codes**, identical for every `--format`: `0` ok, `2` on an invalid `--weeks`
or `--until` (JSON emits `{"status": "error", "message": ...}`), `5` when any week
or the graph row is truncated. The route is `GET /api/v1/analyze/trend` with
`weeks`, `until` and `limit` query params (admin scope, 60 s cache like every
report), and the same payload as `--format json`.

### `trellis analyze intent-families`

**A measurement, not a change to learning.** The learning key is `(intent_family,
item_id)`, and the live `intent_family` comes from `normalize_intent_family`: six
data-platform keyword rows that fall back to `general_context`. A software intent such
as "fix flaky test" lands in a data-validation family on the substring "test", and
"review PR" lands in `general_context`. This command relabels the window's served
packs under a software-work family set and reports whether helpfulness separates by
family, offline and read-only. **Serving and learning still use the legacy key**: no
code that scores, serves, tags or promotes imports the new module, its command or its
route, or names the `intent_families` config key
(`tests/unit/test_intent_families_import_rule.py` pins the allowed importers, one
direction only), and changing the key is a decision for after the readout.

```bash
trellis analyze intent-families [--days N] [--since DATE] [--until DATE] [--limit N] [--format text|json|markdown]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--days` | `30` | Window length, at least `1` |
| `--since` | `--days` before the end | Start of the window: an ISO date or timestamp (UTC); wins over `--days` |
| `--until` | now | End of the window |
| `--limit` | `5000` | Max events scanned per event type |
| `--format` | `text` | `text` (a table), `json` (an `IntentFamilyReport`), or `markdown` (a page with GFM tables) |

**The rules.** `trellis.learning.intent_families` holds an ordered rule list; each rule
names a family and word-boundary keywords or phrases (matched case-insensitively, a
phrase tolerating any whitespace between its words), and **the first rule that matches
wins**. `latest` does not match `test`, `redeploy` counts as `ops`. No match is the
fallback family, `general`. The shipped families are `review` (including merging a
pull request), `bugfix` (a defect noun, a fix verb or a regression), `performance`,
`refactor`, `investigate`, `data` (the old data-platform intents kept together), `docs`,
`maintenance` (dependencies, bumps, upgrades), `ops` (deploy, CI, infrastructure),
`test`, `feature`, `design` and the fallback. Past tenses and inflections ("refactored",
"fails", "documented") land where the bare verb does. Order matters where an intent
could land in two, and each decision is pinned in the classifier table
(`tests/unit/learning/test_intent_families.py`): a verb naming the work (`review`,
`fix`) outranks the object it works on, so `investigate` precedes `data` ("debug the SQL
query" is an investigation); `regression` precedes `performance`, which precedes the
other `bugfix` rules ("performance regression" is a bug, "optimize the planner" is
performance); `docs` precedes `design` ("write the design doc" is a document, and so
are "release notes" and a "pre-release checklist", while "cut the release" is `ops`);
`implement` precedes `design` ("implement the RFC" is the work, not the plan); and a
building verb (`add`, `write`) comes last. Nouns that are common in this codebase and
say nothing about the work ("mutation", "audit", "new") are not keywords, and neither are
the bare words "dependency", "upgrade", "plan", "error" and "failure", which are as often
the object of a feature or a test as a bug or an upkeep task ("add dependency injection",
"add error handling", "retry on failure"): only phrases that name the work count
("update dependencies", "plan the", "errors in", "test failure"). Every match
records the rule id, so the report can show why an intent landed where it did.

A deployment replaces the shipped set in `config.yaml`:

```yaml
retrieval:
  intent_families:
    fallback: general          # optional; default "general"
    rules:                     # ordered; the first match wins
      - id: ship.deploy        # unique; lowercase letters, digits, "_", ".", "-"
        family: ops
        keywords: [deploy, "roll out", rollback]
```

The block replaces the defaults whole; it does not merge. **A malformed block raises
`ConfigError`** (a CLI exit of `5`, HTTP `409`) and never reads as the shipped rules:
a non-mapping or empty block, no `rules`, an unknown key, a rule without `id`, `family`
or keywords, a blank or over-64-character keyword, more than 500 rules or 50 keywords in
a rule, a repeated or reserved (`fallback`) rule id, or a name that is not a lowercase
slug. The message names a position (`rules[3]`) or a count and never a value or a key
you typed, since a config line can hold a credential by accident. A valid block is
compiled once and reused for an identical block.

**The report**, per new family: packs, graded packs (a rating, or feedback citing
items, names the pack), helpful and unhelpful citations, the helpful rate, its
interval, the mean pack rating over packs that carry one (a `feedback_id` recorded twice
counts once) and the top matched rule ids. **Citations join as `analyze value` joins
them**: a cited id counts only if the pack served it, an item cited both ways is
helpful, and an id the pack never served is counted apart as `cited_not_served` (per
family and report-wide), in no rate. The rate keeps its citation weight (total helpful
over total judged citations), but its **interval resamples packs, not citations**
(`interval_method: "pack_bootstrap_95"`: 2,000 resamples of the family's graded packs
with replacement, a fixed seed, the 2.5th and 97.5th percentiles), because the citations
of one pack are not independent; a Wilson interval over them would be several times too
narrow. Report-wide: packs
served, packs analysed (those carrying item rows, as in `analyze value`), sectioned
sectioned packs (`sectioned_packs_excluded`: they carry no per-item rows and are not
analysed), the share that fell to the fallback family, a legacy-by-new cross-tab of pack counts, and how
many packs' stored `intent_family` stamp differs from the legacy family recomputed
here. **A family's rates are withheld below 20 graded packs**, with the reason stated
beside it (`withheld_reason`); an uncited item is not an unhelpful one. A good report has
few packs in the fallback and helpful rates that differ between families; a bad one
leaves most packs in the fallback. Read an interval as a hint about which families to
open and read, not as a test: intervals that do not overlap are not a separation, and
the interval does not account for comparing several families at once.

**No intent text is printed**, on any format: intents are private corpus text and the
report gets published, so it carries counts, family names and rule ids only
(`tests/unit/learning/test_intent_families_report.py` seeds a sentinel intent and
asserts it absent). Every `PACK_ASSEMBLED` read goes through `drop_holdout`, so a
held-out pack and the feedback naming it are dropped; nothing is split by holdout arm
and no session outcome is read.

**Exit codes**, identical for every `--format`: `0` ok (an empty window is a report
with `empty_reason` set, not an error), `2` on an invalid `--days`, `--since` or
`--until` (JSON emits `{"status": "error", "message": ...}`), `5` when a scan hit
`--limit` (the report `status` is `truncated`) or the config block is malformed. The
route is `GET /api/v1/analyze/intent-families` with `days`, `since`, `until` and
`limit` query params (admin scope, 60 s cache like every report), and the same
payload as `--format json`.

### `trellis analyze session-repeats`

Read-only measurement for #1208: how often a later pack of one session serves a near-duplicate sibling (a different id, MinHash-similar text at the pack builder's own threshold) of an item an earlier pack already served, beside exact repeats, chunk siblings, fresh and unreadable items, with estimated tokens per class (`trellis analyze session-repeats [--days N] [--window-minutes M] [--format text|json] [--no-meta-trace]`; held-out packs dropped, text output carries counts and an opaque session handle only, and it changes no serving).

### `trellis analyze near-duplicates`

Read-only count of stored documents that say the same thing in different words. Ingest dedup is an exact content hash plus character-trigram MinHash (Jaccard 0.85), both lexical, so a reworded fact passes them. This pairs whole documents whose stored embeddings have cosine at or above each threshold (default 0.90 and 0.95) and splits the pairs into *lexical* (the shipped ingest MinHash predicate, a default `MinHashIndex` over full content, already catches them) and *paraphrase residue* (it does not), with the documents in a residue pair, connected-component clusters and the largest one, a breakdown by `metadata.source_system` (else the doc id before the first `:`), and a sample of pair ids with their cosine.

```bash
trellis analyze near-duplicates [--threshold 0.90 --threshold 0.95] [--max-docs N] [--neighbors K] [--format text|json] [--no-meta-trace]
```

- **Population.** `list_documents(include_chunks=False)`, newest first, up to `--max-docs` (default 5000; a hit cap is reported with the store's total). Each document lands in one class: archived, superseded, noise, unreadable (non-text content), no embedding, unusable embedding, or embedded. Only embedded documents are paired, and every other class is counted.
- **How embeddings are read.** The `VectorStore` ABC has no enumeration, so each document's vector is fetched with `get(doc_id)` (vector rows are keyed by doc id) and used as the probe of one `query(top_k=--neighbors)` (default 20). Neighbours outside the population are discarded and the cosine is recomputed from the two fetched vectors. Cost: `n` gets, `n` queries (a full scan each on SQLite) and at most `n × k` cosines; no all-pairs loop. MinHash signatures are computed only for documents in a candidate pair.
- **Probe saturation.** The vector store also holds chunk rows and other item kinds, and a document's nearest rows are often its own chunks, so a small top-k can be spent entirely on rows the report discards. No query filter can exclude them: the embed hook writes `doc_id` on every row, chunks included, and the only chunk-specific keys (`parent_doc_id`, `chunk_index`) are present on chunks rather than on documents, which a one-key equality filter cannot invert. The report counts instead: `neighbor_hits_returned` and `neighbor_hits_outside_population` (totals over all probes), `probes_saturated` (the query returned a full top-k and its last row is outside the population, or inside it with a recomputed cosine still at or above the lowest threshold), and `probes_with_no_population_neighbor` (every returned row other than the document itself was outside the population). When more than a tenth of embedded documents' probes are saturated a note says to raise `--neighbors`.
- **What it cannot tell.** Whether a residue pair is the same fact or an update, correction or contradiction; whether merging would help outcomes; anything about unembedded documents; pairs a bounded top-k probe did not return (every count is a lower bound). The thresholds are uncalibrated. The report carries these as `cannot_tell`.
- **Read-only.** It writes nothing, emits no event and builds no `MutationExecutor`; with `--no-meta-trace` the stores are byte-for-byte unchanged. The exit code is the same on both formats. Both formats print document ids in the sample, never document text. It changes no serving.

### `trellis analyze replay`

Read-only counterfactual over the window's already-served packs: the same
`PACK_ASSEMBLED` and `FEEDBACK_RECORDED` events priced under a different serving
policy. Nothing it prints changes what any pack serves, and a held-out pack, with
the feedback naming it, reaches no count in any arm. The width arms
(`--excerpt-max-chars`, `--body-items`, `--max-items`, `--no-refill`) re-run the
budget walk; `--class-prior` and `--graph-selection` are removal-only and count
servings per `(pack_id, item_id)`. The `PACK_ASSEMBLED` table rows for
`injected_items[]` and `budget_trace[]` describe what each reads.

**Session dedup.** The width arms, `--authority-rank`, `--feedback-prior` and `--affinity-boost`
carry `session_dedup_note`, empty unless the policy changes the form of at least
one serving (a body the pack served is a pointer under the policy, or a pointer
the pack served gets a body; a wider `--body-items` does the second) and at
least one replayed pack withheld items by session dedup (a `rejected_items[]` row with reason `session_dedup` or
`session_dedup_pointer_repeat`). Replay cannot rebuild a session's dedup state:
what a later pack in a session withholds depends on the form earlier packs served
each item in, which such a policy changes. For those sessions the counterfactual's
items and tokens are an estimate and can be off in either direction (a later pack
may withhold what the replay counts as served, or serve what it withheld). A
pointer given a body would be suppressed in later packs, so the replay
over-counts. A body made a pointer would no longer be suppressed, so a later pack
may bring it back with a body that the replay does not count. A later serving
made a pointer, of an item the session saw only as a pointer, would be withheld
as `session_dedup_pointer_repeat` while the replay counts it. So a lower
`--body-items` can err either way. An empty note is not proof the count is exact. It is also empty
for a session whose deduped pack served nothing, because such a pack earns no
verdict and is not replayed, and for one whose only dedup effect was a pointer
upgraded to a body, because an upgrade writes no rejected row. A
serving the policy only drops or newly admits does not set the note, and the
re-ranking arms count only the deduped packs they replayed. The note's three
counts are bodies made pointers, pointers given bodies, and deduped packs. The
text output prints the note when it is set; `notes` is unchanged.

**Authority-rank arm.** `trellis analyze replay --authority-rank [--days N]
[--format text|json]` prices turning on `authority_rank_mode`
(`TRELLIS_AUTHORITY_RANK_MODE`, settings key `authority_rank_mode`, values
`off`/`on`, default **off**, risk `caution`), the post-fusion boost described
under `authority_rank` in the `PACK_ASSEMBLED` table. Over flat, attributed,
non-holdout packs it re-scores each served row as `rrf_total` (times its
`content_floor_penalty`) times the multiplier the default config gives the row's own
`document_form`, `node_role` and `signal_quality` (`boosted_by_signal` counts
weighted signals only); every unserved candidate
keeps its recorded `rejected_items[].relevance_score` and a multiplier of 1.0.
It re-sorts the pool, re-runs the `max_items` cut and the token walk, and
treats the first `disclosure.body_items` admitted items as bodies. A pack is
re-run only when, at multiplier 1.0, that reproduces the recorded order,
admission and pointers; otherwise it counts under `unmodelled_reasons`
(`index_pack`, `already_boosted`, `no_rrf_score`, `candidate_unscored`,
`order_not_reproduced`, `pointers_not_reproduced`, plus the shared walk tags).
It reports, per `(pack_id, item_id)` serving: `packs_order_changed`,
`packs_without_boost`, `boosted_servings` and `boosted_by_signal`,
`body_to_pointer` / `pointer_to_body` / `served_now_dropped`, `newly_served`,
and `helpful_up` / `helpful_down` / `unhelpful_up` / `unhelpful_down` (dropped
< pointer < body). Limits, also in `notes`: an unserved candidate is never
re-scored, because the event records no attribution fields for it (status-quo
bias: a boosted candidate the original walk turned away is never lifted);
a newly served item is unjudged; a newly admitted item past the body line is
counted a pointer; served token cost after re-pricing is not reported; and
sectioned packs are not replayed. It combines with no other option (exit `2`).

**Feedback-prior arm.** `trellis analyze replay --feedback-prior [--days N]
[--format text|json]` prices turning on `feedback_prior_mode`
(`TRELLIS_FEEDBACK_PRIOR_MODE`, settings key `feedback_prior_mode`, values
`off`/`shadow`/`on`, default **off**, risk `caution`), the post-fusion
multiplier described under `feedback_prior` in the `PACK_ASSEMBLED` table.
Over the same flat, attributed, non-holdout packs and the same reproduction
checks as the authority-rank arm (plus `already_adjusted` for a pack built
with either prior on), it multiplies every candidate in the recorded pool by
its factor, served or not, because the prior keys on `item_id` alone. **No
leakage:** each pack is scored only on verdicts and fetches recorded strictly
before its own `PACK_ASSEMBLED` and inside the 90-day window before it, never
on its own grades, while the outcome counts use its own grades. It reports
coverage (`servings_with_evidence` of `servings`, `packs_with_evidence`,
`candidates_with_evidence`), `packs_order_changed`, `servings_moved_up` /
`servings_moved_down`, `servings_demoted` / `servings_promoted` (served
`(pack_id, item_id)` pairs whose factor is below / above `1.0`, the ratio to
read before enabling), `helpful_` and `unhelpful_gained_body` /
`_lost_body` / `_dropped` (disjoint: `_lost_body` is a body that became a
pointer, `_dropped` a serving no longer admitted at all, from a body or a
pointer), `unjudged_dropped`, `newly_served`, and
`tokens_before` / `tokens_after` / `token_delta` (a body at its walk charge, a
pointer at its recorded or label cost), so cost reads beside benefit. A newly
served item is unjudged, and a capped evidence scan is named in `notes`. It
combines with no other option (exit `2`).

**Affinity arm.** `trellis analyze replay --affinity-boost [--session-boost F]
[--project-boost F] [--days N] [--format text|json]` is **report-only**: no
serving flag exists. It prices ranking a session capture higher when it comes
from the pack's own session (default `1.5`, the feedback prior's ceiling) or its
own project (default `1.15`, one plus the authority boost's default weight);
both factors multiply when both hold, a boost must be finite and above `0`, and
`1`/`1` reproduces the baseline. Over the same packs and reproduction checks as
the feedback-prior arm (same `unmodelled_reasons`), it re-scores every recorded
candidate, re-sorts, and re-runs the `max_items` cut, the token walk and
graduated disclosure. *What each side reads:* the pack's session is its
`session_id`, **chosen by the caller** (`get_context(session_id=)` and its REST
and SDK twins); no event records the Claude Code session a caller ran in, so an
own-session match exists only for callers that pass that session's id. The
pack's project is the project its `domain_resolution` record names (only a pack
that requested a domain has one), else its `project` stamp (stdio MCP only).
A candidate is a capture when its id, or a chunk id's parent, is under
`capture:`; its session is `metadata.session_id`, trusted only on a row
`is_sweep_shaped_capture` accepts, and its project the one its own
`domain_resolution` names, compared as the demotion citation scope compares
them. Both are read from the document store **as it is now**, once per parent:
`rejected_items` records no metadata and the store keeps no history. Unknown on
either side never counts as a match. *What cannot be replayed:* a candidate
withheld before the walk (session dedup, noise, archived, superseded, class
prior) is not in the pool, and a capture newly admitted was never shown, so it
is unjudged. It reports coverage (`packs_with_session`, `packs_with_project`
with `packs_project_from_domain_resolution` / `_stamp`, `candidates`,
`capture_candidates` with `_with_session`, `_with_project` and `_unresolved`,
`own_session_candidates`, `own_project_candidates`, `packs_with_match`);
`baseline` and `counterfactual`, each with `items`, `body_items`,
`pointer_items`, `tokens` and `helpful_` / `unhelpful_` / `unjudged_items` and
`_tokens` (a cited pointer counts in its verdict's items but its tokens are
unjudged, as in the width arms); `packs_order_changed`;
`own_session_cut_to_served` / `_served_to_cut` and the `own_project_` pair (a
capture matching both counts in both); `newly_served`; `body_to_pointer` /
`pointer_to_body`; and `session_dedup_note`. Coverage decides whether the arm
can answer anything: with no pack carrying a `session_id` that equals a
capture's, the own-session figures are zero by construction. It combines with
no other arm (exit `2`), and `--session-boost` / `--project-boost` without it
exit `2`.

```bash
trellis analyze replay --entity-requires-description [--class-prior] [--days N] [--format text|json]
trellis analyze replay --min-distinct-words N [--entity-requires-description] [--class-prior]
```

**Relevance cutoff (`--relevance-cutoff`).** Prices the default-off collect-seam
gate in `trellis.retrieve.relevance_cutoff`:

```bash
trellis analyze replay --relevance-cutoff [--semantic-min F] [--semantic-ratio R] [--days N] [--format text|json]
```

*Native scores.* Each candidate's `score_breakdown` carries `native_<strategy>`,
the score its strategy produced before fusion: for `semantic` the vector store's
similarity (higher is closer; its range depends on the backend), for `keyword`
the absolute BM25-style rank (a corpus statistic), and for any other strategy its
`relevance_score` at the collect seam. A non-finite score (NaN, inf) is never
recorded; the key is omitted. Dedup merges every copy's keys onto the
winner, and RRF and MMR keep them beside their own keys, so an item two
strategies returned carries both. They reach `PACK_ASSEMBLED.injected_items[]`
inside `score_breakdown` and each `rejected_items[]` row as `native_scores`. They
are telemetry: nothing reads them to score, order or render, and the public path
drops them.

*The gate.* `relevance_cutoff_mode` (`TRELLIS_RELEVANCE_CUTOFF_MODE`, settings
key `relevance_cutoff_mode`) is `off` (default), `shadow` or `on`; an
unrecognised value warns and resolves to `off`. Floors are env-only and have no
default: `TRELLIS_RELEVANCE_CUTOFF_SEMANTIC_MIN` (absolute) and
`TRELLIS_RELEVANCE_CUTOFF_SEMANTIC_RATIO` (0-1, a fraction of the pool's best
`native_semantic`); with both set the higher floor wins, and with neither the
block reads `status: "unconfigured"` and nothing is cut. The ratio floor applies
only when the best finite `native_semantic` is above zero (ArcadeDB with a
non-cosine similarity returns `-distance`, always `<= 0`); otherwise it is
skipped and the block reads `ratio_skipped: "non_positive_best"` (or
`"no_semantic_score"`). An item with no finite semantic score is never cut. An item is cut only when
every strategy that returned it is a configured axis (today only `semantic`) and
it is below the floor; at least three candidates always survive (`min_keep`).
The gate runs after noise, archived, supersession and the class prior, on flat
and sectioned packs. It does not run on public-only packs (`_build_public`):
they are uncut under every mode and their event has no `relevance_cutoff` block. `on` records each cut as `below_relevance_cutoff` (with
`estimated_tokens`), counted by the pack's withheld line, and lists the cut items
in `pack.metadata["relevance_cutoff"]["cut_items"]` so a later section can offer
them as nearby. `shadow` cuts nothing. Both add a `relevance_cutoff` block to
`PACK_ASSEMBLED` (`cut_count`, `cut_tokens`, `threshold`, `best_semantic`,
`kept_by_min_keep`); `off` adds no key. A held-out pack stays blind, as with the
class prior; its event keeps only the configuration (`mode`, `semantic_min`,
`semantic_ratio`), never the outcome or an item id. The ratio floor is
discontinuous at a best of exactly `0`: skipped there, applied in full for any
positive best. An item another strategy returned counts as returned by it even
when that strategy's score was non-finite (no native key), by its declared
`source_strategy` / `strategy_source`.

*The evidence exemption.* `relevance_cutoff_evidence_exempt`
(`TRELLIS_RELEVANCE_CUTOFF_EVIDENCE_EXEMPT`, settings key of the same name) is
`off` (default) or `on`, resolved env > settings > `off`; an unrecognised value
warns and resolves to `off`. With the cutoff in `shadow` or `on`, an item the
floor fails is kept when the feedback prior's evidence ledger (the same reader
as `feedback_prior_mode`, whatever that mode is: helpful citations plus
weighted fetches against unhelpful ones, 90 days, held-out packs dropped)
holds net positive evidence for it: positive evidence above unhelpful (an
unhelpful grade counts against it), from at least two distinct packs
(`MIN_POSITIVE_PACKS`; a pack that graded the item helpful and also fetched it
counts once), so a single fetch never exempts (`evidence_exempts` in
`trellis.retrieve.relevance_cutoff`). The evidence is global: it is not tied
to the intent of the pack being built. The ledger is read at most once per pack
build, shared with the prior, and only when something failed the floor. The
order is: the floor picks the failing ids, exempted ids are then kept and count
toward `min_keep` first, and `min_keep` restores the best of the rest. An
exempted item is not in `cut_items`, not recorded as `below_relevance_cutoff`
and never listed in the nearby section. The `PACK_ASSEMBLED.relevance_cutoff`
block gains `evidence_exempt` (`state`, `count`, `item_ids`, and per id the
`helpful` / `unhelpful` / `fetched` counts); in `shadow` it names what `on`
would exempt, and `cut_items` is then what `on` would still cut. A failed or
capped evidence read exempts nothing and says so in `state`. A held-out pack
keeps only the configuration, gaining `evidence_exempt_mode: "on"`. Public-only
packs are never gated, so the setting changes nothing there. Off adds no key and
reads no evidence. `trellis analyze replay --relevance-cutoff --evidence-exempt`
prices it: each pack is judged only on evidence recorded before its own
assembly, within 90 days and excluding its own grades and fetches, and the
report adds `exempt_restored_servings` (split helpful / unhelpful / unjudged by
that pack's own verdict, with tokens) and `exempt_newly_cut_servings` (a
serving the `min_keep` order now cuts). Like the live provider, it counts a
grade or fetch only when that pack's own `PACK_ASSEMBLED` also falls inside
the 90 days, and it reads the evidence under the live scan limit (20,000
events). A truncated evidence read is reported in `evidence_state` and leaves
those counts at zero. The replay cannot price the self-feeding effect: it sees
only the fetches made while the exemption was off, and an exempted item, once
served, invites more.

*The nearby section.* `nearby_section` (`TRELLIS_NEARBY_SECTION`, settings key
`nearby_section`) is `off` (default) or `on`; an unrecognised value warns and
resolves to `off`. It renders only when the cutoff ran in `on` and cut
something; otherwise no key is added to the pack, its markdown or
`PACK_ASSEMBLED`, so `off` (or `on` without a cut) is byte-identical to a build
without it. The cut items are grouped by `content_tags.domain`, else
`source_system`, else item type; largest group first, ties by label. Only what
the pack could have served is listed: a cut item that the structural filter,
the meta-activity filter or session dedup would have rejected is left out, as
is an id containing a backtick or a non-printable character or longer than 128
characters; the block counts these per reason in `not_listed`
(`structural_filter`, `meta_activity_filter`, `session_dedup`,
`unlistable_id`). The cutoff's own `cut_items` and `rejected_items` are
unchanged. Labels and titles are put on one line and stripped of backticks; `\ * [ ] < >` are backslash-escaped, as is `_` where it could open or close emphasis (so `pack_builder.py` keeps its spelling), and the text is cut
to 60 characters. At most 5 groups and 5 ids per group are listed, and the
whole section stays within 200 estimated tokens: when the first group alone is
over, its trailing ids (then its titles) are dropped until it fits, keeping at
least one id. What a cap left out is counted. After the items and before the
advisories, the pack formatters render:

```
## Nearby (below the relevance cutoff, not shown)
- **domain: billing**: 3 items, ~240 tok: "Invoice retry"; "Dunning rules". `id1` `id2` `id3`
- **source: wiki**: 1 item, ~80 tok. `id4`
*Open a group with one call: `get_items(item_ids=[<a group's ids>], pack_id="<pack id>")`.*
```

The block (`groups[]` with `label`, `count`, `estimated_tokens`, `titles`,
`item_ids`, `ids_left_out`; plus `item_count`, `estimated_tokens`,
`listed_item_ids`, `groups_left_out`, `items_left_out`, `not_listed`,
`section_tokens`, and the rendered text at `markdown`) is at
`pack.metadata["nearby"]` on flat and sectioned packs. `PACK_ASSEMBLED.nearby`
records the same block without `markdown`. The server renders the text once;
the core formatters (MCP, CLI) and the SDK formatters (`trellis_sdk._format`,
used by `TrellisClient`, `AsyncTrellisClient`, the hooks and the skills) all
print that `markdown` string. The REST pack responses (`POST /packs`,
`POST /packs/sectioned`) carry the block as a top-level `nearby` field (the
same keys, `null` when the pack has none), which is where the SDK reads it;
`trellis retrieve pack --format json` emits the same `nearby` key and the text
mode prints the section after the items. The
section is not charged to `max_tokens`, like the advisories. A
`PACK_ITEMS_FETCHED` naming the pack and a listed id joins as fetch evidence for
`feedback_prior_mode` (verdicts still join only to served items), and
`analyze value` counts it as `fetch_joined_nearby` rather than
`item_not_served`. Exclusions: a public-only pack is never cut, so it never
carries the section; a held-out pack's metadata and event are replaced, so
neither carries the section or a listed id; and while the holdout is live a
served pack with no items (session dedup can empty one) drops the block from
its metadata, markdown and event, so it reads like a held-out pack.

*The replay.* Floors come from the flags, else the env vars. Per served
`(pack_id, item_id)` the report counts `helpful_removed`, `unhelpful_removed`
and `unjudged_removed` with their tokens and `tokens_removed`. Each pack's pool
is its served rows plus the rejected rows that carry `native_scores` and whose
reason arises at or after the cutoff stage (`POOL_REJECTION_REASONS`: the cutoff,
dedup, semantic dedup, structural and meta-activity filters, session dedup,
content floor, `max_items`, `token_budget`). Rows removed earlier (noise,
lifecycle, sensitivity, class prior) never reached the live gate and are left
out; an unknown reason is left out and counted as `excluded_unknown_reason`.
A rejected row without native scores cannot join, so a ratio floor can sit lower
than live. `kept_by_min_keep` counts served items `min_keep` restored. A pack with no native score on any row predates
them and counts as `unpriced_servings`. Refill is not modelled: tokens are gross.
It combines with no other arm, and `--semantic-*` without `--relevance-cutoff`
is refused (exit `2` under every `--format`).

**Substance arms.** Two removal-only arms price withholding title-only stubs:

| Option | Withholds a served item when |
|--------|------------------------------|
| `--entity-requires-description` | it is a graph entity (`item_type` `entity`) whose node, as it was when the pack was served, has no `description`, or only a blank one |
| `--min-distinct-words N` | its served text has fewer than `N` distinct words (`N` >= 1) |

Each reports what `--class-prior` reports: `served`, `removed` and `unresolved`
tallies of servings and tokens, split into helpful, unhelpful and unjudged items
by the pack's feedback (an item cited both ways is helpful), plus which rule
removed what and how many servings two rules both removed (counted once). They
combine with each other and with `--class-prior`; they refuse to combine with the
width arms or `--graph-selection` (exit `2`, JSON `{"status": "error", ...}`, the
same for every `--format`, and the message names the flags, e.g. `--max-items`),
because a removal arm that also re-ranked would not
be one. `tokens` are gross, not a repriced pack: replay does not say which
candidate the freed budget would have admitted.

**As served or current state.** Neither predicate is recorded in `PACK_ASSEMBLED`:
`injected_items[]` carries no description flag and no served text (the event
holds only a content hash), so the stores answer, on two bases that the report
names (`judged_on`, and a note repeats them):

* **Graph entities are judged as served.** The graph keeps SCD history, so each
  node is read at the pack's own `PACK_ASSEMBLED.occurred_at`
  (`GraphStore.get_node(..., as_of=...)`, a method every built-in graph backend
  implements and the graph contract suite pins). A stub that gained a description
  after it was served is judged as the stub it was, and counts as removed. A node
  with no version at that time, because it was minted afterwards or hard-deleted
  (`delete_node` purges every version), is `unresolved`.
* **Documents are judged on current state.** The document store keeps no history,
  so the word arm reads a document's `content` as it is now. A document edited
  since the serving answers for a different row; one removed since is
  `unresolved`.

| Predicate | `judged_on` key | Basis | Reads |
|-----------|-----------------|-------|-------|
| `--entity-requires-description` | `entity_requires_description` | `as_served` | the graph node's `description` property at the pack's time: `None`, empty and whitespace-only all count as none; `name`, `title` and `comment` do not rescue it |
| `--min-distinct-words N` | `min_distinct_words.entity` | `as_served` | an entity's served text at the pack's time (its `description`, else `name`, else `title`, mirroring the graph strategy) |
| `--min-distinct-words N` | `min_distinct_words.document` | `current_state` | the document's `content`, for any other item |

When the `PACK_ASSEMBLED` or `FEEDBACK_RECORDED` read hit its scan limit (5000
events per type), the report says so in a note, with the point where its evidence
begins: the oldest events fell outside every count.

The word count is the content floor's (`count_substance_words`) over the text cut
at the default excerpt width: case-folded, so `Alpha alpha ALPHA` is one word;
punctuation is not part of a word; a path or URL is one unit; CJK and Thai
characters count one each. An `observation` is exempt from the word arm, as it is
from the floor, and is counted under `exempt_from_min_distinct_words`.

A serving whose store row cannot be read (the node has no version at the serving
time, the document is gone, the store is unavailable or raises) is counted under `unresolved`, with
`unresolved_entity_description` / `unresolved_min_distinct_words` per rule. It is
never counted as removed or kept. The output names counts only, never item text.

### `trellis analyze holdout`

Read-only analysis of the pack holdout experiment (`TRELLIS_PACK_HOLDOUT_RATE`,
see the [`PACK_ASSEMBLED` payload](#pack_assembled-event-payload)). It reads `PACK_ASSEMBLED`,
`capture.session_packs` and `capture.sweep_completed` and writes nothing, not
even a meta-trace.

```bash
trellis analyze holdout [--days N] [--until ISO] [--rate R] [--outcome NAME] [--itt] \
    [--by-commit] [--operational] [--permutations N] [--bootstraps N] [--power-sims N] [--planned-mde X] \
    [--planned-n N] [--settle-hours H] [--seed N] [--limit N] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--days` | `60` | Window length; a task belongs to the window by its first pack |
| `--until` | now | Window end, ISO-8601 (naive is UTC) |
| `--rate` | the single rate present | The `holdout_rate` to analyse; several rates in the window without it exit `2` |
| `--outcome` | `log1p_turns` | `log1p_turns`, `prs_created`, `log1p_tokens`, `commits`, or the guardrails `log1p_commits` and `any_commit` |
| `--itt` | off | Keep usage-limit cut-offs (the first sensitivity analysis) |
| `--by-commit` | off | Add `by_commit`, a per-build table of the analysed tasks with each arm's outcome mean and the served-minus-withheld difference, builds under 5 withheld tasks pooled as `other`; descriptive and non-decisive, with no interval or p-value, and no other figure changes |
| `--operational` | off | Report only what shows the experiment is running, reading no outcome value; see [`--operational`](#operational-mode) |
| `--permutations` | `10000` | Within-stratum permutations for the two-sided p-value |
| `--bootstraps` | `4000` | Stratified bootstrap replicates for the 95% CI |
| `--power-sims` | `600` | Simulated experiments per power estimate |
| `--planned-mde` | `0.33` | Planned MDE in outcome units (the pre-registration's) |
| `--planned-n` | `114` | Planned analysed tasks (the pre-registration's) |
| `--settle-hours` | `3` | Hours a completed capture sweep must follow a task's latest join before the task counts as finished |
| `--seed` | `20261004` | Seed for every random draw, so a report reproduces |
| `--limit` | `5000` | Max events scanned per event type; with `--operational` it is refused (exit `2`), since that mode pages to completion |

<a id="readout-seal"></a>
**The readout seal.** The experiment is blind only while nobody reads an
outcome, so the outcome is sealed by code. `TRELLIS_HOLDOUT_READOUT_AFTER` is an
ISO-8601 date or timestamp (naive is UTC). Unset or blank, nothing is sealed
and the command behaves as it always has. Set, every surface that computes an
outcome-derived figure (the per-arm means, the estimate, the interval and
p-value, and `--by-commit`'s per-build means) refuses until that instant, and
answers normally from it on; a read at exactly the horizon is open. The gate
is `require_readout_open()` in `trellis.analyze.holdout_gate`, called before
any event is read for a figure, so the refusal carries the horizon and the fact
that the outcome is sealed, and nothing about the arms, their sizes or the
window. It writes no event.

| Surface | Before the horizon | Malformed value |
|---------|--------------------|-----------------|
| `trellis analyze holdout` (with or without `--by-commit`) | exit `3`; `--format json` prints `{"status": "refused", "reason": "outcome_sealed", "horizon": ..., "message": ..., "hint": "trellis analyze holdout --operational"}`; text prints the message. The exit is the same in both formats | exit `5`; the outcome is not read |
| `GET /api/v1/analyze/holdout` | `409`, `code: "holdout_readout_sealed"`, the message naming the horizon; checked before the response cache, so a warm entry cannot answer | `409`, `code: "config_error"` |
| Reports tab (Reports picker, holdout report) | the refusal reads "Failed to run report: ..." with the horizon; the rest of the picker works | the same, with the setting named |
| MCP | no tool reports the outcome | n/a |

A value that is not a date fails closed: the gate raises `ConfigError` rather
than treating it as unset, so a typo withholds the outcome rather than opening
it. REST answers `409`, not `403`, because the Reports tab reads a `403` as an
under-scoped key and would hide the refusal text behind a key banner.
`--operational` is never sealed: it reads no outcome value, and it is the way to
confirm the experiment is running before the horizon. It is a CLI mode; the REST
route and the Reports tab have no operational variant. A new surface that
reports the outcome calls `analyze_holdout_gated`, never `analyze_holdout`, and
`tests/unit/analyze/test_holdout_gate_rule.py` fails until it does. What each
result commits the project to is in the
[decision matrix](../design/holdout-decision-matrix.md).

A unit is a finished sub-agent task (its join names a parent session) whose
first pack is non-empty in its own arm's terms: a withheld row's
`holdout_items` or `holdout_sections` count. Its arm is that first pack's
`holdout` (ITT), and tasks with calls in both arms are counted. The funnel
counts every join that is not a unit, by reason, including first packs from
builds that write no `holdout` key.

The statistic is the stratum-weighted difference in mean outcome, served minus
withheld, with weights `n1*n0/(n1+n0)` over strata of parent session x ISO
week; a stratum holding one arm carries zero weight and is counted. The
p-value comes from permuting arm labels within strata, the 95% CI from a
bootstrap that resamples tasks within each stratum, and power from re-running
the simulation on the analysed outcomes at the realised N. A non-significant
result reads "no effect larger than the MDE detected", never "no effect".

The descriptive block is reported whatever the flag state, and it prints every
figure the pre-registration marks [R]: eligible and analysed tasks per 30 days,
the outcome's within-parent SD, the between-parent share of variance
(bias-adjusted: epsilon-squared, floored at 0), the largest parent session's
share of eligible tasks, packs per task, cut-off share by arm, the served arm's
PR base rate (`pr_base_rate_served`), the analytic MDE at 30, 60 and 90 days
(`mde_by_horizon`: 80% power, t at `N - 2` degrees of freedom, `N` = analysed
tasks per 30 days x days / 30), the N a 10% effect needs (`n_for_10pct_effect`),
and under `sessions` the main sessions with their sub-agent tasks rolled up:
how many reach a retrieval per 30 days, their outcome SD and their MDE at the
same horizons. A main session is dated by when capture wrote its latest join,
and it counts every pack whatever its rate, including those from builds that
write no `holdout` key, where the task figures keep only the analysed rate's.
So the session figures per 30 days divide by the whole window, and the task
figures and the task MDE horizons by the task window (`task_window_since` to
the window end, `task_window_days`): it opens at the window's first row at the
analysed rate unless the newest pack row before the window was already at that
rate, and a note says when it is shorter than `--days`.
It also gives arm counts and binomial checks of the arm ratio
(overall and per ISO week; the pre-registration pauses below p 0.001). A figure
the rows cannot give reads "not measurable: <reason>" in text; in JSON it is
`null` and the nearest `not_measurable` field names the reason. Run with the
flag off, the block is the pre-registration's re-measure and the inference
reads "no withheld arm". The funnel also counts eligible tasks whose capture
reported a pack id it could not parse (`eligible_with_unparsed_pack_ids`),
because their first parsed pack may not be their first call. The non-ephemeral
rule is listed as applied upstream, because capture writes no join for a
session in an ephemeral project. The pre-treatment exclusion drops a task whose
first retrieval came after a stop hook's feedback, read from the join's
`retrieval_timing` (the first retrieval's ordinal among the session's tool
calls, the tool-call count, and whether hook feedback preceded it); the funnel
counts those as `pre_treatment_excluded`. A join written before capture
recorded the timing is undecidable: it stays in, `pre_treatment_unknown` counts
it, and the exclusion reads "partially applied" until none are left (a join is
rewritten with the timing only when its session is parsed again;
[`trellis-session-capture --rejoin-since`](#trellis-session-capture---rejoin-since)
back-fills old ones without a watermark reset, which would re-run distillation;
a back-fill also re-dates each rewritten join, so the main-session rollup, which
windows on the join's `occurred_at`, pulls those old sessions into the current
window). The rule is per session:
an earlier stop's feedback in a multi-prompt session also excludes a later
task's retrieval, which sub-agent units rarely meet. `pre_treatment_hook_feedback_seen`
counts the decided tasks whose session held any hook feedback; zero across
sessions that ran under a stop hook means capture's `HOOK_FEEDBACK_PATTERN`
no longer matches the harness's wording. The rule's other half is applied
from the join's `first_commit_ordinal`: a first retrieval after the session's
first commit is also excluded, and `pre_treatment_excluded_after_commit` counts
those. `no_retrieval` is split into
`never_called`, `errored`, `unparsed` and `empty_answer`, so a transport-failed
`get_context` no longer reads as never called. The post-hoc share is the
fraction of decided tasks whose first retrieval came after hook feedback, after
the first commit or in the last tenth of the session's tool calls; it is `null`
with its reason when no task carries every position.

The report also carries the pre-registered covariate-adjusted permutation as a
secondary analysis, `covariate_adjusted`. It decides nothing: the primary, the
power simulation and the funnel do not depend on it, and its own verdict is
always `secondary_not_decisive`, never the primary's. Capture records the two
pre-treatment covariates in each join's `covariates` block: `brief_chars`, the
length of the first user turn it counts as a person's, and `agent_type_digest`,
a 12-character pseudonymous hash of the sub-agent's type that stays in the
local event log (no text is kept, and the report carries neither the digest nor
an id). The exact specification:

- **Outcome.** The primary's outcome (`--outcome`, default `log1p_turns`), one
  value per analysed task.
- **Subset.** The analysed tasks whose join carries every covariate the
  adjustment needs. The rest are dropped, counted in `n_missing_covariate` and
  never imputed, so `n_used` of `funnel.analysed` tasks are used, and an
  adjusted figure's gap to the primary mixes the adjustment with the subset.
  `unadjusted_same_subset` is the primary's test run on the same tasks' raw
  outcomes, so the gap between the two point estimates is the adjustment
  alone; their p-values and intervals use separate resampling streams and also
  differ by Monte Carlo noise. It is `null` when the fit is refused for too few
  residual degrees of freedom or for no stratum holding both arms.
- **Covariates.** `log1p(brief_chars)` (`brief_length`, pre-registered), and
  that plus the sub-agent type (`brief_length_and_agent_type`, also pre-registered).
  Both are secondary and non-decisive, and each reports `n_used` and
  `n_missing_covariate`, the analysed tasks it fitted and the ones it dropped for a
  missing covariate.
- **Fit.** Least squares of the outcome on one indicator per stratum (parent
  session x ISO week), the covariates and, for the agent type, one indicator per
  level. Types with fewer than 3 tasks pool into a single level first, and the
  most common level (ties broken by digest order, the pooled level last) is the
  reference and is dropped. The
  arm is never a column of the fit, so the residuals do not depend on the
  assignment.
- **Test.** The primary's within-stratum permutation test, with its statistic
  and strata, run on the residuals. It is exact under the sharp null because the
  residuals are the same whichever way the arms are shuffled. The interval is
  the primary's stratified bootstrap of the residual difference with the fitted
  coefficients held fixed, so it ignores their uncertainty and is narrower than
  a refit would give. The text output says so on the Secondary line.
- **Balance gate.** `arm_balance_r2` is the share of the arm indicator's
  within-stratum variance the whole design explains (the drop in its residual
  sum of squares from strata alone to the full design, over the strata-alone
  figure). Above 0.9 the covariates stand in for the arm, the adjusted
  difference is not identified, and the adjustment reads `not_measurable` with
  that reason; `unadjusted_same_subset` is still reported.
- **Other refusals.** `not_measurable` also when no analysed task has the
  covariates, when fewer than 4 residual degrees of freedom remain (tasks used
  less the design's rank), or when no stratum holds both arms. Joins written
  before capture recorded the block stay missing until their session is parsed
  again. A refused fit keeps its `n_used` and `n_missing_covariate`, and the
  text report prints them under its reason; `arm_balance_r2` is `null` unless
  the refusal came after it was computed, and the text line omits it then.
- **Reading the means.** An adjusted run's `mean_residual_served` and
  `mean_residual_withheld` are means of residuals, not of the outcome, and sit
  under no outcome-mean key; `mean_served` and `mean_withheld` are there only on
  the unadjusted run, where they are outcome means.

`--by-commit` adds a descriptive, non-decisive table of how the analysed tasks split across the
builds that served them (`verdict` reads `descriptive, not decisive`), so a reader can judge whether a deploy inside the window
confounds the comparison. It is not a second estimate: no p-value, interval or
verdict per build, and every other figure is what it is without the flag (the
JSON carries no `by_commit` key unless it is passed, and the text table follows
the descriptive block). A task's build is the commit in
`metadata.write_provenance` on its first pack, the first id its join lists,
which is the pack that sets its arm. `build` is the label `analyze health`
gives that stamp in `serve.serving_builds` (`1.0.0 @ <commit>`,
`1.0.0 @ commit unknown`, or `no provenance` when the row has no usable stamp).
Rows are grouped on the commit, so one commit under two versions is one row
labelled with both (`1.0.0, 1.1.0 @ <commit>`) and pooled once; a build with no
commit is keyed by its version. `analyze health` keys on the full
`(version, commit)` pair, so its rows can split a commit that this table joins;
`--operational` keys and labels its rows as this table does, so the two agree on
what a row is. `rows` come in first-seen order, each with `build`, `first_seen`
and `last_seen` (the earliest and latest first-pack times of the tasks counted under
it) and, per arm, `n` and
`outcome_mean`, the mean of the primary's outcome column (`null` for an empty
arm). The rows cover the same tasks as the primary: the analysed set, so cut-offs
(unless `--itt`) and tasks without the outcome are out. A task whose packs came
from more than one build is counted once, under its first pack's build, and also in
`units_spanning_builds`, so the table never sums to more than the analysed
tasks. The commit is the one the build stamped at install, so an editable
install on a moved working tree names the commit it was installed at.

Each `by_commit` row also carries `difference`, the served mean minus the withheld mean of the
tasks it counts, `null` (never 0) when either arm holds none, and `by_commit.verdict` names the
table descriptive and non-decisive: it describes heterogeneity across builds and cannot overturn
or rescue the primary, which averages over the build mix in the window. A build serving fewer than
`pool_threshold` (5) withheld analysed tasks joins one final row named `other`, whose figures and
difference are computed over the pooled tasks, and `pooled_builds` counts the builds in it. The
rows are counts and means of the same tasks as the primary, so `--operational` still prints none
of them.

`parent_concentration` is the one added sensitivity the pre-registration declared before any
outcome was read: how far a single parent session carries the result. It is in every full report
(no flag; it reads no new data), is descriptive and non-decisive, and cannot overturn or rescue
the primary. It reads the primary's analysed tasks, so `--itt` moves it exactly as it moves the
primary, and it draws nothing at random, so no other figure changes. Its keys:

- `top_parent` and `other_parents`: the primary statistic (the stratum-weighted served-minus-withheld
  difference over the parent x ISO-week strata, the same function) on the analysed tasks of the
  parent with the most eligible tasks (the parent `descriptive.top_parent_share` measures; a tie
  goes to the parent met first in the join scan) and on every other parent's. Each carries `n`
  (`served`, `withheld`), `difference` and `reason`.
- `equal_parent_weight`: each parent's plain served mean minus withheld mean, averaged with every
  parent weighted equally (`mean_difference`), over the `parents_both_arms` parents with analysed
  tasks in both arms; `parents_one_arm` counts the parents left out, and `n` counts the included
  parents' tasks per arm. A parent's mean difference does not stratify on the week.
- `note`: the register, as in `by_commit.note`.

There is no p-value, interval or verdict. A figure that cannot be computed is `null` (never 0) with
a `reason`: the primary's own status for the subset (`no tasks`, `no served arm`, `no withheld arm`,
`no stratum with both arms`), `no eligible task`, `no parent with analysed tasks in both arms`, or
`non-finite outcome` (an overflowing outcome value; the figure is null and the report still prints).
No parent session id is reported. The text prints one section after the per-build table, counts
and differences only. A refused read (unsettled window, truncated scan) and a sealed read carry no
`parent_concentration` key, and `--operational` has none.

**Pinned readout and the settled window.** The experiment is read once, at its horizon, with

```bash
trellis analyze holdout --until 2026-12-23T22:47:00Z --days 60 --rate 0.2 --by-commit --limit 20000 --format json
```

`settled_window` says whether that read is complete, and it is checked only when `--until` is
given (`checked: false` otherwise, and the text prints a `window not checked` line; the JSON of
such a read is unchanged). A task whose first pack came just before `--until` is joined
by the first completed capture sweep at or after it, and counts as finished only when a later
sweep ran `--settle-hours` after that join. A sweep that parsed no session and lost some to an
error (`sessions_parsed` 0, `sessions_errored` above 0) settles nothing, in this report and in
`--operational`; a sweep that parsed none and lost none had nothing to do and counts. The window
is also unsettled while any in-window, in-rate task is unfinished, whatever its source: a join
stamped after its source's last sweep (a join-only re-parse, or a long task the second sweep
rewrote) is dropped from the read, so `reason` says so and a later sweep that runs
`--settle-hours` after the latest such join settles it. A join-only re-parse must therefore
precede the settling sweeps. Only sources that wrote an in-scope task (a task with a parent session, in the
window and at the rate, whose first pack is non-empty, served or withheld, and whose join has an
outcome block) are waited on, so a retired source whose tasks are outside the
analysis does not hold the read open, and a stopped source with an in-scope task does, named in
`reason`, at any distance from `--until`. There is no override flag.

Until the window settles the read is refused. The payload is an allow-list: `status` reads
`window not settled`; `window_days`, `since`, `until`, `rate` (as given, `null` when not given),
`outcome`, `itt` and `settle_hours` say what was asked; `planned_mde` and `planned_n` are the
constants; `settled_window` carries `checked`, `settled: false`, `needs_sweep_after`,
`latest_sweep` and `reason`; and one note names `--operational` as the early check. Every other
key (`funnel`, `descriptive`, `by_commit`, `guardrails`, `power`, `inference`,
`covariate_adjusted`, `parent_concentration`, `sessions`, `scan` and the rest) is absent, not `null`. The evidence is
gathered before the check, so the funnel counts and the task units are computed and then
discarded and none of it is published; the rest never runs. The text prints an `INCOMPLETE READ` line,
the time a completed sweep must reach and the note, and no table: `--by-commit` on such a read
prints the refusal. The exit code is `0` either way and does not depend on `--format`.

Why a refusal rather than a read with the figures withheld: who is analysed is decided by whether
a session ended on a usage limit and whether a value exists, and a count of tasks, a rate or a
timestamp moves with how many pack calls a task made, how long it ran and when its join was
written, so listing the keys to blank left each pass a key behind. `tests/unit/analyze/
test_holdout_readout_form.py` pins the allow-list and compares whole payloads of store pairs
that differ in the withheld arm's values, usage-limit flags and missing outcomes, its pack calls
and join times, the timing's tool-call and hook-message counts and an outcome block. The library,
the CLI in both formats and the REST route read them the same, and the same pairs read settled
differ (all but the join-time pair), so the comparison is not vacuous.

The read is not free of behaviour, and three values still move with the store. `needs_sweep_after`
is one timestamp, the latest of the window end (for a source with no sweep after it), each
source's first sweep after the window end plus `--settle-hours`, and the latest unfinished
in-scope join plus `--settle-hours`, so it moves with when the latest unfinished join was
written. `latest_sweep` moves with the sweeps' own times, not with the sessions they parsed.
`reason` carries no count, task id or join time; it moves only with which sources
wrote an in-scope task (and so have to be waited on), the times of the sweeps it names, and whether
an in-scope task is unfinished at all, which adds one fixed clause. Those are the only ways, and
`tests/unit/analyze/test_holdout_readout_form.py` shows a pair that differs only in them.

A join is in scope only if it has an outcome block, and scope reads that block's presence, not its
contents. A missing block can therefore turn a refusal into a full report: a second source with no
sweep whose one in-window task has no block is not waited on, and neither is an unfinished join
that has none. That is accepted. The analysed set never holds a task without a block, so the block
changes who is waited on and nothing the read analyses, and current capture always writes it. A
test pins the flip and names it as accepted.

A checked read whose event scan was truncated (`--limit` cut off the oldest events before the
window start) is refused too, and `reason` gains one fixed clause naming `--limit`, with no count.
Without that, a task making more pack calls could move where the scan stops, and with it which
unfinished task a read sees. Whether a scan truncates still moves with row volume, so that is a
residual: the read turns on whether the cap was reached, not on a figure. Sliding `--until` and
reading `needs_sweep_after` can narrow that pooled timestamp to a few unfinished tasks. It shows no
arm. That was read from the code and not run.

A rate that cannot be resolved (several rates in the window and no `--rate`) still raises its error
before the check, as it does for a settled read. A checked read lists the rates without row counts,
so the message follows the configured rates, not what a task did; which rates it names still
depends on a row existing at that rate. A read with no `--until` does not run the check and keeps
its message with the counts, and is not otherwise changed, and neither is a settled read. The refusal fires for a window the sweeps have not settled, whatever its distance
from the data's last sweep, so it is not a horizon gate, and `--settle-hours 0` settles on one
sweep. With daily sweeps (say at 10:00Z, as an example only) and `--until 2026-12-23T22:47:00Z`,
the first sweep at or after the horizon is the next morning's and the earliest complete read
follows the sweep after it.

A later run of the same command reads the same window: the window is bounded by `--until`, and
`--limit 20000` is the per-event-type scan cap. The scan reads newest first from now and the cap
drops the oldest rows, so a later run reproduces the same pack rows only while `scan.truncated` is
`false`; once enough events accumulate to truncate it, the window start moves and the figures can
change, so raise `--limit`. Joins and sweeps after `--until` are read on purpose, so a task still
running at the horizon appears in a later run once its join is written.

`inference.top_stratum_weight_share` is the share of the estimator's weight (`n1*n0/n` summed over
the strata, not a share of tasks) held by the heaviest stratum, `null` when the primary does not
run. The descriptive block's MDE and N-for-10% size at the analysed `--rate`
(`descriptive.mde_withheld_share`): `(t(.975) + t(.80)) * sd * sqrt(1 / (n * p * (1 - p)))`,
which is the 50/50 `sqrt(4 / n)` at `p = 0.5`. The main-session MDE keeps the planned 50/50 split,
because main sessions pool packs from every rate.

<a id="operational-mode"></a>
`--operational` checks that the experiment is running without opening its
results, so a reader can ask the question before the pre-registered analysis is
due. The outcome-derived figures are never computed, not computed and hidden: the
report is its own model (`mode: "operational"`), with no field that could carry
one.

**The structure.** Operational mode reads the capture joins, the capture
sweeps and, for each join, the one pack row its first pack id names, fetched by
id. It does not scan `PACK_ASSEMBLED`: later packs, the number of packs and the
volume of pack rows never enter the computation, so there is nothing to filter
out of the output. A test enforces this with an event log (`_FirstPackOnlyLog`) that
allows only the join and sweep events and a first pack by id, and raises on any
other event type or attribute. The payloads it hands back are a separate wrapper
(`_GatedLog`) whose join and sweep payloads serve only the keys the report
reads, and refuse the others, including `pop`, `setdefault`, `len`, `repr` and
`==`; `retrieval_results`, `retrieval_errors` and `pack_ids_unparsed` are served
only from a join that names no pack. That bounds what the fixtures read, not the
store: a reader of the events can still read them. Joins and sweeps are paged to completion, so there is no
scan cap and `--limit` with `--operational` is a usage error (exit 2 in both
formats). Joins stamped at one instant are ordered by event id, and
`--by-commit` rows first seen together by row label.

**The rule.** An operational figure depends only on values fixed when a task's
first pack was assembled, and on capture sweep times, which no one task drives.
The first pack's values are its time, its arm draw, its build stamp and rate,
and, from the session's anchor join, the agent type, the brief and covariates
and the two timing flags set before the first retrieval. The anchor is the
earliest join that names a pack, and the earliest of all only when none does:
capture writes a join for any transcript with a turn or a tool call, so a sweep
that lands before the first retrieval writes one that names no pack, and
anchoring on it would lose the task. The anchor is the one read because a later
join for the same session can change the flags, the covariates and the first
pack id; a later join is looked at only while the anchor names no pack, and
only for whether it does. A session with a pack-naming join before the window
start is skipped, so a join written again inside the window cannot bring it in
with other values; so is one whose anchor names no pack when any join of the
session precedes the window, so a pack-free join written again cannot count a
session in a later window. Everything after the first pack is post-treatment and is
never read: later packs, the pack count, a session's length and every outcome
value. Pooling does not make a post-treatment figure safe, because a pooled
count differenced against `eligible_by_arm` across windows recovers it by arm,
so pooled counts of them are absent too. Nothing read is one of those values, so neither one
report nor the differences between reports over several windows (`--until`,
`--days`, or stored nightly output) vary with them. They do vary with when a
join or a sweep was written, as the limits below say.

**One disclosed exception.** Whether a task's join carries an outcome block at
all is read, as presence only: a join without one is dropped before eligibility
(`funnel.no_outcome`), which moves `eligible_by_arm`. Current capture always
writes the block, so such a join comes from an older build. The bound is on the
report, not the store: a reader of the events can still read them.

**Stated limits.** These are not fixed here.

- A session none of whose joins names a pack, or whose first pack has no row,
  has no first pack to anchor on and no arm. It is windowed on its join time
  and counted pooled (`funnel.first_pack_not_found` and the other
  pre-eligibility stages). A join that names no pack is counted only once a
  sweep ran `settle_hours` after it, as the full report admits a join, so a join
  that names a pack and follows within that time replaces it first; one written
  later leaves the session pooled as `no_retrieval` for the nights between
  (`no_outcome` when that join carries no outcome block; a main session's join
  is in no pooled stage).
- A join that names no pack and is too close to a window's end to have settled
  is missing from that night's report. The next window skips it, because the
  session then has a join before its start, so a stored nightly series
  undercounts it. The count is pooled and depends on join time, not on a
  treatment value.
- A task whose first join is written later than the sweep that would admit it
  enters on the first night the join exists, not the night its first pack
  settled. A night asked about again later shows a larger `eligible` only if a
  sweep ran between the first pack's settling time and the join's write. Under
  healthy capture the join is written at the first sweep after the first pack,
  so only a parse or write failure makes it later.
  Three causes are known: a per-session parse error that capture retries at a
  later sweep, a failed join write, and a `--rejoin-since` backfill, which
  stamps the join when it is written.
- A first pack at another rate is counted under `funnel.other_rate`, and a
  later pack at another rate is not read, so it cannot raise the "several
  holdout rates" error that the full report raises. The note for a rate that
  no pack carries then says no first pack was written at it.
- A page or more of joins (or of sweeps) stamped at one instant cannot be paged
  through: this mode refuses (exit 2) where the full report, which reads a
  capped scan, exits 0. The pile carries no arm, and only an imported or
  crafted log reaches it.
- One command line has one exit status across `--format`, not across modes.
  `--limit N` exits 0 on the full report and 2 here, a later pack at another
  rate exits 2 there and 0 here, and a page of joins tied at one timestamp
  exits 0 there and 2 here.

**First-pack admission.** A task is windowed on its first pack's time and
admitted once a completed sweep ran `settle_hours` after that pack. The full
report windows on the first pack too but admits on the latest join, which
capture writes again whenever a session continues, so a continued session moves
the night it counts. The two anchors differ, so operational `eligible`, the
funnel counts and `sessions` can differ from the full report's on the same
night. They are not the same number and neither stands in for the other; the
full report's counts are the preregistered ones. `task_window_since` is the
earliest admitted first pack at the rate, and `task_window_days` runs from it
to the window end.

It keeps `status`, the window and task-window fields, `rate`, `settle_hours` and
`notes`, with no `scan` block and no `effective_window_days`, which describe the
pack scan this mode does not make; the `funnel` stages from
the sub-agent joins admitted on their first pack up to eligibility, without the
join, session, outside-window and unfinished counts, and without the cut-off,
outcome-missing, analysed, post-hoc, hook-feedback-seen and unparsed pack id
counts; the first two `exclusions` (the population and the pre-treatment rule),
without the cut-off one; and `descriptive`: the eligible task count and rate,
`eligible_by_arm`, `arm_ratio` (with its p and the pause-and-fix note), the
top-parent share and `sessions`. The `arm_ratio` populations are `assigned`, the
first pack of each admitted join at the rate, main transcripts and joins with no
outcome block included, which keeps the sample-ratio check; `tasks`, the
eligible tasks; and `assigned YYYY-Wnn`, the first packs by week. No pack row
count is reported: the `rows` block and the `rows YYYY-Wnn` populations are
gone, because packs per task by arm is the input of the recall guardrail.
`sessions` counts main transcripts on their own first pack (`with_first_pack`,
and `eligible` when that pack is non-empty), with no arm and no roll-up of
sub-agent joins. It adds `covariate_coverage`, how many eligible tasks carry
each adjustment's covariates, with no fit. It drops `seed`, `inference`,
`covariate_adjusted`, `power`, `guardrails`, the `outcome` and `itt` echoes, and
from `descriptive` every outcome mean or SD, the MDE and sample-size horizons,
and every count that follows the first pack: analysed tasks, packs per task,
tasks with several packs or both arms, the post-hoc share, and the cut-offs
split by arm. `--outcome` and `--itt` are accepted and change nothing;
`--permutations`, `--bootstraps`, `--power-sims`, `--planned-*` and `--seed` are
validated as for the full report and then unused, so an invalid one exits
alike with and without `--operational`. With `--by-commit`, `by_commit` holds
counts only: per commit the eligible tasks that were `served` and `withheld`,
each under its first pack's build, keyed and labelled as the `--by-commit` table
of the full report keys and labels its rows (one commit stamped under two versions
is one row, named with both). The text and JSON are an inspection aid, not
a pause control: nothing here stops a run.

The guardrails block
(`guardrails`) gives each pre-registered guardrail per arm with its n and no
p-value or verdict: PRs created and any commit (each left out when it is the
primary), log1p commits, tool errors and the re-call rate (tasks whose capture
parsed a second pack id) over the primary's analysed tasks, and the cut-off
rate over every eligible task, cut-offs included. Output is counts and
statistics only, never an id, intent or text. Exit `0` on any report, `2` on an
invalid option or an unnamed choice between rates, in both formats.

### `trellis analyze learning-candidates`

Score the EventLog into learning candidates for human review and write two
artifacts, `intent_learning_candidates.json` and
`promotion_decisions.template.json`. Nothing is promoted here. It is not a pure
read: besides the two files, each run records itself as a meta-Activity in the
graph unless `--no-meta-trace` is passed.

```bash
trellis analyze learning-candidates [--output-dir PATH] [--days N] \
  [--min-support N] [--format text|json] [--no-meta-trace]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--output-dir` | `TRELLIS_LEARNING_ARTIFACTS_DIR`, else `<data_dir>/learning` | Where the two artifacts are written; the directory the Review queue and `curate review-ready` read |
| `--days` | `30` | Days of EventLog history to scan |
| `--min-support` | `2` | Times an item must appear in graded packs, within one intent family, to be scored for that family |
| `--no-meta-trace` | off | Do not record this run as a meta-Activity in the graph |

`--format json` answers `status`, `observation_count`, `candidate_count`,
`candidates_path`, `decisions_template_path` and `candidates`, plus two counts
over that same `candidates` list:

- `by_recommendation_type`: the number of candidates of each
  `recommendation_type` (`promote_guidance`, `promote_precedent`,
  `investigate_noise`), in name order. A type with no candidate is absent, so
  read a missing key as `0`; an empty list gives `{}`. The values sum to
  `candidate_count`.
- `promotion_ready_count`: how many of them pass `is_promotion_ready`,
  the one predicate the promotion-ready digest and `trellis curate
  review-ready` select through (`promote_guidance`, at least one helpful
  citation, no unhelpful one). It equals the artifact's `promotion_ready.count`.

Text output prints the same two: a `By recommendation:` line (only when there
is a candidate) and `N candidates promotion-ready`, with the `review with`
pointer only when `N > 0`.

`candidate_count` includes every `investigate_noise` row, so a large count says
little about promotable knowledge. `promotion_ready_count` narrows it, but it is
not a backlog either: a candidate stays counted after it is promoted, and one a
review would refuse is still counted.

**What `promotion_ready_count` is not.** It counts this run's list, so it moves
with the flags that shape the list: `--min-support` and `--days` decide which
items are candidates at all (a higher floor can only lower it). `--output-dir`
does not change the count; it decides whether the file the review commands read
by default is the one this run wrote. It is also not what `curate
promote-learning` would act on: that plans a promotion for any approved candidate whose type is
`promote_guidance` or `promote_precedent`, whatever its citations.
`curate review-ready` selects the same candidates as `promotion_ready_count`
(its `ready_count`, for the same file), but refuses to approve one whose
precedent already exists or whose item is an `investigate_noise` candidate
under another intent family (unless `--force-contradicted`), so what a reviewer
can approve is at most this count. The auto-promote evaluation is a separate
report with its own floors (by default 5 helpful citations and 3 distinct
sessions).

### `trellis analyze domains`

Read-only usage report for the primary retrieval slice, `domain`. Joins observed
domain values across three sources — `TraceContext.domain` (TraceStore),
`ContentTags.domain` in document metadata (DocumentStore), and pack + feedback
events (EventLog, grouped by the pack payload's `domain`).

```bash
trellis analyze domains [--days N] [--limit N] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--days` | `30` | Days of pack/feedback history to analyze |
| `--limit` | `1000` | Max traces, documents, and events per source to scan |

Per domain it reports: document count, trace count, packs served, graded packs,
and success rate from `FEEDBACK_RECORDED`. Items, traces, and packs with **no**
domain are surfaced under `(none)` so coverage gaps stay visible. Text mode
prints a Rich table sorted by document count descending; JSON mode emits
`{"status": "ok", "days": N, "domains": [...], "capture_domain_resolution": {...},
"pack_domain_resolution": {...}}`.

The last two count the recording-only `domain_resolution` records
([schemas.md](schemas.md#metadatadomain_resolution-recording-only)).
`capture_domain_resolution` is `{captures, by_how, by_resolved, by_version}` over session
captures (`capture:` parent rows, chunks excluded); a capture written before the
record existed counts as `unrecorded`, and one whose session named no project
counts under its `none_*` reason and as `(none)` by resolved.
`pack_domain_resolution` is `{packs, by_how}` over the window's packs; a pack that
named no domain counts as `no_domain`, and one that named a domain but carries no
record as `unrecorded`. `by_version` counts the record's rule version `v`
(`unversioned` when absent). Text mode prints both after the table, at most ten
buckets per line followed by "and N more"; JSON lists every bucket. Each bucket
map is largest first.

Use this to decide which domains to seed in
[`classify.domain_keywords`](tagging-for-retrieval.md#seeding-your-own-domains).

> **Out of scope:** automatic domain discovery/clustering and a domain
> *promotion* analyzer. Those follow the column-leaf pattern (contract first,
> gated on production telemetry) — see
> [`adr-column-leaf-modeling-guardrails.md`](../design/adr-column-leaf-modeling-guardrails.md)
> and [`adr-autonomy-ladder.md`](../design/adr-autonomy-ladder.md) tier 2.

---

## Worker Commands

Unattended learning/curation workers. See [`../design/adr-autonomy-ladder.md`](../design/adr-autonomy-ladder.md) for the four-tier autonomy model these commands operate under.

### `trellis worker tune`

Run one `RuleTuner` pass and, when **Tier-1 auto-promotion** is enabled, auto-promote every qualifying proposal through the same governance pipeline `trellis metrics promote --commit` uses — then arm post-promotion monitoring so degradation auto-rolls-back.

```bash
trellis worker tune [--tuner-name NAME] [--since-days N] [--dry-run] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--tuner-name` | `rule_tuner` | Logical tuner name (cursor + proposal scope). |
| `--since-days` | 30-day window | Read the last N days instead of the tuner's trailing window. When auto-promotion is enabled, a live run also re-monitors earlier auto-promotions over the same N days (30 by default). |
| `--dry-run` | off | Report what *would* auto-promote without mutating stores or emitting events. |
| `--format` | `text` | `text` or `json`. |

**Default behaviour is a pure tuner pass.** Auto-promotion is **off by default** (global default OFF, per Tier-1 invariant (d)). With it disabled and no `--dry-run`, `worker tune` is byte-identical to `trellis metrics tune`: it produces/refreshes proposals and promotes nothing. Without `--dry-run`, non-qualifying proposals stay `pending` for manual review via `trellis metrics promote` — they are reported, never rejected. `--dry-run` persists no proposal and leaves the tuner cursor alone.

#### Enabling Tier-1 auto-promotion

Add a `learning.auto_promote` section to `~/.trellis/config.yaml` (or `$TRELLIS_CONFIG_DIR/config.yaml`):

```yaml
learning:
  auto_promote:
    enabled: true              # default false — master switch, global default OFF
    min_sample_size: 30        # stricter than manual promote (5); must be >= 5
    min_effect_size: 0.25      # stricter than manual promote (0.15); must be >= 0.15
    require_baseline: true      # no baseline => nothing to roll back to => left for a human
    post_min_samples: 20        # min post-promotion outcomes before a degradation verdict
    post_regression_threshold: 0.10  # success-rate drop (abs) that triggers auto-rollback
    post_lookback_days: 7       # monitoring window on either side of the promotion
```

The auto thresholds **must be at least as strict as the manual-promote defaults** — the config loader (and `AutoPromotePolicy`) rejects looser values loudly rather than silently weakening the autonomous gate. Monitoring is always armed (`auto_demote` is forced on); you cannot auto-promote without an armed rollback.

#### Audit trail

Each autonomous action emits a **dedicated, self-identifying** event in addition to the normal governance event:

| Event | Emitted when |
|-------|--------------|
| `parameters.auto_promoted` (`PARAMS_AUTO_PROMOTED`) | A qualifying proposal is auto-promoted (alongside `PARAMS_UPDATED`). |
| `parameters.auto_rolled_back` (`PARAMS_AUTO_ROLLED_BACK`) | Post-promotion monitoring demotes a degraded snapshot (alongside the rollback's `PARAMS_UPDATED` and `PARAMETERS_DEGRADED`). |

Degradation that accrues *after* the promoting pass is caught on a later pass: each `worker tune` run re-monitors recent auto-promotions and rolls back any that have since degraded.

The manual `trellis metrics promote` path is unchanged and emits only `PARAMS_UPDATED` — the dedicated events distinguish "a human promoted this" from "the system promoted this on its own."

### `trellis worker curate`

Run one **full curation cycle** (Tier-2). Calls the curation library functions directly — no shelling out — in this fixed order:

1. **effectiveness feedback** (`run_effectiveness_feedback`) — demote: noise-tag low-value items;
2. **advisory generation** (`AdvisoryGenerator.generate`);
3. **advisory fitness loop** (`run_advisory_fitness_loop`) — adjust confidence / suppress weak advisories;
4. **learning candidates** (`build_learning_observations_from_event_log` → `analyze_learning_observations` → `write_learning_review_artifacts`) — writes promote-half review artifacts to `--output-dir`, by default the directory the API's Review queue reads (see **Learning artifacts directory** under [Review queue](#review-queue-admin-scope)).

```bash
trellis worker curate [--output-dir DIR] [--days N] [--interval SECONDS] \
  [--dry-run] [--reconcile-first] \
  [--skip-noise-tags] [--skip-advisories] [--skip-learning] \
  [--no-meta-trace] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--output-dir` / `-o` | `$TRELLIS_LEARNING_ARTIFACTS_DIR`, else `<data_dir>/learning` | Directory for the learning-candidate review artifacts. The default is the directory `GET /api/v1/learning/candidates` reads; pass this only to write somewhere the API does not look. |
| `--days` | `30` | Days of EventLog history to scan. |
| `--interval` | (off) | Loop mode: re-run the cycle every N seconds until SIGINT/SIGTERM. Plain sleep — **no scheduler dependency** (APScheduler/Celery deliberately rejected). |
| `--dry-run` | off | Analyze only — no noise tags, no advisory mutations, no artifacts written. Each stage that runs still records its meta-Activity but no finding; add `--no-meta-trace` to skip that. |
| `--reconcile-first` | off | Backfill `pack_feedback.jsonl` into the EventLog (`reconcile_feedback_log_to_event_log`) before the cycle. Refused with `--dry-run` (exit 2); preview with `trellis admin reconcile-feedback --dry-run` (add `--log-dir <data_dir>` for a log kept in the data directory, which `--reconcile-first` also scans). |
| `--skip-noise-tags` | off | Skip stage 1. |
| `--skip-advisories` | off | Skip stages 2 + 3. |
| `--skip-learning` | off | Skip stage 4. |
| `--no-meta-trace` | off | Skip recording each stage as a meta-Activity. |
| `--format` | `text` | `text` or `json`. |

**Promotion stays human-gated.** This command writes learning candidates for review and **never promotes** (Tier-2 invariant). To promote, review the emitted `promotion_decisions.template.json`, set `approved: true` on the rows you want, then run `trellis curate promote-learning`. In `--interval` mode each cycle logs one structured `worker_curate.cycle` line with the headline counts (noise-tagged, advisories generated/suppressed, candidates written); SIGINT/SIGTERM drains the current cycle and exits cleanly.

**Promotion-ready digest (#845).** Both `--format json`'s `learning_promotion_ready` field and the `intent_learning_candidates.json` artifact's `promotion_ready` key carry a surfacing-only summary — `count` of `promote_guidance` candidates with `helpful_count >= LEARNING_PROMOTION_READY_MIN_HELPFUL_COUNT` (currently `1`) and `unhelpful_count == 0`, plus `top` (up to 5, ranked by `helpful_count` desc, then `success_rate` desc, then `times_served` desc). Text output prints `"N candidate(s) promotion-ready — review with trellis curate promote-learning or the Review tab"` when `N > 0` (singular at `N == 1`). Nothing here promotes anything; it only tells a reader that candidates are waiting. A candidate's `precedent_name` also gets a readable fallback name (first non-empty line of its document, frontmatter and heading markers stripped) when it has no `title` and its item resolves — kept as a bare item id only when the item can't be resolved.

**What a promoted precedent carries.** Its description opens with a bounded excerpt of the source document (`PRECEDENT_SOURCE_EXCERPT_MAX_CHARS`, read from the document store when `promote-learning` builds the command; `properties.source_excerpt_status` is `included` or the reason there is none), and it gets a `precedent_applies_to` edge to each entity the serving packs were seeded from (`PACK_ASSEMBLED.seed_entity_ids`, recorded only when the graph axis expanded seeds). A pack whose graph axis expanded no seeds records none, so its candidate gets no edges. An unseeded graph axis serves nothing by default (#961), so a flat pack then reaches that precedent through its document row: by keyword always, by embedding only when embed-on-ingest is on (it defaults off). With the recency window opted in, it can also reach it while it is among the newest nodes. A precedent whose source is labelled above `internal` (`confidential` or `restricted`, a chunk judged by its parent too) carries no source text and no source id outside `properties.source_item_id`: no excerpt, a neutral name unless a reviewer supplied one, a statistics sentence without the id, and `source_excerpt_status` reads `source_labelled`. A promotion built while the document store could not be read reads `source_excerpt_status` `lookup_failed`: no excerpt, a neutral name, and nothing said about the source's label. A later promotion does not take it for a redaction (`lookup_failed`, like `source_labelled`, is a status beside which the neutral name is not read as a redaction's mark), so promoting the same candidate again after the store is back, or after the source is relabelled, builds the precedent as that run finds the source (#1080).

### `trellis worker enrich`

Batch-enrich under-tagged documents via the LLM `EnrichmentService`, writing the suggested tags / classification / importance back into each document's `metadata.content_tags`.

```bash
trellis worker enrich [--concurrency N] [--limit N] \
  [--reenrich] [--dry-run] [--scan-cap N] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--concurrency` | `3` | Parallel enrichment requests. |
| `--limit` | `50` | Max documents to enrich this run. |
| `--reenrich` | off | Also take documents that have already been through this path. |
| `--dry-run` | off | Select + report candidates without calling the LLM. |
| `--scan-cap` | `20000` | Max rows read looking for candidates (at least `1`); the scan stops there even if older un-enriched documents remain. |
| `--format` | `text` | `text` or `json`. |

**Selection predicate.** A document is a candidate when its `metadata.content_tags` is missing/empty, **or** when `content_tags.classified_mode != "enrichment"` — i.e. it has never been through this path. `--reenrich` takes the already-enriched too. (This used to select on `content_tags.tag_confidence`, a key `ContentTags` does not define and nothing ever wrote, so the threshold could never skip anything.) A promoted precedent's document row (an id in the `precedent://learning/` namespace) is **never** a candidate, with or without `--reenrich`: its `document_form` and `decision` tag belong to the precedent handlers, and the row is skipped before any model call. Neither is a redaction tombstone (the blank archived row a redaction leaves): there is nothing to enrich, and it never carries tags, so it would otherwise be selected on every pass and cost a model call each time.

**How far selection reads (#1068).** Documents are read newest-first in pages (at least 1,000 rows each, or `5 × --limit` when that is larger) until `--limit` candidates are found, the store ends, or `--scan-cap` rows have been read. Enriched rows, promoted precedents and tombstones are skipped but still count as read, so a newest stretch made only of them no longer hides the older documents behind it. `--format json` reports `scanned` (rows read, in whole pages) and `scan_capped` in both the dry-run and the real-run payload; text mode prints one yellow line before the summary when the scan was capped. `scan_capped: true` with fewer than `--limit` selected is not "nothing left to enrich": older documents were not examined, so raise `--scan-cap`. It is a report, not a failure, and the exit code is the same in both formats. A store of exactly `--scan-cap` rows also reads as capped, since a full last page cannot say whether more lie behind it. Every page is a full-row read, so a store with nothing left to enrich reads up to `--scan-cap` rows on every run. A scheduled run therefore enriches older un-enriched documents it used to pass over, and writes `auto_importance` and `document_form` to them, `--limit` rows per run.

**Concurrency counters in `--format json` (#421).** The candidate page is a snapshot taken before *N* model calls, so the write-back re-reads each row and merges only the keys this path owns. `stale_snapshot` counts rows another writer changed inside that window — those are still enriched, onto their current content, so it is a concurrency signal rather than a failure count. `vanished` counts rows deleted inside the window, which are **skipped** (writing them back would resurrect a deleted document). A standing non-zero `stale_snapshot` means the batch is racing another writer and wants a smaller `--limit`. `skipped_redacted` (always present) counts only rows **redacted inside the window** (a tombstone that already existed at selection time is never selected, so it does not appear here): the tags came from text that is gone, so they are dropped rather than written onto the blank tombstone, and the row is neither `enriched` nor `vanished` and emits no `MEMORY_OP_JUDGED` event. The text summary's "concurrent writes" line prints when it is non-zero.

**Requires an LLM extra.** Enrichment needs a configured `llm:` block plus the matching `[llm-openai]` / `[llm-anthropic]` extra. With no buildable client the command **exits non-zero with an actionable message** naming the missing config/extra — it never silently no-ops.

**Labelled documents are not sent.** A document labelled above `internal`, or whose label cannot be read, is not a candidate while the `enrichment` route is not declared local. It takes no seat under `--limit`, and it is counted as `skipped_egress_withheld` in the JSON report (dry run and live run) with a matching `egress_withheld:` line in the text report. Its enrichment tags stop updating; the tags it already has keep being served as they are. Unlabelled and `internal` documents are enriched exactly as before. See [Keeping labelled content off a hosted model](#keeping-labelled-content-off-a-hosted-model).

### `trellis worker mine-precedents`

Mine precedent candidates from failure / partial traces (wraps `PrecedentMiner.mine`; `generate_precedent_candidates` is the same run returning only the candidates).

```bash
trellis worker mine-precedents [--domain D] [--min-traces N] \
  [--limit N] [--scan-cap N] [--strict] [--dry-run] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--domain` | (all) | Restrict mining to this trace domain. |
| `--min-traces` | `3` | Minimum failure/partial traces required to mine (at least 1). |
| `--limit` | `100` | Max **failure/partial** traces to find (at least `--min-traces`; below it the command exits `2` in both formats). It counts failures, not traces read. At most 20 of them, the newest, are shown to the model per run; older ones are not paged. |
| `--scan-cap` | `5000` | Most traces to read, newest first, looking for failure/partial ones. |
| `--strict` | off | Exit `1` when the model call failed (`outcome: llm_error`), in both formats. Off by default: the failure is reported (`status: "partial"`) and the exit is `0`. |
| `--dry-run` | off | Report how many failure/partial traces are in scope, and whether a run would skip them as already mined, without calling the LLM. |
| `--format` | `text` | `text` or `json`. |

Candidates are **surfaced** as `PRECEDENT_CANDIDATE_MINED` events (one per candidate) but **not promoted**: `get_lessons`, `trellis retrieve precedents` and `GET /precedents` read `PRECEDENT_PROMOTED` only and never serve a mined candidate, and nothing routes one into the Review queue yet. Older versions emitted candidates as `PRECEDENT_PROMOTED` with `source="precedent_miner"`; readers skip those rows. Like `enrich`, this requires an LLM extra and exits loudly when none is configured.

**How far it reads.** `TraceStore.query` has no outcome filter, so the miner reads the newest traces and keeps the failure/partial ones, widening the read (the first read is at least 100 wide, then it doubles) until it holds enough to analyse, the store ends, or `--scan-cap` traces have been read. "Enough" is `max(min(--limit, 20), --min-traces)`: at most 20 failures are shown to the model per run, so reading on for the rest of a large `--limit` would change nothing. A stretch of recent successes therefore no longer hides older failures. A scan that reaches the cap reads up to three times `--scan-cap` rows in all, because each widening re-reads the window before it; a store of exactly `--scan-cap` traces is not reported as cut off. `failure_traces_in_scope` is the failures found (at most `--limit`); because the read stops once it has enough, it is not a count of the store's failures.

**Why a run produced nothing.** `--format json` carries `outcome` in both the dry-run and the real-run payload, with `traces_examined`, `scan_cap`, `read_bound_hit`, `skipped_unchanged`, `source_digest` and `already_mined_candidate_ids`; `would_mine` (dry run) is true only for `outcome: would_mine`. `outcome` is one of:

| `outcome` | Meaning |
|---|---|
| `mined` | The model returned candidates; they were written. |
| `would_mine` | Dry run only: a real run would ask the model. |
| `skipped_unchanged` | The same failure traces were mined before; nothing was asked or written. |
| `no_failures` | The store was read to its end and holds no failure/partial trace (zero found is this whatever `--min-traces` is). |
| `below_min_traces` | The store was read to its end; it holds fewer than `--min-traces`. |
| `read_bound_hit` | The read stopped at `--scan-cap` before it held enough failures. Older traces were not read, so this is **not** "no failures"; raise `--scan-cap`. |
| `no_candidates` | The model answered and returned no usable candidate. |
| `llm_error` | The model call failed; nothing was written. |

`no_candidates` and `llm_error` write nothing, so they leave nothing for a later run to skip against: every scheduled run pays for the call again.

`read_bound_hit: true` also appears on a `mined` run that found fewer failures than it wanted at the cap. Text output prints one sentence for every outcome. These are reports, not failures: the exit code is `0` for every outcome and is the same in both formats, and `status` is `"ok"` except on `llm_error`, where it is `"partial"` (the `trellis worker capture-sessions` convention). `--strict` makes `llm_error` exit `1` in both formats; unlike `capture-sessions` it is off by default, so a scheduled run does not go red on a model outage unless asked. A malformed model reply still raises, as before.

**A rerun over unchanged failures mints nothing.** Each candidate event records `source_digest`, a digest of the (at most 20) newest failure traces the model was shown plus the `--domain` scope, and `mining_run_id` and `run_candidate_count`, which say which run wrote it and how many events that run meant to write. The events are written only after every item in the model's reply has validated. A run whose digest matches a *complete* earlier run (some one `mining_run_id` with all `run_candidate_count` events present) skips: no model call, no event, `outcome: skipped_unchanged`, and that run's ids in `already_mined_candidate_ids`. A run cut off part-way by a failed write is not complete, so the next run retries. The lookup reads the newest 200 events for the digest; a run that minted more than 200 candidates cannot be shown complete and mines again every time. A new failure among the newest 20 changes the digest, so the next run mines again. A new success does not, unless it pushes a failure out of the read window, which can only happen when the read stopped at `--scan-cap`: the failures the window holds are the input, so a shrunken set is a different input and mines again (there is no subset check). Failures beyond the newest 20 are not paged. The key is the input, not the output: it does not judge whether two candidates mean the same thing, and it cannot skip against a run that wrote nothing (a malformed reply, `no_candidates`, `llm_error`) or against candidates minted before the digest was recorded, which carry no key. There is no flag to force a re-mine of unchanged failures.

### `trellis worker distill-precedents`

Distill **candidate precedents** from traces with a deterministic, LLM-free
distiller. Dry run by default: it reads traces and reports counts, and writes
nothing.

```bash
trellis worker distill-precedents [--since ISO] [--until ISO] [--limit N] \
  [--domain D] [--apply] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--since` / `--until` | (none) | Read traces created in this ISO-8601 window (inclusive). |
| `--limit` | 500 | Most traces to read, newest first. A window with more behind it reports `truncated: true`. |
| `--domain` | (all) | Restrict the read to one trace domain. |
| `--apply` | off | Record the new candidates through the governed `precedent.candidate` operation. |

Rules (see `trellis.learning.precedent_distill`): a step with an `error`
followed later by a step of the same `step_type`/`name` without one is a
recovery. Each distinct failed approach (arguments that differ from the step that
worked) gives an `avoid`, and the step that worked gives one `do`
(`failed_step_avoid`, `failed_step_do`). A failure with the same arguments as the
success was transient: it gives no `avoid`, and a recovery with only transient
failures is skipped as `transient_retry`. A `failure` or `partial` outcome with a
summary gives an `avoid` (`failed_outcome`); a smooth run gives nothing. A
candidate that would only restate the intent is skipped, and a trace whose
records fail the schema's bounds is skipped as `invalid_record`; neither stops the
run.

Two quiet limits are counted instead of stated in text. `dropped` reports
`entity_id_overlong` (a step's entity id longer than the schema allows is left out
of the situation, not truncated) and `failed_approach_over_cap` (distinct failed
approaches beyond the cap of `avoid` lines kept). When a failed approach's shown
arguments equal the working call's after the display cut, its `avoid` text names
the first differing key (`differs at 'key'`) so the two lines are not identical.
An integral float compares equal to the integer (`1.0` and `1`).

The JSON report carries `mode`, `traces_read`, `truncated`, `candidates`,
`by_rule`, `skipped` (by reason), `dropped` (by reason), `duplicates` (already
recorded), `would_record` (dry run) or `recorded` (`--apply`), `rejected`,
`failed` and `candidate_ids`. It carries no trace text. The exit code does not
depend on `--format`.

**Candidates are never served.** `precedent.candidate` (args: `record`, a
`PrecedentRecord`) emits one `PRECEDENT_CANDIDATE_MINED` event and writes to no
document, graph or vector store, so `get_lessons`, `GET /precedents`, the domain
list and every pack skip them. The idempotency key is the candidate id: a rerun
records nothing new and counts the repeats as `duplicates`. Activation (minting a
servable precedent from a candidate) is deferred. The `deterministic`
tier is recorded from any caller; a `local_model` record is recorded only from
`trellis worker distill-precedents-local`, and a record naming `human` is refused
as a policy violation. See
[`adr-precedent-record.md`](../design/adr-precedent-record.md).

### `trellis worker distill-precedents-local`

Distill candidate precedents with a **local** model, and merge near-duplicate
candidates. The deterministic distiller covers what a rule can see; this covers
the rest. Dry run by default. **Every model call is a logged judged op**, and no
call leaves the host: both consumers refuse any route not declared `local: true`.

```bash
trellis worker distill-precedents-local [--since ISO] [--until ISO] [--limit N] \
  [--merge-limit N] [--domain D] [--apply] [--model-id LABEL] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--since` / `--until` | (none) | Read traces created in this ISO-8601 window (inclusive). |
| `--limit` | 10 | Most traces sent to the model, newest first (each is a call). A window with more behind it reports `truncated: true`. |
| `--merge-limit` | 5 | Most candidate pairs sent to the merge model. `0` skips merging. The pairs are drawn from the newest 200 recorded candidates (see `merge_pool` below). |
| `--domain` | (all) | Restrict the read to one trace domain. |
| `--apply` | off | Record the new candidates through the governed `precedent.candidate` operation. |
| `--model-id` | the route's `model` | The label the judged events carry. A route with no `model` needs it. |

Routing. The command builds two clients, for the `precedent_distill` and
`precedent_merge` consumers (`LLMConsumer` in
[`llm/routing.py`](../../src/trellis/llm/routing.py)). `local: true` is declared,
never inferred, and an unrouted consumer inherits the parent block's flag, so a
cloud parent keeps both consumers refused. Generic placeholders:

```yaml
llm:
  provider: openai                       # any OpenAI-compatible endpoint
  base_url: http://localhost:11434/v1
  api_key_env: LOCAL_LLM_API_KEY
  model: placeholder-model
  local: true                            # this endpoint stays on the host
  tiers:
    local-judge:
      model: placeholder-larger-model    # same endpoint, so the tier stays local
  routes:
    precedent_distill: local-judge       # leave routes: out and both consumers
    precedent_merge: local-judge         # inherit the parent block, flag included
```

A route that is not local is refused before any call: the run exits with
`EXIT_POLICY` (3), `refusals` reads `{"route_not_local": N}`, and no model is
called. This is stricter than the egress gate, which only keeps content labelled
above `internal` off a non-local route. The gate is defence in depth behind
`require_local`: it does not fire on a local route, and a route that fails the
locality check is refused before it is reached. On a local route a trace whose
documents it withholds is still skipped.

Distillation (`precedent-distill/v1`, [`trellis.learning.precedent_local`](../../src/trellis/learning/precedent_local.py)).
A trace the deterministic tier already covers is skipped (`deterministic_covered`,
the rule wins), as is one with no usable content (`no_content`), and a lesson that
only restates the trace's intent (`restates_intent`). The model must answer with
one JSON object of exactly the documented shape; anything else (a fence, prose
around it, an extra or missing key) is `unparsed`, logged and counted, never
repaired. Prompt text is bounded with `truncate_excerpt` and marked with
`elide_text`. Records carry `provenance_tier: local_model` and a confidence capped
at 0.5.

Merge (`precedent-merge/v1`). Two candidates are paired when they share an
`intent_family` and their trigger words overlap (or they name a common entity),
cheaply and deterministically. On a `same` verdict the command produces one new
candidate whose evidence is the union of both and whose `evidence.merged_from`
names both parents. **A merge never deletes or rewrites a recorded candidate**;
the parents stay recorded.

The merge pool is the newest 200 recorded candidates (`MERGE_POOL_LIMIT`), read
newest first, with the 201st row only to detect a cap. When more are recorded than
that, the older ones are not paired in this run; the JSON report's
`merge_pool: {read, limit, truncated}` and the text render's `merge pool:` line say
so (`merge_pool` is `null` with `--merge-limit 0`). Candidate pairs are sorted by
candidate id after the read, so the pairing does not depend on the read order.

Judged ops. Each model call emits one `MEMORY_OP_JUDGED` event, in dry-run and
`--apply` alike, because the events are the training stream: `distillation`
(`lesson` / `no_lesson` / `unparsed`) for a trace, `reconciliation` (`same` /
`different` / `unparsed`) for a pair, since two stored items are judged to be the
same thing or not. The payload holds ids, a digest of the prompt, the model label
and the verdict, never trace or record text; the prompt version rides on the
event's `source` (`learning:precedent-distill/v1`).

The JSON report carries `status`, `mode`, `prompt_versions`, `models`, `window`,
`traces_read`, `truncated`, `merge_pool`, `model_calls` (by op), `outcomes`, `refusals` (by
reason), `skipped` (by reason), `llm_errors`, `judged_events` (the number emitted,
by op and in total), `candidates`, `duplicates`, `would_record` (dry run) or
`recorded` (`--apply`), `rejected`, `failed` and `candidate_ids`. It carries no
trace or record text. The exit code does not depend on `--format`: 3 for a refused
route, 5 when model calls failed, 2 for a bad window or a missing model label.
A rerun asks the model again (a `no_lesson` or `different` verdict is not
remembered); recorded candidates are never duplicated.

**Candidates are still never served,** and the command is in no nightly script.
The governed operation accepts a `local_model` record only when both hold: the
`requested_by` is this command's, and the event log holds the judged operation
that produced the record (a `lesson` verdict about the one trace it cites, or a
`same` verdict about the two candidates it merged). `requested_by` is a caller-set
string on MCP `execute_mutation` and REST `/commands/batch` without a principal, so
it is not enough alone, and no MCP tool or REST route can emit the judged event. The
command emits it before it records. A record with no such event is refused with the
same policy violation and a fixed message that quotes no record text; any other
caller, and every `human` record, is refused as before.

### `trellis worker distill-advisory-precedents`

Distill **candidate precedents** from the stored `ANTI_PATTERN`
advisories, the sibling of `distill-precedents` whose source is the advisory store
instead of traces. Dry run by default: it reads the advisories and reports counts,
and writes nothing. It changes no advisory, and what the advisory generator
produces, stores, suppresses or serves is untouched.

```bash
trellis worker distill-advisory-precedents [--apply] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--apply` | off | Record the new candidates through the governed `precedent.candidate` operation. |

The one rule (see `trellis.learning.advisory_candidates`) states a measured
association, never a cause. `advisory_anti_pattern`: an item whose packs succeeded
less often than the packs without it gives an `avoid` on that item. `APPROACH`
advisories are not mapped: they are a retrieval-axis association, not an agent
lesson. Skipped with a counted reason: `suppressed`, `retired`,
`category_not_lesson_shaped` (every other category, `APPROACH` included),
`missing_subject`, `missing_evidence`, `not_a_failure_association`,
`entity_id_overlong`, `invalid_record`.

A candidate is new only if neither its id nor its finding (rule, distiller
version, advisory id, action kind) is recorded. The generator keys an advisory on
its subject and not on its numbers, so the same finding returns nightly with moved
counts and a new record id; the counts of the night it was first recorded stand,
and `finding_recorded` counts the later ones.

The JSON report carries `mode`, `status`, `advisories_read`, `candidates`,
`by_rule`, `skipped`, `duplicates`, `finding_recorded`, `would_record` (dry run) or
`recorded` (`--apply`), `rejected`, `failed`, `store_degraded` and `candidate_ids`.
It carries no advisory text. The exit code does not depend on `--format`. As
`distill-precedents`, candidates are event-only and never served, and the command
is not wired into any nightly script.

### `trellis curate evaluate-precedent-gate`

Count, night by night, what the two-stage precedent gate would mint and activate.
**Report only:** it serves nothing, promotes nothing, demotes nothing, builds no
executor, emits no event (not even on failure) and writes to no store. It exists to
price the gate before any serving code reads it.

```bash
trellis curate evaluate-precedent-gate [--candidates PATH] [--days N] \
  [--scan-limit N] [--trace-limit N] [--domain D] [--dry-run] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--candidates` | learning-artifacts dir | `intent_learning_candidates.json`, read as `auto-promote-candidates` reads it. |
| `--days` | 30 | Look-back window for packs, feedback and traces. |
| `--scan-limit` | 5000 | Most events read per event type, newest first. A capped read is stated. |
| `--trace-limit` | 500 | Most traces the dry distiller reads. |
| `--domain` | (all) | Restrict stage 1 to one trace domain. |
| `--dry-run` | off | Accepted for symmetry with `auto-promote-candidates`; the command writes nothing with or without it. |

**Stage 1 (mint)** runs `trellis worker distill-precedents` in dry-run over the
window's traces (the same function, not a subprocess) and reports `traces_read`,
`would_mint`, `duplicates` of already-recorded candidates, `by_rule`, `skipped` and
`dropped` counters. Beside it, `stage1.advisory_source` reports the same stage run
over the stored advisories (`trellis worker distill-advisory-precedents` in
dry-run): `advisories_read`, `candidates`, `would_mint`, `duplicates`,
`finding_recorded`, `by_rule`, `skipped` and `store_degraded`. The trace source's
keys are unchanged. The advisory source reads every stored advisory: `--days` bounds
the traces, packs and feedback, not this source, and the text report says so. The
text report also warns when `store_degraded` is true (the advisory file loaded only
in part).

**Stage 2 (activate)** tests each promotable learning candidate, the same
population `auto-promote-candidates` evaluates, against h >= 3 helpful citations,
u < h, >= 2 distinct helpful sessions, a within-pack permutation P < 0.05 and a
lift >= 1.2 over the pack baseline (see
[`adr-precedent-record.md`](../design/adr-precedent-record.md), "Stage 2 activation
criteria"). Beside it, the current gate's verdict from the candidates file's
`citation_evidence`. The `stage2` block reports `evaluated`, `promotable`,
`not_promotable`, `current_gate_pass`, `new_gate_pass`, `both`, `only_new`,
`only_current`, `failed_at` (the first criterion each candidate missed:
`helpful`, `unhelpful`, `sessions`, `p_value`, `lift`; the counts add up to the
candidates that failed), `without_graded_servings`, the thresholds of both gates, a
`differences` list saying why the two counts are not one measurement twice, and
`targets`: candidate ids that pass at least one gate, with counts, lift and P.

The two gates read different evidence. The current gate reads the candidates file's
`citation_evidence`, which counts a citation per feedback event and counts ungraded
packs as servings; the new gate recomputes from this window, counts a pack once and
only packs a grader named items in, lets helpful win over unhelpful on one item, and
judges a candidate over the graded packs of its own intent family. Candidates
already promoted are evaluated like any other.

Recorded candidates (`PRECEDENT_CANDIDATE_MINED`) are event-only and never served,
so they have no citations: `candidates_recorded` and `candidates_with_servings`
(expected 0 until serving reads candidates) say so plainly. `packs` reports
`scanned`, `held_out_dropped`, `with_item_rows` and `graded` and the same for
feedback: held-out packs and the feedback naming them reach no count
(`drop_holdout`), and the numbers dropped are stated. `scan` states any truncated
read and `notes` repeats it. Implicit signals (fetches, re-retrieval) feed
nothing here.

Output is counts and candidate ids only: no item text, intent or trace text. The
exit code is `0` on a completed run and does not depend on `--format`; a
configuration `ValueError` exits `2` with a value-free message in both formats.

Proposed nightly line, next to the auto-promote report:

```bash
trellis curate evaluate-precedent-gate --dry-run --format json
```

### `trellis worker capture-sessions`

Run one Claude Code session-capture sweep — the `trellis worker` front door for the same code path as the `trellis-session-capture` console script and `python -m trellis_workers.session_capture`.

```bash
trellis worker capture-sessions [--dry-run] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--dry-run` | off | Plan the sweep without writing memories or advancing the watermark. |
| `--format` | `text` | `text` or `json`. |

Everything else is configured by the `TRELLIS_CAPTURE_*` environment variables documented in [session-auto-capture.md](session-auto-capture.md). **Requires a distillation judge** (an `llm:` block): distillation fail-closes, so a sweep without one captures nothing — the command exits non-zero rather than reporting a clean no-op. A judge that goes away *mid*-sweep is counted in `sessions_judge_unavailable` (split by cause in `sessions_judge_unavailable_by_reason`), reported as `"status": "partial"`, and also exits non-zero unless `TRELLIS_CAPTURE_STRICT=0`. A session that raises mid-sweep is skipped and left for retry rather than ending the sweep; it is counted in `sessions_errored` and handled the same way (`"partial"`, non-zero unless `TRELLIS_CAPTURE_STRICT=0`).

### `trellis-session-capture --rejoin-since`

A one-off back-fill for `CAPTURE_SESSION_PACKS` joins written before a payload key
existed (`outcome`, `retrieval_timing`, `covariates`). The sweep parses a transcript
again only when its file changes, so an old join would otherwise read as `unknown`
to the pack holdout's pre-treatment exclusion for good. A watermark reset is not the
remedy: it re-runs distillation through the judge and can write near-duplicate
memories.

A count added inside `outcome` is such a key too. `outcome.memory_tool_calls` is how
many of the session's `tool_calls` were to a Trellis MCP tool (any server whose name
holds `trellis`; a `Bash` call to the `trellis` CLI is not one). A join written before
it lacks the key, and a rejoin writes that join again with the count, read from the
unchanged transcript. A missing key means unknown, not `0`: a session that made no
Trellis call reads `0`. No report or analysis reads the count. A whole-history rejoin
adds one event per session, and those count against the holdout's scan limit, so compare
the `--dry-run` count with the limit first, and pass `--limit` if the sum exceeds it:
the report states the truncation, and its figures move.

```bash
trellis-session-capture --rejoin-since 2026-10-01T00:00:00Z [--dry-run]
```

It takes every transcript the sweep would discover whose file mtime is at or after
the instant (ISO-8601 **with** a UTC offset; a naive value is a usage error, exit 2),
**ignoring the watermark**, parses it exactly as the sweep does (same parent and
sub-agent resolution, same `TRELLIS_CAPTURE_SOURCE_SYSTEM`) and writes a join only
where it differs from the session's latest one. Transcripts from an ephemeral
project are skipped, as in the sweep.

It does **not** build or call a judge (no `llm:` block is needed), distil, gate,
write a memory or document, emit `CAPTURE_SWEEP_COMPLETED` or a training pair, or
read or write the watermark file. `--dry-run` writes nothing and reports the counts
a live run would. The report is JSON on stdout: `mode` (`"rejoin"`), `since`,
`dry_run`, `transcripts_root`, `source_system`, `sessions_scanned` (= `pack_joins_recorded` + `pack_joins_unchanged` +
`sessions_skipped_empty` + `sessions_errored`), `sessions_skipped_ephemeral`. A
session that raises is counted in `sessions_errored`, logged as
`capture_rejoin_session_failed`, and skipped; the run goes on and exits `3`
whatever `TRELLIS_CAPTURE_STRICT` says.

A rewritten join is stamped when it is written, never backdated, and the holdout
reads that stamp in three places (`src/trellis/analyze/holdout.py`):

1. **Settle.** `_finished` requires a completed, non-dry-run sweep at least
   `trellis analyze holdout --settle-hours` (default 3) after the session's latest
   join, so every rewritten session reads `unfinished` until the next sweep that
   completes that long after the rejoin. A read given `--until` is also refused
   (`settled_window.settled: false`, `reason` saying that in-window tasks are unfinished) while any in-window
   task is unfinished, so run the rejoin before the settling sweeps, at least 3
   hours before a sweep, and read the holdout only after that sweep. Without
   `--until` the refusal does not apply.
2. **Main-session rollup.** `_sessions` windows on the latest join's `occurred_at`,
   so the rollup re-dates to the rejoin time, and a run with `--until` earlier than
   the rejoin drops every rewritten session from the rollup. The rollup is
   descriptive; the primary estimate does not read it.
3. **Join scan.** The scan that reads joins is windowed by event time, so it sees a
   rewritten join at its new time.

The per-task primary analysis is unaffected: it dates a task from its first pack, and
reads only the latest join's payload. Selection is by mtime, so re-dating only moves a
join later; it cannot pull in a session whose transcript last changed before the
instant.

**Choose an instant at or before the start of the holdout window you will analyse**
(its first holdout row). A transcript's mtime is roughly when the session ended,
which is after treatment, and never earlier than its first pack. An instant inside
the window decides only the sessions that ended after it and leaves the rest
`unknown`; if being withheld changes how long a session runs, that selection differs
by arm and biases the estimate. An instant at or before the window start covers
every unit in it.

Check `source_system` in a `--dry-run` report before the live run: it comes from the
caller's `TRELLIS_CAPTURE_SOURCE_SYSTEM`, and if that differs from the nightly sweep's,
every join is rewritten under the wrong source and its sweep-based settle check never
passes.

A rejoin over a whole experiment can roughly double the joins in the window, and the
holdout's join scan keeps only the newest `--limit` events (default 5000). When it
truncates, the evidence window starts later and earlier units fall `outside_window`
in both arms, which costs units rather than biasing them. Read the report's scan
coverage after the rejoin, and raise `trellis analyze holdout --limit` if it was cut.

---

### `trellis worker backfill-project-records`

Backfill the project record (`metadata["domain_resolution"]`) onto session captures
written before the capture sweep recorded it. The sweep never revisits an unchanged
memory, so without this every older capture reads as `unrecorded` to anything that
reads the record. **Dry run by default**; `--apply` writes.

```bash
trellis worker backfill-project-records [--apply] [--limit N] [--stale-versions] \
    [--transcripts-root PATH] [--format text|json]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--apply` | off | Write the records. Without it nothing is written. |
| `--limit N` | none | Write (or, in a dry run, count) at most `N` records, then stop (`limit_reached`). |
| `--stale-versions` | off | Also rewrite a record whose rule version `v` is below the current `RULE_VERSION`, or that has none. Without it such a record is counted as `stale_version` and left alone. |
| `--transcripts-root` | the sweep's | `TRELLIS_CAPTURE_TRANSCRIPTS_ROOT`, else `~/.claude/projects`. |
| `--format` | `text` | `text` or `json`. |

**The join.** A capture is a document whose id starts `capture:<source>:`
(`TRELLIS_CAPTURE_SOURCE_SYSTEM`, as the sweep reads it); chunk rows are skipped. It is
joined on its stored `metadata["session_id"]` to every transcript under the root whose
file stem equals it, which is how the sweep derives a session id, sub-agent
transcripts nested under their parent session included. Nothing else is read: never
the capture's text, title or tags. No transcript: `transcript_missing`, and no record
is written.

**Only sweep-shaped rows are read (#1448).** Before the join, the row must carry the
marks every sweep write leaves: `metadata.source_system` equal to the id's `<source>`
segment, and `metadata.source_path` of the form `session/<session_id>#<n>` naming the
row's own `session_id` (`trellis.core.reserved_doc_ids.is_sweep_shaped_capture`). It is
checked on the first read and again on the re-read before the write. A row without
them (no `session_id` included) is `not_a_capture` and nothing is written. These marks
are not proof of authorship: they were writable through a caller door until #1448
reserved the `capture:` namespace, so a row a caller planted earlier with the same
shape passes. Since #1448 no caller door may create or rewrite a `capture:` row (see
[Reserved document ids](#reserved-capture-ids)), so a row written after it is the
sweep's. A capture whose only matching
transcripts sit under a temp-directory project (`is_ephemeral_project`, the sweep's
own skip rule) is `ephemeral` and nothing is written; one with both a temp-directory
transcript and another is `ambiguous`, because the capture may have come from either.
Two or more transcripts with that stem: the record is written only if every one
yields the same record, otherwise `ambiguous`. An existing record that is not usable
(not a mapping, or with no `how`: what `analyze domains` already counts as
unrecorded) is replaced like a missing one. The record is computed by
the sweep's own function, so a session that names no project gets the same `none_*`
record the sweep would write, and a launch directory that no longer exists reads
`project_from: cwd_absent`. Every backfilled record also carries `"backfilled": true`.

**`cwd_absent` is unverified.** The directory was gone when the record was computed,
so nothing confirmed it was the project: a removed worktree resolves to its own
directory name, not its repository's. A reader comparing projects should treat a
`cwd_absent` record as unverified. For the same reason `--stale-versions` never
replaces a capture-time record (one without `"backfilled": true`) with a `cwd_absent`
one: that capture is counted `stale_kept` and left alone.

**The write changes exactly one key, on each row.** It goes through
`apply_derived_metadata` with no vector store: the row is re-read, `domain_resolution`
is merged onto its current metadata, and it is written by `put_document` with the
row's own content and `preserve_updated_at=True`, so the id, content, `content_hash`
and `updated_at` are unchanged. Then `domain_resolution`, and only it, is mirrored
onto the vector row by `sync_vector_metadata_outcome(keys=("domain_resolution",))`
(the embedding is kept; `vector_rows` counts `synced`, `unchanged`, `absent` when the
capture was never embedded, `chunked` for a chunked parent, `no_store`, or `failed`;
a `failed` mirror leaves the document row `written` and the exit code unchanged, and
`trellis admin resync-vector-metadata` repairs it). `put_document`'s own mirror is deliberately not used: it copies every
mirrored key (`content_tags`, `auto_importance`, `lifecycle`, `data_classification`),
so a vector row that had diverged from its document (an archive or noise tag that
reached only the document) would be repaired and the semantic axis would serve
differently. A divergent vector row keeps its divergence in every other key. The
record goes on the parent row only, where the sweep puts it; chunk rows are not
touched. A chunked capture's parent has no vector row and its chunks never carry the
record (`vector_rows: chunked`). A redaction tombstone is not written (`redacted`). A
second `--apply` writes nothing (`already_recorded`).

**Concurrency: there is no compare-and-swap.** The record's state is checked on the
first read and again on the re-read just before the write, so a record a sweep wrote
meanwhile is kept. But the re-read and the write are two statements with no
transaction between them (about 4 ms per row on SQLite), and any write to the same row
inside that gap is lost, on the document row and, for `domain_resolution`, on the
vector row; a redaction landing inside the store's own write is undone (the content
comes back), not merely lost. Not only a capture sweep writes capture rows: the API and MCP processes
read-then-put them at any time (supersession stamps, `apply_noise_tags`, label writes,
retention archive, redaction, corrections). This is the same race class the repo
already accepts for its metadata writers. Run `--apply` in a quiet period, and never
alongside a bulk writer: a capture sweep, `analyze apply-noise-tags`, a retention
prune, `admin resync-vector-metadata` or a classify refresh. A redaction that lands
before the write is refused by the tombstone guard and counted `redacted`, not
`error`, so it does not change the exit code.

**Side effects every metadata writer shares.** A metadata-only put re-inserts the
row's keyword-index entry, so two documents with tied scores can swap order in a raw
store search. The capture scan pages by offset while other writers run, so a run
concurrent with them can count a row twice (`already_recorded` the second time) or
skip one; a second run picks up a skipped row.

**Output.** `outcomes` counts every capture scanned in exactly one of this closed set:

| Outcome | Meaning | Written |
|---------|---------|---------|
| `would_write` / `written` | Record computed; written with `--apply` | yes (`--apply`) |
| `already_recorded` | Carries a current-version record | no |
| `stale_version` | Carries an older-version record; `--stale-versions` not passed | no |
| `stale_kept` | `--stale-versions`, but the capture-time record would become `cwd_absent` | no |
| `ephemeral` | Only temp-directory transcripts match | no |
| `not_a_capture` | The row lacks the sweep's marks (`source_system`, a `source_path` naming its `session_id`) | no |
| `transcript_missing` | No transcript matches the row's `session_id` | no |
| `ambiguous` | Matching transcripts disagree, or mix temp-directory and other | no |
| `redacted` | A redaction tombstone, read or landing before the write | no |
| `vanished` | Deleted while the run went | no |
| `error` | The record could not be computed, or the write raised | no |

`stale_replaced` counts the writes that replaced a stale record. `by_how`,
`by_project_from` and `by_resolved` count the records written (or that would be);
project names appear only as those counts, and text output caps each line at ten
buckets as `analyze domains` does. No path, session id or document id is printed. An
`error` is logged as `capture_record_backfill_failed`; any error makes `status`
`"partial"` and the exit code `1`, whatever `--format`.

**Serving change: none.** The record is stripped at the serving boundary
(`trellis.retrieve.servable`) and domain scoping reads `domain` alone, so packs are
identical before and after `--apply`
(`tests/unit/workers/session_capture/test_backfill_project_records.py::TestNothingServedChanges`).
Running `--apply` on a deployment is still a metadata write to stored documents.

### `trellis-session-capture eval-judge`

The first stage of the shared model-eval harness; to add another stage see [model-eval-stages.md](model-eval-stages.md).

An offline comparison of judge configurations ("arms") on the same transcripts. Each transcript is parsed with the sweep's own `parse_session`, judged with `distill_session` (same prompt builder, same context-window pre-flight, same parser) and passed through the sweep's own candidate gates (`gate_candidate`: secret scan, injection guard, worthiness). It stops there: no `MutationExecutor`, no document, event, vector or watermark write, and no store is opened.

```bash
trellis-session-capture eval-judge \
  --transcripts /path/to/transcripts \
  --arms arms.yaml \
  --output /scratch/judge-eval-1 \
  [--gold gold.jsonl] [--max-transcripts 50] [--timeout 60] \
  [--include-ephemeral] [--egress-labels] \
  [--case-kinds full,incremental] [--split-fraction 0.5]
```

The arm file (YAML or JSON) is `{"arms": [...]}`; unknown keys are refused:

```yaml
arms:
  - name: small-8k            # file-name safe; used in summary-<name>.json
    model: some-model
    base_url: http://127.0.0.1:11434/v1   # OpenAI-compatible endpoint
    api_key_env: JUDGE_KEY    # the NAME of the variable; the key is never in the file
    salient_chars: 8000       # default 8000, the sweep's default
    context_tokens: 4096      # default 4096, the sweep's default
    prompt_variant: default   # "default" (the production prompt) or "verbatim_evidence" (eval-only)
    max_tokens: 1200          # completion cap, default 1200, the sweep's; also reserved out of context_tokens
    local: false              # same meaning as llm.local in config.yaml
    provider: openai          # "openai" (default) or "anthropic" (needs the llm-anthropic extra; base_url is then the Messages endpoint)
    reasoning_effort: high    # optional, default unset; passed to the client as llm.reasoning_effort
    input_usd_per_mtok: 1.0   # optional price per million prompt tokens
    output_usd_per_mtok: 5.0  # optional price per million completion tokens
    concurrency: 1            # optional calls of this arm in flight at once (default 1; never fingerprinted)
```

**Reasoning effort.** Unset, the request is exactly what it was before the field existed. Set on an `openai` arm, it is sent verbatim as `reasoning_effort` on `chat.completions.create`; the endpoint decides which values it accepts. Set on an `anthropic` arm, the request carries `thinking: {type: adaptive}` and `output_config: {effort: <value>}` (documented values `low`, `medium`, `high`, `xhigh`, `max`) and no `budget_tokens`, because the fixed-budget form is deprecated on the 4.6 models and rejected on later ones. Adaptive thinking draws from `max_tokens`, so raise `max_tokens` (and `context_tokens` with it) to cover thinking and answer; it needs a 4.6 or later model, so set `model` too. Only the text blocks of a reply are parsed; thinking blocks are dropped. In `config.yaml` the same key, `llm.reasoning_effort`, is read from the parent `llm:` block only; a tier neither sets nor inherits it.

**Cost.** When both prices are set the arm summary carries `estimated_cost_usd`: prompt tokens times the input price plus completion tokens times the output price, per million, over calls that reported usage. Cache discounts are not modelled. Without both prices it is `null`. Prices are never part of the arm fingerprint, so changing one does not block a resume.

A reasoning model can spend the whole completion cap thinking and reply with no content; such a call is still `outcome: malformed` (production parses it the same way), but its row carries `empty_content: true` and `parse_error: "empty_content: the reply had no content"`, and the summary counts `empty_content_replies`. Raise `max_tokens` (and `context_tokens` with it) for such an arm. Each judge call gets a freshly built client, because each runs under its own event loop.

The key is read from the named environment variable by the registry's own client builder and is never logged or written. An endpoint that needs no key still needs the variable set to some value; an unset one exits `1` naming the arm and `api_key_env` (never the variable's name, which could be a key typed in its place), as does a missing provider extra or an unusable route. A missing `--transcripts` directory exits `1`. The output directory is refused (exit `1`) when it is inside a git work tree, because the rows hold distilled memory text from private transcripts; a directory it creates is `0700` and every file it creates is `0600`.

**Differences from the sweep, on purpose.** Every non-empty transcript is judged (the sweep's clean-session sampling would compare arms on different inputs). Like the sweep, a transcript from a throwaway project directory (`is_ephemeral_project`) is skipped, recorded as `outcome: skipped_ephemeral`; `--include-ephemeral` judges them too.

**Egress: two rules.** Each call row records which one decided (`egress_rule`) and, when withheld, why (`egress_reason`).

- `strict` (the default): no store is opened. A transcript that named any pack is treated as served `restricted` content and is withheld from an arm whose route is not `local: true` (`outcome: egress_withheld`, `egress_reason: pack_named`, nothing sent). Stricter than the sweep: a remote arm sees only transcripts that named no pack.
- `labels` (`--egress-labels`): the sweep's own rule. The configured stores are opened as the sweep opens them (`StoreRegistry.from_config_dir()`) and only read: each named pack's `PACK_ASSEMBLED` event and the labels of the documents it served, through the same function the sweep calls. A served document labelled above `internal` withholds the transcript from a non-local arm (`egress_reason: label_withheld`); any read that fails withholds it too (`egress_reason: unreadable`), on any arm, as the sweep holds such a session. Stricter than the sweep in two places, on any arm, because the opened stores may not be the deployment that served the transcript's packs: a named pack whose `PACK_ASSEMBLED` event the opened event log does not hold withholds the transcript (`egress_reason: pack_unrecorded`; the sweep skips such a pack), and so does a pack line that did not parse (`egress_reason: pack_unparsed`). The command exits `1` when the resolved config directory (`TRELLIS_CONFIG_DIR`, default `~/.trellis`) has no `config.yaml`, checked before anything is opened or created, or when the configured stores cannot be opened. No executor, no event, no write.

**Output.** `calls.jsonl` holds one row per transcript and arm (outcome, `unavailable_reason`, `egress_rule`, `egress_reason`, latency, prompt and completion tokens when the endpoint reported them, `reasoning_tokens` (the reasoning or thinking share of the completion tokens, `null` when not reported; the summary sums it over the calls that reported it), an `attempt_id` and an `arm_fingerprint`). `candidates.jsonl` holds one row per proposed candidate: its fields, its call's `attempt_id`, the deciding `gate` (`accepted`, `secret_scan`, `injection`, `worthiness`) and `worthiness` outcome, `evidence_check`, `evidence_grounded`, `evidence_in_window` and `within_arm_duplicate`. A candidate a secret scan blocked (`redacted: true`) keeps only its matched class labels and its booleans; title, memory, evidence, `memory_type` and `signal` are written as `null`. The eval scans `memory_type` and `signal` as well as the rendered memory (`eval_field_scan_classes`); `gate` stays the production gate's verdict. `summary-<arm>.json` holds the per-arm totals, and the same JSON is printed on stdout. A rerun skips every (transcript, arm) pair already in `calls.jsonl`, failures included; delete a row to retry it. A candidate row counts only if its `attempt_id` matches its pair's call row, so rows of an interrupted attempt are ignored. Resuming an arm whose model, `base_url`, `local`, `salient_chars`, `context_tokens`, `prompt_variant`, `max_tokens`, `provider` or `reasoning_effort` changed exits `1` naming the arm: use a new arm name or a new output directory. Each call row also records the run settings `egress_rule` and `include_ephemeral`, and resuming with a different egress rule or `--include-ephemeral` setting than the rows already in the directory exits `1` naming the setting. The output directory is made (or tightened) to `0700` and every file in it to `0600`, including ones already there; an `--output` that is present but not a directory (a file, a dangling link) exits `1`. When `--gold` is given, the `intersection` block carries a `reason` when no transcript was completed by every arm. A failed or timed-out call is recorded and the run continues. With every arm at `concurrency: 1` (the default) the arms run one call at a time and rows land in transcript order; when any arm's `concurrency` is above 1, each arm runs in its own pool of that many calls, a full arm never holds up another, and rows land in completion order (resume, refusals and summaries are unchanged). With `--egress-labels`, the label stores are read one egress check at a time across arms.

**Prompt variants.** `default` is the production prompt, byte for byte. `verbatim_evidence` is eval-only: the same prompt with the `attributed` rule and the `evidence` field changed to require an exact, contiguous quote copied character-for-character from the session text (20 to 300 characters, no paraphrase, no ellipsis, no added citation), and to omit a candidate that has none. It is derived from the production prompt by string replacement that fails at import if the replaced text is gone, so it cannot silently equal `default`. The sweep never uses it.

**What the metrics mean, and what they do not.**

- `evidence_check_meaningful`: `true` only when the arm's prompt variant asks for evidence as a verbatim quote (today only `verbatim_evidence`). **`evidence_check`, `grounded_rate`, `accepted_grounded_rate`, `evidence_too_short` and `evidence_in_window_rate` are only meaningful when it is `true`**: the `default` prompt asks for evidence as "a path, a command, a date", not a quote, so a model that follows it reads as ungrounded and the check measures nothing.

- `grounded_rate`: the share of candidates whose `evidence` string appears verbatim, whitespace-normalised, in the parsed conversation. It detects fabricated evidence. **Grounded is not the same as useful**: a grounded memory can be trivial, and a good memory whose evidence is paraphrased reads as ungrounded. Empty evidence counts as not grounded. Evidence under 20 characters, whitespace-normalised, is `evidence_check: evidence_too_short` with `evidence_grounded: null` (a word or two appears in almost any conversation); it counts as not grounded and is totalled in `evidence_too_short`.
- `evidence_in_window_rate`: the share whose evidence appears in the elided window the judge was actually shown. Grounded but not in the window means the quote came from text the judge never saw. That is worth reading, not proof of a defect.
- `duplicate_rate`: the share of candidates whose normalised title and memory exactly repeat an earlier candidate for the same transcript and arm. It does not catch paraphrases or duplicates across transcripts.
- `candidates_accepted`, `rejected_by_gate`: what the production gates would have let through. The gates are deterministic floors, not a quality grade.
- `failures`, `timeouts`, `mean_latency_s`, `prompt_tokens`, `completion_tokens`: cost and reliability. `mean_latency_s` covers calls the judge answered (`candidates`, `empty`, `malformed`); `failed_calls_mean_latency_s` covers sent calls that failed or timed out; token totals cover only the calls in `calls_reporting_usage`.

**Gold.** `--gold` takes JSONL rows `{"transcript_id": ..., "text": ..., "evidence": ...}` (`evidence` optional). `transcript_id` is the transcript's path relative to `--transcripts`, as written in the rows. Accepted candidates are matched one-to-one to gold rows of the same transcript: an evidence-quote containment (either way, normalised, the contained side at least 20 characters) scores 1.0, else normalised token Jaccard of title plus memory against the gold text, if at or above 0.5. The pairing is an optimal assignment (#1375): the most pairs, then the highest total score, with ties left after that broken by content, so neither the order of the candidates nor of the gold rows changes it. The greedy matcher it replaced (candidates in order, each to its best remaining row, a tie to the earlier row) depended on both orders and could give a row to a candidate that had an equal alternative while another candidate needed it; its figures are kept beside the primary ones for one release as `greedy_matched`, `greedy_precision` and `greedy_recall` in each `gold` and `intersection` block. In an incremental case the two can differ in either direction even with placement unchanged: total score ranks above located rows, so the assignment can give a candidate a higher-scoring unlocated row and leave a located row unpaired that greedy would have matched. `precision` is matched over accepted, `recall` is matched over gold rows, both over the transcripts the judge answered (`candidates`, `empty`, `malformed`). A transcript it did not answer (withheld, skipped, timed out, failed, too large) is not a miss: it is counted in `transcripts_not_judged_by_outcome` and its gold rows in `gold_rows_excluded_not_judged`. Arms that withheld or failed on different transcripts are then scored on different sets, so the printed report adds `intersection`: precision and recall per arm over only the transcripts every arm answered, with their count. Misses go to `unmatched-candidates-<arm>.jsonl` and `unmatched-gold-<arm>.jsonl` for a human to read. No model grades anything. A low precision can mean the gold set is incomplete rather than that the judge is wrong.

**Incremental cases.** `--case-kinds` takes `full` (the default: the whole session, as above) and/or `incremental`. An incremental case judges a transcript the way the sweep judges a session that grew since its last judgement: the turns from the split on are the conversation, and the turns before it reach the prompt only as the read-only `<already_captured>` block. The prior block and the sliced conversation come from production's own `plan_judge` and `slice_digest` (handed a progress record that says the first part was judged, with the `min_new_chars` floor off and the session idle), and the prompt from the same `build_distill_messages`; nothing is re-typed. The prompt is byte for byte the sweep's only for an arm at the production default `salient_chars` and `prompt_variant` (and the sweep's default 1,500-character prior block); an arm that sets either is judged with its own, as its full cases are. Its resume key is the transcript id plus `::incremental`.

- **The split** is `floor(turns × --split-fraction)` (default `0.5`), clamped so each part keeps at least one turn; it counts parsed turns, so it always falls on a turn boundary. It is a fraction of the transcript's turns chosen by the eval, not where a real first judgement stopped reading: the sweep's prior part ends wherever the session happened to be when it was last judged, which the eval cannot know. A transcript of fewer than two turns is `outcome: skipped_too_few_turns`, never sent. Each incremental call row records `case_kind`, `source_transcript_id`, `split_turn`, `turns_total` and `prior_context_chars` (the block's length, after the sweep's 1,500-character tail cut). With `incremental` among the kinds, the split fraction is a run setting: resuming with a different one exits `1`.
- **Repeat rate**, measured without a model. Each incremental candidate row gets `repeat`, `repeat_basis` and `prior_only_share`, compared against the prior block as shown (its elision marker dropped) and the new part's salient text. An evidence quote of at least 20 characters decides first: found in the new part, not a repeat (`evidence_in_new`); found only in the prior block, a repeat (`evidence_in_prior_only`). Otherwise the title and memory decide (`lexical`): of their distinct normalised word tokens of at least 4 characters, the share found in the prior block and not in the new part, a repeat at `>= 0.5` (`REPEAT_PRIOR_ONLY_SHARE`). Under 3 such tokens is `too_few_tokens`, `repeat: null`, and not measured. A paraphrase in new words lowers the share, so the lexical rule under-counts repeats. `repeat_rate` is repeats over measured candidates, `accepted_repeat_rate` the same over accepted ones; `repeat_by_basis` counts each basis.
- **Never blended.** The top level of `summary-<arm>.json` (and `intersection`) covers full cases only, carrying `case_kind: "full"`, exactly as before case kinds existed; a row with no `case_kind` reads as full. Incremental cases get their own `incremental` block in the same summary (the same metrics, plus `skipped_too_few_turns` and the repeat metrics) and the report its own `incremental_intersection`.
- **Gold for incremental cases** is the transcript's gold rows placed by their evidence, compared as the gold matcher compares it (case-folded, punctuation dropped). A row whose evidence is found in the turns after the split is kept. One found in the turns before the split and not after it belongs to the prior part and is left out (`placement.gold_rows_prior_only_excluded`). Evidence is looked for in salient text first; a row found in neither salient part is then looked for in the full text, tool input and output included, placed where each falls between the turns, and the same rule applies (`gold_rows_kept_by_full_text`, `gold_rows_prior_only_by_full_text`; a row salient text places never moves). The full text is read only when the turns it yields are exactly the parsed transcript's; otherwise (or when the file cannot be read, a tool input nested past the recursion limit included) its rows stay unlocated and the transcript is counted (`transcripts_full_text_unavailable`). One found in neither part of either text cannot be located (a paraphrased quote, or gold written for another version of the transcript) and is also left out of recall, and counted (`gold_rows_unlocated_excluded`). The matcher still pairs candidates with it, in the same assignment, which after pairs and score prefers located rows, so a tie goes to a located row: a candidate it pairs with an unlocated row leaves the precision denominator too, and is counted (`candidates_paired_with_unlocated_excluded`), rather than scored as a miss. Those candidates are listed in `excluded-candidates-<arm>-incremental.jsonl`. A second candidate restating the same row is a miss, as in a full case. `repeat_rate` still reads salient text only, so a candidate repeating a prior-part fact found only in tool output is a miss against precision (its gold row is the prior part's) but not counted as a repeat. A row with no evidence or evidence under 20 characters cannot be placed and is kept (`gold_rows_unplaceable_kept`), so give gold rows evidence. Placement reads the whole prior part, while the repeat check reads only the tail the judge was shown: placement asks whose fact a gold row is, and the earlier judgement read every prior turn; the repeat check asks whether the judge restated what it was shown as already captured. Placement re-reads the transcript; when it no longer parses to the recorded `turns_total` every row is kept and the transcript counted (`transcripts_placement_unavailable`). The placement counts in each arm's block cover the transcripts that arm completed, so `gold_rows` plus the two excluded counts is their gold rows before exclusion. Misses go to `unmatched-candidates-<arm>-incremental.jsonl` and `unmatched-gold-<arm>-incremental.jsonl`.

**Over-window prompts.** Every arm declares `context_tokens`, and the judge's own pre-flight refuses a prompt estimated over it, less `max_tokens`, before any call: the row is `outcome: unavailable`, `unavailable_reason: prompt_too_large`, nothing is sent, and, like every call the judge did not answer, its gold rows leave both denominators. Each summary block counts these by name in `skipped_exceeds_context`, so a small-window arm's figures are read against how many transcripts it never saw. The outcome keeps production's name, so rows written before the count existed still resume. Chunking a long transcript is not done.

### `trellis-session-capture eval-embeddings`

The second stage of the shared model-eval harness ([model-eval-stages.md](model-eval-stages.md)). An offline comparison of embedding models ("arms"): for a fixed set of queries with known relevant documents, which model retrieves them best? Each arm embeds the corpus once, in batches, then embeds each query and ranks that arm's corpus by cosine similarity in memory. No store is opened and nothing is written to one.

```bash
trellis-session-capture eval-embeddings \
  --corpus corpus.jsonl \
  --queries queries.jsonl \
  --arms arms.yaml \
  --output /scratch/embed-eval-1 \
  [--k 5,10,20] [--timeout 60] [--format json|text]
```

**Inputs.** All three are the operator's own files; none ships in the repo.

- Corpus JSONL, one row per document: `{"id": "d1", "text": "...", "sensitivity": "internal"}`. `sensitivity` (`public`, `internal`, `confidential`, `restricted`) is optional; see Egress. A duplicate `id` exits `1`. Text is cut at `EMBED_INPUT_CHAR_CAP` (8000 characters) before it is embedded, as the document write hook cuts a document. That matches the hook only: corpus ingest chunks a long file instead, and a reference served by its summary is embedded from that summary, so give such rows the text production embeds.
- Queries JSONL, one row per query: `{"query_id": "q1", "text": "...", "relevant_ids": ["d1", "d7"], "relevance": {"d7": 3}, "sensitivity": "public"}`. A query needs `relevant_ids`, `relevance` or both; `relevance` grades are integers `>= 1`, and an id listed only in `relevant_ids` is grade 1. A query is embedded as given, as retrieval embeds an intent. A duplicate `query_id` exits `1`.
- Arm file (YAML or JSON), `{"arms": [...]}`; unknown keys are refused:

```yaml
arms:
  - name: small-local           # file-name safe; used in summary-<name>.json
    model: some-embedding-model
    base_url: http://127.0.0.1:11434/v1   # OpenAI-compatible endpoint; omit for the provider's hosted default
    api_key_env: EMBED_KEY      # the NAME of the variable; an endpoint that needs no key still needs it set
    local: true                 # same meaning as embeddings.local in config.yaml; never inferred
    dimensions: 512             # optional, sent as `dimensions` for models that can shorten; production's embed path cannot send it
    batch_size: 32              # corpus rows per call (default 32, at most 2048)
    concurrency: 1              # optional calls of this arm in flight at once (never fingerprinted)
    input_usd_per_mtok: 0.02    # optional price per million prompt tokens
    output_usd_per_mtok: 0      # set 0 with an input price for estimated_cost_usd
```

The eval calls `embeddings.create` on an OpenAI-compatible client of its own, one batch per call, because production's `embedding_fn` embeds one text per call and reports no usage. A missing key variable, a missing `openai` package, or `local: true` on the hosted default endpoint (no `base_url`) exits `1` naming the arm.

**Egress.** A row or query reaches an arm only when `may_reach_route` admits its label on that arm's route, and the route is local only when the arm says `local: true`, read through `EgressGate.for_embedder` as production reads `embeddings.local`. **A row or query with no `sensitivity` is judged `restricted`**, stricter than production, which reads an unlabelled document as `internal`, so an unlabelled file reaches only a local arm; label rows `public` or `internal` to send them to a hosted arm. A withheld corpus row is never sent, is counted on its batch row (`rows_withheld`) and is absent from that arm's index; a batch with every row withheld is `outcome: withheld`. A relevant id withheld from an arm stays in that arm's denominators as a miss and is counted (`relevant_withheld`, and per arm `queries_with_relevant_withheld`), so an arm is not credited for a smaller corpus. A withheld query is `outcome: withheld` (`egress_reason: label_above_route`), never sent and never scored.

**Relevant ids missing from the corpus** are counted, never dropped silently: per query (`relevant_missing` beside `relevant_total`) and in the report's `queries` block (`with_missing_relevant`, `missing_relevant_ids`). They leave the denominators. A query none of whose relevant ids is in the corpus is `outcome: skipped`, `skip_reason: no_relevant_in_corpus`, and is never sent (`queries.no_relevant_in_corpus`).

**Metrics**, over the arm's own `ok` queries (`queries_scored`, in `metrics`) and again over the **common set**, the queries every arm scored `ok` (`common.queries` and `common.metrics` in each arm's summary, `common_queries` in the report), each with a seeded percentile bootstrap 95% interval (`<metric>_ci95`, `null` under two queries). Compare arms on the common set: a withheld query leaves only its own arm's denominator, so a hosted arm scored on one query and a local arm scored on two can both print recall 1.0 from different queries. An arm that scored nothing empties the common set (`common_queries: 0`, every common metric `null`).

- `recall@k` for each `--k`: relevant ids present in the corpus ranked within k, over relevant ids present in the corpus.
- `mrr`: the mean reciprocal rank of the first relevant id (0 when none is ranked).
- `ndcg@10`: linear gain (`grade / log2(rank + 1)`), the ideal ordering being every present relevant id sorted by grade.

Ties in cosine similarity keep corpus order. The arm summary also carries the core summary for the corpus and the queries (outcomes, token totals, latency), `prompt_tokens` over both, and `estimated_cost_usd` when both prices are set.

**Resume and refusals.** `corpus_calls.jsonl` has one row per arm and batch; `calls.jsonl` one per arm and query, with each relevant id's rank. A rerun skips every batch and query already recorded, failures included; an interrupted corpus embed resumes at the first batch with no row and re-embeds nothing that finished. An arm with a `failed` or `empty` batch runs no query (its `corpus.complete` is `false`) and the other arms go on; delete that batch's row to retry it. Every `ok` batch must keep its vector file, holding as many ids as its row's `rows_embedded`: a missing, short or unreadable file fails that arm before its queries run, named in `corpus.vectors_error` (with `corpus.complete` `false`) and never counted as a withheld row, while the other arms go on and keep their rows; delete the named batch's row (and the arm's query rows, if any) to embed it again. Resuming an arm whose `model`, `base_url`, `provider`, `dimensions`, `batch_size` or `local` changed exits `1`, as does a changed corpus file (every row records `corpus_sha256`) or, once queries have rows, a changed queries file (query rows also record `queries_sha256`; batch rows do not, so a changed queries file neither refuses a corpus resume nor re-embeds it). The key's variable name, `concurrency` and the prices are not fingerprinted. `local` must be a YAML or JSON boolean (the string `"true"` is refused), and `api_key_env` must look like a variable name. Neither a load error nor a build error prints a value from the arm file: a load error names the field and the rule, with any position segment the schema does not declare (a dict key, an unknown field's name) shown as `<key>` (or a YAML or JSON position and a fixed phrase), and a missing key is reported as "the environment variable named by api_key_env of arm <name> is not set", so a key typed into the file is not echoed.

**Output**, in a directory refused (exit `1`) inside a git work tree, made `0700` with every file `0600`: the two calls files, `vectors/<arm>/<batch_id>.npz` (the batch's ids and float32 vectors, written before the batch's row), and `summary-<arm>.json`. `--format json` (the default) prints `{"status": "ok", ...}` with the `queries` block and every arm's summary, or `{"status": "error", "error": ...}`; `--format text` prints the common-set count and one line per arm (its own figures, then the common set's, then any `vectors_error`). The exit code is the same in either format: `0` when the run finished, `1` on a configuration error, with the message on stderr.

### `trellis-session-capture eval-tags`

The third stage of the shared model-eval harness ([model-eval-stages.md](model-eval-stages.md)). An offline check of tagging: for documents whose tags a human wrote down, how often does each arm assign the same ones? No store is opened and nothing is written to one.

```bash
trellis-session-capture eval-tags \
  --sample sample.jsonl \
  --arms arms.yaml \
  --output /scratch/tag-eval-1 \
  [--timeout 60] [--format json|text]
```

**Inputs.** Both are the operator's own files; none ships in the repo.

- Sample JSONL, one row per document: `{"id": "r1", "text": "...", "expected": {"domain": ["gardening"], "content_type": "procedure", "scope": "project", "signal_quality": "high"}, "sensitivity": "internal", "metadata": {"title": "..."}}`. `expected` must name at least one of the four `ContentTags` facets, and a facet it leaves out is not scored for that row; `domain` is a list or one string, and `"domain": []` is scored (it expects no domain). The other three take their `ContentTags` values. `metadata` is optional and is what production's classifiers read beside the text (`title`, `source_system`, `file_path`, `entity_type`), built into the classification context by `default_context_builder` as the refresh and shadow passes build it. `sensitivity` is optional; see Egress. Unknown keys, an empty `expected`, a value outside a facet's vocabulary and a duplicate `id` exit `1` naming the line, never the row's text.
- Arm file (YAML or JSON), `{"arms": [...]}`; unknown keys are refused, and `kind` picks the arm's shape:

```yaml
arms:
  - name: deterministic          # file-name safe; used in summary-<name>.json
    kind: deterministic          # the ingestion pipeline: no model, no key, no cost
    domain_keywords:             # optional; stands in for classify.domain_keywords
      gardening: [tomato, compost]
  - name: some-model
    kind: llm                    # production's LLM tagger on one model
    model: some-chat-model
    base_url: http://127.0.0.1:11434/v1   # omit for the provider's hosted default
    api_key_env: TAG_EVAL_KEY    # the NAME of the variable; an endpoint that needs no key still needs it set
    provider: openai             # or anthropic
    local: true                  # same meaning as llm.local in config.yaml; never inferred
    reasoning_effort: low        # optional
    concurrency: 1               # optional, never fingerprinted
    input_usd_per_mtok: 0.10     # optional prices for estimated_cost_usd
    output_usd_per_mtok: 0.40
```

**What each kind runs.** A `deterministic` arm runs `build_ingestion_pipeline` (the structural, keyword-domain and source-system classifiers), with `domain_keywords` merged over the built-in keyword map as `classify.domain_keywords` is; its prices default to `0`, so its `estimated_cost_usd` is `0.0`. An `llm` arm builds its client with the registry's own provider code (`build_llm_client` for the `classify_shadow` consumer, from an `llm:` block holding only the arm's fields) and runs `LLMFacetClassifier` over an `EnrichmentService` with its defaults, called as the shadow pass calls it: the production prompt and parser, unchanged. That classifier maps the model's tags to `domain` and its classification to `document_form` (recorded on the call row, not scored), and assigns none of `content_type`, `scope` or `signal_quality`, so an `llm` arm's coverage of those three is `0` by construction. The eval wraps the arm's client only to apply `--timeout`, time the call and replace a provider exception with one carrying its class name alone. A missing key variable, a missing provider package, or `local: true` on the hosted default endpoint (no `base_url`) exits `1` naming the arm.

**What is scored** is each facet as the classifier returned it: before `to_content_tags` fills a missing `signal_quality` with `standard`, and before classify-on-write drops `domain`. It measures what a classifier says, not what a write keeps. A single-valued facet is its first value; `domain` values on both sides pass through the enrichment parser's `normalize_tag` before they are compared as sets. Comparison is otherwise exact.

**Egress.** A row reaches an `llm` arm only when `may_reach_route` admits its label on that arm's route, and the route is local only when the arm says `local: true`, read through `EgressGate.for_route` as production reads `llm.local`. **A row with no `sensitivity` is judged `restricted`**, so an unlabelled row reaches only a local arm. A withheld row is `outcome: withheld` (`egress_reason: label_above_route`), never sent and never scored. A `deterministic` arm sends nothing and sees every row.

**Outcomes.** `ok` (some facet got a value), `empty` (the classifier answered with no tags), `failed` (with `failure_kind`: the enrichment parser's own `parse_error`, `model_error` for a transport error or a timeout, or `model_identity_missing`; `error` names the exception class when one was raised) and `withheld`. Rows that are `ok` or `empty` are scored; `failed` and `withheld` rows are counted and not.

**Metrics**, per arm over its own scored rows (`facets`) and again over the **common set**, the rows every arm scored (`common.rows` and `common.facets` per arm, `common_rows` in the report). Compare arms on the common set: a row withheld from a hosted arm leaves only that arm's denominator. Each mean carries a seeded bootstrap 95% interval (`ci95`, `null` under two rows); a mean over no rows is `null`.

- `content_type`, `scope`, `signal_quality`: `expected` (rows naming the facet), `answered` (of those, rows the arm gave a value), `coverage` (answered over expected), `accuracy` (exact matches over expected: a blank counts as wrong) and `accuracy_when_answered`.
- `domain`: `exact_set` (predicted set equals expected set, over rows naming `domain`), `precision` (over rows where the arm predicted a domain), `recall` (over rows expecting a non-empty domain), each a mean of per-row values, and `coverage`.

Each arm's summary also carries `parse_failures`, `failure_kinds`, the core summary (outcomes, token totals, `mean_latency_s`, `estimated_cost_usd` when both prices are set) and, for an `llm` arm, `model` and `local`. The report's `sample` block counts rows, unlabelled rows and rows naming each facet.

**Resume and refusals.** `calls.jsonl` has one row per arm and sample row, with what the arm predicted. A rerun skips every pair already recorded, failures included. Resuming an arm whose `kind`, `domain_keywords`, `model`, `base_url`, `provider`, `local` or `reasoning_effort` changed exits `1`, as does a changed sample file (every row records `sample_sha256`). The key's variable name, `concurrency` and the prices are not fingerprinted, and neither is the production prompt's text: a resume across a change to it mixes rows from both prompts. `local` must be a YAML or JSON boolean (the string `"true"` is refused), and `api_key_env` must look like a variable name. Neither a load error nor a build error prints a value from the arm file: a load error names the field and the rule, with any position segment the schema does not declare (a dict key, an unknown field's name) shown as `<key>` (or a YAML or JSON position and a fixed phrase, and an unknown `kind` a fixed message), and a missing key is reported as "is the environment variable named by api_key_env of arm <name> set?", so a key typed into the file is not echoed.

**Output**, in a directory refused (exit `1`) inside a git work tree, made `0700` with every file `0600`: `calls.jsonl` and `summary-<arm>.json`. `--format json` (the default) prints `{"status": "ok", ...}` with the `sample` block, `common_rows`, `edge_caveat` (edge figures are not a model-quality score) and every arm's summary, or `{"status": "error", "error": ...}`; `--format text` prints the sample counts, the common-set count, the edge caveat as a `note:` line and, per arm, its outcomes and its own and common figures. The exit code is the same in either format: `0` when the run finished, `1` on a configuration error, with the message on stderr.

### `trellis-session-capture eval-extraction`

The fourth stage of the shared model-eval harness ([model-eval-stages.md](model-eval-stages.md)). An offline check of memory extraction: for texts whose entities a human wrote down, how many does each arm's run of production's extractor find, and how much does it add? No store is opened and nothing is written to one.

```bash
trellis-session-capture eval-extraction \
  --sample sample.jsonl \
  --arms arms.yaml \
  --output /scratch/extraction-eval-1 \
  [--timeout 60] [--format json|text]
```

**Inputs.** Both are the operator's own files; none ships in the repo.

- Sample JSONL, one row per source text: `{"id": "r1", "text": "...", "expected": {"entities": [{"name": "Example Org", "entity_type": "organization", "aliases": ["ExOrg"]}], "edges": [{"source": "ExOrg", "target": "Example Tool", "edge_kind": "uses"}]}, "sensitivity": "internal", "participant_names": ["Speaker A"], "metadata": {}}`. `entity_type`, `aliases`, `edges`, `edge_kind`, `sensitivity`, `participant_names` and `metadata` are optional. `"entities": []` is scored (it expects no entity); a row without `edges` is not scored on edges. An edge endpoint names an expected entity by its name or an alias. `participant_names` is the one field added for the extractor's path: the speaker labels corpus sync hands the draft policy for a conversation, read only for the `policy_kept` figures. `metadata` is kept on the row and read by nothing. Unknown keys, a blank alias, two expected entities sharing a name or alias, an edge endpoint naming no expected entity and a duplicate `id` exit `1` naming the line, never the row's text.
- Arm file (YAML or JSON), `{"arms": [...]}`; unknown keys are refused. `kind` is `llm`, the only kind:

```yaml
arms:
  - name: some-model             # file-name safe; used in summary-<name>.json
    kind: llm                    # production's memory extractor on one model
    model: some-chat-model
    base_url: http://127.0.0.1:11434/v1   # omit for the provider's hosted default
    api_key_env: EXTRACT_EVAL_KEY  # the NAME of the variable; an endpoint that needs no key still needs it set
    provider: openai             # or anthropic
    local: true                  # same meaning as llm.local in config.yaml; never inferred
    reasoning_effort: low        # optional
    max_tokens: 4000             # optional completion budget; unset sends production's
    concurrency: 1               # optional, never fingerprinted
    input_usd_per_mtok: 0.10     # optional prices for estimated_cost_usd
    output_usd_per_mtok: 0.40
```

**What an arm runs.** Production's memory extractor, `build_save_memory_extractor` (the path MCP `save_memory` and corpus sync run), built per row around a client the registry's own provider code builds for the arm (`build_llm_client` for the `memory_extraction` consumer), and called as `run_memory_extraction` calls it: `source_hint="save_memory"` and the same call and token budget (one call; `max_tokens` is the default of `TRELLIS_MEMORY_EXTRACTION_COMPLETION_TOKENS`, 1000, unless the arm sets `max_tokens`; the eval does not read the variable, so an arm without one measures the shipped default). The prompt (`MEMORY_EXTRACTION_V1`) and the parser are production's, unchanged. The extractor's alias-match stage answers no match, because the eval opens no graph, so every draft comes from the LLM stage. There is no deterministic arm: no shipped deterministic extractor reads prose. The eval wraps the arm's client only to apply `--timeout`, time the call and replace a provider exception with one carrying its class name alone. A missing key variable, a missing provider package, or `local: true` on the hosted default endpoint (no `base_url`) exits `1` naming the arm.

**Which figure is which.** `raw` scores the extractor's result as returned, before the memory draft policy and before any write. `policy_kept` scores the subset of the same drafts that `apply_memory_draft_policy` would keep: it drops a person-typed draft named as a conversation participant (the built-in labels plus the row's `participant_names`) and every edge naming one. Neither figure is what a write stores. `MEMORY_EXTRACTION_V1` tells the model not to produce edges, so the edge figures measure output the production prompt forbids.

**Matching.** Names on both sides pass through `normalize_entity_name` (trim, collapse whitespace, `casefold`, NFC); an expected entity matches a predicted name equal to its name or any alias. Matching is one to one in the extractor's order, so a second draft of an already matched entity is an unsupported extra. Types and kinds are compared after production's canonicalisers, ignoring case. A predicted edge is matched when both endpoints resolve to expected entities and an unmatched expected edge joins the same two in the same direction; among several such expected edges, one of the predicted edge's kind is taken first; an edge whose endpoint names no expected entity is counted in `endpoint_unmatched` and in `unsupported`. Production's parser keeps only edges keyed `source_id`/`target_id`, and those values are compared as names.

**Egress.** A row reaches an arm only when `may_reach_route` admits its label on that arm's route, and the route is local only when the arm says `local: true`, read through `EgressGate.for_route`. **A row with no `sensitivity` is judged `restricted`**, so an unlabelled row reaches only a local arm. A withheld row is `outcome: withheld` (`egress_reason: label_above_route`), never sent and never scored.

**Outcomes.** `ok` (at least one draft), `empty` (the extractor answered with none), `failed` (with `failure_kind`: the extractor's own, such as `parse_error` or `max_tokens_reached` for an unparseable reply the provider reports as cut off at the budget, or `error` for a transport error or a timeout, with `error` naming the exception class) and `withheld`. Rows that are `ok` or `empty` are scored; `failed` and `withheld` rows are counted and not. A reply the parser read only by salvage is scored and counted in `salvaged` by salvage kind.

**Metrics**, per arm, for `raw` and `policy_kept`, over the arm's own scored rows and again over the **common set**, the rows every arm scored (`common.rows`, `common.raw` and `common.policy_kept` per arm, `common_rows` in the report). Compare arms on the common set.

- `entities`: `precision` (over rows with a predicted entity), `recall` (over rows expecting one) and `f1`, each a mean of per-row values with a seeded bootstrap 95% interval (`ci95`, `null` under two rows); `micro`, the same three pooled over all rows, with the counts; `type_accuracy` over matched entities whose expected entity names a type; `unsupported`, the predicted entities that matched nothing.
- `edges`, over rows that state `edges`: `precision`, `recall`, `f1` and `micro` as for entities; `kind_accuracy` over matched edges whose expected edge names a kind; `unsupported` and `endpoint_unmatched`.

An empty denominator is `null`, never `0.0`. Each arm's summary also carries `parse_failures`, `failure_kinds`, `salvaged`, `llm_calls`, `model`, `local` and the core summary (outcomes, token totals, `mean_latency_s`, `estimated_cost_usd` when both prices are set). The report's `sample` block counts rows, unlabelled rows, expected entities, rows expecting edges and expected edges.

**Resume and refusals.** `calls.jsonl` has one row per arm and sample row, with what the arm extracted and each draft's `policy_kept` mark. A rerun skips every pair already recorded, failures included. Resuming an arm whose `model` or `local` changed exits `1`, as does a changed sample file (every row records `sample_sha256`). The key's variable name, `concurrency` and the prices are not fingerprinted, and neither is the production prompt's text. `local` must be a YAML or JSON boolean (the string `"true"` is refused). Neither a load error nor a build error prints a value from the arm file, whether it was typed as a value, a dict key or an unknown field's name, and a missing key is reported as "is the environment variable named by api_key_env of arm <name> set?". A failed call prints and logs nothing from the row.

**Output**, in a directory refused (exit `1`) inside a git work tree, made `0700` with every file `0600`: `calls.jsonl` and `summary-<arm>.json`. `--format json` (the default) prints `{"status": "ok", ...}` with the `sample` block, `common_rows` and every arm's summary, or `{"status": "error", "error": ...}`; `--format text` prints the sample counts, the common-set count and, per arm, its outcomes and its own and common figures for both views. The exit code is the same in either format: `0` when the run finished, `1` on a configuration error, with the message on stderr.

### `trellis-session-capture eval-reconcile`

The fifth stage of the shared model-eval harness ([model-eval-stages.md](model-eval-stages.md)). An offline check of the reconcile judge: for pairs of memories whose verdict a human wrote down, how often does each arm's run of production's judge give ADD, UPDATE, SUPERSEDE or NOOP as expected, and how often does it make the two costly mistakes? No store is opened, no document is written, no event is emitted and nothing served changes.

```bash
trellis-session-capture eval-reconcile \
  --sample sample.jsonl \
  --arms arms.yaml \
  --output /scratch/reconcile-eval-1 \
  [--timeout 60] [--format json|text]
```

**Inputs.** Both are the operator's own files; none ships in the repo.

- Sample JSONL, one row per pair: `{"id": "r1", "new": "...", "candidate": "...", "expected": "SUPERSEDE", "similarity": 0.9, "sensitivity": "internal", "metadata": {}}`. `new` is the incoming memory's text, `candidate` the stored near-duplicate's. `expected` is `ADD`, `UPDATE`, `SUPERSEDE` or `NOOP` in any case. `similarity` (0 to 1, default `0.85`, the MinHash index's default threshold) is printed in the judge's prompt as production prints the candidate's score. `sensitivity` is the pair's one label: production asks the predicate of both texts, so give the higher of the two. `metadata` is kept on the row and read by nothing. Unknown keys, an unknown verdict, a blank text and a duplicate `id` exit `1` naming the line and field, never the row's text.
- Arm file (YAML or JSON), `{"arms": [...]}`, exactly as `eval-extraction` takes it (`kind: llm`, `model`, `base_url`, `api_key_env`, `provider`, `local`, `reasoning_effort`, `max_tokens`, `concurrency`, prices). An arm without `max_tokens` sends the default of `TRELLIS_RECONCILE_COMPLETION_TOKENS` (200).

**What an arm runs.** Production's reconcile judge, `judge_reconcile`, called as `save_memory` calls it: the new text, a `ReconcileCandidate` (the row's `candidate` text and `similarity`), `--timeout` and the arm's `model` as the model id, on a client the registry's own provider code builds for the arm (`build_llm_client` for the `reconcile` consumer). The prompt (`build_reconcile_messages`) and the parser (`parse_verdict`) are production's, unchanged. `judge_reconcile` reads no store and emits no event; the client is wrapped only to time the call, record its usage and replace a provider exception with one carrying its class name alone, since the judge logs what it catches. A missing key variable, a missing provider package, or `local: true` on the hosted default endpoint exits `1` naming the arm.

**Egress.** As in `eval-extraction`: a row reaches an arm only when `may_reach_route` admits its label on the arm's route, read through `EgressGate.for_route` for the `reconcile` consumer, and **a row with no `sensitivity` is judged `restricted`**, so it reaches only a `local: true` arm. A withheld row is `outcome: withheld` (`egress_reason: label_above_route`), never sent and never scored.

**Outcomes.** `ok` (the judge returned the model's verdict, with `predicted` and `confidence`), `failed` and `withheld`. A judge fallback is `failed` with `fallback_reason` (and `failure_kind`) `timeout`, `model_error` (the call raised; `error` names the class), `malformed_response` (the parser refused the reply, an unknown verdict included) or `max_tokens_reached` (the parser refused a reply the provider reports as cut off at the arm's budget). Only `ok` rows are scored; a fallback is counted in `fallbacks` by reason, because production stores it as a plain ADD the model did not choose.

**Metrics**, per arm over its own scored rows, and again in `common` over the rows every arm scored (`common_rows` in the report). Compare arms on the common set.

- `accuracy`: the mean of per-row 0/1 with a seeded bootstrap 95% interval (`ci95`, `null` under two rows).
- `confusion`: `confusion[expected][predicted]`, the four verdicts each way.
- `per_verdict`: `expected` and `predicted` counts, `precision` and `recall` per verdict.
- `wrong_supersede` (predicted SUPERSEDE, expected anything else: it would hide a current memory) and `wrong_noop` (predicted NOOP, expected anything else: it would drop a new one), each with `count`, `rate` over scored rows and `false_positive_rate` over scored rows that did not expect that verdict.
- `confidence`: the mean model confidence of `correct` and of `incorrect` verdicts.
- Per arm only: `accuracy_as_served`, over scored and fallback rows, reading each fallback as ADD, as production serves it.

An empty denominator is `null`, never `0.0`. Each arm's summary also carries `rows_scored`, `fallbacks`, `failure_kinds`, `model`, `local` and the core summary (outcomes, token totals, `mean_latency_s`, `estimated_cost_usd` when both prices are set). The report's `sample` block counts rows, unlabelled rows and rows expecting each verdict.

**Resume and refusals.** `calls.jsonl` has one row per arm and sample row, with the verdict. A rerun skips every pair already recorded, failures included. Resuming an arm whose `model`, `base_url`, `provider`, `local` or `reasoning_effort` changed exits `1`, as does a changed sample file (every row records `sample_sha256`). The key's variable name, `concurrency` and the prices are not fingerprinted, and neither is the production prompt's text. Neither a load error nor a build error prints a value from the arm file, and a failed call prints and logs nothing from the row.

**Output**, in a directory refused (exit `1`) inside a git work tree, made `0700` with every file `0600`: `calls.jsonl` and `summary-<arm>.json`. `--format json` (the default) prints `{"status": "ok", ...}` with the `sample` block, `common_rows` and every arm's summary, or `{"status": "error", "error": ...}`; `--format text` prints the sample counts, the common-set count and, per arm, its outcomes, fallbacks, `accuracy_as_served` and its own and common figures. The exit code is the same in either format: `0` when the run finished, `1` on a configuration error, with the message on stderr.

### `trellis-session-capture eval-pack-judge`

A stage of the shared model-eval harness ([model-eval-stages.md](model-eval-stages.md)). An offline check of the shadow pack judge (`trellis analyze pack-judge`): for (intent, item text) pairs whose label a human wrote down, how often does each arm's run of production's judge answer `helpful`, `unhelpful` or `unsure` as expected, and how often does its reply fail the strict parser? No store is opened, no document is written, no event is emitted and nothing served changes.

```bash
trellis-session-capture eval-pack-judge \
  --sample sample.jsonl \
  --arms arms.yaml \
  --output /scratch/pack-judge-eval-1 \
  [--timeout 60] [--format json|text]
```

**Inputs.** Both are the operator's own files; none ships in the repo.

- Sample JSONL, one row per judged item: `{"id": "p1", "intent": "...", "item_text": "...", "expected": "unhelpful", "sensitivity": "internal", "metadata": {}}`. `intent` is a pack's task intent, `item_text` the text of one item it served. `expected` is `helpful`, `unhelpful` or `unsure` in any case; `unparsed` and `unjudgeable` are not answers and are refused. `sensitivity` is the pair's one label: the intent names what the pack served, and production keeps a whole pack off a non-local route when any of its items is not permitted, so give the higher of the two. `metadata` is kept on the row and read by nothing. Unknown keys, an unknown label, a blank text, an empty file and a duplicate `id` exit `1` naming the line and field, never the row's text.
- Arm file (YAML or JSON), `{"arms": [...]}`, exactly as `eval-extraction` takes it (`kind: llm`, `model`, `base_url`, `api_key_env`, `provider`, `local`, `reasoning_effort`, `concurrency`, prices). This stage does not send an arm's `max_tokens`, so an arm that sets one is refused (exit `1`).

**What an arm runs.** Production's one question, `_ask_judge` in `trellis.learning.pack_judge`, called as `judge_window` calls it (the intent and the item text), on a client the registry's own provider code builds for the arm (`build_llm_client` for the `pack_judge` consumer). The system prompt, the user template, the elision limits, the temperature, the answer cap and the strict parser (`parse_label`) are production's, imported unchanged. The client is wrapped to apply `--timeout` (`_ask_judge` sets none), time the call, record its usage and replace a provider exception with one carrying its class name alone. A missing key variable, a missing provider package, or `local: true` on the hosted default endpoint exits `1` naming the arm.

**Egress.** As in `eval-reconcile`: a row reaches an arm only when `may_reach_route` admits its label on the arm's route, read through `EgressGate.for_route` for the `pack_judge` consumer, and **a row with no `sensitivity` is judged `restricted`**, so it reaches only a `local: true` arm. A withheld row is `outcome: withheld` (`egress_reason: label_above_route`), never sent and never scored.

**Outcomes.** `ok` (the reply parsed as one of the three answers, with `predicted` and `reported_model`), `failed` and `withheld`. A `failed` row carries `failure_kind`: `unparsed` (the parser refused the reply; counted in `parse_failures`), `timeout`, or `error` (the call raised; `error` names the class). Only `ok` rows are scored, as production keeps an unparsed row out of calibration.

**Metrics**, per arm over its own scored rows, and again in `common` over the rows every arm scored (`common_rows` in the report). Compare arms on the common set.

- `agreement`: the mean of per-row 0/1 with a seeded bootstrap 95% interval (`ci95`, `null` under two rows); `correct` and `rows` beside it.
- `confusion`: `confusion[expected][predicted]`, the three answers each way.
- `per_label`: `expected` and `predicted` counts, `precision` and `recall` per label. `unhelpful` recall is the share of human-unhelpful items the judge also called unhelpful.
- `kappa`: production's `cohens_kappa` over the rows where both sides said `helpful` or `unhelpful` (`kappa_n`), or `null` with `kappa_unavailable` naming why.
- Per arm only: `parse_failures`, and `agreement_as_served` over scored and unparsed rows, counting each unparsed reply as a miss.

An empty denominator is `null`, never `0.0`. Each arm's summary also carries `rows_scored`, `failure_kinds`, `model`, `local` and the core summary (outcomes, token totals, `mean_latency_s`, `estimated_cost_usd` when both prices are set). The report carries `prompt_version` and `prompt_fingerprint` (production's `prompt_fingerprint()`), and its `sample` block counts rows, unlabelled rows and rows expecting each label.

**Resume and refusals.** `calls.jsonl` has one row per arm and sample row, with the label. A rerun skips every pair already recorded, failures included. Resuming an arm whose `model`, `base_url`, `provider`, `local` or `reasoning_effort` changed exits `1`, as does a changed sample file (`sample_sha256`) or a changed judge prompt (`prompt_fingerprint`, `prompt_version`), each recorded on every row. The key's variable name, `concurrency` and the prices are not fingerprinted. Neither a load error nor a build error prints a value from the arm file, and a failed call prints and logs nothing from the row.

**Output**, in a directory refused (exit `1`) inside a git work tree, made `0700` with every file `0600`: `calls.jsonl` and `summary-<arm>.json`. `--format json` (the default) prints `{"status": "ok", ...}` with the prompt identity, the `sample` block, `common_rows` and every arm's summary, or `{"status": "error", "error": ...}`; `--format text` prints the prompt identity, the sample counts, the common-set count and, per arm, its outcomes, parse failures, `agreement_as_served` and its own and common figures. The exit code is the same in either format: `0` when the run finished, `1` on a configuration error, with the message on stderr.

### `trellis-session-capture eval-precedent`

A stage of the shared model-eval harness ([model-eval-stages.md](model-eval-stages.md)). An offline check of local precedent distillation: for traces whose verdict a human wrote down, how often does each arm's run of production's distiller say correctly whether the run teaches a reusable lesson, in the right direction, and how often does it make the two costly mistakes? No store is opened, no record or document is written, no event is emitted and nothing served changes.

```bash
trellis-session-capture eval-precedent \
  --sample sample.jsonl \
  --arms arms.yaml \
  --output /scratch/precedent-eval-1 \
  [--timeout 60] [--format json|text]
```

**Which call, and why.** `distill_trace_local` (`trellis.learning.precedent_local`, the `precedent_distill` consumer behind `trellis worker distill-precedents-local`): the local-model tier of [adr-precedent-record.md](../design/adr-precedent-record.md), whose records feed the governed `precedent.candidate` operation. It reads one trace and answers lesson or no lesson, which fits one sample row per case. The other precedent model call, `PrecedentMiner._ask_llm` (`trellis worker mine-precedents`), reads up to 20 failure traces at once into loose legacy `Precedent` objects and is a manual-only job; it is not evaluated here. Neither call runs on a schedule today. The deterministic distiller makes no model call.

**Inputs.** Both are the operator's own files; none ships in the repo.

- Sample JSONL, one row per trace: `{"id": "p1", "trace": {...}, "expected": {"verdict": "lesson", "lessons": [{"kind": "avoid", "terms": ["lockfile"]}]}, "sensitivity": "internal", "metadata": {}}`. `trace` is a whole trace as `trellis ingest trace` takes it. `expected.verdict` is `lesson` or `no_lesson`. `expected.lessons` is optional and allowed only with `lesson`: each entry names a lesson's direction (`do` or `avoid`) and one or more words its text must carry. `sensitivity` is the trace's label. `metadata` is kept on the row and read by nothing. Unknown keys, an unknown verdict or kind, a bad trace and a duplicate `id` exit `1` naming the line and field, never the row's text.
- Arm file (YAML or JSON), `{"arms": [...]}`, exactly as `eval-extraction` takes it (`kind: llm`, `model`, `base_url`, `api_key_env`, `provider`, `local`, `reasoning_effort`, `concurrency`, prices). This stage does not send an arm's `max_tokens`, so an arm that sets one is refused (exit `1`).

**What an arm runs.** Production's `distill_trace_local` on the row's trace, through a `LocalModelRunner` built for the `precedent_distill` consumer from the arm's own `llm:` block, with no document store and no event log, on a client the registry's own provider code builds for the arm. The prompt, the strict parser, the drop of a lesson that restates the intent, the drop of one that fails the record schema and the confidence cap (`0.5`) are production's, unchanged; the per-call `MEMORY_OP_JUDGED` event production emits is not. The client is wrapped to time the call against `--timeout`, record its usage and replace a provider exception with one carrying its class name alone. A missing key variable, a missing provider package, or `local: true` on the hosted default endpoint exits `1` naming the arm.

**Timeout.** Production sets no timeout on this call: the worker waits as long as the model takes. The eval cuts each call at `--timeout` seconds (default `60`) and records it as `failed` (`timeout`), so raise `--timeout` for a slow local model rather than read its timeouts as model failures.

**Egress.** As in `eval-extraction`: a row reaches an arm only when `may_reach_route` admits its label on the arm's route, read through `EgressGate.for_route` for the `precedent_distill` consumer, and **a row with no `sensitivity` is judged `restricted`**. Such a row is `outcome: withheld` (`egress_reason: label_above_route`). Production refuses any route not declared `local: true` for this consumer whatever the label, and its worker stops on that refusal (`EXIT_POLICY`). This stage does the same: **an arm without `local: true` is refused**, exit `1` naming the arm, before any row runs, since it would withhold every row and leave no row common to every arm. It compares local models only. Production's refusal is still caught per row as a second line (`withheld`, `route_not_local`).

**Outcomes.** `ok` (the model replied in the documented shape; the row carries the model's `verdict`, `kept`, the number of records production kept, the kept `records` and the `skips` behind any dropped lesson), `failed`, `withheld` and `skipped`. `failed` has `failure_kind` `unparsed` (the strict parser refused the reply), `timeout` or `error` (the call raised; `error` names the class). `skipped` is a trace production would not send: the deterministic tier already covers it (`deterministic_covered`) or it says nothing beyond its intent (`no_content`); no call is made. Only `ok` rows are scored.

**Metrics**, per arm over its own scored rows, and again in `common` over the rows every arm scored (`common_rows` in the report). Compare arms on the common set. A row reads `lesson` when production kept at least one record from the call, `no_lesson` otherwise.

- `accuracy`: that verdict against `expected.verdict`, the mean of per-row 0/1 with a seeded bootstrap 95% interval (`ci95`, `null` under two rows).
- `confusion`: `confusion[expected][predicted]`, 2x2.
- `false_lesson` (recorded a lesson where none was expected: a noise candidate) and `missed_lesson` (recorded nothing where a lesson was expected), each with `count`, `rate` over scored rows and `false_positive_rate` over scored rows that did not expect that verdict.
- `model_verdict_accuracy`: the model's own `lesson`/`no_lesson` reply, before production's drops.
- `lessons`, over the rows that list expected lessons: a kept record matches an expected lesson when its kind is the lesson's and every term appears, case-folded, in its action, trigger or because text, one record to one lesson. The count is a maximum matching, so it does not depend on the order of the records or the lessons. `precision` is matched over kept records, `recall` matched over expected lessons. It checks subject and direction, not wording.
- Per arm only: `accuracy_as_served`, over scored and failed rows, reading each failed row as `no_lesson`, since production records nothing for it.

An empty denominator is `null`, never `0.0`. Each arm's summary also carries `rows_scored`, `failure_kinds`, `egress_reasons`, `skip_reasons`, `dropped` (lessons production dropped from scored rows, by reason), `model`, `local` and the core summary (outcomes, token totals, `mean_latency_s`, `estimated_cost_usd` when both prices are set). The report's `sample` block counts rows, unlabelled rows, rows expecting each verdict and rows listing lessons.

**Resume and refusals.** `calls.jsonl` has one row per arm and sample row, with the kept records' text. A rerun skips every pair already recorded, failures included. Resuming an arm whose `model`, `base_url`, `provider`, `local` or `reasoning_effort` changed exits `1`, as does a changed sample file (every row records `sample_sha256`). The key's variable name, `concurrency` and the prices are not fingerprinted, and neither is the production prompt's text. Neither a load error nor a build error prints a value from the arm file, and a failed call prints and logs nothing from the row.

**Output**, in a directory refused (exit `1`) inside a git work tree, made `0700` with every file `0600`: `calls.jsonl` and `summary-<arm>.json`. `--format json` (the default) prints `{"status": "ok", ...}` with the `sample` block, `common_rows` and every arm's summary, or `{"status": "error", "error": ...}`; `--format text` prints the sample counts, the common-set count and, per arm, its outcomes, failures, `accuracy_as_served` and its own and common figures. The exit code is the same in either format: `0` when the run finished, `1` on a configuration error, with the message on stderr.

## API Authentication

The REST API authenticates with scoped API keys (roadmap item E.5, issue #191).

### Modes

`TRELLIS_AUTH_MODE` controls the posture:

| Mode | No credential | Invalid credential | Valid credential |
|------|---------------|--------------------|------------------|
| `off` | passes, all scopes | passes, all scopes | passes, all scopes |
| `optional` | passes, all scopes (migration mode) | 401 | scoped |
| `required` | 401 | 401 | scoped |

When `TRELLIS_AUTH_MODE` is **unset**, the mode is inferred for backwards
compatibility: `required` if `TRELLIS_API_KEY` is set, else `off`. An invalid
value crashes at startup — there is no silent fallback. `off` and `optional`
log a loud startup warning.

### Token format and headers

Tokens look like `trellis_ak_<key_id>.<secret>` — `key_id` is 12 hex chars,
the secret half is never stored (only its SHA-256). Present a token on either
header (`X-API-Key` wins when both are sent):

```
X-API-Key: trellis_ak_4f3a2b1c0d9e.zJx...
Authorization: Bearer trellis_ak_4f3a2b1c0d9e.zJx...
```

**Legacy shared secret:** a token exactly matching `TRELLIS_API_KEY` is
granted all scopes, so single-secret deployments keep working while
migrating to scoped keys.

### Scopes

Seven scopes: `read`, `ingest`, `mutate`, `admin`, plus the two read-clearance
scopes `confidential` and `restricted` and the narrowing scope `external` (see
[Sensitivity](#sensitivity-clearance)). `admin` implies all others except
`external`, which grants nothing by itself and is only minted as `read,external`.
The router → scope map:

| Router (`/api/v1`) | Required scope |
|--------------------|----------------|
| `retrieve` (search, packs, entities, traces, precedents) | `read` |
| `ingest` (traces, evidence, vectors, bulk) | `ingest` |
| `mutations` (`/commands/batch`) | `mutate`, plus `admin` per operation — see below |
| `curate` (precedents, links, entities, documents, feedback) | `mutate` |
| `extract` (`/extract/drafts`) | `mutate` |
| `admin` (health, stats, effectiveness, advisories, vector reset) | `admin` |
| `explore` (`/documents`, `/graph/history`) | `read` |
| `explore` (`/events`, `/events/{event_id}`, `/packs`, `/packs/{pack_id}`) | `admin` (route-level, replays other callers' pack telemetry) |
| `analyze` (`/analyze`, `/analyze/{report}`) | `admin` (every report replays other callers' pack telemetry) |
| `observations` GETs | `read` |
| `observations` POSTs (`/observations`, `/measurements`) | `mutate` |
| `policies` GETs | `read` |
| `policies` POST / DELETE | `admin` |

`/commands/batch` accepts any `Operation`, and `mutate` alone is not enough
for all of them: a batch containing any operation outside
`NON_DESTRUCTIVE_OPERATIONS` (entity merge, redaction, retention prune,
alias rebind, link/label removal, schedule/settings/classify-rule writes —
see `trellis.mutate.immutable_core`) is refused whole, with no command
executed, unless the key carries `admin`. The 403 body names every refused
operation. `requested_by` on a command stays a caller-chosen audit label;
holding `admin` does not make it verified.

`/healthz`, `/readyz`, `/api/version`, `/metrics`, and `/ui` stay reachable
without a credential by default (see [Production exposure](#production-exposure)
for what `/readyz` and `/metrics` reveal to anonymous callers). A valid key
lacking the required scope gets 403; missing or invalid credentials get an
undifferentiated 401 (the failure category is logged server-side only).

### Sensitivity clearance

A document can carry a sensitivity label (`public`, `internal`, `confidential`,
`restricted`), set with the optional `sensitivity` argument of MCP `save_memory`
and `save_knowledge` (for `save_knowledge` it labels the evidence document
created from `content`). A reader is served a labelled document only when its
key holds the matching scope:

| Key scopes | Reads up to |
|------------|-------------|
| `read` (and `ingest`, `mutate`) | `internal` |
| `confidential` | `confidential` |
| `restricted`, `admin` | `restricted` |
| `read,external` | `public` |

An unlabelled document reads as `internal`, so a store with no labels behaves
exactly as before. A key can only label up to its own clearance. Withheld items
appear in a pack's withholding note as `sensitivity N`, as counts only. MCP over
stdio, auth mode `off`, and the CLI are unrestricted. A document labelled above
`internal` is not memory-extracted, and the `save_memory` reply says so.
Graph nodes and entities carry no label.

**An `external` key** (`trellis admin api-keys create --name <n> --scopes read,external`)
is the one key that inverts that default. It reads at `public`, so a pack, a
search, `GET /documents` and `get_items` serve it only a stored document someone
labelled `public`: an unlabelled document reads `internal` and is withheld.

**The tier is enforced only under auth mode `required`.** With `TRELLIS_AUTH_MODE`
`off`, or `optional` and the key omitted from the request, no key is presented
and nothing here applies: the caller reads as trusted. Trusted-local callers and
MCP over stdio read at `restricted`. Deploy the keys behind `required`.

The rule the tier is built on is that **what an `external` key receives does not
depend on anything it may not read**. The public path therefore never ranks a
hidden row: a pack, a search page and a document list are computed from the
documents labelled `public` alone, so a document the key may not read is in no
result set and in no score's statistics. Adding or removing such documents leaves
every payload this key gets unchanged, apart from ids and clocks drawn per call.
The residuals are listed under "does not guard" below (timing, and a row the
document store cannot parse). The points that follow are each a change for this key
alone: every other key is served exactly what it was.

- **One predicate decides "public", on every surface.** A document is served to
  this key only when its stored `data_classification` is exactly the record the
  labelling paths write for `public` (`save_memory` / `save_knowledge`
  `sensitivity`, and `curate classify-sensitivity`):
  `{"sensitivity": "public", "regulatory_tags": [], "jurisdiction": [],
  "classified_by": ["caller"], "classification_version": "1"}`. The store filter and
  the per-row gate both take that record from one function
  (`trellis.schemas.classification.is_public_label` and `public_label_record`), so
  the list, `GET /documents/{id}`, `GET /search`, `GET /documents?q=`, a pack and
  `get_items` cannot disagree. A document whose record merely *reads* `public`, a
  bare `{"sensitivity": "public"}`, `classified_by: ["import"]`, regulatory tags or a
  jurisdiction, is served by none of them: the predicate fails closed. A clearance
  above `public` is unchanged (it reads the sensitivity value). **Frontmatter is
  not enough.** `ingest-corpus` stores a file's `sensitivity` or
  `data_classification` frontmatter as the bare record, so a corpus document is
  served to no `external` key until a person relabels it:
  `trellis curate classify-sensitivity <doc_id> --sensitivity public` (or
  `POST /api/v1/documents/{doc_id}/sensitivity`). That command writes the exact
  record, or refuses with the names of the fields it would discard (it replaces
  `classified_by` and does not refuse over it). A test pins a
  hand-written copy of the record against both the filter and the gate
  (`tests/unit/retrieve/test_public_label_pin.py`), so a schema change that would
  turn every stored `public` document into an empty answer fails on purpose.
- **Only two axes run, and neither asks a store to search.** The document store is
  asked for one thing: the documents labelled `public`
  (`DocumentStore.list_documents(filters=...)`, equality on the label evaluated in
  the query), newest first, at most 2000. The clearance check then judges every row
  a second time, so it can only narrow. A pack reads them once for both axes. The
  **keyword axis** matches and scores those rows itself and never calls
  `DocumentStore.search`, because a full-text index covers every row and a word
  looked up in it is looked up among hidden rows. A document matches when its text
  holds **any** of the query's words, the reading both stores' full-text queries
  give (SQLite `OR`-joins the first 20 `[A-Za-z0-9]+` words, Postgres uses an
  any-term `tsquery`). The score is BM25 with the document count and document
  frequency taken over the public rows read (ties break on `doc_id`). Matching is
  whole-word, ASCII, case-insensitive: the stores' tokenisers (SQLite `unicode61`
  folding of diacritics, stemming on Postgres, non-ASCII words) are **not**
  reproduced, so a query that depends on them matches differently on this path.
  The **semantic axis** never calls `VectorStore.query` (two backends filter after an
  over-fetch, so a hidden row would still push a public one out): it reads each
  public document's own stored vector with `VectorStore.get` (one `get` per public
  document, so on a networked backend that is one round trip each, reasoned here and
  not measured), computes cosine locally (ties on `doc_id`) and skips a row whose
  vector is missing, unusable or the wrong width. A document the corpus ingest
  split into chunks has chunk vectors and no parent vector, so the semantic axis
  cannot read it: `axes.semantic` still reads `ran` and `axes.failed` is empty, and
  the keyword axis still finds it. Only these two axes run, by allow-list: a graph
  strategy or a plugin strategy is not asked, so a strategy added later fails
  closed. One that did not run is listed in `axes.failed`. Ranking quality on this
  path differs from the internal path, by design.

- **A chunk is never served to it.** A chunk is a slice of a document
  (`<parent>#chunk-N`). A pack, `GET /search`, `GET /documents`, MCP `search` and
  `get_items` serve it none, and a chunk id answers exactly as a missing id
  (`GET /documents/{id}` is a 404, `get_items` lists it as not found). The label
  of the whole document is what the key may read; a chunk is not a whole document.
- **Text and metadata come from the stored document row, never from the vector
  row.** The vector row is an embed-time snapshot: its text and metadata can lag a
  later edit or relabel, and a stale copy is not something the key may read. The
  excerpt is cut as a pack cuts it (`truncate_excerpt`, the configured excerpt
  limit). An item that has no stored row is withheld.
- **Metadata is an allowlist: `title` and `document_form`, and nothing else.**
  `title` is kept when it is a non-empty string, as stored: it is not capped and not
  stripped of markup, and MCP `index=True` lines flatten its whitespace and cut it
  to 80 characters, nothing more. A legacy `content_type` outside the facet
  vocabulary is shown as `document_form`. Every other key is dropped from what is
  served: entity and trace ids, supersession and reconcile pointers, source paths,
  tags, scoring and gating keys, lifecycle state, labels, shadow tags and anything a
  writer adds later. Dropped from the response is not dropped from the query: a
  caller's `domain` and tag filters are matched against the public document's own
  stored metadata, which the response never shows, so a filter can test those
  fields of a document labelled `public` (never of a document that is not). A key a new writer adds is therefore not served until someone
  adds it to `PUBLIC_METADATA_KEYS` (`trellis.retrieve.sensitivity`), and the strategy
  that found an item still reads as `strategy_source`. A sectioned pack routes an
  item to a section from the allowlisted metadata only, so a section's affinity,
  content-type or scope filter cannot be used to read a stored field the pack would
  not serve.
- **No count sees past the filter.** `withholding` keeps its keys and reads zero
  or empty in every one of them, apart from `served_count`, which is what the
  caller was sent; `rejected_items` is empty; `candidates_found` counts only the
  items that passed the readable, archived, noise, supersession and class-prior
  gates. No MCP surface prints a `**Withheld:**` line. The `axes` block reads
  `"graph": "absent"` for this key, since a pack to it never runs a graph axis and
  a report of one would describe the graph. Over REST a document row carries no
  `rank` for this key, and `include_chunks` is echoed `false` whatever was asked.
- **`GET /search`, `GET /documents?q=`, a no-`q` `GET /documents` and a pack share
  one read of the public rows.** The keyword page is the first `limit` of the public
  matches, in the order above, and a no-`q` list is the newest public rows; nothing
  is read past the public rows, so a page is as long as it would be if the
  unreadable documents did not exist.
- **The ceiling is "the newest 2000 public documents".** One read holds at most 2000
  documents labelled `public` (`PUBLIC_ROW_CEILING`), newest first. The label is a
  query predicate, so a hidden row cannot reach the ceiling or choose which public
  rows are in it: it is a function of what the key may read and nothing it may not,
  and no score's statistics include a hidden row, with no qualifier. Above 2000
  public documents the older ones are out of reach of the keyword and semantic
  reads, a count is a clip, and `GET /documents` reports `total_exact: false`; a pack
  and `/search` carry no field for it.
- **Public reads are bounded.** A public read lists and tokenises up to 2000 whole
  documents however narrow the question, so at most `MAX_CONCURRENT_PUBLIC_READS`
  (2, a constant in `trellis.retrieve.public_rank`) run at once in a process. A read
  over the limit is refused at once, never queued: REST answers `429` with
  `Retry-After: 1` (documented in the OpenAPI spec on `/search`, `/packs`,
  `/packs/sectioned` and `/documents`, body code `public_read_busy`), and MCP answers
  an error result whose text reads `public_read_busy: ... (retry_after_seconds=1)`
  (the server raises code `-32004` with `data.retry_after_seconds`, but the MCP SDK
  puts only the error flag and that text on the wire, so a client reads the text). Only
  public reads take a slot, and the refusal depends on public traffic alone, so it
  says nothing about hidden rows or about other keys' traffic. A key that reads
  above `public` is never counted and never refused. The limit is per process: a
  deployment of several workers holds that many reads per worker.
- **`/api/version` answers as an anonymous probe does** (no provenance and no
  write-behaviour settings unless `TRELLIS_OPS_DETAIL` is `public`), as `/readyz`
  does.

A pack to an `external` key carries no advisory and no capture-health banner. It
is not drawn into the holdout, and it neither reads nor writes session dedup, so a
`session_id` neither thins its pack nor records one for another caller to be thinned
by. It emits no `PACK_ASSEMBLED`, so it is outside holdout, attribution, promotion
and every other reader of that event. It emits `PUBLIC_PACK_SERVED`
(`pack.public_served`) instead, with exactly `pack_id`, `served_item_ids`, `count` and
`key_id`, so what the key read is still audited. The feedback prior never runs on
this path, whatever `feedback_prior_mode` says, so the event never carries a
`feedback_prior` block. The key cannot write a feedback
row for its pack (its scope satisfies `read` and nothing else, so `POST
/packs/{pack_id}/feedback` and MCP `record_feedback` refuse it), which is why no
reader waits for one. `get_items` still emits `pack.items_fetched`, as it does for
every caller: it names the ids the caller itself asked for and the ones it was
served, and nothing in `src/` reads that event.

Anything that cannot carry a label is refused to it. Over REST these answer
403 with the reason: `/graph/search`, `/graph/search/facets`, `/entities/{id}`,
`/traces`, `/traces/domains`, `/traces/{id}`, `/precedents`, `/precedents/domains`,
`/graph/history`, `/observations`, `/measurements`, `/policies`, `/policies/{id}`
and `/classify/rules`. Over MCP `get_graph`, `get_lessons`, `get_file_context` and
`query_observations` raise a policy-denied error with the same reason, and
`get_items` answers a graph or trace id exactly as it answers a missing one.
`/readyz` returns the status line an anonymous probe gets. It can write nothing:
the scope satisfies `read` and no other scope, and minting it beside `ingest`,
`mutate`, `admin`, `confidential` or `restricted` is refused. If a stored key
somehow holds both, the lower clearance wins and the key stays read-only. A stored
scope string is matched without regard to case or surrounding space, per list
element: a stored list `["read", "External"]` holds `external`, so a hand-edited key
row cannot fall back to `internal`. A single string `"read,external"` is neither
scope (it holds no `read`, its clearance is `internal`, and every route answers
403). A label
is judged on the stored document row, never on the metadata a pack item carries.

An existence probe by id stays closed: a document the key may not read, a chunk and
an id that does not exist answer in the same words. So does a row whose stored
metadata cannot be parsed (not JSON, empty, nested past the recursion limit, an integer
past the parser's digit limit, or on SQLite not valid UTF-8, and on Postgres a JSONB string
that is not JSON): on REST
`GET /documents/{id}` and in `get_items` it answers as a missing id, and a mixed
`get_items` call lists it among the not-found ids without failing the call. A store
fault (an outage, a failed query) still answers 500, because it does not depend on
the id, and a key above `public` still sees the 500 for such a row.

In a list, a search page or a pack the same row is withheld, not failed: the public label
filter does not match a row whose metadata cannot be read as a JSON object, so every other
row is still served. SQLite records it as a `public_read_unparseable_row` warning, one per
such row per read (the event the by-id read uses); on Postgres a JSONB value that is not an
object never matches the filter, so there is nothing to record. A key above `public` is
unchanged. This covers unreadable *metadata* only: a row labelled public whose `doc_id`,
`content`, `content_hash`, `created_at` or `updated_at` is not valid UTF-8 cannot be decoded
into a page, and still makes every external read answer 500 on SQLite while it exists.

Status and body do not depend on hidden rows; response time does. On SQLite, `/documents?limit=5` over 200 public rows took 6.2 ms with no hidden
row, 90.3 ms with 20,000 and 432.3 ms with 100,000, because the label filter scans
every row. That time is also how long a read holds one of the two slots, so it moves
how often other external keys are answered 429.

What this does **not** guard: a `read` key, and every key that existed before,
still reads everything unlabelled. Nothing labels a document `public`
automatically; that is a human act (`save_memory`/`save_knowledge`
`sensitivity`, or `curate classify-sensitivity`), and a document whose label is
missing, malformed or not the exact public record is never served to an `external`
key. In particular a corpus file's `sensitivity: public` frontmatter is not enough:
it is stored bare and served to no `external` key until a person runs
`trellis curate classify-sensitivity <doc_id> --sensitivity public`. The key does not
bound what an operator labels `public`, does not limit domains, and the `/ui`
page and other routes that need no credential are unchanged. It also does not
guard:

- **Timing, and what a public read costs the process.** A request that has to read
  more documents takes longer, and latency is not equalised. A public read lists and
  tokenises up to 2000 whole documents however narrow the question, in pure Python
  under the GIL, so the process-wide limit bounds how many run at once and not what
  one costs. Measured on SQLite with 2000 public documents of about 20 KB, in one
  process (synthetic, an in-process client; a networked store was not measured): one
  `/search` alone takes about 1.2 s and a `read` key's pack about 0.12 s. An internal
  `GET /documents/{id}` answers in about 3 ms when idle and about 40 a second
  complete, and the same under four concurrent `read`-key pack loops (median 3.8 ms).
  Under four external `/search` loops about 4 to 5 a second completed, with the limit
  off, at 2 or at 1 when the loops honour `Retry-After`, and the limit
  leaves a tail on internal requests (p90 about 300 ms at 2) with a median that varies
  by run: in one 20 s run per mode at a limit of 2, hot loops gave p50 12.3 ms and p90
  290 ms over 224 samples (81% under 50 ms), and loops waiting `Retry-After` gave p50
  64.8 ms and p90 320 ms over 123 samples (50% under 50 ms), against an idle p50 of
  5.1 ms; with the limit off the p50 was 8 ms and the p90 599 ms, because the slow
  requests are most of the window. A client that
  ignores `Retry-After` and retries at once is held to the limit: across four loops it
  drew about 120 refusals a second at 2 and about 210 at 1, and the slowest internal
  request fell from 755 ms to 534 ms and 464 ms, at a median of 14 and 18 ms against
  8 ms with the limit off, because the refusals themselves cost. Neither 2 nor 1 removes
  the tail while external reads run (a read in flight plausibly holds the GIL in long
  stretches; that is reasoned, not profiled), so the limit stays at 2:
  it caps the amplification, not the baseline. An operator who serves a large
  public corpus to many external keys should run them in a separate process. One
  `VectorStore.get` per public document on a networked backend is reasoned, not
  measured.
- **Auth modes.** The tier exists only under `required`, as above; nothing in `off`,
  or in `optional` with the key omitted, is enforced.
- **A scoped token set as `TRELLIS_API_KEY`.** The REST shared-secret check runs
  before the key store and grants every scope, so a token carrying only
  `read,external` that is also the value of `TRELLIS_API_KEY` reads at `restricted`
  over REST, while MCP over HTTP verifies tokens against the key store only and
  keeps the scopes (`public`). Do not set `TRELLIS_API_KEY` to a scoped key.
- **A stale embedding.** A public document whose embedding is older than its text is
  ranked on the semantic axis by the old words, and those words move its rank (the
  text served is always the stored text). Re-embed after an edit.
- **A row the document store cannot parse.** The keyword axis never asks a store to
  search, so a query word is not looked up among rows the key may not read, and a
  corrupt row cannot answer differently by whether it holds the word (measured: for
  each corrupt shape below, every status and every body is the same with and without
  the queried words in the row, and no body carries the row or its text).
  The SQLite store's *filtered* listing, which is how the label predicate reads public
  rows, withholds such a row rather than failing on it: the predicate parses the column
  the way the read that follows does (`json.loads`), so a row whose `metadata_json` is not
  JSON, is JSON that is not an object (`[1]`, `null`, `"str"`, `5`), is not valid UTF-8,
  has bytes after a NUL, is JSON5 rather than JSON, or is nested past the parser's limit
  does not match, and every other row is served. It is recorded as a
  `public_read_unparseable_row` warning, one per row per read. A row `json.loads` reads
  but SQLite's strict JSON check would not (`NaN`, `Infinity`) is a readable row and is
  judged by its label. Not covered: a row labelled public whose `doc_id`, `content`,
  `content_hash`, `created_at` or `updated_at` is not valid UTF-8 still makes every
  external read answer 500 while it exists, because the page cannot be built. No `put` writes any of these; they are store
  faults. A key that reads more than `public` reads JSON that is not an object
  differently from before: `[1]`, `"str"`, `5`, `true` and a list of pairs with a key that
  is not a string (`[[1, 2]]`) hold no label the gate can read,
  so the row reads `restricted`. A `read` or `confidential` key is served every other row
  and not this one (`GET /documents` and `GET /search` answer 200 without it, where they
  answered 500; by id it is a 404), and a `restricted` or `admin` key is served it, as it is
  every row. `null`, an empty value (`[]`, `""`, `0`, `false`) and a list of pairs are judged
  as they always were. A chunk of such a row reads `restricted` too, in a list with
  `include_chunks=true`, in `search` and by id (by id it was served before). A pack is
  unchanged: it judges the item's own metadata, and still serves such a row to a `read`
  key. The one place a pack reaches this gate, a served item whose `supersedes_doc_id`,
  `updates_doc_id`, `evidence_ref` or `source_item_id` names such a row, still raises at
  `internal` and `confidential`, as it did, and keeps the pointer at `restricted`. A row of non-JSON text, or of a text
  column the page cannot decode, still fails an unfiltered listing and a `search` that
  matches it for every key above `public`, as before.

Two answers no longer reveal a document the caller cannot read. A superseded
document whose declared successor the caller may not read is served, as it would
be if the successor did not exist (the successor is judged the way the pack's
own gate judges it: by its own label, and a chunk by its parent's too). The
served items are the same with and without that successor among the candidates;
the pack's counters (`candidates_found`, `total`, `by_reason.sensitivity`) still
count it as a sensitivity withholding, as for any hidden candidate, for every caller
but an `external` key, whose pack carries no counter that sees past its filter. A served
document's own reconcile pointers are dropped from the served copy when they
name a document the caller cannot read: `lifecycle.superseded_by` (on a loser,
naming its successor), `supersedes_doc_id` (on a successor, naming its loser)
and `updates_doc_id` (on an UPDATE addendum, naming the candidate it
annotates); the last two are written by the reconcile-on-write path and by
session capture. All three are single id strings, and there is no other
metadata key that stores one. The
drop applies to every surface that serves stored metadata: flat and sectioned
packs, `GET /api/v1/documents/{id}`, the rows of `GET /api/v1/documents` (the
list and `?q=`), and `GET /api/v1/search`. The store judges the named id, so the
answer does not depend on whether it matched the query, and a store error reads
as unreadable (a chunk under a parent-fetch outage reads as unreadable, so the
pointer is dropped). One store judgement runs per response, over the distinct
ids its rows name. The stored record is never rewritten, and a reader of
everything (`restricted`, `admin`, auth off) does no reads and sees the record
as stored. The loser's `lifecycle.state` stays `superseded`, so such a caller
can tell that some document it cannot read supersedes this one, though not
which; likewise the `reconciliation` marker (`supersede` or `update`) stays when
its pointer is dropped, so a reader can tell a hidden counterpart exists but not
which. The concealment is itself an existence answer: a caller that can write a
document carrying a guessed pointer id and read it back learns, from whether the
id survives, whether a document by that id exists above its clearance. That is
nothing beyond the accepted 409 posture on `POST /api/v1/documents` below. A
malformed pointer (anything but a non-empty string) is left as stored.
A graph node names a document id the same way, in three places: `document_ids`,
and in its properties the string `evidence_ref` (`save_knowledge` fills both with
the same id) and `lifecycle.superseded_by` (`supersede_entity` stamps it with the
successor's evidence document). A node is served whole, since it carries no
label, but without any id the caller may not read in any of them: on `GET
/api/v1/graph/history` (every version), `GET /api/v1/entities/{id}` (the entity
and every node of its `subgraph`), `GET /api/v1/graph/search` (every hit's
`properties`), MCP `get_graph` (the root and each neighbour), MCP `get_items` on an
entity id, the entities `build_file_context` returns, and the observation reads: `GET
/api/v1/observations` and MCP `query_observations` (every observation's
`evidence_ref`, which is normally a document id). A pointer key is removed rather than blanked, `lifecycle.state` and every
other property stay, and a `document_ids` member that is not a string, a
`document_ids` that is not a list and an `evidence_ref` that is not a string are
left as stored. The store judges the ids as above, in one pass over the distinct
ids the whole response names, except that an id in the promoted-precedent namespace
is judged as the precedent read doors judge it (its source's label, not its own
row, which carries none): a key that cannot read the precedent does not see its id
named by another node on any of the routes above that serve one, and a cleared key
does. Depth,
neighbours and relationships do not change. A graph-axis pack item spreads its
node's properties into its `metadata`, so `metadata.evidence_ref` on a pack item
is a concealed carrier too, on the same footing as the supersession pointers: it
is dropped from `POST /api/v1/packs` and `/packs/sectioned` for a caller below
`restricted`, the item is still served in the same position, and supersession
that resolves through the ref (a loser whose successor a node names) is decided
before the drop. `GET /api/v1/graph/search/facets` counts nodes per `node_type` and
names no property, so there is nothing in it to conceal, and a concealed pointer
never removes a node, so it changes neither those counts nor `/graph/search`'s
`total`. Only a withheld promoted precedent leaves them (see
[`trellis retrieve precedents`](#trellis-retrieve-precedents)). An edge is concealed on the same terms in the `subgraph` of `GET
/api/v1/entities/{id}`: a string top-level `evidence_ref` (the provenance
column, not a node property) reads `null` when it names a document the caller may
not read, and a pointer inside its `properties` (`evidence_ref`,
`lifecycle.superseded_by`, `supersedes_doc_id`, `updates_doc_id`) is removed;
every other field and property stays, and a value that is not a string is left as
stored. The column is blanked rather than removed because every stored edge row
carries it (null when unset), so a missing key would say the edge cites a
document the caller may not read; `properties` keys are absent when unset, so
their removal says nothing. The
entity, its nodes and its edges are judged in one pass, so a response costs one
store read per distinct id whichever kind of row names it. MCP `get_graph` reads
the same edges and renders only their endpoints and type, so it names no edge
pointer. A learning-sourced precedent node's `properties.source_item_id` (the
item it was promoted from, often a document) is withheld like the node's other
pointers, and so is `metadata.source_item_id` on the pack item the graph axis
builds from that node: it is dropped from `POST /api/v1/packs` and
`/packs/sectioned` for a caller below `restricted`, and the item is still served
in the same position.
With `TRELLIS_REQUIRE_PACK_ATTRIBUTION` or `TRELLIS_REQUIRE_BODIED_ATTRIBUTION` on,
MCP `record_feedback` names, and counts, only the served ids the caller may
read; a pack that served none reads as an unknown pack and the call is
recorded. A trusted-local caller sees every id. The ids a refusal names are in
its message text, capped at 20 with the count of the rest stated, because
the error's `data` does not reach an MCP client; the same list is what the
clearance rule above applies to. Each id is clipped to 100 characters and shown
with any non-printable character or backtick replaced by `?`, so a stored item
id cannot lengthen the text or write a line of its own. The pack id the refusal
names is echoed as given.

The same clearance governs writes, under one rule: **a key cannot write a label
above its own clearance, and cannot touch a document it may not read.**

- `classification.set` (CLI `trellis curate classify-sensitivity`, REST `POST
  /api/v1/documents/{doc_id}/sensitivity`) relabels a document. A document above
  the caller's clearance answers `target_not_found`, in the same words as a
  missing one, so a key cannot learn that it exists by trying to relabel it. The
  new label must be within the caller's clearance too (`policy_violation`,
  nothing written). Any cleared key with the `mutate` scope may lower a label it
  can read; the scope is not `admin`.
- `classification.tag_regulatory` (CLI `trellis curate tag-regulatory`, REST `POST
  /api/v1/documents/{doc_id}/regulatory-tags`) follows the same two rules for the
  document, and takes no label, so it has no ceiling of its own to exceed. It refuses
  whatever would move a document in or out of a caller's reach: a `public` document
  and a record that cannot be read.
- **A label applies only to a document.** Both verbs above refuse an id that is not a
  live document (a graph node, a trace, a deleted document, an id never stored) as
  `target_not_found`, nothing written, on every door: the two REST routes, `POST
  /api/v1/commands/batch`, MCP `execute_mutation` and both CLI commands. Through the
  executor that is a `REJECTED` result and a `MUTATION_REJECTED` event with reason
  `target_not_found`; the REST routes answer 400 and the CLI exits non-zero, the same
  on `--format json` and `--format text`. The reason is that only a document carries a
  label a reader checks: a pack, a document read and an `external` key judge an id by
  the document row at that id, and an id with no row is given no verdict (it reads as
  unlabelled). A label stored anywhere else would be accepted and then do nothing.
  Honouring labels on nodes and traces is a different feature (every read of a node
  and a trace would need a label rule) and is not part of this policy.
  **Labels already stored on a non-document id stay where they are**; there is no
  migration and nothing deletes them. A label can reach a graph node, edge or trace
  only as a raw `data_classification` key inside its own properties or metadata bag,
  which those writers accept as an ordinary property. **A node's key is honoured by
  packs and by these direct graph reads**: a pack withholds the node from a caller
  below it, and so do MCP `get_graph` (root and neighbours), `get_items` and
  `get_file_context`, and REST `GET /api/v1/graph/search`,
  `GET /api/v1/entities/{id}` (root and neighbours) and `GET /api/v1/graph/history`,
  which answer as for a missing node. The observation and measurement reads (REST
  `GET /api/v1/observations` and `GET /api/v1/measurements`, MCP
  `query_observations`) leave such a node out of their rows, and the precedent
  listing (REST `GET /api/v1/precedents` and `GET /api/v1/precedents/domains`, MCP
  `get_lessons`) leaves out a promotion whose current node carries such a key
  (#1264). `total` on graph search and the `/graph/search/facets` counts leave a
  labelled node out as they leave out a withheld precedent, and with a depth above 1
  `get_graph` and `GET /api/v1/entities/{id}` leave out a node whose every path
  from the root within `depth` runs through a withheld node (#1264). Graph search
  `offset` counts readable matches as `total` does, so paging no longer shows that
  a labelled node matches. A key on an edge or a trace stays inert. To list such
  rows read-only there is no command that enumerates them across a store; for an id
  you suspect, `trellis retrieve entity <id> --format json` shows a node's properties
  and `trellis retrieve trace <id> --format json` a trace's metadata, so look for a
  `data_classification` key in them. No command removes the key.
- `evidence.ingest` refuses a label above the caller's clearance, on a new id
  and an existing one, in the words `classification.set` uses. At an id that
  already names a document it also refuses to overwrite one above the caller's
  clearance and to lower a stored label (relabel with `classification.set`),
  as `save_memory`/`save_knowledge` do. These checks live in the handler, so
  `POST /api/v1/commands/batch`, `POST /api/v1/documents` and MCP
  `execute_mutation` are covered, and so is every trusted caller (the CLI,
  workers, extractors), for whom they are transparent while no document carries
  a label.
- MCP `save_memory(supersedes=)` and `save_knowledge(supersedes=)` stamp their
  target, so they are writes to it: a target above the caller's clearance is
  answered as a missing one and left unchanged.
- `redaction.apply`, `precedent.demote`, `precedent.reinstate` and a
  learning-path `precedent.promote` (`entity_type="precedent"`, which rewrites
  the precedent's document row) aimed at a document above the caller's
  clearance are denied at Stage 2 as a `policy_violation`, recorded as a
  `MUTATION_REJECTED` event. That answer differs from the one for a missing id,
  so these four, and an `evidence.ingest` overwrite, tell a key that the
  document exists; the read side's by-id not-found parity does not extend to
  them.
- `retention.restore` reads each document at the caller's clearance in its
  handler instead, and skips one above it exactly as it skips an id that names
  nothing (`skipped_ids`), so it does not reveal that the document exists. A
  graph node is judged the same way, by the rule `get_graph` applies (its
  `data_classification` property, and for a promoted precedent its row and
  source); an unlabelled node reads `internal`, as an unlabelled document does,
  and a public-only caller reads no node at all, as `get_graph` refuses it.
  A promoted precedent's row whose node is above the clearance is skipped too.
- REST `POST /api/v1/documents` takes an optional `sensitivity` beside `doc_id`,
  `content` and `metadata`, under the rules `POST /api/v1/evidence` and the MCP
  save tools use: a label above the key's own clearance is a 403, an unknown
  label (or one that is not a string) is a 422, and so is a raw
  `data_classification` key in `metadata` (for every caller, `admin` included:
  the label has one door). `metadata` must be an object (422 otherwise). A
  `lifecycle` or `evidence_ref` key in `metadata` is also a 422, whatever its
  value and the caller: the pack builder withholds by id, so a `lifecycle` would
  withhold every item under this document's id (a graph node's included) and an
  `evidence_ref` the item whose successor it names. `correction_proposal_id`, `correction_of` and `correction_evidence_uri` are refused the same way: only `trellis curate corrections apply` writes them. So is `domain_resolution`, the project record demotion reads under `own_project` scope: only the session-capture sweep and `trellis worker backfill-project-records` write it, and neither passes this door (#1448). A `doc_id` under `capture:` is refused here too (`reserved_capture_id`): this route cannot send a `lifecycle`, the one change a caller may make to a capture row. Supersede with MCP `save_memory(supersedes=...)`; the
  refusal names the writer for each key. The handler does not hold this rule:
  `evidence.ingest` takes the keys from `save_memory(supersedes=)`, so each
  agent-facing door holds it. MCP `save_memory` holds the same strict rule on
  its `metadata` argument (below). `POST /evidence` needs no check, because it never
  stores the body's `metadata` (only the `evidence_type`, `source_origin` and
  sensitivity label it builds itself). `POST /commands/batch` and MCP `execute_mutation` hold a
  narrower rule for an `evidence.ingest` command's `evidence.metadata`: a
  `lifecycle` is accepted only as `{"state": "current"}` with every other field
  null or at its default (the operator restore below; a set field, a
  `deprecation_reason` included, is refused), and
  an `evidence_ref`, a correction note or a `domain_resolution` only when it equals the value the document the command writes
  already holds (so a metadata bag read back
  and re-sent keeps working). Anything else is a 422 for the whole batch,
  before any command runs, or an `INVALID_PARAMS` for `execute_mutation`, and the
  message names the governed writer. A stored document above the key's clearance
  reads as absent for that comparison. Nothing is written on any refusal. The overwrite check compares the label this request
  writes, so a re-put that omits `sensitivity` over a labelled document is the
  downgrade it always was.
- REST `POST /api/v1/vectors` judges every row before it writes any, so a refused
  batch stores nothing. A row whose `item_id` names a document above the key's
  clearance, or a chunk of one (a chunk id is judged by its parent's label,
  whether or not the chunk has a row of its own), is a 409 with nothing written.
  The route stores a vector for any id, so it has no "missing document" answer to
  give instead, and an id that names no document is written as before. A raw
  `data_classification` in a row's `metadata` is a 422 for every caller, auth
  `off` and `admin` included (a vector row's label is mirrored from its
  document). A row that is not an object, or whose `metadata` is neither an
  object nor `null`, is a 422 too, as is a row whose `item_id` is present but
  not a string (an id the gate cannot read as text is not coerced to one). A key
  at `restricted`, auth `off` and a shared secret are never refused, and the gate
  reads no document for them.
- Whatever the caller, a row whose `item_id` names a stored document is written
  carrying that document's mirrored metadata (`data_classification`,
  `lifecycle`, `content_tags`, `auto_importance`; the same keys, and the same
  copy-if-present, remove-if-absent rule, as `sync_vector_metadata`, plus
  `evidence_ref`, which names a successor to the pack builder), over
  anything the row's own `metadata` says. The semantic axis builds a pack item,
  excerpt included, from this row, so a rewrite that left it unlabelled would
  serve a restricted document at a lower clearance. A chunk id is mirrored from
  its own stored document, as the chunk embed path does; the parent's label is
  not copied onto it but read through the chunk id when the row is served. A row
  at a stored document also takes that document's content (the excerpt a
  semantic hit serves, cut as the embed path cuts it) and role (`node_role`,
  `node_type`, `agent_id`, `document_form`, the legacy flat `content_type`
  that `document_form_of` reads as a form, removed where the document has
  none), not the caller's. An id that names no document is written as sent. The trace and memory extraction
  hooks keep running at `restricted`: they write graph drafts, which target no
  document.
- `POST /api/v1/vectors` also refuses, with a 422 and nothing written, a row
  the semantic axis could not serve (it skips and logs such a row,
  `semantic_row_skipped_malformed_metadata`, so an accepted one would answer 200
  and then never appear in a pack): a `metadata.content` or
  `metadata.excerpt` that is not a string (serving reads `content`, else
  `excerpt`, and truncates it; a non-string `excerpt` is refused whether or not
  `content` is present); a `metadata.auto_importance` that is not a finite number
  (a bool is not one); and an `auto_importance` at or above the importance decay
  threshold (0.5 by default) with no `importance_scored_at`, in `metadata` or in
  `metadata.content_tags`. The detail names the row and field
  (`vectors[1].metadata.content must be a string`). It is judged on what the
  caller sent, whether or not the row's document will overwrite the key
  (`auto_importance` is mirrored). An `item_id` starting `trace-summary:` is a 422
  for every caller, `admin` and auth `off` included: that namespace is the
  trace-embed worker's, and a vector row under it makes the worker treat the trace
  as embedded and skip it for good. An `item_id` starting `precedent://learning/` is a
  422 for every caller too, whether or not any document or node holds the id: that
  namespace is the reviewed promotion's, whose own vector row is written in process
  with its document and never through this route, and a row there would be served
  as that promoted precedent with the caller's text. MCP and the SDK have no vector
  write; `evidence.ingest` already refuses a document id there.
- A `vector` that is present must be a list of numbers (a bool is not one), each
  finite and within float32 range, or the row is a 422 (`vectors[1].vector[3]
  must be a finite number within float32 range`): the store keeps float32, where
  a larger value becomes `inf` and the row's score `NaN`, which also breaks the
  pack's audit event. Its squared length must stay under 1e38 as well, because
  the store's float32 norm overflows past about 3.4e38 even when every element
  fits (`[3e38] * 8` scores `NaN` against an ordinary query). Its float32 norm
  may not be zero (`[0.0] * 8`, `[1e-30] * 8` and `[1e-23] * 8` all are, the last
  two because the sum of squares underflows), as the SQLite store skips a norm-0
  row and it would never be served. Its length must equal the store's width when
  the store declares one (`VectorStore.dimensions`; pgvector, ArcadeDB and Neo4j
  do). SQLite declares none and the store interface has no way to ask what width
  its rows hold, so there the first non-empty vector of the batch sets the width
  the rest must match and a batch is not checked against rows already stored: a
  later batch of another width is accepted on SQLite. A query there scores only
  the rows of its own width and skips the rest (#1058), logging one
  `vector_query.width_mismatch` warning when no row of its width is left. Only a missing, `null` or empty-list `vector` is not
  judged (the second pass counts it in `errors`); `0`, `false`, `""` and `{}`
  are not lists and are a 422.
- A row whose `item_id` names no stored document (a chunk id with no chunk
  document included) may not carry `metadata.lifecycle` or `metadata.evidence_ref`
  (422, whatever the value and the caller): the pack builder withholds by id, so a
  `lifecycle` of `{"state": "superseded", "superseded_by": ...}` at an id would
  withhold every item holding that id, the real one from another axis included,
  and an `evidence_ref` makes the row the successor another item's
  `superseded_by` resolves to. At a stored document the keys are not refused: the
  document's own `lifecycle` and `evidence_ref` are written over them. These two
  keys are the only metadata refused at an id that names nothing at all (neither
  a stored document nor a current graph node); there every other key is stored
  as sent. Only a row that carries one of these keys costs the first pass a
  document read. The write drops them again, without an error, if the document
  has been deleted by the time the row is mirrored, so a delete between the two
  reads cannot let them through.
- **A row at a graph node's id repeats the node or leaves the key out (#1057).**
  An id that names a current graph node and no stored document makes the row a
  second copy of the node. The pack builder keeps the higher-scoring copy of an
  id and judges that copy's metadata (a `structural` `node_role` drops it, an
  `activity` `node_type` with a meta `agent_id` drops it, `document_form` feeds
  the class-prior gate, `content` is the text served), so a forged value would
  decide what is withheld or shown for a node the caller did not write. For such
  an id, `node_role`, `node_type`, `agent_id`, `document_form`, the flat
  `content_type`, `excerpt` and `content` must each equal what the node says of
  itself or be left out; one that differs, or that the node does not carry, is a
  422 naming the row, the key and the id (`vectors[i].metadata.<key> must match
  the graph node '<id>', or be left out`), never either value, and the whole
  batch stores nothing. "What the node says of itself" is its `node_role` (a node
  with none reads as `semantic`) and `node_type` columns, its own `agent_id`,
  `document_form` and `content_type` properties, and, for `content` and
  `excerpt`, the text the graph axis serves for it: its `description`, else its
  `name`, else its `title`, compared exactly (no trimming or truncation). A row
  that repeats the node, or carries none of those keys, is stored as sent, so an
  honest writer's row is unchanged. An id that names a stored document keeps the
  rule above (the row takes the document's identity); an id that names neither a
  document nor a node is stored as sent. On a graph-backed vector store (ArcadeDB,
  Neo4j) the vector attaches to a node, and a node made only to hold a vector is
  judged like any other, since the store keeps no marker for it; refusing a
  collision between a document id and such a node is not part of this rule.
- For a chunk id (`<parent>#chunk-<digits>`) a written row's `parent_doc_id` is
  the chunk document's own, else the parent the id names, over whatever the row
  supplied; for any other id it is kept as supplied. Serving trusts a row's
  `parent_doc_id` before the id when it judges a chunk's parent, so a supplied
  one could lower a chunk's effective label. Only a `restricted` key or auth
  `off` can write a restricted chunk's row (a lower key is refused 409 first), so
  those are the callers this closes it for.
- `POST /api/v1/vectors` is all-or-nothing only in its first pass (the 422s, the
  409 and the unreadable-id error above). The second pass writes row by row. A
  row with no `item_id` (absent, `null` or empty) or no `vector` (absent, `null`
  or empty) is counted in `errors` and stores nothing, and so is a row whose
  document read or upsert fails, with the rest still landing
  (`{"upserted": 1, "errors": 1}`, status 200). If a relabel's own vector sync
  runs between the route's read of the document and its upsert, the upsert
  overwrites the synced row, and it stays stale until a later sync or
  `trellis admin resync-vector-metadata`.
- The credentialed write routes `POST /api/v1/links`, `/entities`, `/feedback`,
  `/traces`, `/observations` and `/measurements` build their executor at the
  key's clearance, as `/documents` and `/evidence` do, instead of at
  `restricted`. `link.create`, `feedback.record`, trace ingest and
  `measurement.record` name no document, so the floor has nothing to refuse on
  them today; the clearance is threaded so a later rule that does cannot be
  bypassed by a route that forgot it. `entity.create`, `entity.update` and
  `observation.record` do name one, through `evidence_ref` (next bullet).
- **A graph node's `evidence_ref` names a document the caller may read, and a node
  keeps the one it has (#1057).** `evidence_ref` on a node is the document the
  pack builder resolves another item's `superseded_by` to, so `entity.create`,
  `entity.update` and `observation.record` apply one rule on every door that
  reaches them: `POST /api/v1/commands/batch`, MCP `execute_mutation`,
  `POST /api/v1/entities`, `POST /api/v1/observations` and MCP
  `record_observation`. A refusal is a `REJECTED` command with a typed
  `error_code` (REST 400 on `/observations`, `status: "rejected"` from the MCP
  tools), written before any node version, alias or domain event, and it never
  echoes the stored value:
  - `node_evidence_ref_unreadable`: the value names no document, or one above the
    caller's clearance. Both get the same words (the value is echoed back,
    truncated to 120 characters), so a refusal does not tell a key that a
    document it may not read exists; this holds for a trusted-local caller too,
    for whom "above clearance" cannot occur and only a missing document is
    refused. `null` is accepted where the node holds none: it points nowhere.
    Save the document first (MCP `save_knowledge(evidence_ref=...)` checks this).
  - `node_evidence_ref_not_a_string`: the value is not a non-empty string.
  - `node_evidence_ref_changed`: the node already holds an `evidence_ref` the
    caller can read, and the value differs (`null` and `""` included). When the
    caller cannot read the document the stored value names (above its clearance,
    or gone; for a promoted precedent, above its source's label, the judgement
    the graph reads make), a different value is refused as
    `node_evidence_ref_unreadable` (or `node_evidence_ref_not_a_string`) instead,
    in the words a node holding no pointer would get, so the refusal does not say
    that a pointer exists. A `null` from that caller is accepted, as a pointerless
    node accepts it, and writes nothing to the pointer: the stored value is left as
    it was (`entity.update`, `entity.create`; `observation.record` reads a `null`
    as leaving it out). A caller
    that can write a document and send the stored id as a guess still has it
    accepted unread; that needs the full id and is the same accepted posture as
    the 409 on `POST /api/v1/documents`. Sending the stored value again is
    accepted whether or not its document still exists, so a read-modify-write
    that echoes the node back is not refused, and `entity.update` on a node that
    holds one leaves it in place when the key is absent. `entity.create` over an
    existing node is judged the same way, against the node it would replace.

  An observation is judged against its own id's node: `observation.record` with
  an `evidence_ref` that names no readable document is now refused where it
  was previously stored as sent, and re-recording an observation id with a
  different `evidence_ref` is refused. Recording one again with no
  `evidence_ref` keeps the pointer the node holds.
- **An upsert that leaves `evidence_ref` out keeps the one the node holds.**
  `entity.create` over an existing id and `observation.record` or
  `measurement.record` of an existing id replace the node's property bag, so without this a call that
  merely omitted the key would clear the pointer and a later `entity.update`
  could set any readable document in its place. The stored pointer is carried
  into the new version when the command leaves the key out (a stored `null` or
  `""` is not held and is not carried), the same way an omitted `document_ids`
  is left alone. The rest of the bag is still replaced. A re-extraction that
  used to lose the pointer now keeps it, and since the pack builder resolves
  another item's `superseded_by` through an item's `evidence_ref`, supersession
  can resolve where the pointer used to be lost. A caller that never sends
  `evidence_ref` on a node that holds none, or sends a readable document id
  once, stores the row it always stored.
- **Accepted posture: the 409 tells a key the document exists.** An
  `evidence.ingest` overwrite refusal (`POST /api/v1/evidence`,
  `POST /api/v1/documents`, `POST /api/v1/commands/batch`) and the
  `POST /api/v1/vectors` refusal name the document id, so a key below a
  document's label can learn that the id is taken by trying to write it. This is
  the same posture as the Stage-2 refusals above and is accepted for the same
  reason: answering as for a fresh id would mean either writing over the
  document or reporting a success that wrote nothing, and a write that
  silently does not happen is worse than a refusal that names its target. A
  document's label, content and metadata are never in the refusal.

A trusted-local caller (stdio, auth `off`, the CLI) holds `restricted` and is
never refused. The clearance is a required keyword of `build_curate_executor`,
so a surface that forgets to name one fails at the call.

### Managing keys

```bash
# Mint a key — the token is printed ONCE and never stored
trellis admin api-keys create --name ci-reader --scopes read --format json

# Multiple scopes
trellis admin api-keys create --name ingest-bot --scopes read,ingest

# List keys (key_id, name, scopes, created_at, revoked — never the hash)
trellis admin api-keys list --format json

# Revoke (exits non-zero if unknown or already revoked)
trellis admin api-keys revoke <KEY_ID> --format json

# Mint with a default domain for the traces the key writes (see "Per-key default domain")
trellis admin api-keys create --name ingest-bot --scopes ingest --default-domain storefront-web

# Set or remove a live key's default domain
trellis admin api-keys set-defaults <KEY_ID> --domain storefront-web --format json
trellis admin api-keys set-defaults <KEY_ID> --clear
```

### API key management

Keys can be listed, minted and revoked from the REST API and the UI's **Keys**
tab as well as the CLI. Every surface goes through the same governed path
(`Operation.API_KEY_MINT` / `API_KEY_REVOKE`, `build_api_keys_executor`), so a
denying policy blocks all of them alike and one scope check decides what is
valid: `external` is accepted only as `read,external`, and
`trellis admin api-keys create`, `POST /api-keys` and the UI refuse
`read,admin,external` with the same message.

| Surface | List | Mint | Revoke |
|---|---|---|---|
| REST (admin scope) | `GET /api/v1/api-keys` | `POST /api/v1/api-keys` `{"name", "scopes"}` (201) | `DELETE /api/v1/api-keys/{key_id}` |
| CLI | `trellis admin api-keys list` | `trellis admin api-keys create` | `trellis admin api-keys revoke <KEY_ID>` |
| MCP (admin scope) | `list_api_keys` | none, by design | `revoke_api_key` |
| UI | Keys tab | Keys tab, with scope presets | Keys tab, typed confirmation |

- **The token is returned once**, in the mint response (`token`, with a
  `Cache-Control: no-store` header). Only a hash is stored, so a lost token is
  revoked and replaced, never recovered. `GET /api-keys` and `list_api_keys`
  return `key_id`, `name`, `scopes`, `created_at`, `revoked` and `revoked_at`,
  never a hash or any part of a secret. The list also carries the scope
  `presets` the UI offers.
- **An `external` key is refused on every route and tool above.** They need the
  `admin` scope, which an `external` key does not hold.
- **No MCP tool mints a key.** A token is a credential, and a mint tool would
  give an agent a way to widen its own access. Mint from the CLI, the REST route
  or the UI.
- **Mint and revoke need an identified admin credential.** Over REST, a stored key that
  holds `admin` or the shared `TRELLIS_API_KEY` secret (which the server treats as
  admin; the event names it `shared-secret`) may mint and revoke. An anonymous caller
  may not: in `TRELLIS_AUTH_MODE=optional` with no key it gets 403 pointing at `trellis
  admin api-keys`; in `off` the server ignores a presented key, so every REST caller is
  anonymous (a stored key and the secret included) and the 403 points only at the CLI.
  That is a change for those modes, where an anonymous caller otherwise holds every
  scope. The MCP `revoke_api_key` tool is narrower: it needs a stored admin key and does
  not accept the shared secret (the MCP verifier takes stored keys only); an
  unidentified session is refused and pointed at the CLI. Listing is unchanged. The Keys
  tab says so when no key is stored in the browser.
- **The last admin.** A stored admin key cannot revoke itself, on REST or MCP. That is
  the whole guard: the shared secret has no key id, so over REST it can revoke the only
  stored admin, and the CLI can revoke any key. Unsetting the secret afterwards leaves
  no REST or MCP admin, and the CLI is then the way back. Two admin keys revoking each
  other at the same moment can also reach zero (read from the code, not reproduced).
- **Errors.** An unknown key id answers 404, an already-revoked one 409, an
  invalid scope list or name 400, and a policy that denies the operation 400 (as
  the other write routes do). A store that is degraded or stale, a corrupt
  `policies.json` and a duplicate answer 409. A stored admin key revoking itself
  answers 409 on REST and stays live (the rejection reason is `cannot_revoke_own_key`,
  which MCP returns as `reason` beside `status: rejected`); the CLI holds no key, so it
  never meets this. The CLI exits 2 for an unknown key id, an already-revoked one and
  an invalid scope list or name, as before, and 5 for a corrupt `policies.json`. A
  server fault answers 500 with a fixed message and no exception text; the MCP
  `list_api_keys` and `revoke_api_key` tools answer an escaped exception with
  `status: error` and a fixed message the same way. A corrupt `policies.json` on MCP
  `revoke_api_key` is one such exception, so it gets that fixed text where REST
  answers 409 with the message.
- **Names** are 1 to 120 characters with no control character (NUL, newline,
  ESC and the rest of Unicode category `C`, plus line and paragraph
  separators), on every surface including the CLI. A name stored before the rule
  still lists, and the CLI table prints control characters escaped.
- **A caller cannot revoke the key it is authenticated with.** The REST route and
  the MCP tool answer with a refusal (409 on REST) and the key stays live, so an
  admin cannot lock itself out by a misclick. The CLI has no authenticated key
  and can revoke any key, so it is the recovery path except in one case: a
  corrupt `policies.json` fails Stage 2 closed (CLI exit 5, REST 409, the message
  names the file), and until that file is fixed or removed no surface, the CLI
  included, can mint or revoke.
- **Audit events.** A mint emits `api_key.minted` and a revoke emits `api_key.revoked`,
  from whichever surface did the work, the CLI included. The payload is `key_id`,
  `name`, `scopes`, `minted_by` / `revoked_by` and, when the caller was an API key,
  `actor_key_id` and `actor_key_name`. It never holds the token, the secret or its hash.
  A refusal by the executor (unknown key, policy denial and the like) emits
  `mutation.rejected` instead; the REST identity 403 and the MCP `unidentified_caller`
  refusal never reach the executor, so they leave a warning log line
  (`api_key_write_refused_unidentified`, no secret) and no event. The generic
  `execute_mutation` tool and `POST /commands/batch` have no handler for these
  operations, so neither can mint or revoke a key. Key operations are neither an accept
  nor a reject for capture health: refusals do not raise the banner and a mint does not
  clear one.
- **A store failure on the audit write does not change the outcome.** If the key
  store write succeeded and the event cannot be recorded because of a failure the
  executor's emit guard lists, which is what both shipped event logs raise, the
  operation answers success with the warning `audit_event_not_recorded` (a mint
  still returns its token), and an error log names the command, key id and
  operation, never a secret. Warnings (this one and any `warn`-verdict policy) are
  in the REST body, the CLI's text and JSON, the MCP result and the Keys tab. The
  CLI also succeeds and warns when the event log cannot be opened at all, so a
  corrupt `events.db` cannot keep a compromised key live. A successful run that
  tolerated a failed open always carries the warning, even if a later `api_key.*`
  write landed, because the executor's own `mutation.executed` record is missing in
  that case; a CLI refusal (`already_revoked`, `unknown_key_id`) changed nothing and
  does not print it.
- **Outside that list the operation reports a failure after the write.** An
  environment-level failure the guard does not list, such as a broken import or
  running out of memory, on the executor's `mutation.executed` emit answers REST 500
  or CLI `store_error` although the key store write has committed. A mint then
  returns no token and leaves a live key nobody holds; a revoke has taken effect.
  Run `trellis admin api-keys list`, then revoke the orphan.
- Not covered: expiry, a last-used stamp, editing a key's scopes, per-key domain
  limits.

### Per-key default domain

A key may carry a default `domain` (decision-ledger D-6). A trace written with that
key whose `context.domain` is missing or blank is stored with the key's value, so a
scheduled agent cannot omit its project. **Write side only:** no read route consumes
it, so a key's default never narrows a pack (D-5).

**Serving.** No retrieval code changes, but a filled trace is domain-tagged like any
other: its embedded document carries the domain, and precedent distillation keys on it.
So setting a default on a key makes that key's later traces domain-tagged, and reads
scoped to a different domain stop returning them. With no default set, serving is
unchanged. **Do not set a default on a production key before the holdout readout
(2026-12-23)**, for the same reason as D-5: it changes what the holdout arms are served.

| Surface | Set at mint | Set or clear later |
|---|---|---|
| CLI | `trellis admin api-keys create --default-domain X` | `trellis admin api-keys set-defaults <KEY_ID> --domain X` / `--clear` |
| REST (admin scope) | `POST /api/v1/api-keys` `{"name", "scopes", "defaults": {"domain"}}` | `PUT /api/v1/api-keys/{key_id}/defaults` `{"defaults": {"domain"}}`; `{"defaults": null}`, `{"defaults": {"domain": null}}` or `{}` clears (a PUT with no body is 422) |

- **Where it is filled.** Every route that ingests a trace with a key: MCP
  `save_experience`, MCP `execute_mutation` with `trace.ingest`, REST `POST /traces`,
  and REST `POST /commands/batch` for each `trace.ingest` command, before the trace is
  ingested (a stored trace is immutable). The CLI, stdio MCP and auth mode `off` hold no
  key, so they fill nothing. Bulk ingest (entities, edges and aliases), evidence,
  documents and every read route (`POST /packs`, `get_context`, `search` and the rest)
  ignore the default.
- **The caller wins.** A `context.domain` the call set is stored as sent; a blank one
  counts as omitted. A filled trace carries `metadata["domain_source"] =
  "api_key_default"`, and a different `domain_source` the caller sent moves to
  `domain_source_unverified` (or, if the caller also sent that key, to the first free
  `domain_source_unverified_2`, `_3`, ...; nothing the caller sent is overwritten).
  Trace metadata is caller-writable, so the key records a
  fill but does not prove one.
- **Values.** 1 to 120 characters after stripping, with no control, format or line- or
  paragraph-separator character, as for key names; never case-folded. A refused value
  is CLI exit 2 or REST 400 with nothing written; an unknown field is 422.
- **`set-defaults` replaces the block.** Passing both `--clear` and `--domain`, or
  neither, exits 2 with nothing written. It acts on a live key only: an unknown id is
  404 on REST and exit 2 on the CLI, a revoked one 409 and exit 2. The exit code does
  not depend on `--format`.
- **Governed and audited.** Every change runs `Operation.API_KEY_UPDATE` through
  `build_api_keys_executor` and emits `api_key.updated` with `key_id`, `name`,
  `scopes`, `changed: ["defaults"]`, the new `defaults` (or `null`), `updated_by` and,
  over REST, `actor_key_id` / `actor_key_name`. No MCP tool sets a default.
- **Listing.** `trellis admin api-keys list`, `GET /api-keys` and `list_api_keys` show
  `defaults` for a key that has one; a key without one lists as before.
- **Migration.** The key table gains a nullable `defaults` column on the first open
  after an upgrade (SQLite `ALTER TABLE`, Postgres `ADD COLUMN IF NOT EXISTS`). Every
  existing key reads as having no default. A stored block this build cannot read (corrupt,
  nested too deep to decode, or written by a later build with a field it does not know),
  or whose value the write path would refuse (a newline, say, from a row edited outside
  the API), reads as no default with the warning `api_key_defaults_unreadable`; the key
  still authenticates and fills nothing.
- **Order on the write.** The fill runs before the `domain_resolution` record (see
  schemas.md), so that record describes the filled domain, and `save_experience`'s
  ` | domain "x" is new here; ...` note can name it. Both are advisory: a failure in
  either leaves the trace as sent and the write goes ahead.

### Production exposure

Three env toggles control what an unauthenticated caller can reach.
All three validate at startup — an unrecognized value crashes
`create_app` rather than guessing a posture.

| Env var | Values | Default | Effect |
|---------|--------|---------|--------|
| `TRELLIS_UI_ENABLED` | `true` / `false` | `true` | `false`: `/ui` is not mounted and `/` redirects to `/api/version` instead of `/ui/`. |
| `TRELLIS_OPS_DETAIL` | `authenticated` / `public` | `authenticated` | Who sees the per-backend `/readyz` breakdown (backend names, latencies, raw error strings). The `{"status": ...}` line is always public, so orchestrator probes need zero credentials. `public` restores the pre-gating full body for everyone. |
| `TRELLIS_METRICS_PUBLIC` | `true` / `false` | `true` | `false`: `/metrics` requires a valid credential of any scope and returns 401 otherwise; an `external` key gets 403. `true` keeps it open for credential-less Prometheus scrape jobs. |

"Authenticated" for `/readyz` detail and gated `/metrics` means
*any* valid credential — no specific scope is required. The check
follows the effective `TRELLIS_AUTH_MODE`: in `off` every request
counts as authenticated (dev behavior unchanged), in `optional`
anonymous callers pass with full scopes, so the gates only bite in
`required` mode. A presented-but-invalid credential always gets 401
on these endpoints — it is never silently downgraded to the
anonymous minimal response.

**UI key flow.** The static UI at `/ui` stores an API key in browser
`localStorage` and sends it as `X-API-Key` on every API fetch. Use the
key icon in the nav bar to set or clear the key; when any API call
returns 401, the UI surfaces the key-entry banner automatically. Mint
a key with `trellis admin api-keys create` — the dashboard's stats /
health / effectiveness cards, the Events and Packs tabs, and the
Reports tab are all `admin`-scoped, while the graph, traces,
precedents, memories, and policies views need only `read`, so an
`admin` key covers the whole UI.

---

## REST API

Start with `trellis admin serve` or `trellis-api`. Base path: `/api/v1/`.

### Ingest

| Method | Endpoint | Body | Description |
|--------|----------|------|-------------|
| POST | `/traces` | Trace JSON | Ingest a trace |
| POST | `/evidence` | Evidence JSON | Ingest evidence |

### Retrieve

| Method | Endpoint | Params/Body | Description |
|--------|----------|-------------|-------------|
| GET | `/search` | `?q=...&domain=...&limit=20&include_chunks=false` | Full-text search; `limit` is 1 to 500, anything else a 422. `<parent>#chunk-N` fragment rows are **excluded by default** (#396) — they are slices of documents the same search already ranks, and on the reference deployment 56% of rows are chunks. The exclusion is pushed into the store rather than applied to the response, so the result set refills with the documents the fragments were sliced from instead of simply getting shorter — a short result set still means "that is all there is". Pass `include_chunks=true` for the unfiltered set; the applied setting is echoed on the response. |
| POST | `/packs` | `{intent, domain?, max_items?, max_tokens?, run_id?, intent_family?}` | Assemble context pack. `run_id` / `intent_family` ride the `PACK_ASSEMBLED` event so the learning loop can credit the run and bucket the intent instead of falling back to `unknown-run` / `general_context`; `intent_family` is derived from `intent` when omitted. |
| GET | `/entities/{id}` | — | Get entity with subgraph |
| GET | `/graph/search` | `?q=...&node_type=...&sort=created_at&order=desc&limit=50&offset=0` | Page current graph nodes, with their `total`. `q` matches a substring of the name, `node_id` or `node_type` in any case (ASCII letters only on SQLite); `%`, `_` and `\` are literal. |
| GET | `/graph/search/facets` | `?q=...` | Count current graph nodes per stored `node_type` under `/graph/search`'s `q`; the counts sum to its `total`. |
| GET | `/traces` | `?domain=...&limit=20` | List traces; `limit` is 1 to 500, anything else a 422 |
| GET | `/traces/{id}` | — | Get trace by ID, with `evidence_links`: for each evidence ref that something can show, keyed by `evidence_id`, `{document_id}` when a document holds the evidence record (the evidence writers store it under its `evidence_id`), else `{entity_id}` when trace extraction wrote its `evidence:<id>` graph node. A ref with neither, or with an empty `evidence_id`, has no entry. `evidence_links` is `null` when the knowledge stores cannot be read; the trace is still served. |
| GET | `/precedents` | `?domain=...&limit=20` | List precedents. Excludes precedents whose graph node is stamped `Lifecycle.state="demoted"` or `"archived"`; the filter applies before `limit`. A `payload.source_item_id` naming a document above the key's clearance is left out of that row's `payload`. |
| GET | `/precedents/domains` | — | Count promoted precedents per domain, for a domain filter's options. Excludes demoted/archived precedents, same filter as above. |

### Explore

A mixed-scope router: `/documents` and `/graph/history` stay `read`;
the four pack-telemetry routes below (`/events`, `/events/{event_id}`,
`/packs`, `/packs/{pack_id}`) each carry their own route-level `admin`
requirement, because they replay other callers' pack telemetry —
intents, served item ids and titles, attribution.

| Method | Endpoint | Scope | Params/Body | Description |
|--------|----------|-------|-------------|-------------|
| GET | `/documents` | `read` | `?q=...&limit=50&offset=0&include_chunks=false` | List or search documents, previews only. A search (`q` set) is paged the same way the unfiltered list is — `offset`/`limit` both apply to the matches, not just to the unfiltered case. Nothing in `DocumentStore` counts a query's total matches, so a search captures up to a bounded scan window once and pages that capture; `total_exact: false` on the response means the query matched at least that many documents, so `total` is a floor, not an exact count. For an `external` key the scan window is the newest 2000 public documents and a read over the process's public-read limit answers `429` with `Retry-After`. |
| GET | `/documents/{doc_id}` | `read` | — | Get one document by id. 404 when absent. |
| GET | `/graph/history` | `read` | `?entity_id=...` | All versions of a graph node, newest first (SCD-2 audit trail). 404 when the entity has none. |
| GET | `/events` | `admin` | `?event_type=...&entity_id=...&since=...&until=...&order=desc&limit=100&include_payload=false` | Tail or filter the event log, newest first by default. `GET /events` has no offset — page older history by passing the oldest `occurred_at` you have as `until`. |
| GET | `/events/{event_id}` | `admin` | — | Get one event by id, independent of whatever recency window a list caller has loaded (`GET /events` pages by `until`, with no `event_id` filter, so an older row is otherwise unreachable by id alone). 404 when absent. |
| GET | `/packs` | `admin` | `?until=...&limit=50` | List assembled context packs (newest first), summary fields only. |
| GET | `/packs/{pack_id}` | `admin` | — | Full pack telemetry: what was injected, rejected, and why, plus joined feedback (capped at 50 rows; `feedback_total` and `feedback_truncated` report the true count). 404 when absent. |

### Curate

| Method | Endpoint | Body | Description |
|--------|----------|------|-------------|
| POST | `/precedents` | `{trace_id, title, description}` | Promote trace |
| POST | `/precedents/{target_id}/demote` | `{reason, requested_by?}` | Demote precedent (SCD-2 rewrite, not a purge; reversal is `/precedents/{target_id}/reinstate` below -- see `trellis curate demote-precedent` above) |
| POST | `/precedents/{target_id}/reinstate` | `{reason, requested_by?}` | Reinstate a demoted precedent (SCD-2 rewrite back to `"current"`, vector row re-synced; refuses a non-`"demoted"` target or the automatic-requester identity -- see `trellis curate reinstate-precedent` above) |
| POST | `/links` | `{source_id, target_id, edge_kind?}` | Create edge |
| POST | `/entities` | `{entity_type, name, properties?}` | Create entity |
| POST | `/feedback` | `{target_id, rating, comment?, pack_id?}` | Record feedback (pass `pack_id` so it joins) |
| POST | `/packs/{pack_id}/feedback` | `{rating, success?, comment?}` | Pack-specific feedback |

### Admin

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/stats` | Store statistics |
| GET | `/effectiveness` | Context effectiveness report |
| GET | `/metrics/timeseries` | Improvement-metric trend series (see below) |

### Review queue (admin scope)

The Review view in the static UI (`/ui/` → **Review**) is a human-decision
inbox. Every endpoint below is on the admin router, so it requires the
`admin` scope, respects `TRELLIS_UI_ENABLED` / ops-gating, and — for the
write actions — emits a `REVIEW_DECISION_RECORDED` audit event stamped
with the authenticated key identity (in addition to the surface-specific
event the underlying pipeline already emits). The autonomy tiers that
decide which surfaces are human-gated are described in
`docs/design/adr-autonomy-ladder.md`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/proposals` | List pending tuner proposals with `effect_size` / `sample_size` / `baseline_values` / `proposed_values` |
| GET | `/proposals/{id}/preview` | Dry-run a promotion — predict promote/reject, mutate nothing |
| POST | `/proposals/{id}/promote` | Promote through the governed pipeline (same logic as `trellis metrics promote --commit`) |
| POST | `/proposals/{id}/reject` | Reject (human-gated); body `{reason?}` |
| GET | `/learning/candidates` | Serve the most-recent `intent_learning_candidates.json` artifact (`status: "error"` + `code` + a `hint` naming the path when there is none to read) |
| POST | `/learning/candidates/{candidate_id}/decline` | Record that a reviewer declined one candidate; body `{reason?}` (default `declined_by_reviewer`). Emits `REVIEW_DECISION_RECORDED` (`surface: "learning_promotion"`, `action: "decline"`, `candidate_ids: [id]`, reviewer `key_id` / `key_name`) and writes nothing else. The candidate stays listed: `GET /learning/candidates` adds `last_declined_at` to every candidate (`null` when never declined; `declines_unreadable: true` when the decision events could not be read) and it can still be approved. Display only: the agreement metric counts a decline as a disagreement, the Review backlog stops counting the candidate, and no gate reads it. A decline never retracts a promotion: declining a candidate that was already promoted is accepted, the agreement measure then reads it as a disagreement, and the precedent stays served. `reason` is at most 2,000 characters (`422` above that). `404` for an id the artifact does not list, `409` with the same `detail` as below when there is no artifact |
| POST | `/learning/promotions` | Promote approved candidates via `MutationExecutor`; body `{decisions: [{candidate_id, approved, rationale?}]}`. The response's `status` is the verdict `promote-learning` states (`ok` / `refused` / `failed`, from the same function; an approved row with a blank `candidate_id` makes it `refused`, and rows that promoted still landed), `named_count` the approved rows that name a candidate, and `promoted_count` the rows this run fully wrote, `already_promoted_count` the rows whose precedent already held the promotion and were written not at all (re-submitting is safe; the row reads `already_promoted`); the HTTP status is 200 for every verdict. The `REVIEW_DECISION_RECORDED` event it emits names in `candidate_ids` only the approvals the run accepted (landed or already promoted) and in `refused_candidate_ids` the rest |
| GET | `/schema-evolution/candidates` | List latest `WELL_KNOWN_CANDIDATE` event per `candidate_id` |
| POST | `/schema-evolution/{id}/draft-adr` | Render the promotion-ADR markdown (copyable/downloadable in the UI). **Only** action — there is no promote endpoint; promotion is a one-way ADR commitment |
| GET | `/code-proposals` | List recent `PROPOSAL_DRAFTED` events with `markdown_preview` (read-only) |

**Sections in the UI.** The Review view has four collapsible queue sections,
each with a live count:

1. **Tuner proposals** — Approve / Reject buttons. Approve first runs the
   dry-run preview and shows the predicted decision before a confirm step,
   and disables the confirm button when that preview predicts a
   rejection (nothing it could do but spend the one proposal). Approve
   wraps `promote_proposal`; Reject wraps `reject_proposal`. Both routes
   and the CLI (`trellis metrics promote`) share the same
   `trellis.learning.tuners.promote_proposal` / `preview_promotion`
   functions, the same unconditional reachability check (refused even
   under `force`), and — since both now default `allow_no_baseline` to
   `False` — the same baseline requirement: a scope's first promotion is
   refused by default on either surface. A no-baseline refusal is not
   terminal (the proposal stays `pending`, not `rejected`), so it can
   still be bootstrapped later — but only from the CLI, via
   `trellis metrics promote --allow-no-baseline`, which skips only
   `PromotionPolicy.allow_no_baseline`, not min-sample-size, min-effect-
   size, reachability, or the immutable-core check. The Review queue
   exposes no equivalent override, so a scope with no snapshot yet can
   never clear its own first refusal from the UI alone. The CLI's
   `--force` is the coarser, pre-existing escape hatch: it skips the
   whole policy gate, including the baseline requirement, but never the
   reachability or immutable-core refusals (which no flag skips).
2. **Learning promotion candidates** — candidate cards with metrics, an
   approve checkbox + rationale field, and a single submit that runs the
   existing `prepare_learning_promotions` → `MutationExecutor` path.
3. **Schema-evolution candidates** — only a **Draft ADR** action, which
   returns the rendered ADR markdown in a copyable / downloadable panel.
   No approve/promote button (a tooltip explains why).
4. **Code-authoring proposals** — read-only list with markdown preview.

**Learning artifacts directory.** `GET /learning/candidates` and `POST
/learning/promotions` read the `intent_learning_candidates.json` artifact
that `trellis worker curate` and `trellis analyze learning-candidates`
write. The writers and the server resolve the directory the same way
(`trellis.learning.resolve_learning_artifacts_dir`):
`TRELLIS_LEARNING_ARTIFACTS_DIR` when set, else `<data_dir>/learning`,
beside `stores/`. A writer run with no `--output-dir` against the API's
data directory therefore lands where the queue reads; a deployment that
sets the variable must set it on the writer and the API alike. The list
response names the directory in `artifacts_dir`. When there is nothing to
serve, it still answers `200`, but with `status: "error"`, a `code`
(`learning_artifacts_dir_missing`, `learning_candidates_missing`,
`learning_candidates_unreadable` or `stores_dir_unconfigured`) and a
`hint` naming the path, so an unwritten artifact never reads as an empty
queue. The promote endpoint answers `409` with `detail: {code, message,
path}` for the same four conditions. The static UI's Review tab reads the
two "no writer has produced it yet" codes (`learning_artifacts_dir_missing`,
`learning_candidates_missing`) as an empty state that shows the hint, and
every other `status: "error"` answer, including a code it does not know, as
an error; the response itself is unchanged.

### Improvement-metrics dashboard (admin scope)

The **Metrics** view in the static UI (`/ui/` → **Metrics**) charts five
improvement metrics over time. Every series is computed **server-side from
the EventLog on read** — there is no new storage and no caching layer (POC
scale). The endpoint is on the admin router, so it requires the `admin`
scope and respects `TRELLIS_UI_ENABLED` / ops-gating like the rest of
admin. It is read-only and never mutates a store.

```
GET /api/v1/metrics/timeseries?metric=<name>&days=<n>&bucket=day&group_by=<axis>
```

| Param | Values | Default | Notes |
|-------|--------|---------|-------|
| `metric` | one of the five below | — (required) | Unknown value → `422` |
| `days` | positive int | `30` | Look-back window; non-positive → `422` |
| `bucket` | `day` | `day` | Only daily buckets are implemented; anything else → `422` |
| `group_by` | `domain` \| `intent_family` \| `none` | `none` | Unknown value → `422` |

The five metrics (priority order; each a named `metric` value):

| Metric | Definition |
|--------|------------|
| `pack_success_rate` | Share of graded packs with a positive outcome per bucket (`PACK_ASSEMBLED ⋈ FEEDBACK_RECORDED` on `pack_id`, same join as `learning/pack_observations.py`). |
| `reference_rate` | `items_referenced / items_served` per bucket — the best "are packs getting better" proxy. Pooled per bucket (sum referenced / sum served). |
| `advisory_fitness` | Mean advisory confidence per bucket (from the fitness loop's `ADVISORY_SUPPRESSED` / `ADVISORY_RESTORED` `new_confidence`); `sample_count` is the suppressed-advisory count. |
| `noise_tag_volume` | Items flipped to `signal_quality="noise"` per bucket, counted from `TAGS_REFRESHED` audit events whose `after` tags carry the noise label. |
| `parameter_promotions` | Governance event counts per bucket (`PARAMS_UPDATED` + `TUNER_PROPOSAL_CREATED` / `_REJECTED` + `PARAMETERS_DEGRADED`). There are no `PARAMS_AUTO_*` events in this tree; `parameter_promotions` groups by event **type**, not by `domain` / `intent_family`. |

**Response shape.** A list of series, each with a `group_key` and a list of
`{bucket_start, value, sample_count}` points sorted ascending. **Buckets with
no data are omitted** (not zero-filled) — clients infer gaps from the missing
`bucket_start` keys (an absent day means "no signal", not "zero"). Grouping
resolves `domain` from the `PACK_ASSEMBLED` payload and `intent_family` from
the `FEEDBACK_RECORDED` payload; events lacking the requested dimension fall
under `"all"`. The aggregation lives in
`trellis.retrieve.metrics_timeseries.compute_timeseries` (the route is a thin
adapter).

**Definitional parity.** Where a metric overlaps with the agent-loop
convergence scenario, the formula matches that scenario's helpers in
`eval/scenarios/_convergence_common.py` in the `trellis-evals` repo (`pack_success_rate` ↔
`round_success_rate`; `reference_rate` ↔ the useful-fraction in
`_base_round_metrics` / `_convergence_stats`; `advisory_fitness`'s suppressed
count ↔ `advisories_suppressed_total`). Each shared formula is cross-referenced
in a code comment at its call site.

**UI.** Metrics 1–4 render as inline-SVG line charts (zero dependencies, no
build step); `parameter_promotions` renders as an annotated events strip
(grouped bars by event type). A domain / intent-family group-by selector and a
day-window selector drive all charts.

---

## MCP Macro Tools

Start with `trellis-mcp`. The server is a package: `mcp/server.py` is the entry point and re-exports the old module's names, and the tools live in `mcp/tools/<family>.py` (see [testing.md § Patching a name in the MCP server](testing.md#patching-a-name-in-the-mcp-server)). 20 tools: 12 core tools and 3 sectioned-context tools for richer pack assembly return markdown, and 5 structured tools (observations, the mutation escape hatch and the two admin-scope API-key tools) return JSON. The count and each table below are pinned to the registered tools by `tests/unit/mcp/test_readme_tool_count.py`.

**Core tools**

| Tool | Args | Returns |
|------|------|---------|
| `get_context` | `intent`, `domain?`, `max_tokens?`, `session_id?`, `run_id?`, `sections?`, `index?`, `refresh?`, `retrieval_phase?` | Markdown pack fusing keyword + graph + semantic axes (RRF, recency/importance decay, session dedup) with a citable `pack_id`. Pass `sections` for the sectioned layout. Pass `run_id` (the unit of work this context is for — narrower than `session_id`) so later feedback can credit the runs a memory actually helped; without it the learning join buckets the pack under `unknown-run`. Pass `index=True` for the id index (see "Progressive disclosure" below); mutually exclusive with `sections`. Pass `retrieval_phase="post_hoc"` when retrieving after the work is done, e.g. to check conclusions — `"pre_work"` and `"mid_task"` are the other allowed values; an unrecognised value is refused (`INVALID_PARAMS`), never silently stored. |
| `save_experience` | `trace_json` | Confirmation with trace_id. The server sets `metadata.project` before ingest ([trace-format.md § Project stamp](trace-format.md#project-stamp)) |
| `save_knowledge` | `name`, `entity_type?`, `properties?`, `relates_to?`, `edge_kind?`, `content?`, `evidence_ref?`, `supersedes?` | Confirmation with entity_id. `supersedes` names an entity this one replaces (see "The stamp's first deterministic producer" above). |
| `save_memory` | `content`, `metadata?`, `doc_id?`, `supersedes?` | Confirmation with doc_id. `supersedes` names a document this memory replaces. Tags the document inline when `TRELLIS_ENABLE_CLASSIFY_ON_INGEST=1` (see "Document → content tags"), embeds it when `TRELLIS_ENABLE_EMBED_ON_INGEST=1`. A `doc_id` that names a redacted document is refused (`redaction_tombstone_overwrite`) with nothing written: an agent's save is not the owner's decision to bring a redacted id back, and `save_memory` has no parameter for it. The error names the ways that can: `trellis ingest evidence --reingest-redacted`, `execute_mutation` with `evidence.reingest_redacted=true`, or `reingest_redacted: true` in the body of `POST /api/v1/evidence` or `POST /api/v1/documents`. |
| `get_lessons` | `domain?`, `limit?`, `max_tokens?` | Markdown list of precedents, excluding demoted/archived ones |
| `get_graph` | `entity_id`, `depth?`, `max_tokens?` | Markdown subgraph. Renders each node's `document_ids` as copy-pastable evidence pointers — an `Evidence documents` section for the root entity, an inline `docs:` suffix per neighbor — so entity → evidence is followable with `get_items`. |
| `find_entity` | `query`, `node_type?`, `limit?` (1-100, default 10), `max_tokens?` (default 1500) | Markdown list, one line per entity: id in backticks, type, name and a short `description`/`summary`, then a hint that `get_graph(entity_id)` walks from an id. A case-insensitive substring of the name, id or type, matched and withheld as `GET /graph/search` does (the shared code is `trellis.retrieve.node_search`): a withheld entity is neither listed nor counted. No match is a stated answer; a blank query is an invalid-params error. Refused to an external key, as `get_graph` is. Lines that do not fit `max_tokens` are dropped whole and counted. |
| `get_items` | `item_ids`, `pack_id?`, `max_tokens?` | Markdown bodies for known ids (max 50), resolved against the document store, the graph, then the trace store. Items over budget are omitted whole with their ids listed for a follow-up call — never truncated; unknown ids are listed as not found. Emits `PACK_ITEMS_FETCHED` with the served ids; pass the `pack_id` that surfaced them to keep the fetch attributable. |
| `record_feedback` | `trace_id?`, `pack_id?`, `success?`, `rating?`, `notes?`, `helpful_item_ids?`, `unhelpful_item_ids?`, `followed_advisory_ids?` | Confirmation |
| `propose_correction` | `item_id`, `corrected_content`, `reason`, `pack_id?`, `evidence_uri?` | Confirmation with the proposal id. Records a proposal only: the item stays served unchanged and the corrected text is never served (it lives only in the `CORRECTION_PROPOSED` event, Operational Plane) until a reviewer runs `trellis curate corrections apply`. Needs the `ingest` scope, so an `external` key is refused. Refused with a named `reason` and nothing written for a blank field, a NUL byte or lone surrogate in any field, a `reason` over 2000 characters, a `pack_id` or `evidence_uri` over 2048, a target that is missing or above the caller's clearance (answered alike), a chunked document, an archived or superseded target, identical or near-identical text, or a secret-scan match in `corrected_content`, `reason` or `evidence_uri`. The proposal carries the target's sensitivity label. The proposal id is derived from the item and the corrected text only, so the same text for the same item returns the same id and writes nothing, whatever the `reason`. Once that proposal is rejected (or applied), proposing the same text again is answered as already proposed and resolved, with nothing written; change `corrected_content` to file a new proposal. Reviewers decide with [`trellis curate corrections`](#trellis-curate-corrections). |
| `search` | `query`, `limit?`, `max_tokens?`, `index?`, `retrieval_phase?` | Markdown search results |
| `get_file_context` | `paths`, `include_unconfirmed?`, `max_tokens?` | Markdown context per file path (#307): documents that name the path — as their own `metadata.source_path` (exact, or a `/`-boundary suffix match so absolute paths find stored relpaths) **or** as a member of `metadata.files_touched`, the repo paths a trace's tool calls demonstrably modified (#549) — plus graph entities doc-linked to them. Each document reports `matched_via`, and a `files_touched` hit renders annotated: a record of *changing* the file is a different claim from the file's own documentation. Every item carries store timestamps and each path a `Newest memory` line so a client can staleness-gate against the file's mtime. Unconfirmed extraction mints are excluded unless `include_unconfirmed=true` (#301). |

**Sectioned-context tools (deprecated aliases — #262)**

All three now route through the same one retrieval path as `get_context` and are retained as thin aliases for one release. Prefer `get_context` — for custom sections pass `get_context(intent, sections=[...])` (identical schema to `get_sectioned_context`); the objective/task presets are fixed section layouts over the same path.

| Tool | Args | Returns |
|------|------|---------|
| `get_objective_context` | `intent`, `domain?`, `max_tokens?`, `session_id?`, `retrieval_phase?` | Markdown pack with fixed `Domain Knowledge` + `Operational Context` sections; designed to be called once at workflow start. |
| `get_task_context` | `intent`, `entity_ids?`, `domain?`, `max_tokens?`, `session_id?`, `retrieval_phase?` | Markdown pack scoped to specific entities; designed for per-step retrieval inside a workflow. The ids also seed the graph axis (one hop, merged with seeds derived from the intent, at most 8 in all, the ids you name first), so a precedent attached to a named entity is reachable however many newer nodes exist; an id the graph does not hold is ignored. |
| `get_sectioned_context` | `intent`, `sections`, `domain?`, `max_tokens?`, `session_id?`, `retrieval_phase?` | Markdown pack with caller-defined sections (custom affinities, content types, scopes, per-section budgets). |

**Structured tools (JSON, not markdown)**

| Tool | Args | Returns |
|------|------|---------|
| `record_observation` | `subject_entity_id`, `subject_entity_type`, `observer_agent_id`, `content`, `confidence`, `evidence_ref?`, `metadata?` | JSON `{"status": "ok", "observation_id": ...}`. Lands an `Observation` node with a `hasObservation` edge from the subject — see [schemas.md → Observation](schemas.md#observation). Routed through the governed pipeline (`observation.record`); an `evidence_ref` must name a document the key may read, else `{"status": "rejected", ...}` (see "A graph node's `evidence_ref` names a document" under Sensitivity clearance). |
| `query_observations` | `subject_entity_id?`, `observer_agent_id?`, `limit?` | JSON `{"status": "ok", "observations": [...]}` — each entry is the Observation property dict plus `node_id` and `node_type`. |
| `execute_mutation` | `operation`, `args`, `idempotency_key?`, `actor?` | JSON `CommandResult`. MCP parity with `POST /commands/batch` for a single command; same five-stage governed pipeline, so policy gates and audit events apply identically. One difference: for `trace.ingest` the server sets `metadata.project` before ingest and targets the command at the trace (`target_type: "trace"`, the trace's id), as for `save_experience` ([trace-format.md § Project stamp](trace-format.md#project-stamp)). `operation` accepts the wire value (`"link.create"`) or the enum key (`"LINK_CREATE"`). Any operation outside `NON_DESTRUCTIVE_OPERATIONS` (entity merge, redaction, retention prune, alias rebind, link/label removal, schedule/settings/classify-rule writes) is refused before a `Command` is built unless the caller holds `admin`: over HTTP transport this reads the FastMCP access token's scopes; on stdio, the trusted local transport, it is allowed unconditionally. The refusal is the tool's normal error reply (`POLICY_DENIED`), not a fabricated success. `actor` stays a caller-chosen audit label; `admin` does not verify it. |
| `list_api_keys` | none | JSON `{"status": "ok", "keys": [...], "count": N}`: every key, live and revoked, never a secret or its hash. Needs the `admin` scope; see [API key management](#api-key-management). |
| `revoke_api_key` | `key_id` | JSON with `status` (`ok` on success) and `key_id`, or `reason` and `message` when refused. Revokes through the governed pipeline; needs a stored `admin` key, refuses an unidentified session and the key it is authenticated with. See [API key management](#api-key-management). |

`session_id` lets `get_context` and the three sectioned tools deduplicate items returned by recent calls in the same session. `max_tokens` defaults to 2000, and `get_items` to 4000. The three sectioned tools default to `retrieval.budgets` in `config.yaml`, or 4000 if it is unset; pass `max_tokens > 0` to override it.

All read tools track token usage in the event log for observability.

### Progressive Disclosure — index, traverse, fetch

Reading a full pack to decide which items were worth reading is the expensive way round. Three layers let the model filter ids before paying for bodies:

1. **Index** — `get_context(intent, index=True)` (or `search(query, index=True)`) renders one line per item: `- `item_id` (type, ~N tok) Title`. No excerpt bodies, so the same `max_tokens` surveys far more items. The label is the item's `title` metadata when it has one, otherwise the head of its excerpt; `~N tok` is what serving that item in a full pack *would* have cost.
2. **Traverse** — `get_graph(entity_id)` renders each node's `document_ids` as evidence pointers, so an interesting entity leads to the documents that attest it. With a name but no id, `find_entity(query)` looks the id up.
3. **Fetch** — `get_items(item_ids=[...], pack_id=...)` returns the bodies actually wanted.

The index is a **real pack**, not a preview: same `pack_id`, same `PACK_ASSEMBLED` telemetry (per-item hashes, `injected_items`, session dedup), so `record_feedback(pack_id=..., helpful_item_ids=[...])` attributes exactly as it does for a full pack. Only the budget charge and the rendering differ — the payload carries `index_mode: true` so analysis can tell the two serve shapes apart, and an index serve counts as a serve for session dedup (`refresh=True` is still the re-injection escape hatch).

Passing `pack_id` to `get_items` is what keeps the fetch attributable: the `PACK_ITEMS_FETCHED` event records `served_item_ids` against the pack whose index surfaced them, so "fetched but graded unhelpful" is distinguishable from "never fetched at all". An id the caller may not read is answered "not found", exactly as a missing one; the event lists it under `not_found_item_ids` and again under `withheld_item_ids`, so an auditor can tell the two apart. On this event `withheld_item_ids` means clearance or precedent refusals only, unlike the `withholding` block on `PACK_ASSEMBLED`, which also counts serving gates such as noise and supersession. A public-only caller's graph and trace ids are never looked up, and for that caller a stored document row that fails to parse is recorded as not found, so neither is counted as withheld.

```
get_context("pgbouncer failover", index=True)
  → # Context index for: pgbouncer failover
    **pack_id:** `01HABCDEF...`
    - `doc-7` (document, ~410 tok) Failover runbook
    - `svc-api` (entity, ~28 tok) API Gateway

get_graph("svc-api")   → ## Evidence documents (1)
                         - `doc-7`

get_items(["doc-7"], pack_id="01HABCDEF...")   → full body
```

### Capture-health banner

Every pack-returning tool — `get_context` (flat and sectioned), `search`, and the three sectioned aliases — prepends a one-block warning when a **write** surface has gone dark (#309):

```markdown
> **WARNING: memory capture is failing.** 5 write attempt(s) rejected and 0 accepted in the last 24h from: mcp:save_experience (since 2026-08-21 04:12 UTC). New experience from this session is NOT being saved. Diagnose with `trellis analyze health`.
```

The rule is **per surface**, evaluated over a trailing window: a surface warns when it has at least `TRELLIS_CAPTURE_WARN_THRESHOLD` rejected writes — boundary `WRITE_REJECTED` (#297) plus executor `MUTATION_REJECTED`, aggregated under one `mcp:<tool>` label — and **no** accepted write of its own. Per-surface, not global, because the incident this exists to catch has successful writes in the same window by construction: every MCP `save_*` call rejected while a nightly `trellis ingest corpus` keeps landing rows. A global "zero accepted anywhere" rule would stay silent through exactly that outage.

Executor rejections with `reason="idempotency_replay"` are excluded — a replayed command is a duplicate submission of a write that already landed, not a write that went dark.

**Which surfaces warn, and what counts as an accept** (#461):

| Surface | Raises the banner? | Accept event that clears it |
|---|---|---|
| `mcp:save_experience`, `mcp:save_knowledge` | yes | `MUTATION_EXECUTED` with that `requested_by` |
| `mcp:save_memory` | yes | `MUTATION_EXECUTED` **or** `MEMORY_STORED`, either carrying that `requested_by` |
| `mcp:record_feedback` | **no** — grading, not capture | n/a; rejections still counted by `trellis analyze health` |
| `config:policy_file` | yes | any accepted **governed** write (`MUTATION_EXECUTED`, any `requested_by`) newer than the last rejection (see [Policy Commands](#policy-commands)). `MEMORY_STORED` does **not** clear it — widening the accept set for `save_memory` did not widen this rule |
| `(unknown)` | yes | nothing — deliberately unclearable |

Two labels used to be structurally unclearable. `mcp:save_memory`'s only `MUTATION_EXECUTED` then came from memory extraction (a stored memory now carries its own, from the `evidence.ingest` command it submits, so the premise no longer holds, but `MEMORY_STORED` stays the executor-independent signal), which is gated on `TRELLIS_ENABLE_MEMORY_EXTRACTION` (**off** by default) and emits nothing when extraction yields no drafts — so on a default deployment a perfectly healthy `save_memory` cleared nothing and three rejections pinned the banner for a full window. `MEMORY_STORED` is its unconditional success signal and now clears it. And `mcp:record_feedback` captures no experience at all: its success path is `FEEDBACK_RECORDED`, which no `MUTATION_EXECUTED` accompanies, so the headline *"New experience from this session is NOT being saved"* was false in both halves. It is out of the banner and unchanged in `trellis analyze health`. Exclusion is a deny-list — a surface is watched unless explicitly named — and `tests/unit/mcp/test_capture_surface_roster.py` enumerates every boundary-rejection site, fails if its tool cannot demonstrate an accept by actually making a successful call, and separately sweeps all of `src/` — both call spellings — so no module outside the MCP server modules (`mcp/server.py`, `mcp/app.py`, `mcp/boundary.py`, `mcp/rejections.py`, `mcp/wiring.py`, `mcp/tools/`) can raise a banner no roster has classified, while inside them every emitter call must route through the wrapper the roster scans for. The hand-written success recipes are asserted against the scan too: every other guard divides by the scan's own output, so only a hand count catches the scan silently shrinking.

One residue, named rather than hidden: `save_memory` emits nothing on a *dedup* hit, so a surface whose every successful call is a duplicate has no accept to clear with. It also produces no rejections, so it cannot raise the banner on its own.

| Knob | Default | Notes |
|------|---------|-------|
| `TRELLIS_CAPTURE_WARN_THRESHOLD` | `3` | Rejections one surface needs before it warns (claude-mem's three-consecutive-failures rule). **`0` disables the check entirely** — and skips the store round-trip. |
| `TRELLIS_CAPTURE_WARN_WINDOW_HOURS` | `24` | Trailing window the counts are taken over. |

These are read-side knobs — they shape what retrieval *serves*, not what ingest *writes* — so they live in `src/trellis/ops/capture_health.py`, not `write_config.py`, and do **not** appear in `trellis admin write-config`.

Two properties worth knowing before you read a banner:

- **It rides outside `max_tokens`.** The pack is budgeted first and the banner prepended after, because a warning the budget can evict is a warning that disappears on exactly the small packs a dark capture path produces. Budget for ~60 extra tokens while capture is down.
- **The empty state carries it too.** A pack with no items and no banner means greenfield; a pack with no items and a banner means the writes never landed. Distinguishing those is the point.

The check is advisory telemetry and fails soft: if it raises, the pack is served unbannered (the `track_token_usage` GRACEFUL-DEGRADATION posture). Indeterminate presents as healthy. Run `trellis analyze health` for the full per-tool accept/reject breakdown and rejection-kind taxonomy.

### Rejection rate and recovery in `trellis analyze health`

`trellis analyze health` turns `warn` on a repeated rejection, and the report carries a `recovery` block beside it. The rule used to be an absolute count with no denominator, counted error elements rather than attempts, and said the cause was a schema that disagrees with its docs. A busy, healthy tool crossed it on volume alone and stayed at `warn`.

* **Attempts, not error elements.** `repeated_collisions[].count` is the number of distinct rejected calls that hit a `(kind, loc)`, with list indices normalised (`steps.3.x` and `steps.7.x` are one location). A call that fails on twelve steps is one attempt. `boundary_kinds` is unchanged and still counts error elements, which is what a taxonomy wants.
* **Rated per tool, with a floor.** A payload rejection warns only when it is repeated (`_REPEAT_COLLISION_WARN`, 3 attempts), the tool has at least `_MIN_ATTEMPTS_FOR_COLLISION_RATE` (10) attempts in the window, and the rejected share of them is strictly above `_COLLISION_RATE_WARN` (5%). Each row carries `tool`, `count`, `tool_attempts` and `rate`. The thresholds are starting points chosen from the shape of the code, not fitted to any deployment's traffic: tune them when a window of real data says they are wrong. The floor can hide a low-volume total failure: 9 of 9 `save_knowledge` calls rejected is under the 10-attempt floor and reads ok, and one kind spread over many `loc` values, each under 5% of the tool's attempts, does the same. The rate finds a repeated payload fault in a busy tool, not a tool that has stopped working.
* **What counts as an attempt.** A tool's attempts are its accepted calls, its calls that answered success without writing, and its rejected calls. `save_experience` fans out (one call is a `trace.ingest` command plus one command per extracted entity and edge), so it counts only `trace.ingest` accepts **and** `trace.ingest` executor rejections: a rejected extraction command is not a rejected call, and a tool whose extraction commands are refused in bulk does not dilute the rate. Every other tool counts executed commands, so the rate can miss the truth in either direction. A call that runs several commands counts several times (the rate understates). A call that returns success without running one counts not at all (the rate overstates). `save_memory` answers a duplicate that way, so each such reply (exact, near-match, or judged already covered by the reconcile path) now emits `WRITE_NOOP` with the tool and a closed `reason` (`exact_duplicate`, `fuzzy_duplicate`, `judged_covered`) and no content or id; the report counts it as an attempt and prints the count as `noop`. A duplicate that stamps `supersedes` is counted once, by the write the stamp makes. **Rows from before the event existed are not there to count, so a window that still holds them overstates the `save_memory` rate until it rolls past them.**
* **Coerced writes.** A trace accepted after the boundary repaired a bare-string step `result` or a `context.repo` key (see [trace-format.md](trace-format.md#repairs-the-server-applies)) emits one `WRITE_COERCED` event: the surface, a `repairs` list of `{path, rule}` items (`str_to_summary`, `moved_to_metadata`) and the trace id, never a value. The report counts it per surface and per rule as `coerced`, `coerced_by_rule` and `coercion_rate` (coerced over that surface's attempts), beside the rejections. A coerced call is an accepted call: it is not a rejection and not a second attempt, and a surface that only ever coerces reads `ok`. A repaired trace whose `trace_id` is already stored still emits the event and still names the repair in its reply, although nothing new was stored, so `coerced` counts repaired calls, not repaired traces stored.
* **`mcp:record_feedback` is rated against its own event.** The tool runs no executor command, so its accepted call is the `FEEDBACK_RECORDED` event it emits with `source="mcp"`; the REST route and `trellis curate feedback` emit the same event type under other sources and are not counted here. It has no `accepted_by_operation`. A reply that says feedback was recorded while the event log was unavailable leaves no event and counts as no attempt. File conditions (`config_unreadable`, `stale_write`) are a condition of the file and not a share of any tool's calls: they warn on recurrence alone and `rate` and `tool_attempts` are `null`.
* **The reason names possibilities, not a cause.** It reads `repeated rejection: <kind> at <loc> xN on <tool> (R% of A attempts) — cause not established: ...` and lists the schema, its docs or skill, the rejection hint, and callers sending a bad payload as candidates. The row says how often and where, not which.
* **`recovery`: was a rejected write retried and accepted?** MCP boundary `WRITE_REJECTED` rows written by this build carry `recovery_window_s`. When the same MCP tool next returns without raising inside that window, the server emits `WRITE_RECOVERED` (`tool`, `rejected_attempts`, `window_s`, and nothing else). `recovery` reports `tracked_rejections`, `recovered_rejections`, `pending_rejections`, `recovered_share` and `by_tool`. **This is an approximation, and it can sit on either side of the truth.** The pairing is by tool within `RECOVERY_WINDOW_SECONDS` (120 s), held in process memory. Keying per tool is a choice and not a limit of the transport: a stdio server serves one process per client, and an authenticated HTTP request carries a key id (`current_principal_id`) that the pairing does not use. It overstates when another caller's accepted call of the same tool stands in for the retry. It understates when the retry arrives after the window, goes through another tool or process, or follows a server restart, which drops the pending rejections. "Accepted" means the call returned without raising: a duplicate reply that wrote nothing still emits `WRITE_RECOVERED`, and so does `record_feedback` answering "recorded" while the event log was unavailable. A rejection noted more than a window before the next one is dropped rather than carried, so a rejection from yesterday cannot be claimed by today's accepted call. `pending_rejections` counts tracked rejections whose window had not closed when the report was read and that no recovery followed; they can still be recovered, so they are left out of `recovered_share`'s denominator, and the share is `null` while only pending rows remain. The server's clock stamps the rows and the reader's clock decides what is pending, so a few seconds of skew can move a row across that line. `recovered` is capped at `tracked` per tool: that cap is the only way it can exceed it, and it applies when a recovery in the window belongs to a rejection written before the window opened. Nothing identifying is stored. Rows written before tracking lack `recovery_window_s` and stay out of the denominator, so a window of only old rows reports `recovered_share: null` ("not measured"), not 0.
* The recovery share is reported and does not change `status`.

### Retrieval adoption in `trellis analyze health`

Every other serve signal in `trellis analyze health` starts from a pack that exists, so a deployment whose agents never retrieve reads as an empty window, not a failure. The `retrieval` section starts a step earlier, from the sessions the capture sweep parsed. It reads the `CAPTURE_SESSION_PACKS` events the sweep already writes (one per session, keyed on the session id; a session's latest event in the window is its join) and adds no probe.

| Field | Meaning |
|-------|---------|
| `sessions` | Distinct sessions with a join in the window (`--days`, default 7). A sub-agent's transcript has its own join and is one session. |
| `sessions_with_packs` | Of those, the sessions whose latest join names at least one `pack_ids` entry. A pack the holdout withheld still counts: the agent asked, and this section measures asking. |
| `adoption` | `sessions_with_packs / sessions`, or `null` when `state` is `insufficient_data`. |
| `state` | `ok` at or above the floor; `warn` below it; `insufficient_data` below the session minimum, whatever the ratio. |
| `floor`, `min_sessions` | The two thresholds, echoed so a reader of the JSON does not need the source: `0.5` and `10`. |
| `scan` | The read's coverage, merged into the report's top-level `scan` like every other section's. |

`warn` adds one `reasons` entry (`retrieval adoption 25% (3/12 captured sessions received a pack in 7 day(s)) is below the 50% floor`) and turns `status` to `warn`; `insufficient_data` never does. The thresholds are constants in `trellis.ops.retrieval_adoption`, not settings: a floor an operator can retune per deployment stops being a comparable reading across deployments. The ratio is over *captured* sessions, so a deployment whose capture is not running has no sessions to count and reads `insufficient_data`; its capture state is the `capture` section's to report. A join that names no pack is also what a transcript with an unparseable retrieval result looks like, so a low ratio is a prompt to read a few joins, not proof that agents are not retrieving. Exit codes are unchanged, and the section is in `--format json` as `retrieval`.

### `get_lessons` pack event (opt-in)

`get_lessons` serves promoted precedents and, by default, records no `PACK_ASSEMBLED`, so
nothing it serves can be graded. Set `TRELLIS_GET_LESSONS_PACK_EVENT` (or the
`get_lessons_pack_event` setting; env > settings > default **off**; an unrecognised env value
warns and reads as off) and each call that serves at least one lesson emits one
`PACK_ASSEMBLED` and ends its reply with a footer naming the pack:

```
**pack_id:** `<ulid>`

Served ids (cite in record_feedback):
- `<precedent id>` <title>
```

Off, the reply is byte-identical to before and no event is written; the footer is appended
only after the event is stored. The row carries `surface: "get_lessons"`, the flat pack keys
readers use (`injected_item_ids`, `injected_items[]` with `item_type: "precedent"`, `rank`,
`title`, `domain`), and only the lessons that fit `max_tokens`, since those are the ones
served. It is never drawn for the pack holdout: the row carries no `holdout` or `holdout_rate`
key and `variants` is `{}`, so `drop_holdout` keeps it and `trellis analyze holdout` reads it as
a row written before any experiment, never as a second rate in the window. It is off by default,
and reads as off (warning `get_lessons_pack_event_suppressed_by_holdout`) whenever
`TRELLIS_PACK_HOLDOUT_RATE` is above zero, because a reader that counts retrievals from
`PACK_ASSEMBLED` would see a new event stream appear mid-window. Once on, lessons rows count
as packs wherever `PACK_ASSEMBLED` is counted (health `serve`, `analyze pack-telemetry`, the
advisory generator's per-strategy correlation under `strategy_source: "get_lessons"`); none of
those readers keys on `surface` yet.

### Citing Pack Elements in Feedback

Every pack-assembling tool — the three sectioned-context tools and the flat `get_context` / `search` paths alike (#392, decision-ledger D-4) — renders each response with a `pack_id` header and full item/advisory IDs in backticks so agents can cite specific elements when calling `record_feedback`. Empty packs are no exception: the header and footer appear at every holdout rate, so an empty pack's advisories can be cited too. Advisories sit above the footer, so the footer is the last thing in the response:

```markdown
# Context for: deploy checklist
**pack_id:** `01HABCDEF...`

## Domain Knowledge
- `doc_ownership_rules` (document, 0.82): Ownership rules for platform...

## Advisories
1. `adv_01HXYZ` **[pattern]** Always run dry-run first (n=12, effect=+18%) — cite it in `followed_advisory_ids` if you act on it.

---
*Cite feedback via `record_feedback(pack_id="01HABCDEF...", rating=..., helpful_item_ids=[...], unhelpful_item_ids=[...], followed_advisory_ids=[...])`.*
```

When an agent finishes the task, it calls `record_feedback` with the copied IDs:

- `pack_id` (preferred over `trace_id` when feedback follows a context retrieval) — attributes the outcome to the pack.
- `rating` (0.0–1.0) — grades how useful the pack actually was. Omit `success` when grading: it is derived from the rating (≥ 0.5 counts as a success), so a mediocre pack is not recorded as an unqualified win. Passing `success` alone still works and is recorded as `rating` 1.0 / 0.0.
- `helpful_item_ids` / `unhelpful_item_ids` — cite the specific pack items that actually helped or were noise.
- `followed_advisory_ids` — cite the advisories whose guidance was acted on.

**The minimal call.** `pack_id` plus `helpful_item_ids` and/or `unhelpful_item_ids`, with no `rating`
and no `success`, is a valid call on the MCP tool, `POST /packs/{pack_id}/feedback` and
`TrellisClient.record_feedback`. The server derives the rating as the helpful share of the named pack
items, `len(helpful) / (len(helpful) + len(unhelpful))` over distinct ids, and `success` follows from it:
a derived rating must be *above* 0.5 to count as a success (an explicit `rating` of 0.5 still does):

| Call cites | `rating` | `success` |
|---|---|---|
| only `unhelpful_item_ids` | 0.0 | false |
| one helpful, one unhelpful | 0.5 | false |
| one id in both lists | 0.5 | false |
| two helpful, one unhelpful | 0.67 | true |
| only `helpful_item_ids` | 1.0 | true |
| only `ignored_item_ids` | none (payload 0.0) | false |

A derived rating carries `rating_derived: true` in the `FEEDBACK_RECORDED` payload and in the
`pack_feedback.jsonl` row, so a reader can tell it from a grade; the key is absent when the caller
supplied the rating or the success, and it survives `trellis admin reconcile-feedback`. The MCP reply
names it ("Feedback recorded (negative, rating 0.00, derived from the cited ids) ..."). The REST and
SDK responses are unchanged: `feedback` is `positive` or `negative`, and the payload is where the
number is.

- An explicit `rating` is always recorded as sent (a `rating` of 1.0 on an unhelpful-only call is the
  caller's claim). An explicit `success` alone is recorded as sent, with `rating` 1.0 / 0.0 as before.
  Neither is marked. An explicit `success` sent beside a `rating` is also recorded as sent, even when
  the two contradict (`rating` 0.2 with `success` true is a success): demotion, promotion and advisories
  read `success`, so the rating does not overrule it (#1436). `trellis curate feedback` and
  `POST /feedback` take no `success` and always derive it from the rating.
- `followed_advisory_ids` and `ignored_item_ids` do not count in the share. An advisory is guidance the
  agent acted on, not a verdict on a served item (it is never a member of the pack's `injected_item_ids`),
  and ignored scores nothing yet.
- A derived even split is no net evidence of help, so it is not a win (#1208); an id named in both
  lists counts on each side and lands there too.
- A call naming only `ignored_item_ids` (and no followed advisory) derives no rating, but the agent
  used nothing it was shown, so it records `success` false, payload `rating` 0.0, no marker (#1208).
  Pack-level `success` never demotes an item: demotion needs per-item `unhelpful` citations.
- A call naming no pack item at all (no ids, or advisory ids only, with or without ignored ids) has
  nothing to derive from, so it keeps its earlier effect: `success` true, `rating` 1.0, no marker.
  Refusing it would turn a call that is valid today on every surface into an error.

Before #1194 every such call recorded `rating` 1.0, so an unhelpful-only grade counted as a win.
`FEEDBACK_RECORDED` rows written before then cannot be told apart from a grade of 1.0. Pass a `rating`
whenever you can: it is the one value the server never second-guesses.
`tests/unit/mcp/test_minimal_feedback_form.py` pins each case on each surface. The
`TRELLIS_GRADING_TRAILER` knob above still names `rating` in the call it suggests.

These element-level signals land in the `FEEDBACK_RECORDED` event payload so the fitness loops (`trellis analyze apply-noise-tags`, `trellis analyze advisory-effectiveness`) can attribute outcomes more precisely than pack-level success alone.

The cited ids are *not* written as `items_served` — they are what the agent referenced, not what the pack contained. The payload leaves `items_served` empty so the reference-rate metric keeps joining against the pack's own `PACK_ASSEMBLED` `injected_item_ids`; synthesizing it from the citations would report a 100% reference rate for every attributed pack.

**What the MCP reply says about the ids you cited.** The reply's first line is unchanged. When the
call names a `pack_id`, a further line starting `note:` can follow it, written after the feedback is
recorded and changing neither the event, the `pack_feedback.jsonl` row, the exit nor whether the
call is refused:

- Ids in `helpful_item_ids` or `unhelpful_item_ids` that the pack did not serve are listed (the
  first ten, with the count of the rest, each clipped and made safe as in a refusal), and their
  credit is stated as not confirmed: the learning join still credits a served id the caller may not
  read, and strips a padded one. They are still recorded as cited. `ignored_item_ids` and `followed_advisory_ids`
  are not checked: the learning join never credits either.
- A `pack_id` with no assembled-pack record gets a note that the pack is unknown and the feedback
  cannot be confirmed to join any item. It is recorded as before, and the attribution refusals still fail open for it.
  The id is read stripped of surrounding whitespace, as the learning join reads a recorded one.
- A pack whose record holds no served ids (assembled empty, or recorded before served ids were
  written) gets no note, so a citation on it reads like any other reply.
- An id the pack served but the caller may not read is treated as unserved, and a pack whose served
  ids are all unreadable reads as unknown whether or not the call cites anything, so two calls
  cannot tell "above my clearance" from "no such pack". A trusted-local caller is not restricted.
- A read that failed says nothing about the pack, so there is no note when the event log cannot be
  read or when the readability check of a served id fails; the reply is then the first line alone,
  or the first line and the audit-row notice.

The note reads only a pack's served ids, never anything held back from it, so it is the same on any
pack that serves nothing.

The MCP tool and `POST /api/v1/packs/{pack_id}/feedback` share both the mapping (`PackFeedback.from_agent_signal`) and the writer (`trellis.feedback.recording.record_feedback`), so identical inputs mean the same thing on either surface: one call appends the durable `pack_feedback.jsonl` row under `<stores_dir>/feedback/` **and** emits the authoritative `FEEDBACK_RECORDED` event. The emit fails soft — when the event sink is down the tool still returns, the audit row is on disk, and `trellis admin reconcile-feedback` (which reads `<stores_dir>/feedback` by default; or `worker curate --reconcile-first`, which scans that directory) replays it.

### Retrieval Budgets

The three sectioned-context tools (`get_objective_context`, `get_task_context`, `get_sectioned_context`) resolve their token budgets from the `retrieval.budgets` section of `~/.trellis/config.yaml`. This lets you right-size budgets per tool and per domain without touching code.

```yaml
retrieval:
  budgets:
    default:
      max_tokens: 4000
      max_items: 30
    by_tool:
      get_objective_context:
        max_tokens: 5000
        max_items: 25
      get_task_context:
        max_tokens: 2500
      get_sectioned_context:
        max_tokens: 8000
    by_domain:
      orders:
        max_tokens_multiplier: 1.25
```

**Resolution order** (highest to lowest precedence):

1. Caller-supplied `max_tokens` argument (when positive — `0` is the sentinel for "use config").
2. `by_tool.<tool_name>` entry (complete `BudgetSpec`; unspecified fields fall back to the spec's built-in defaults, *not* to the `default` section).
3. `default` section.
4. Hardcoded fallback: `max_tokens=4000`, `max_items=30`.

A `by_domain` multiplier, when present, scales the resolved `max_tokens`/`max_items` before caller overrides are applied. Caller overrides bypass domain multipliers.

### OpenClaw Setup

OpenClaw has native MCP client support. Add Trellis to your `openclaw.json`:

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

Or install via ClawHub:

```bash
clawhub install trellis-ai
```

After restarting OpenClaw, the agent has access to all 16 macro tools above. See [`examples/integrations/openclaw/`](../../examples/integrations/openclaw/) for the full setup guide and skill definition.

---

## Python SDK

```python
from trellis_sdk import TrellisClient

# HTTP client against a running trellis-api
client = TrellisClient(base_url="http://localhost:8420")

# Tests: in-process ASGI client, no network listener
from trellis.testing import in_memory_client
with in_memory_client(tmp_path / "stores") as client:
    ...
```

### Client Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `ingest_trace(trace: dict)` | `str` (trace_id) | Ingest a trace |
| `search(query, domain?, limit?)` | `list[dict]` | Search documents |
| `get_trace(trace_id)` | `dict \| None` | Get trace by ID |
| `list_traces(domain?, limit?)` | `list[dict]` | List recent traces |
| `assemble_pack(intent, **kwargs)` | `dict` | Assemble context pack |
| `get_entity(entity_id)` | `dict \| None` | Get entity |
| `create_entity(name, entity_type?, properties?)` | `str` (node_id) | Create entity |
| `create_link(source_id, target_id, edge_kind?)` | `str` (edge_id) | Create edge |
| `record_feedback(pack_id, success, helpful_item_ids?, unhelpful_item_ids?, followed_advisory_ids?, target_id?, rating?, comment?)` | `PackFeedbackResponse` | Record element-level pack feedback |
| `close()` | — | Release resources |

`record_feedback` mirrors the MCP `record_feedback` tool and routes through
`trellis.feedback.recording.record_feedback` server-side: it appends the durable
`pack_feedback.jsonl` audit row and emits the authoritative `FEEDBACK_RECORDED`
event to the operational EventLog. The returned `PackFeedbackResponse` carries
`event_log_in_sync` — check it to confirm the event reached the log. `False`
means only the JSONL row landed and a reconcile is owed (the emission
soft-failed); the SDK does not swallow that signal. `AsyncTrellisClient` exposes
the same method as a coroutine.

### Skill Functions

Pre-summarized markdown for LLM context injection:

```python
from trellis_sdk.skills import (
    get_context_for_task,
    get_latest_successful_trace,
    save_trace_and_extract_lessons,
    get_recent_activity,
)

context = get_context_for_task(client, "implement retry logic", domain="orders-api")
```

`domain=` drops items tagged with another domain; omit it to search across projects.

All skill functions return `str` (markdown), not data objects.

### Workflow Integration Hooks

`trellis_sdk.hooks` packages the pre-task / post-task integration points a
workflow engine needs into three classes. Each wraps a `TrellisClient` and
**degrades gracefully** — a hook method never raises into the host workflow.
On a Trellis outage (server down, 4xx, version mismatch, mid-call drop) the
hook logs a `structlog` warning and returns a sentinel, so the host agent's
task never fails because Trellis is down. Pass `raise_errors=True` to the
constructor to opt into exceptions instead.

| Class | When | Key method(s) | Sentinel on failure |
|-------|------|---------------|---------------------|
| `ContextInjector` | pre-task | `for_intent(intent, domain?, max_tokens?)`, `for_entities(entity_ids, intent?, domain?, max_tokens?)` | `""` (empty markdown) |
| `TraceRecorder` | post-task | `record(step_name, status, duration_ms, entity_ids?, summary?, metrics?, error?, domain?)` | `None` (no trace_id) |
| `ResultFeedback` | post-task | `record_success(target_entity_id, result_name, summary, full_content?, metadata?, pack_id?, helpful_item_ids?)`, `record_failure(target_entity_id, error_summary, trace_id?, pack_id?, unhelpful_item_ids?)` | `HookResult(ok=False)` |

```python
from trellis_sdk import ContextInjector, TraceRecorder, ResultFeedback, TrellisClient

client = TrellisClient(base_url="http://127.0.0.1:8420")
injector = ContextInjector(client)
recorder = TraceRecorder(client, workflow_id="run-42", agent_id="planner")
feedback = ResultFeedback(client)

brief = injector.for_intent("add rate limiting", domain="orders-api") # -> markdown
trace_id = recorder.record("plan", "success", 1200, summary="done")   # -> trace_id | None
result = feedback.record_success(                                     # -> HookResult
    target_entity_id="entity:orders-api",
    result_name="rate-limit config",
    summary="token bucket",
    pack_id="pack:abc",          # also grades the supporting pack (positive)
    helpful_item_ids=["doc:1"],
)
```

`ContextInjector` calls `assemble_pack` and falls back to per-entity lookups
(`for_entities`) when the pack is empty, splitting the token budget across
included entities. `TraceRecorder` builds a `source="workflow"` trace tying
every step to `workflow_id` and records failures as well as successes
(`status` is coerced to `unknown` if not one of `success|failure|partial`).
`ResultFeedback` creates a `DOCUMENT` entity + `DESCRIBED_BY` edge on success
and routes pack grading through the SDK's `record_feedback` method (the
authoritative EventLog path) — never a hand-rolled HTTP call. An
`AsyncResultFeedback` variant wraps `AsyncTrellisClient`.

Because the SDK is HTTP-only, the hooks require a running `trellis-api`
server. For tests and examples without a network listener, construct the
hooks against the in-process client from `trellis.testing.in_memory_client`.
A runnable end-to-end demo lives at `examples/hooks_generic_workflow.py`.

## Keeping labelled content off a hosted model

On the paths listed below, content labelled above `internal` (`DataClassification.sensitivity` of `confidential` or `restricted`) does not reach a chat or generate LLM route, or the embedder, unless that route or embedder is declared local, provided the stored row still carries the label. The paths that are not listed, and a label that has been lost, are named under "What this does not cover" below. A route that says nothing is treated as cloud; a `localhost` `base_url` is not a declaration. Declare it in `config.yaml`:

```yaml
llm:
  provider: openai
  base_url: http://localhost:11434/v1
  model: local-model
  api_key_env: LOCAL_LLM_KEY   # a client needs a credential to build; any non-empty value will do if the server ignores it
  local: true          # this endpoint keeps content on the host
  tiers:
    hosted:
      base_url: https://api.example.com/v1
      api_key_env: HOSTED_API_KEY   # its own credential: a tier that moves base_url must name one
      model: hosted-model    # moves base_url, so it does not inherit local: true
  routes:
    enrichment: hosted
```

`local` must be a boolean (a malformed value is an `llm.local` routing error, `EXIT_STORE`). A tier that keeps the parent's `provider` and `base_url` inherits the parent's declaration; a tier that moves either inherits nothing and can set its own `local`. `trellis admin llm-routes --format json` reports the resolved value per consumer.

`local: true` is your statement about where the endpoint sends content, and Trellis cannot check it. A local router or proxy that forwards to a hosted model is not local. What is checked is that a URL is present, not what it says: `local: true` on a route that names `provider: openai` or `anthropic` with no `base_url` is rejected as an `llm.local` routing error, because that route is the vendor's cloud. A vendor URL written out (`base_url: https://api.openai.com/v1`) passes, and so does any provider name other than those two, with or without a URL.

A route builds a client only if its credential resolves, so a local endpoint that needs no key still needs `api_key_env` naming a variable set to a non-empty value, as the example does. A route declared local never falls back to `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`: without a resolvable credential its consumer gets no client.

These paths ask the same predicate, `trellis.llm.egress`, and report what they skipped under the reason `egress_withheld`. They are the only ones that do; the paths that send content to a chat or generate route without asking it are named under "What this does not cover" below:

| Path | Where the skip is counted |
|---|---|
| `trellis worker enrich` | `skipped_egress_withheld` (JSON) / `egress_withheld:` line (text) |
| `trellis classify shadow` | `skipped_egress_withheld` / `egress_withheld:` line |
| MCP reconcile-on-write | `fallback_reason: egress_withheld` on the reconcile outcome; the memory is stored as a plain ADD and the reason is not a judge failure |
| Session-capture reconcile pass | `candidates_skipped_egress_withheld` in the capture report and text line |
| Precedent mining (`trellis worker mine-precedents`) | `skipped_egress_withheld` in the JSON report (dry run and live run) and an `egress_withheld:` text line: failure traces citing a labelled evidence document are left out of what the model sees. A store that could not answer is `skipped_egress_unreadable` (an `egress_unreadable:` line), makes the run `status: partial`, and fails `--strict`. A run where every failure trace was kept back is outcome `all_withheld`; `below_min_traces_due_to_egress` is true when withheld traces put it under the minimum |
| Session-capture distillation | `sessions_skipped_egress_withheld` in the capture report and text line: a session served a labelled document is not distilled and stays un-watermarked, so a sweep over a local route distils it. A store that could not answer is `sessions_skipped_egress_unreadable` instead (a pack event with no readable item list is withheld, not unreadable, because it never will be readable): a warning, a `partial` run, and a failed run under strict mode. `analyze health` reads both from the capture funnel |
| Memory extraction (`save_memory`, `ingest-corpus`, `ingest-conversations`) | skipped whatever the route, because the entity names it mints land in an unlabelled graph: the `save_memory` note, and `extraction_skipped_labelled` in the sync reports |
| Embedding of stored content (every ingest and write path, `worker embed-traces`, `admin reindex-vectors`) | an `embed.withheld` event for an inline write, a count in each batch report; see [Embedding](#embedding) |

A skip never carries document text, a title or an id into a report beyond what the report already printed. Unlabelled and `internal` documents are sent as before, prompt included, with these exceptions. Three hold content back with nothing labelled: a chunk-shaped id with no parent row is withheld whatever its own label, a session whose pack event records no readable item list is withheld, and a document the store could not be asked about is held back as unreadable. The fourth is that a reconcile pair is judged only if both sides may be sent, so an unlabelled memory whose nearest stored row is labelled is not judged. A row whose stored bytes do not parse (a document's metadata, or a pack event's payload) is withheld, not unreadable, because it will not parse on a retry; a chunk whose parent row does not parse is withheld on the same ground.

**A memory stored under `egress_withheld` is revisited by `trellis curate rejudge-withheld` (#1134).** Reconcile-on-write stores a withheld memory as a plain ADD marked `skipped`, so both rows stay current until something judges the pair. The sweep reads the memory ids from the `RECONCILE_DEGRADED` events with `reason=egress_withheld` (neither the marker nor the event names the near-duplicate, so it re-finds the nearest older, current one through a MinHash index at the write path's threshold, skipping any row above the caller's clearance by the write path's own test; the threshold matches but the seeded population can be wider than the write path's index, so the sweep may pick an older candidate the write path never saw), keeps the rows still marked `skipped` and `current`, and asks the egress gate again for each pair as it stands then: a pair whose route is still not local and whose side is still labelled above `internal` stays pending, is counted as `still_withheld` and is never sent, and a pair the gate permits is judged by `judge_reconcile` and its verdict applied by the write path's own seams (a SUPERSEDE stale-marks the older row through `mark_document_superseded`; an UPDATE links the older row; a NOOP is recorded and stale-marks nothing; nothing is deleted). The `skipped` marker is replaced by the verdict's, which is what keeps a judged row from being found again, and `MEMORY_OP_JUDGED` is emitted as at write time. A promoted precedent's row is never stamped (`target_protected`). The command is report-only unless `--apply` is passed, and report-only never calls the judge: it finds, screens the pair through the egress gate (local and free) and re-finds the candidate, then stops, counting the pairs `--apply` would judge as `would_judge`, so a report-only run spends no model call and sends no text off-host, and `judged` and `judged_by_verdict` read zero until `--apply`. The same name is used in the JSON report and the text report. Under `--apply`, a judge that fails or does not answer is `judge_failures` and the row stays pending for the next run, and a SUPERSEDE whose stamp raises (for example SQLite `database is locked`) takes its claim back to `skipped` as a refusal does, counts under `apply_failures` and is found pending on the next run. A verdict that was written but whose `MEMORY_OP_JUDGED` event could not be emitted counts as applied and logs `rejudge_verdict_event_failed`. The exit code is non-zero (`EXIT_STORE`) only when a store cannot be read or a verdict cannot be written, never because pairs are pending, and is the same under `--format json` and `--format text`. Nothing schedules it, and a deployment with `TRELLIS_ENABLE_RECONCILE_ON_WRITE` off has no such rows. The session-capture reconcile pass is not covered: it already leaves a withheld candidate for a later run over a local route (`candidates_skipped_egress_withheld`).

**A captured memory carries the label of what its session was served.** An unlabelled document reads `internal`, so a memory distilled from a session served a `confidential` document would be served to a caller cleared only to `internal`, and sent to a non-local enrichment or mining route. `worker capture-sessions` therefore stamps the memory, before the write, with the strictest label above `internal` among the documents the session's packs served (`data_classification` with `classified_by: ["session-inherit"]`), on every route, from the same read that screens the transcript; a chunk id takes its parent's label. On a route declared local the session is still distilled and the memory carries the label. A served item that cannot be judged (an unparseable row, a chunk whose parent is gone, a pack event with no readable item list) stamps `restricted`; a store that could not answer holds the session instead (`sessions_skipped_egress_unreadable`, un-watermarked), so a memory is never written unlabelled because a read failed. A label already on the stored row is never lowered, and nothing is added when nothing served is above `internal`. Only the sensitivity is inherited, not `regulatory_tags`. A dry run counts what it would stamp and writes nothing. `memories_label_inherited` (with `memories_label_inherited_by_level`) in the capture report, and a `labels inherited:` text line, count the memories written (or, in a dry run, planned) with a stamp. `trellis analyze health` sums that count by level over its window in the capture section (a `labels:` line, and `memories_label_inherited`, `memories_label_inherited_by_level` and `sweeps_reporting_label_inheritance` in `capture.funnel` of the JSON); it counts stamped writes, not rows now stored, and `sweeps_reporting_label_inheritance` says how many live sweeps in the window reported the counter, so a zero from a build that predates it reads differently from a true zero. Memories written before this change are not restamped, and a memory whose identical text was captured earlier is left as it was.

### Embedding

A document labelled above `internal` is not sent to an embedder unless the `embeddings:` block declares it local. As for a route, nothing is inferred: a block that says nothing is cloud, and so is a `localhost` `base_url` or a `TRELLIS_EMBEDDING_FN` callable without `local: true`.

```yaml
embeddings:
  provider: openai
  base_url: http://localhost:11434/v1
  model: local-embed-model
  api_key_env: LOCAL_EMBED_KEY
  local: true          # this endpoint keeps content on the host
```

`local` is checked as an `llm:` route's is: a boolean or absent, and `local: true` on `provider: openai` or `anthropic` with no `base_url` is refused. A malformed value is an `embeddings.local` `ConfigError` where the embedder resolves, not a silent cloud. A deployment that sets only `TRELLIS_EMBEDDING_FN` declares with `embeddings: {local: true}`. The declaration is config only: the `embeddings:` block has no environment overrides, and it is not a write-behaviour knob, so there is no environment-variable form and no `trellis admin write-config` entry. `local: true` is your statement about where the embedder sends content; Trellis cannot check it.

**What a withheld document does.** It is stored as usual and gets no vector row. Keyword and graph retrieval still find it; only the semantic axis cannot. A chunk is judged by its parent's label, and a chunk-shaped id with no parent row is withheld. A document the store could not be asked about is `unreadable`, counted apart from `withheld`. Unlabelled and `internal` documents are embedded as before, and a deployment that declares `local: true` embeds exactly what it embedded before.

**A trace summary is judged by the documents its trace cites.** A summary carries no label of its own, so `worker embed-traces` and `admin reindex-vectors --force` read the `evidence_used` ids of the trace and ask the gate about each stored document they name, as precedent mining does. One cited document labelled above `internal` withholds the summary; otherwise one the store could not answer for leaves it `unreadable`; withheld wins when both occur. Own label is checked first: a withheld label wins over an unreadable citation, so a summary whose label already forbids the embedder never holds the cursor. **A summary the gate declines is stored, without a vector row.** The worker's handler writes the summary document first, as every other writer does, and then asks the gate, so keyword and graph retrieval find a summary whose trace cites a labelled document and only the semantic axis cannot. A redacted summary id is refused by the write seam before the gate is asked and counts as `skipped_redacted`, never as withheld.

**A summary inherits the strictest label it cites.** An unlabelled document reads `internal`, so a stored summary with no label would serve the digest of a `confidential` document to a caller cleared only to `internal`. `worker embed-traces` therefore stamps the summary, before the write, with the strictest label above `internal` among the documents its trace cites (`data_classification` with `classified_by: ["trace-summary:cited"]`), and a pack withholds it from a caller below that label (`rejected_items`, reason `sensitivity`) and serves it at or above. The label is read from the same pass over the citations as the egress verdict, and on a local embedder too: serving clearance does not depend on where the vector was computed. A citation (or the trace) the store could not read stamps `restricted` and the trace goes on the retry list (below). A summary that cites nothing above `internal` gains no label key. The stamp is derived on every write, so a rewrite (the retry of an unreadable one, `--reset-watermark` after a relabel) replaces it up or down and drops it once nothing cited is above `internal`; a label anyone else set on a summary is never replaced. A summary that already has a vector is not rewritten by the pass, so a **restamp sweep** closes the gap for a cited document relabelled later: after the pass, at most once per hour (`restamp_interval`; always right after `--reset-watermark`; `--dry-run` counts and writes nothing), it judges every stored trace summary against its citations as they are now and **raises** one whose citations give a stricter label than it carries, through the same governed executor with an `embed="none"` handler (no embedder call). A summary a person labelled keeps that label and its other fields and is raised in place (`classified_by` gains `trace-summary:cited`); a label is never lowered, so a citation relabelled down leaves the stamp where it is until a person relabels the summary (over-withholding, the safe direction). The summary's vector row stays, since it cannot be unsent, and the write mirrors the new label onto it; deleting it is the redaction and retention paths' job. A citation the store cannot read is counted (`restamp_unreadable`), left alone (even beside a citation that would raise it: an unreadable one judges as `restricted`, which a raise-only sweep could never take back), and retried by the next sweep, an interval later. That includes a citation that becomes unreadable between the sweep's read and the write's own re-read: the `embed="none"` handler then writes the label the sweep judged instead of stamping the `restricted` an unreadable citation gives, the result carries a `restamp_citations_unreadable` warning, and the sweep counts the summary under `restamp_raised` and `restamp_unreadable`, so the pass is `partial` and the next sweep re-judges it (a citation raised in between is caught there, since a sweep only raises). When the re-read is clean, its own fresher verdict wins. A raise the clearance rule refuses (a person labelled the summary above the sweep's label in between) is `restamp_failed`, and nothing is lowered. The first-write and pass paths still stamp `restricted` for an unreadable citation, because the pass's retry replaces that stamp. An unclean sweep marks its time as a clean one does, so one citation that stays unreadable does not turn every pass into a full sweep. It makes `status` `partial` and the CLI exit non-zero, as does a refused raise (`restamp_failed`). Cost per sweep: one listing of the summaries (paged), then per summary a document read, a trace read and a read per citation, so N summaries citing k documents each cost N·k citation reads with nothing cached across summaries, plus one judging pass and one write per raised summary; a summary already at `restricted` is not judged. The first sweep after an upgrade runs at once and raises every earlier summary whose citations are labelled, so those leave packs below their label in one step. Between a relabel and the next sweep a summary keeps its old label for up to an hour. Only the sensitivity is inherited, not regulatory tags: no retrieval, egress or auth gate reads `regulatory_tags`, so inheriting them would change nothing a caller sees.

**How a stored summary gets its vector.** An `unreadable` summary goes on the worker's retry list, so every later pass writes it again and embeds it once the store answers. A `withheld` one is a fact about the citations, so the cursor advances past it and a plain later pass will not look at it again. After the cited document is relabelled to `internal` or below, or `embeddings: {local: true}` is declared, run `trellis worker embed-traces --reset-watermark` to rescan: a trace whose summary has no vector row is embedded then. `admin reindex-vectors` leaves a `trace-summary:` id that has no vector to the worker (it counts it in `skipped_reserved`), because a vector row at that id would make the worker skip the trace for good.

**A held trace does not hold the cursor: the retry list.** A trace that cannot be embedded *yet* (an `unreadable` verdict, a failed write, a refused policy check, a summary that is empty only under `--no-step-errors`) goes on a bounded retry list in the watermark file, oldest first, and the cursor moves past it. Without the list a held trace at the front made every pass retake the same oldest `--max-scan` slice, so newer traces were never reached, the backlog grew past `max-scan` x 20 and every pass then refused with `TraceEmbedScanLimitError`. Each pass first attempts every listed trace again (a vector row or a permanent refusal, `withheld`, redacted or invalid, takes it off the list; one still unreadable stays, with no attempt budget), then up to `--max-scan` new traces, so a pass does at most `--max-scan` new traces plus the list. `--limit` bounds the new traces only. The list holds up to 100 traces (`RETRY_LIST_LIMIT`). **A full list holds the cursor exactly as before the list existed**: the cursor stops behind the first held trace the list has no room for, later traces are still attempted, and no trace is ever dropped to make room. The report carries `retry_pending`, the count on the list when the pass ended; `status` is `partial` and the exit code non-zero while it is above zero, and the text report prints a `retry list:` line. `--dry-run` attempts the listed traces to count them, writes no list and reports the list as stored. `--reset-watermark` forgets the list with the cursor, since the re-scan reaches every listed trace itself. A listed trace the trace store no longer has can never be embedded, so it leaves the list; the report carries `retry_missing`, the count of those the pass found, and the warning `trace_embed_retry_trace_missing` is no longer the only record. Traces are immutable, so one going missing means a store was swapped or edited by hand. `status` is `partial` and the exit code non-zero for that one pass (the list no longer holds the trace, so the next pass is clean), in both `--format`s, and the text report prints a second `retry list:` line; a dry run counts it too and changes no list. A summary that renders to nothing is counted under `skipped_empty`, and the pass that counts it is `partial` with a non-zero exit code; what happens to the trace depends on why it is empty. **Empty even with step errors on** (a blank intent, no outcome summary and no step errors, which `ingest trace` stores because `Trace.intent` has no minimum length): no flag and no later pass can change it, since the renderer reads only the immutable trace, so the cursor moves past it, it takes no list slot and the next pass is clean; its `failures` entry reads `rendered summary was empty even with step errors; not retried`. A list written by an earlier build that holds such a trace loses it on the first pass, counted once. **Empty only because of `--no-step-errors`** (its only prose is a step error): it stays on the list, since a later pass without the flag embeds it and takes it off, and until then every pass counts it again. `--reset-watermark` re-scans, so a blank trace is counted once more after it. The watermark is written through `trellis.core.atomic_write.atomic_write_text`, which fsyncs the file before the rename and the directory after it; a failed write, a symlink loop at the path included (reported as `OSError` with `errno` `ELOOP`, where Python before 3.13 raised `RuntimeError`), is still logged and does not fail the pass. A watermark file that holds a non-empty list is written as format version 2, which a build from before the list reads as an unknown version and so rescans from the beginning (slower, never skipping a row); a file with an empty list stays version 1, and either version loads.

**Where the skip is counted.** An inline write (`save_memory`, `ingest`, the evidence, precedent and redaction writers) has no report, so it emits an `embed.withheld` event keyed by document id (no content, payload `verdict` and `reason`), and `trellis analyze health` prints `Embeds kept off the embedder: N withheld by label, M unreadable` when either is non-zero; an unreadable skip also adds a warning to the health reasons. `M` counts distinct documents: the worker retries a held summary on every pass but emits its `unreadable` event once a day per document, and the reader counts a document once however many events it finds, so a summary held for a week is one, not seven hundred. The warning says how each kind of document gets its vector: a `trace-summary:` id is retried by the next `worker embed-traces` pass, any other document is embedded when it is rewritten or by `admin reindex-vectors`. A batch job counts it in its own report:

| Job | Withheld | Store could not answer |
|---|---|---|
| `ingest-corpus`, `ingest-conversations` | `embed_skipped_egress_withheld` and an `embedding skipped` text line | `embed_skipped_egress_unreadable` |
| `worker embed-traces` | `skipped_egress_withheld` (a cited document is labelled, or the summary is); the summary is stored with no vector and the pass advances past it | `skipped_egress_unreadable` (a cited document or the trace could not be read); the summary is stored with no vector, the trace goes on the retry list, `status` is `partial` and the exit code is non-zero |
| `admin reindex-vectors` | `skipped_egress_withheld` and a `Kept off the embedder` text line | `skipped_egress_unreadable` (a store could not be asked, or a trace summary's trace could not be loaded) |

Both `worker embed-traces --dry-run` and `admin reindex-vectors --dry-run` ask the gate about the documents a trace cites, so they count a withheld or unreadable summary as such rather than as one they would embed. A dry run of the worker writes no `embed.withheld` event and no document; it asks the same `summary_verdict` the live write does, including a label the summary would carry.

**Rolling this out.** A deployment that runs a local embedder without declaring it will stop embedding its labelled documents after upgrading, and those documents drop out of the semantic axis. Before pulling, add `local: true` to its `embeddings:` block. A deployment whose embedder is hosted, or that holds no labelled documents, sees no change in what a pack serves.

**Not covered here.** The query embedding of a caller's intent at retrieval time is not stored content and is not gated. A document that already has a vector row and is later relabelled above `internal` keeps the row: nothing removes it, and `trellis admin reindex-vectors` only adds and refreshes rows, so it is not a remedy.

### What changes for a labelled document

- **Corpus sync.** For a document whose metadata carries a label above `internal` (supplied by the handler in this run, or stored on the row and kept by an update or a move), `ingest-corpus` no longer sends the text to the extractor, whatever the route is declared (the entities land in the graph, which carries no label), so such a document mints no graph entities. It used to send it.
- **Orphan chunks.** A chunk-shaped id whose parent row is absent is withheld, where retrieval judges it by its own label. This holds for precedent mining and session distillation too, and it is one of three cases where content is held back with nothing labelled (the others are a pack event with no readable item list, withheld, and a store that cannot answer, unreadable): such a session is counted as withheld (not unreadable, because it does not pass on a retry) and is withheld again on every sweep.
- **A moved or renamed corpus file keeps its label (#1132).** `ingest-corpus` re-keys a file whose bytes reappear under a new path, and the new row now carries the `data_classification` record stored on the row it replaces: the whole record, so `regulatory_tags`, `jurisdiction` and `classified_by` come with it, and a record that is present but malformed is carried as it stands and still reads as `restricted`. A label this run supplies (frontmatter or operator metadata) replaces the stored record, whole, exactly as it does when an update merges the stored metadata; that holds for a label lower than the stored one too, on a move and on an update alike. Before this, a move wrote only the run's own metadata, so a document labelled with `trellis curate classify-sensitivity` was read as unlabelled by every gate after a rename: it was served below its label and its text could reach the extractor and a route not declared local. A moved document that is labelled above `internal` is now withheld from a pack below its label and from an embedder or extractor not declared local, where it was served and sent before. An unlabelled moved document is served and sent as before. **Only that key and `lifecycle` are carried** (next entry). A move still rebuilds `content_tags` from this run and any other key an earlier run or another tool wrote on the old row; an update keeps all of them. Re-apply them after a move if they matter. The one exception is a noise demotion on the parent row (#1456): a `signal_quality: noise` stored on the old row is kept on the new one, with its stored `classified_at` and `importance_scored_at`, so the moved document stays withheld and its rebuilt chunks take the parent's `noise` (see [`trellis ingest corpus`](#trellis-ingest-corpus)). A demotion stored on a chunk alone is still not carried.
- **A moved file keeps its lifecycle state (#1132).** A moved file's new row carries the `lifecycle` record of the row it replaces, whole (`state`, `valid_until`, `deprecation_reason`, `superseded_by`), under this run's metadata, so a value this run supplies still wins as on an update. Each chunk row takes the record of the old chunk with the same index (a move re-chunks the same bytes), and only that key, so a chunk is never stamped from its parent. A document that retention archived, or that a reconcile verdict or `supersedes=` stamped superseded, stays withheld from a pack after a rename; before this it came back as current and was served again. The new row's `updated_at` is the move's time, as for any moved row: the id is new, so there is no clock to preserve. **Not repointed:** the successor of a superseded file keeps the `supersedes_doc_id` it was written with, which names the id the move deleted. Nothing that decides what is served reads it (the pairwise gate reads the loser's own `lifecycle.superseded_by`, which is carried), but the id no longer resolves. The reverse case is also not handled: when the moved file is itself the successor, the loser's `superseded_by` still names the old id, so the loser's successor is no longer in a pool and the loser is served by its own recency. An `updates_doc_id` that names a moved file dangles the same way.

### What this does not cover

- **Embedding.** Covered for stored content, see [Embedding](#embedding). Not covered: the query embedding of a caller's intent, and a vector row written before its document was relabelled above `internal`.
- **`get_items` and `get_file_context`.** The results of these MCP calls carry no pack header, so a transcript cannot name the documents they returned, and a session that read a labelled document through them is distilled as before.
- **A labelled document that reaches a transcript, by a route the log cannot show.** Distillation is gated on the packs a session was served, read from the transcript's pack ids and their `PACK_ASSEMBLED` events. A retrieval result the parser could not read a pack id from (`pack_ids_unparsed`), a pack whose event the log no longer holds, and a labelled document pasted into a session some other way are not followed, so the session is sent as before. A pack event the log could not return, or a served document whose row could not be read, keeps the session off the route and is counted as `sessions_skipped_egress_unreadable`, a fault a later sweep may clear. A pack event that records no readable item list (read from `injected_item_ids`, `injected_items[]` and `sections[].item_ids` together, so a sectioned pack from before `injected_items[]` existed is judged by its section ids) is a permanent fact of an immutable event: it keeps the session off the route, is counted as `sessions_skipped_egress_withheld`, and does not fail strict mode. A pack that truly served nothing, `injected_item_ids: []`, is fine. A session withheld on a label is re-read and re-counted by every sweep, with no age bound, until the route is declared local or the label changes.
- **A relabel between scan and send.** `worker enrich` and `classify shadow` read the label when they scan for candidates. A document relabelled after the scan is not re-read before the send, and a chunk's parent label cached in that run stays permitted for the rest of it.
- **Reconcile-on-write, flag on.** With `TRELLIS_ENABLE_RECONCILE_ON_WRITE` off nothing changes. With it on and a route not declared local, a pair with a labelled side is not judged: the new memory is stored as a plain ADD and both rows stay current, so a pack can serve the old fact. Nothing re-judges a withheld pair later.
- **A trace that cites no stored document.** A trace carries no label of its own. Mining and the trace-summary embed (`worker embed-traces`, `admin reindex-vectors --force`) judge it by the documents in `evidence_used`, which the evidence writers store under the `evidence_id`; an id with no stored row (a graph entity, say) names nothing that carries a label, and a trace whose prose summarises a labelled document without citing it is sent as before, to a route or an embedder alike. Withheld traces take no seat among the 20 shown to the model and are not counted in `failure_traces_in_scope`, but they do count against `--limit`, because the filter runs after the scan stops: a store whose newest failures are labelled can report `below_min_traces` or `all_withheld` while older unlabelled failures exist. The report says so (`below_min_traces_due_to_egress`, the `all_withheld` outcome) rather than reading as an empty store.
