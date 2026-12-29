# Integrate Your Agent with Trellis

The one-page decision tree for wiring an external agent system into Trellis. Pick the path that matches how your agent is built, run the steps, then confirm it worked with the verification step at the end of each path.

```
How does your agent talk to tools?
│
├─ It speaks MCP (Claude Code, Cursor, Claude Desktop, any MCP client)
│     → Path 1: MCP + skills  (no code)
│
├─ It's a Python framework (LangGraph, CrewAI, a custom loop)
│     → Path 2: SDK + hooks  (pip install, wrap your tasks)
│
├─ It's a script, a CI job, or a non-Python service
│     → Path 3: REST + CLI  (HTTP calls / shell commands)
│
└─ It's a model you call with an API key, given Trellis tools
      → Path 4: system prompt  (paste a text; no skills involved)
```

All four paths read and write the **same substrate**. An agent that records traces over MCP and a CI job that posts traces over REST land in the same graph; a Python agent retrieves a pack that includes everything every other surface wrote.

---

## Path 1 — MCP-speaking agent

For any agent that loads MCP servers: Claude Code, Cursor, Claude Desktop, or any other MCP client. This is the no-code path.

### Steps

1. **Install Trellis, then register the MCP server.**

   ```bash
   pip install trellis-ai          # or, from a checkout: pip install -e ".[dev]"
   trellis admin quickstart --with-skills user
   ```

   `quickstart` initializes local SQLite stores and (with `--with-skills user`)
   installs four drop-in skills into `~/.claude/skills/`. It then prints the
   `claude mcp add` command that registers the `trellis` MCP server with
   Claude Code; run that command once. Use `--with-skills project` to install
   into `./.claude/skills/` instead, and `--scope project` to keep stores
   beside your code. Run with `--format json` if you want machine-readable
   output.

2. **Restart your agent** so it picks up the new MCP server and skills.

3. **(Optional) Seed demo data** so retrieval has something to return on day one:

   ```bash
   trellis demo load
   ```

### What the four skills make your agent do automatically

The skills install as `/retrieve-before-task`, `/record-after-task`,
`/link-evidence` and `/trellis-loop`. Together they close the loop without you prompting for it
every session:

- **Pre-task retrieve** (`retrieve-before-task`): before non-trivial work —
  and again after a pivot, after compaction, and in each dispatched subagent —
  the agent calls `get_context` and reasons from prior traces, precedents, and
  graph knowledge instead of re-deriving them.
- **Post-task record** (`record-after-task`): after meaningful work, the agent
  writes a structured trace via `save_experience` and grades the packs it was
  served with `record_feedback`, citing item ids (`helpful_item_ids` /
  `unhelpful_item_ids`) — this is what makes future retrievals useful.
- **Evidence linking** (`link-evidence`): when the agent learns a durable fact,
  it stores it with `save_knowledge`, linked to the graph entity the fact is
  about, so the fact resurfaces from any future task that touches the same
  area.
- **The loop for subagents** (`trellis-loop`): a dispatched subagent reads no
  skill, so this one carries a short paragraph to add to every agent
  definition and to `CLAUDE.md`. `install-skills` prints the same paragraph.

You can install or reinstall the skills on their own at any time with
`trellis admin install-skills user` (or `project`). It is idempotent — existing
skills are skipped and reported; pass `--force` to overwrite.

### Hooks that keep the loop closed (Claude Code)

Skills and a `CLAUDE.md` paragraph ask the agent to retrieve and to grade; a
hook makes the harness do the asking, which is what keeps the loop closed in
long sessions and in subagents that never read a skill. One command installs
the set into a `settings.json`:

```bash
trellis admin install-hooks              # ~/.claude/settings.json
trellis admin install-hooks --scope project
trellis admin install-hooks --dry-run    # print the result, write nothing
trellis admin install-hooks --uninstall  # remove exactly what was added
```

Which hook does what:

| Hook (event) | What it does | When it stays silent |
|---|---|---|
| Pre-work nudge (`UserPromptSubmit`, `SubagentStart`) | Once per session, says to call `get_context` before reading files. | The session has already retrieved from Trellis, or has already been nudged. A first prompt is nudged even before Claude Code has written the transcript file. |
| First-edit soft deny (`PreToolUse` on `Edit`, `Write`, `MultiEdit`, `NotebookEdit`) | Declines the first edit of a session that has not retrieved yet and says why; the retry goes through. On for subagents by default (`--edit-deny subagents`), `all` adds the main session, `off` removes it. | The session has retrieved, or has already been told once. |
| Grading ask (`Stop`, `SubagentStop`) | Once per served pack, asks the agent to call `record_feedback` naming `helpful_item_ids` / `unhelpful_item_ids`, and to save a trace if none was saved. | Fewer tool uses than `--grading-threshold` (default 10), no pack served, or a pack already graded with item ids. |

The hooks read only the session transcript Claude Code hands them: no store,
no network, no Trellis config. Each one fails open: an error, a missing,
oversized or slow transcript, or `TRELLIS_HOOKS_DISABLED=1` makes it do
nothing. They need the `trellis-hook` console script (installed with the
package) on the `PATH` of the shell Claude Code runs hooks through.

A hook recognises a retrieval only when the MCP server's registered name
contains `trellis` (`trellis`, `claude_ai_Trellis` and `trellis-http` all do).
Under any other name, such as `memory`, the edit deny fires even after the
agent retrieved, the nudge fires, and the grade ask never fires, so register
the server with `trellis` in its name.

Subagents can also be given the rule directly. This appends the agent rule to
each `*.md` agent definition in a directory, after the frontmatter, and
`--uninstall` removes it again:

```bash
trellis admin install-agent-rule --agents-dir path/to/agents
```

The hooks raise retrieval rates, so a deployment that runs a holdout should
install them at a window boundary. Options, exit codes and JSON output:
[`install-hooks`](../agent-guide/operations.md#trellis-admin-install-hooks).

### How you know it worked

In your agent, ask it to **call `get_context`** with a one-sentence intent
(e.g. *"call get_context for: improve retry handling in the payments client"*).
A working install returns token-budgeted markdown — a context pack — rather than
a "tool not found" error. If you ran `trellis demo load`, the pack will contain
seeded items; on an empty store it returns an explicit "no relevant context"
note, which still proves the round-trip works.

You can also confirm the binary and stores from a shell:

```bash
trellis-mcp --help          # MCP server is on PATH
trellis admin health        # checks config and store paths (no network connection; reads each SQLite file read-only)
```

### Per-client setup notes

- **Claude Code** — [mcp-claude-code.md](mcp-claude-code.md)
- **Cursor** — [mcp-cursor.md](mcp-cursor.md)
- **Claude Desktop** — [mcp-claude-desktop.md](mcp-claude-desktop.md)

---

## Path 2 — Python agent framework

For LangGraph, CrewAI, or a custom Python loop, integrate through the SDK and
its task hooks rather than MCP. The hooks are deliberately thin wrappers around
the same REST surface.

### Steps

1. **Install and start a server** the SDK can talk to (the SDK is HTTP-only —
   there is no in-process "local mode"):

   ```bash
   pip install trellis-ai
   trellis admin serve            # REST API + UI on http://127.0.0.1:8420
   ```

2. **Wrap your tasks** with the three hooks from `trellis_sdk.hooks`:

   - `ContextInjector` — pulls a context pack before a task runs and injects it
     into the agent's prompt/state.
   - `TraceRecorder` — records a structured trace when the task completes.
   - `ResultFeedback` — grades the outcome so item-level attribution can tune
     future retrieval.

   Reference implementations (these example files land alongside the hooks
   branch): `examples/hooks_generic_workflow.py` for a framework-agnostic loop,
   and `examples/langgraph_agent.py` for a LangGraph node wiring.

3. **Rely on the never-raise degradation contract.** The hooks are designed to
   never throw into your agent's control flow — if Trellis is unreachable or a
   call fails, the hook logs and degrades to a no-op rather than crashing the
   task. Your agent keeps running with or without Trellis; integration is
   additive, never load-bearing for correctness.

### How you know it worked

With the server running, hit it directly to confirm the surface the hooks call:

```bash
curl -s http://127.0.0.1:8420/api/version
```

Then run your hook-wrapped agent once and confirm a trace landed:

```bash
trellis retrieve traces --limit 5 --format json
```

A trace whose `intent` matches the task you just ran means `TraceRecorder` is
writing through. A subsequent run that surfaces that trace in its injected pack
means `ContextInjector` is reading the loop back.

---

## Path 3 — Scripts, CI, or non-Python services

For anything that can make an HTTP call or run a shell command: bash scripts,
CI pipelines, Go/Rust/Node services. Use the REST API and the CLI directly. This
path is fully available on `main` today.

### Steps

1. **Run the API** (or point at an existing shared deployment):

   ```bash
   trellis admin serve --port 8420
   ```

   Base path is `/api/v1/`.

2. **Record a trace** when a job finishes:

   ```bash
   curl -s -X POST http://127.0.0.1:8420/api/v1/traces \
     -H 'Content-Type: application/json' \
     -d '{
       "source": "workflow",
       "intent": "deploy orders-api v2.3",
       "steps": [{"step_type": "note", "name": "deploy",
                  "result": {"ok": true}}],
       "outcome": {"status": "success", "summary": "Canary promoted, no errors."},
       "context": {"domain": "orders-api"}
     }'
   ```

   Or from the CLI, against the local stores without a server:

   ```bash
   trellis ingest trace ./trace.json --format json
   ```

3. **Retrieve a context pack** before a job acts:

   ```bash
   curl -s -X POST http://127.0.0.1:8420/api/v1/packs \
     -H 'Content-Type: application/json' \
     -d '{"intent": "diagnose deploy failure", "domain": "orders-api", "max_items": 20}'
   ```

   `domain` names a project or system. It scopes the pack: an item tagged with
   another domain is dropped (one with no domain is kept), so leave it out to
   search across projects.

### How you know it worked

The `POST /api/v1/traces` call returns JSON with the new trace's id and an
`ok`/success status. Confirm it persisted by reading it back:

```bash
curl -s 'http://127.0.0.1:8420/api/v1/search?q=orders-api&domain=orders-api'
```

A non-empty result set that includes your trace means the write committed and
is retrievable.

### Reference

- [docs/agent-guide/operations.md](../agent-guide/operations.md) — full REST,
  CLI, MCP, and Python mutation API reference (every endpoint and flag).
- [docs/agent-guide/trace-format.md](../agent-guide/trace-format.md) —
  constructing valid trace JSON.

---

## Path 4 — A model with an API key plus Trellis tools

For a model you call yourself (the Messages API, the OpenAI API, a LangGraph
or other framework agent) that has the Trellis tools. There is no skill to
load, so the loop reaches the model as text in its system message.

### Steps

1. **Give the model the Trellis tools**, from an MCP client or from wrappers
   over the SDK or REST API (Path 1, 2 or 3 covers that).

2. **Put the loop in its system message:**

   ```bash
   trellis admin show-prompt                 # print the system prompt
   trellis admin show-prompt --format json   # {"variant": ..., "text": ...}
   ```

   [system-prompt.md](system-prompt.md) holds the text, where to paste it for
   each host, and the two shorter variants for `CLAUDE.md` and for agent
   definitions.

### How you know it worked

Give the model a small task and read its first tool call: it should be
`get_context`. After the task, `trellis retrieve traces --limit 5 --format
json` lists the trace it saved.

---

## What runs on the Trellis side

Two server-side processes back all four paths. Path 1 (MCP) runs the stores
in-process and needs neither, but a shared or production deployment runs both.

### The API + UI server — `trellis admin serve`

```bash
trellis admin serve --port 8420
```

Serves the REST API (`/api/v1/`), the version/health endpoints, and the web UI
(`/ui`). This is the surface the SDK (Path 2) and HTTP clients (Path 3) talk to,
and the way multiple agents share one substrate. By default it binds loopback;
set `TRELLIS_API_HOST=0.0.0.0` (or `--host 0.0.0.0`) for container deployments —
also set `TRELLIS_AUTH_MODE=required` and mint a key with `trellis admin
api-keys create` first, since a non-loopback bind without it is refused
(#189; see [operations.md](../agent-guide/operations.md#trellis-admin-serve)).

### The curation loops — `trellis worker`

These are the background loops that keep the substrate useful as production
moves: demoting noisy items, tuning retrieval weights from feedback
attribution, enriching items with LLM-derived tags, and mining recurring traces
into reusable precedents. They consume the same EventLog-authoritative feedback
signal that the skills and hooks produce. For the concepts — refresh modes,
schedule boundaries, and curator workflows — see
[docs/agent-guide/freshness-and-curation.md](../agent-guide/freshness-and-curation.md).
For how to run them — flags, autonomy tiers, scheduling — see the operating runbook: [running-trellis.md](running-trellis.md) and [scheduled-curation.md](../deployment/scheduled-curation.md).

---

## Next steps

- **Path 1 details:** [mcp-claude-code.md](mcp-claude-code.md) and the
  [skills/](../../skills/) templates.
- **Path 4 details:** [system-prompt.md](system-prompt.md).
- **Decisions before a team / production rollout:**
  [setup-decisions.md](setup-decisions.md) — domains & ontology, ownership,
  API security.
- **The full surface map:** [../agent-guide/surfaces.md](../agent-guide/surfaces.md)
  — which of REST / MCP / SDK to use for each capability.
