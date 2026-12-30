<p align="center">
  <img src="assets/trellis-logo.svg" alt="Trellis" width="420">
</p>

# Trellis

[![Tests](https://github.com/ronsse/trellis-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/ronsse/trellis-ai/actions/workflows/tests.yml)
[![Lint](https://github.com/ronsse/trellis-ai/actions/workflows/lint.yml/badge.svg)](https://github.com/ronsse/trellis-ai/actions/workflows/lint.yml)
[![Type Check](https://github.com/ronsse/trellis-ai/actions/workflows/typecheck.yml/badge.svg)](https://github.com/ronsse/trellis-ai/actions/workflows/typecheck.yml)
[![PyPI](https://img.shields.io/pypi/v/trellis-ai.svg)](https://pypi.org/project/trellis-ai/)
[![Python](https://img.shields.io/pypi/pyversions/trellis-ai.svg)](https://pypi.org/project/trellis-ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/ronsse/trellis-ai/blob/main/LICENSE)

**Memory for AI agents that keeps score.** Trellis gives Claude Code, Cursor and your own agents one shared memory that you host yourself. Before a task, an agent asks for context and gets a short pack of relevant notes, facts and past work. Afterwards it grades that pack, item by item, so you can see which memories help and drop the ones that don't.

It runs on SQLite with one `pip install`. No account or cloud service is needed.

```mermaid
flowchart LR
    Agent(["Agent"]) -->|"1. asks for context"| Pack("Context pack<br/>numbered items, token budget")
    Pack -->|"2. informs"| Work("Work")
    Work -->|"3. saves what happened"| Store[("Your store")]
    Work -->|"4. grades each item"| Store
    Store -->|"next pack"| Pack
```

## Try it

Python 3.11 or newer.

```bash
pip install trellis-ai
export TRELLIS_CONFIG_DIR=/tmp/trellis-demo   # keeps the demo out of your real store
trellis admin init
trellis demo load                             # 66 sample items from a made-up company
trellis retrieve pack --intent "deploy staging for user-api"
```

That last command prints the pack an agent would get. `trellis admin serve` opens the same data in a browser at http://localhost:8420.

When you are done, run `unset TRELLIS_CONFIG_DIR`. Your own store will live in `~/.trellis`.

## Connect Claude Code

```bash
trellis admin quickstart --with-skills user
claude mcp add --scope user trellis -- trellis-mcp
```

Restart Claude Code, then ask it to save something and, in a new session, to look it up. The skills tell Claude when to retrieve, save and grade. If it still forgets, `trellis admin install-hooks` adds reminders to your Claude Code settings (`--uninstall` removes them).

| Agent | Setup |
|---|---|
| Claude Code | [guide](https://github.com/ronsse/trellis-ai/blob/main/docs/getting-started/mcp-claude-code.md) |
| Cursor | [guide](https://github.com/ronsse/trellis-ai/blob/main/docs/getting-started/mcp-cursor.md) |
| Claude Desktop | [guide](https://github.com/ronsse/trellis-ai/blob/main/docs/getting-started/mcp-claude-desktop.md) |
| Your own agent, over MCP, REST or Python | [which one to use](https://github.com/ronsse/trellis-ai/blob/main/docs/getting-started/integrate-your-agent.md) |
| A model with no skills, called by API key | [system prompt](https://github.com/ronsse/trellis-ai/blob/main/docs/getting-started/system-prompt.md) |

## Turn on semantic search

A new install searches by keyword and by links between known things. To also search by meaning, add an embedding model to `~/.trellis/config.yaml`. This example uses a local, OpenAI-compatible server:

```yaml
embeddings:
  provider: openai
  base_url: http://localhost:11434/v1
  model: your-embedding-model
  api_key_env: LOCAL_EMBED_KEY
  local: true
```

Set `TRELLIS_ENABLE_EMBED_ON_INGEST=1` in the environment Trellis runs in, so new items are embedded as they are saved. The [operations guide](https://github.com/ronsse/trellis-ai/blob/main/docs/agent-guide/operations.md) covers hosted providers and existing items.

## What makes it different

- **Grades attach to items.** Every pack has an id, and so does everything in it. An agent can say "this note helped, that one didn't", and you can trace any grade back to exactly what was served.
- **You can see why.** Each pack records what it considered, what it left out and the reason. `trellis analyze` reports on that history and can replay past packs under different settings before you change anything.
- **Agents can't quietly rewrite memory.** Records of past work never change. Other writes pass a policy check and leave an audit event.
- **One memory, many agents.** Local tools and remote clients can share a store, with separate keys and access limits for each.
- **Your infrastructure.** SQLite by default; Postgres, ArcadeDB, Neo4j and S3 when you need them.

## What improves over time, and what doesn't

Trellis is not self-tuning out of the box. Grades are recorded as they arrive, but acting on them is a job you schedule:

```bash
trellis worker curate --dry-run   # show what would change
trellis worker curate             # hide items that keep being graded unhelpful
```

[Scheduled curation](https://github.com/ronsse/trellis-ai/blob/main/docs/deployment/scheduled-curation.md) has cron and systemd recipes. New lessons wait for your review, and changes to ranking weights do too unless you opt in.

**Does it make agents better?** Not proven yet. On the author's own server, some sub-agent tasks were randomly given no first pack, and the number of turns each task took was compared:

| | |
|---|---|
| Tasks with a pack / without | 654 / 169 |
| Difference | about 7% fewer turns with a pack |
| 95% interval | 17% fewer to 6% more |

That interval includes zero, so this is not evidence of an effect. It is one person's setup, and one long session supplied 84% of the tasks. The tools behind the test ship with Trellis, so you can measure your own.

## When not to use it

- You have one chatbot with short conversations. A good prompt is enough.
- You only need similarity search. Use a vector database.
- You want a hosted service. Trellis is software you run.

## Learn more

- [Getting started](https://github.com/ronsse/trellis-ai/blob/main/docs/getting-started/README.md): a five-minute walkthrough
- [Reference](https://github.com/ronsse/trellis-ai/blob/main/docs/reference.md): architecture, MCP tools, REST API, Python SDK, storage
- [Setup decisions](https://github.com/ronsse/trellis-ai/blob/main/docs/getting-started/setup-decisions.md): read before a team or production install
- [Operations guide](https://github.com/ronsse/trellis-ai/blob/main/docs/agent-guide/operations.md): every command and setting
- [Examples](https://github.com/ronsse/trellis-ai/tree/main/examples): LangGraph, Obsidian, OpenClaw and SDK scripts
- [Roadmap](https://github.com/ronsse/trellis-ai/blob/main/docs/ROADMAP.md) and [design decisions](https://github.com/ronsse/trellis-ai/tree/main/docs/design)

## Contributing

```bash
git clone https://github.com/ronsse/trellis-ai.git
cd trellis-ai
uv pip install -e ".[dev]"
pytest tests/unit/
```

See [CONTRIBUTING.md](https://github.com/ronsse/trellis-ai/blob/main/CONTRIBUTING.md). Coding agents should start with [AGENTS.md](https://github.com/ronsse/trellis-ai/blob/main/AGENTS.md).

MIT licensed. See [LICENSE](https://github.com/ronsse/trellis-ai/blob/main/LICENSE).
