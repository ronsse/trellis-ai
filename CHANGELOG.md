# Changelog

All notable changes to Trellis will be documented in this file.

## [Unreleased]

### Changed

- **`TRELLIS_MCP_INSTRUCTIONS` lets an operator send `initialize` instructions that use Trellis only on request.** The server's instructions are the only guidance a hosted or remote client gets, and they told every client to call `get_context` before non-trivial work, `save_experience` after and to grade every pack; a deployment that wanted memory consulted only when the user asks had no way to say so to those clients. `loop` (the default, unset or blank) sends the same text, byte for byte. `on_request` opens with the same product line, says the tools are used when the user asks for memory to be consulted or saved and not as an automatic step of every task or of a dispatched subagent, and keeps the reference a caller needs once asked (`get_context` arguments and pack shape, the `save_experience` step shape, grading by item ids and `propose_correction`, `save_memory`, `find_entity` / `get_graph`), dropping the loop's framing lines; it is no longer than the loop text. The two share their wording through fragments in `trellis_wire.loop_text`, where `mcp_instructions(mode="loop")` renders either. The value is read once when the server is built (`trellis.mcp.instructions`), case-insensitive; an unrecognised value sends `loop` and `trellis-mcp` logs `mcp_instructions_env_unrecognised` (naming the variable, never the value) once logging is on stderr, so nothing reaches the stdio transport's stdout at import. No shipped prompt file, skill, hook, pack footer or grading trailer changes. `docs/design/swarm-handoff.md` §7 now says a subagent prompt carries the Trellis loop only when the operator asked for Trellis on that work. Serving change: none by default; with `TRELLIS_MCP_INSTRUCTIONS=on_request` the server's `initialize` instructions change, and no pack, ranking or tool behaviour does.

- **A memory-extraction pass that raises outside the LLM call writes an `extractor_raised` row (ADR §2.7).** #1453 recorded a raised LLM call (`model_error`); a raise anywhere else before a draft reached the write (inside the extractor, or in the draft policy) still wrote no `extraction.failed` row, so `analyze health` could not see the lost memory. The hook seam in `run_memory_extraction` now writes one, with the exception class and never its message, counted in `lost_extractions` and selected by `reextract-memories --lost` (whose status for it stays `failed_extractor_raised`). A raise that already has its row gets no second one: an `ExtractionFailureError`, or an exception `LLMExtractor` marks for that document once its `model_error` row was appended (`trellis.extract.telemetry.mark_failure_recorded` / `failure_already_recorded`, which walks the cause chain); `emit_extraction_failure` now returns whether it appended. A reused exception instance does not suppress another document's row; an exception that refuses attributes cannot be marked and can get both rows. The step is advisory and wrapped whole. The code-authoring worker's `_FAILURE_KIND_ACTIONS` gains `entities_partially_written` and `extractor_raised`. Serving change: none.

- **The last doc examples that gave `domain` a kind of work now name a project (#1344).** `skills/README.md` advised pre-filling `domain="backend"`; `docs/design/classification-layer.md` passed `domain="platform"` to `PackBuilder.build` twice and queried `domain = "data-platform"` in its Dataview example. All now use `orders-api`. `tests/unit/test_docs_domain_examples_rule.py` reads both pages and gains the spaced `domain = "x"` comparison form (any spacing around `=`), which it did not read before; on the old text it fails 2 tests. The page's `ContentTags.domain` facet vocabulary (`data-pipeline`, `infrastructure`, ...) is the tagging pipeline's area-of-knowledge facet, not the `domain=` scope, and is unchanged; so is the historical fixture line in `implementation-roadmap.md`. Serving change: none.

- **Equal-similarity `near_duplicate` warnings are listed by match id (#1457).** `sync_records` (corpus sync, conversation import, session capture's `CaptureReport.warnings`) listed a record's near-duplicates in the MinHash index's order, which breaks a tie in set order and so follows the hash seed: two processes reported the same run differently. Each record's matches are now ordered by similarity, highest first, then id. The index's own order is unchanged, so which stored capture the reconcile judge is shown, and every verdict, are as before. Serving change: none.

- **A re-put capture's stored supersede claim is no longer declined uncounted (#1457).** #1437 counted a claim on a target stamped at an earlier checkpoint of the same sweep. The stored-verdict path in `adjudicate` still dropped the claim, counting nothing, when the target was archived, deprecated, superseded by another capture, deleted or tombstoned before the sweep began, or stamped by a run killed before this one (whose in-memory `swept_superseded` set is lost). The decision is unchanged and so is every row: the claim is still declined at adjudication and still stays on the capture's row. It is now counted, with its warning: `supersessions_refused` (`supersede_target_not_current` with `target_state`, `"deleted"` for a deleted target, or `supersede_target_already_superseded`), or `supersessions_failed` (`supersede_target_protected`) for a tombstone. A landed capture whose target was deleted since is counted the same way and keeps its claim. A `(successor, target)` pair is counted at most once per sweep, so twin re-puts count one claim at any `checkpoint_every`; a claim left on its row is counted again by each later sweep that re-puts it, so the count is per sweep, not per claim. A dry run counts none. `worker capture-sessions` prints a deleted target on the refused line, not the red failure line, and `trellis analyze health` sums `supersessions_refused` into its capture funnel (`funnel.supersessions_refused`, and a text line when non-zero). Compared with `main` over two seeded probes (240 and 588 arms, single and multi-sweep, cadences 1, 2 and 100, killed-then-rerun), every lifecycle stamp, successor pointer, served set and stored row (metadata and vector metadata, claim keys included) is identical; only the counters and warnings differ. Serving change: none.
- **A corpus re-sync keeps a noise demotion, and `--tag` refuses reserved metadata keys (#1456).** `trellis ingest corpus` (and every `sync_records` caller) rebuilt a parent row's `content_tags` from the note's frontmatter on an edit, and from this run alone on a move, so a `signal_quality: "noise"` the feedback loop had written was dropped and the note served again. The write now keeps a stored `noise` value and its stored `classified_at` / `importance_scored_at` exactly (so `classify backfill` does not read the kept row as stale and lift it), with every other facet taken from this run, and the vector row mirrors it. `counts.demotions_kept` (CLI JSON, `--dry-run` included, and `CORPUS_SYNCED`) counts the parent rows kept. No stored record distinguishes the loop's demotion from a note's own frontmatter `signal_quality: noise`, so that is kept too, and frontmatter `signal_quality: standard` does not override a stored `noise`; a different note written at a reused path without a `--prune` in between inherits the old row's demotion. The way out is the new `trellis curate lift-noise <doc_id> --reason` (operation `content_tags.lift_noise`, admin-only on the generic surfaces, event `CONTENT_TAGS_NOISE_LIFTED`): `noise` -> `standard` with fresh stamps, metadata-only, on the document, its vector row and its noise chunk rows; it refuses a document where neither it nor any of its chunks is `noise`, and a redaction tombstone (`lift_noise_redacted`). A lift that raises part-way still emits the event, naming what it lifted, `unfinished_ids` and the `error` class, and naming the parent again finishes it. A lifted document stays lifted across a re-sync unless its frontmatter declares `noise`, and the nightly effectiveness pass does not re-demote it on the evidence it overrode: the demotion gate ignores an item's unhelpful citations dated at or before its latest `CONTENT_TAGS_NOISE_LIFTED` event (new refusal reason `citations_predate_noise_lift`, per-decision `unhelpful_predate_noise_lift` / `unhelpful_predate_foreign_project`, report `noise_lifts_read` / `noise_lift_scan_truncated`); later citations count as before. A citation is dated by the earlier of its event's `occurred_at` and its payload `timestamp_utc`, so pre-lift feedback that `reconcile-feedback` replays after the lift still predates it. A lift whose event cannot be written is not recorded, so the demotion can return on existing evidence: `lift-noise` says so (warning `noise_lift_not_recorded`, JSON `status: "not_recorded"`, `lift_recorded: false`) and exits `5` in both formats. With no lift event the gate's output is unchanged. `--tag k=v` on `ingest corpus` and `ingest conversations` now refuses the frontmatter-reserved keys, the governed pointer keys (`DOCUMENT_POINTER_REFUSALS`) and `content_tags`, from one roster (`RESERVED_OPERATOR_TAG_KEYS`), exit `2` in both formats, and writes nothing: `--tag lifecycle=current` no longer undoes a `curate archive`. `markdown._RESERVED_KEYS` is now public as `RESERVED_FRONTMATTER_KEYS`. A note declaring both a reserved frontmatter key and its namespaced name (`lifecycle` and `frontmatter_lifecycle`) no longer loses one to the other: the literal one is stored as `frontmatter_frontmatter_<key>` with a `frontmatter_key_collision` warning, and the same holds at any depth, whatever the order of the lines. Serving change: a corpus or conversation document the feedback loop tagged noise stays withheld after its source is edited (when it declares frontmatter `content_tags`) or moved; on `main` it came back. A reserved `--tag` run that used to write is refused.

- **`trellis analyze replay` says when session dedup makes its counterfactual an estimate.** The width arms, `--authority-rank` and `--feedback-prior` gain `session_dedup_note`, set only when a replayed pack withheld items by session dedup and the policy changes the form of at least one serving, either a body the pack served that it serves as a pointer or a pointer the pack served that it serves with a body (a serving it only drops or newly admits does not count): replay cannot rebuild a session's dedup state, so for those sessions the counterfactual's items and tokens can be off in either direction. The text output prints it; every other report key, `notes` included, is unchanged.

- **The demotion citation scope says when it discounted every unhelpful citation, and counts the item reads that failed (#1448).** Under `TRELLIS_DEMOTION_CITATION_SCOPE=own_project`, an item whose unhelpful citations were all discounted is refused as `all_unhelpful_citations_discounted` instead of `no_unhelpful_citation`, which still means nobody cited it unhelpful; `all` never produces the new reason, and what is admitted does not change. The effectiveness report gains `citation_scope_reads_degraded`, the items whose own document row could not be read (each read as an unknown side, as before), and `trellis analyze context-effectiveness` prints it when it is not zero. `GET /settings` now has a test that its effective `noise_demotion_citation_scope` follows the env and the stored value.

- **`trellis analyze judged-outcomes` counts the ignored verdict as its own number (#1441).** It read only `helpful_item_ids` and `unhelpful_item_ids`, so a judged memory a grader read and did not use looked the same as one nobody graded. Each cell (and the `by_op_type` and `totals` rollups) adds `named_ignored`, the rows below cited whose subject a grader named in `ignored_item_ids` in a pack that served it at or after the judgment, split as `graded_uncited_ignored` and `served_ungraded_ignored`; the report adds `feedback_rows_with_ignored_field`, `pack_targeted_ignored_only` and `ignored_stray_citations`, and the text output appends `named ignored N` to a cell that has any. A cited row is never counted ignored (helpful > unhelpful > ignored, as in `analyze value`), and an ignored-only pack stays unattributed. The rungs, rollups, gate readings and verdict are unchanged, and every pre-existing key is identical: pinned by a with/without-ignored test and checked on 48 seeded event logs against `main`, where the judged report (new keys stripped), `analyze trend` and `analyze_effectiveness` (noise candidates and demotion screen) matched on every seed. The ids are read through `pack_value`'s private reader, never `collect_pack_verdicts`. `test_no_actuator_reads_the_ignored_verdict` moves `judged_outcomes.py` from its actuator list to the new-field allowlist (it is a report; `trend.py` stays an actuator and the scan proves it copies none of the fields) and now also scans the private reader's name. Whether an exported training pair should carry ignored as a weak negative is left open; no exporter exists. Serving change: none.
- **An explicit `success` sent beside a contradicting `rating` is the documented rule, and a test pins who reads which (#1436).** `PackFeedback.from_agent_signal` (MCP `record_feedback`, `POST /packs/{pack_id}/feedback`, `TrellisClient.record_feedback`) records a sent `success` as sent, so `rating` 0.2 with `success` true is a success, while `trellis curate feedback` and `POST /feedback` take no `success` and always derive it from the rating. `tests/unit/feedback/test_success_rating_contradiction.py` seeds such rows and shows that noise demotion (`analyze_effectiveness`), the promotion join, the advisory join and the pack-outcome reports all read `success`, so they agree on a contradictory row, while the `intent_families` mean rating reads `rating`. `docs/design/claude-md-rationale.md` no longer says the two families cannot disagree, and `docs/agent-guide/operations.md` states the rule. No code path changes. Serving change: none.

- **`trellis analyze holdout` adds `parent_concentration`, the parent-concentration sensitivity the pre-registration declared (descriptive, non-decisive).** Every full report now carries it, with no flag: on the primary's analysed tasks (so `--itt` moves it as it moves the primary), `top_parent` and `other_parents` give the primary's stratum-weighted served-minus-withheld difference on the tasks of the parent `descriptive.top_parent_share` measures and on every other parent's, and `equal_parent_weight` averages each parent's served-minus-withheld mean difference with every parent weighted equally, over the parents holding both arms, counting the ones left out. Each figure has n per arm and no p-value, interval or verdict; one that cannot be computed is null with a `reason`. No parent session id is reported, and the text prints one section after the per-build table. It reads no new data and draws nothing at random, so every pre-existing key of the report is byte-identical; a refused, sealed or `--operational` read carries no such key. Serving change: none.

- **`trellis worker backfill-project-records` backfills the project record onto session captures written before it existed.** The capture sweep has recorded each new capture's project in `metadata["domain_resolution"]` since #1435, but never revisits an unchanged memory, so older captures stayed `unrecorded`. The command joins each capture without a record to its transcript by stored `session_id` (the transcript's file stem, the sweep's own derivation, sub-agent transcripts included) and writes the record the sweep's own function computes, marked `"backfilled": true`. Dry run by default; `--apply` writes, `--limit N` caps the writes, `--stale-versions` also rewrites a record below the current `RULE_VERSION`, and `--transcripts-root` defaults to the sweep's. A capture whose transcript is gone gets no record (`transcript_missing`), never a guess; two transcripts that disagree on a session, or a temp-directory one beside another, are `ambiguous` and written nothing; a session run in a temp directory, which the sweep never captures, is `ephemeral` and written nothing; and `--stale-versions` keeps a capture-time record rather than replace it with an unverified `cwd_absent` one (`stale_kept`). `--apply` changes exactly one key, `domain_resolution`, on the document row (through `apply_derived_metadata`: id, content, hash and `updated_at` unchanged) and on its vector row (mirrored by that key alone, without a re-embed), so a vector row that had diverged from its document keeps its divergence; parent rows only. There is no compare-and-swap: a write to the same row between the re-read and the write is lost, so run `--apply` in a quiet period and never beside a bulk writer; a redaction landing first is counted `redacted`, not `error`. A second `--apply` writes nothing. Output is counts only (by outcome, `how`, `project_from` and resolved name), and any `error` exits `1` whatever `--format`. `trellis_workers.session_capture.sweep` gains `transcripts_root()` and `capture_source_system()`, which the sweep and the rejoin now call. Serving change: none from merging or from running it; the record is stripped from packs and not scoped on.
- **The demotion gate can discount "unhelpful" citations from another project: `TRELLIS_DEMOTION_CITATION_SCOPE` (settings key `noise_demotion_citation_scope`, default `all`).** Under `all` every unhelpful citation counts, as before. Under `own_project` a citation stops counting as evidence only when both sides name a project and the two differ: the citing pack's `PACK_ASSEMBLED.domain_resolution.resolved` and the item's own `metadata["domain_resolution"].resolved` (#1435). A side that is unrecorded or `none_*`, or a pack that named no domain, counts as before; helpful citations are never scoped. The item side is read from the item's own document row, so a chunk is not resolved to its parent and a trace id reads as unknown; `analyze_effectiveness` gains an optional `document_store` for this, which the CLI, the REST `/effectiveness` routes, `run_effectiveness_feedback` and the curate worker (dry run included) now pass. Each `demotion_screen.decisions[]` row adds `unhelpful_counted`, `unhelpful_foreign_project` and `unhelpful_unknown_side`, and the screen adds `citation_scope` and `scope_comparison` (demoted under each scope, the set difference both ways, and unhelpful citations split into same-project, foreign-project and unknown-side), computed whichever scope is active. `trellis analyze context-effectiveness` prints the comparison. An unrecognised value resolves to `all` with a warning that names the variable or setting, never the value. Nothing un-tags an item already tagged as noise. With the setting unset or `all`, every pre-existing field of the report and every noise-tag write are identical to before. Serving change: none while the setting is unset or `all`; under `own_project` fewer items are noise-tagged, so more are served.

- **The temporary `opentelemetry-api` cap is gone, and ruff and mypy move to 0.17.8 and 2.5.0.** The cap kept `opentelemetry-api` 1.46.0, which made the arguments of `get_logger` after the name keyword-only, away from the positional call in `fastapi` 0.165's ASGI telemetry. Both sides have since fixed it: `opentelemetry-api` 1.46.1 takes those arguments positionally again, and `fastapi` 0.165.2 calls the logger provider's `get_logger` by keyword. Only `fastapi` 0.165.0 or 0.165.1 beside `opentelemetry-api` 1.46.0 still fails, and a fresh install resolves to neither (it picks `fastapi` 0.168.4 and `opentelemetry-api` 1.46.2), so no `fastapi` floor is added. The new tools reported two things, both fixed in code: ruff's `PLW1641` on two test classes that define `__eq__` without `__hash__` (they were already unhashable, which `__hash__ = None` now states), and mypy's `no-any-return` on three returns in `GraphSearch._query_nodes`, where mypy 2.5 narrows the annotated result variable to `Any`; the method now names the `GraphStore` ABC for its calls. Serving change: none.

- **`trellis analyze value`, `memory-yield` and `unanswered-intents` count the ignored verdict as its own number.** Pack feedback can name a served item helpful, unhelpful or ignored (`ignored_item_ids`), and the three reports counted only the first two, so a served item a grader read and did not use was indistinguishable from one nobody mentioned. Each report now carries ignored as a third count beside the other two, in the JSON and the text output, and folds it into neither: `analyze value` reports `ignored_tokens` as the part of `unjudged_tokens` named ignored (also per axis cell, tier and graph-selection bucket), with `ignored_token_fraction` and `useful_token_fraction_judged_with_ignored` beside the unchanged conditional; `memory-yield` adds `ignored_servings`, `graded_ignored`, `tokens_ignored` and `served_ungraded_ignored` to every path, trace and capture row; `unanswered-intents` adds an independent `unanswered_named_ignored` / `unanswered_not_named_ignored` split. Each report resolves an id named more than one way by the rule it already used for helpful against unhelpful (`value`: helpful > unhelpful > ignored, unioned per pack; `memory-yield` and `unanswered-intents`: each claim counts on its own). Every report says how many feedback rows carried `ignored_item_ids` at all, so "none ignored" can be told from "not recorded"; a row without the key reads as zero ignored and is kept. No existing field, ratio or denominator changes, pinned by a differential test against goldens captured before the change. Serving change: none; the demotion gate, noise tagging, promotion, advisories and replay do not read the new counts (`tests/unit/analyze/test_yield_reports_ignored.py`), and `collect_pack_verdicts` is untouched.

- **`TRELLIS_GRAPH_SEED_NAMESPACES` narrows which namespaces the graph seed extractor probes, and each graph item records the seed path that reached it.** Unset (the default) builds the extractor exactly as before. A comma-separated subset of `domain,team,artifact,agent,tool` restricts the probe, and name aliases always apply. `trellis admin settings set` and the settings PUT refuse an unknown name or an empty list. At pack build an unusable value falls back to the default list instead of failing retrieval: it logs one warning per distinct value, never echoing it, and marks every such pack with `axes.graph_seed_namespaces_state` / `PACK_ASSEMBLED.graph_seed_namespaces_state` = `invalid_fallback_default`. A non-default list is stated as `axes.graph_seed_namespaces` and `PACK_ASSEMBLED.graph_seed_namespaces`. Each seeded graph item carries `metadata["graph_seed_namespace"]` (a namespace, or `alias` / `caller` / `seed_ids` / `bare_id` / `unattributed`), forwarded to `injected_items[]`, and `trellis analyze value` adds a `by_graph_seed_namespace` block in which rows from before the record count as `unrecorded`.

- **The memory-extraction and reconcile-judge completion budgets are operator knobs, and a reply cut off at one has its own failure kind (#1419).** `TRELLIS_MEMORY_EXTRACTION_COMPLETION_TOKENS` (default `1000`) sets the `max_tokens` the memory extractor sends on MCP `save_memory` and the ingest hook, and `TRELLIS_RECONCILE_COMPLETION_TOKENS` (default `200`) sets the reconcile judge's on `save_memory`, the session-capture reconcile pass and `reconcile rejudge`. Both live in `write_config.py`, take settings-store overrides, and show in `trellis admin write-config` and `GET /api/version`. A set value that is not an integer from 1 to 1,000,000 is refused as `TRELLIS_CAPTURE_COMPLETION_TOKENS` refuses one, never replaced by the default; a reconcile fallback it causes carries a `setting` key on `reconcile.degraded` naming the variable, and `GET /api/v1/settings` gives the field a value-free `parse_error`. `LLMResponse` gains an optional `stop_reason`, which the Anthropic adapter passes through and the OpenAI adapter fills from `finish_reason` (`length` becomes `max_tokens`); a client that sets none is unaffected. An unparseable reply whose stop reason is `max_tokens` is now `extraction.failed` with `failure_kind: max_tokens_reached`, and a reconcile fallback with `fallback_reason: max_tokens_reached`, where both used to read as a malformed reply. The reply's length is never read as a cut-off. The extraction and reconcile eval arms take an optional `max_tokens` (unset sends production's default and keeps the arm's fingerprint); the pack-judge and precedent stages refuse an arm that sets one, since they do not send it. ADR `adr-extraction-failure-telemetry.md` §2.5 records the kind. Serving change: none; with neither variable set every request is unchanged.

- **Memory extraction's output cap rises from 400 to 1,000 tokens.** One constant, `MEMORY_EXTRACT_MAX_TOKENS` in `trellis.extract.save_memory`, now sets the cap for MCP `save_memory`, the ingest hook (`run_memory_extraction`) and the extraction eval. On an entity-dense memory a Claude model's complete reply ran to about 420 tokens. At 400 it was cut off mid-JSON, and the parse failure wrote no entity at all: the save succeeded and the graph got nothing. Short memories still get short replies; the cap is a ceiling. Serving change: none (extraction is write-side, and unconfirmed mints stay out of packs by default).

- **The `typer` floor is `>=0.27.2`, the first release with `typer.exceptions`.** The CLI's root group imports `TyperException` from that module, so an install that kept an older `typer` under the old `>=0.9` floor failed at import. `uv.lock` moves to typer 0.29.4, and the same refresh brings mypy and ruff up to the versions `pyproject.toml` already pins. Serving change: none.

- **The container image installs the `llm-anthropic` extra beside `llm-openai`.** An `llm:` tier with `provider: anthropic` used to raise `BackendNotInstalledError` inside the container, so only host processes could route a consumer to a Claude model. Serving change: none; no route changes until a deployment's config names one.

### Fixed

- **A SQLite store closes a thread's connection when the thread dies, so a long-running server no longer runs out of file descriptors.** `SQLiteStoreBase` opens one connection per thread and kept every one until `close()`. The MCP server checks each API key on an anyio worker thread, and anyio retires a worker after 10 idle seconds, so sparse requests each left an open connection (two descriptors) behind until the process reached its open-file limit. The registry now holds weak references, and an owner object in the thread's own locals closes the connection as the thread exits. That covers all nine SQLite stores. An uncommitted transaction left by a dead thread is rolled back then too, instead of holding its lock. Live threads keep separate connections, and `close()` still closes them all. `tests/unit/stores/test_sqlite_connection_lifetime.py` pins it. Serving change: none.

- **Session dedup recognises an item it served as a disclosure pointer (#1426).** Session dedup runs before graduated disclosure, and `PACK_ASSEMBLED.injected_item_hashes` hashed each item as served, so a pointer recorded the pointer text's hash; the next build in the session missed it and #258's rule (a hash miss means the content changed) served the item again, as a pointer or a body. A pointer's entry is now the hash of the excerpt it replaced (`DisclosureResult.pointer_content_hashes`), and the reader takes the served form from the same row's `disclosure.pointer_item_ids`. For an unchanged item: seen with a body in the window, suppressed as before; seen only as a pointer, served once more if it gets a body this time, and otherwise withheld as `session_dedup_pointer_repeat`, recorded in `rejected_items` and the pack's withholding statement, with the freed slot not refilled. The walk had charged it, so its `budget_trace` step stays as `included: false` with `withheld: "session_dedup_pointer_repeat"` at the walk's charge, and the rejected row is priced at that charge; `trellis analyze replay` spends the charge without serving the item, so it still reproduces the walk and an identity policy reports a token delta of 0. Its `session_dedup_note` still means an estimate off in either direction: a pointer given a body over-counts, as before, and a body made a pointer can now over-count as well as under-count, because the builder withholds a pointer repeat the replay counts as served; the note's docstring and the operations guide list the cases, and the two in which it stays empty although the count is off. The `**Withheld:**` note gains one sentence when the reason is present, saying to use `get_items` with the id from the earlier pack, or `refresh=True`. Changed content is re-served and `refresh=True` bypasses dedup, both as before. A row written before the fix hashed the pointer text, so it never matches and the item is re-served once, as before; the row that serving writes covers it from then on. `trellis analyze session-repeats` adds `pointer_upgrade`, the part of `exact_repeat` that gave a body to an item the window had shown only as a pointer, and `session_dedup_pointer_repeat` joins `KNOWN_REJECTION_REASONS` and the relevance-cutoff replay pool. No new setting. The only new payload key is `budget_trace[].withheld`, written only on a withheld step. Serving change: yes, for callers that send a `session_id` with disclosure on: unchanged items already served as pointers are no longer served as pointers again. Callers with no `session_id`, and sessions with disclosure off, are served exactly what they were; their only payload difference is a pointer's `injected_item_hashes` value.
- **Memory extraction records an LLM call that raised and a partly written batch, and a policy denial no longer counts as lost (#1438, #1439, #1440).** When the extraction LLM call raises, `LLMExtractor` now writes an `extraction.failed` row of kind `model_error` naming the document, with digests, the input length and the exception class but never its message, before re-raising; before, the memory was stored with nothing extracted and no row said so. A governed batch where some commands land and others do not writes `entities_partially_written` with `commands_succeeded` and `commands_refused`, which `trellis analyze health` reports as `memory_extraction.partial_extractions` beside the losses. A batch a policy gate refused whole writes `policy_violation` instead of `entities_not_written`, is counted as `memory_extraction.policy_denied_extractions` rather than in `lost_extractions`, and is not selected by `trellis admin reextract-memories --lost`; a mixed batch is still a loss. `reextract-memories` reports a raised call as `failed_model_error` and a denied repair as `failed_policy_violation`. Serving change: none; events and health counts only.
- **Agent-guide examples give `domain` a project or system name (#1344).** The trace, pack, SDK, CLI and REST examples in `trace-format.md` (its `TraceContext` field row included), `schemas.md`, `playbooks.md`, `operations.md`, `integrate-your-agent.md`, `docs/getting-started/README.md` and the README used kinds of work (`backend`, `platform`, `infra`); they now use synthetic project names, and the examples that pass `domain` to a read say that an item tagged with another domain is dropped. `tests/unit/test_docs_domain_examples_rule.py` refuses a kind-of-work value in those pages, in JSON, keyword, flag, query-string, node-id, unquoted YAML and prose `e.g.` form, and holds a hand-read floor of example values per page.

- **The operations guide's MCP tool count is the registered count, and both tool tables are pinned (#1326).** The guide said 16 tools; the server registers 20. It now states 12 core, 3 sectioned-context and 5 structured tools, its structured table lists `list_api_keys` and `revoke_api_key`, and the README's table gains `find_entity`, `propose_correction` and the two key tools. `tests/unit/mcp/test_readme_tool_count.py` now fails when the guide's count or split, or either table, differs from the registered tools.

- **A markdown note's frontmatter can no longer set `lifecycle` or `evidence_ref` on its document.** `trellis ingest corpus` stored every frontmatter key as top-level metadata, so a note declaring `lifecycle: {state: archived}` archived itself (withheld from packs) and one declaring `evidence_ref` named an evidence document, past the refusal every caller document door applies to both keys. They are now stored as `frontmatter_lifecycle` and `frontmatter_evidence_ref`, as `domain_resolution` has been since #1448. A row a governed path archived or superseded is no longer reverted by a re-sync of a note that declares `lifecycle`. Rows written before this change keep what they stored: a re-sync merges the stored bag under the new one, so a note that archived itself stays archived until its row's `lifecycle` is cleared (for example with `retention.restore`).
- **A re-put capture's stored supersede claim is refused and counted at every checkpoint cadence when its target was stamped earlier in the same sweep (#1437).** When a session-capture sweep re-puts a capture an earlier run left without its chunks, and the target its stored verdict supersedes was stamped for another capture at an earlier checkpoint of the same sweep, `adjudicate` stripped the claim off the candidate with no count and no warning, and the stored row kept naming a target that names someone else. A single pass carried the same claim to `apply_supersessions`, which refuses it: `supersessions_refused` (also on the `CAPTURE_SWEEP_COMPLETED` event), a `supersede_target_already_superseded` warning, and the claim withdrawn under `stale_recheck`. The stored-verdict path now judges that target as the current row it was when the sweep began (`swept_superseded`, as `_load_existing` does since #1414), so every cadence matches the single pass. Serving change: none in which items are served or withheld; `partition_superseded` reads only a loser's `superseded_by`, which is unchanged. The re-put row's own metadata at `checkpoint_every` below the batch size now reads `reconciliation: stale_recheck` with no `supersedes_doc_id`, as a single pass already left it.

- **A caller can no longer write a document's `domain_resolution` record (#1448).** The key the demotion pass reads under `TRELLIS_DEMOTION_CITATION_SCOPE=own_project` (#1443) joins `lifecycle`, `evidence_ref` and the correction notes in `DOCUMENT_POINTER_REFUSALS` (`src/trellis/mutate/evidence_pointer_keys.py`), so every door that holds that table holds it: MCP `save_memory` and `POST /documents` refuse it whatever the value (`INVALID_PARAMS` with `data.field`, or 422), and MCP `execute_mutation` and `POST /commands/batch` refuse an `evidence.ingest` that sets it unless the stored row already holds the same record, so a read-back bag sent again keeps working. Nothing is written on a refusal and no event is emitted, as for the other keys. Corpus sync namespaces a markdown note's frontmatter `domain_resolution` to `frontmatter_domain_resolution`, as it does the sync layer's own keys. `POST /evidence` (the SDK's only document write) and `save_knowledge` never stored caller metadata on a document and are pinned by tests. The session-capture sweep and `trellis worker backfill-project-records` write past every door. A caller's re-put through `POST /documents` replaces the bag and drops a stored record, exactly as it drops a stored `lifecycle`; a test pins the two together. Trace metadata is not covered: a caller-supplied trace record is still kept as sent. Refusing the key alone left the backfill steerable, since it picks rows by the `capture:` id prefix and joins them by `metadata.session_id`, both caller-writable. So **the `capture:` namespace is reserved too**: `EvidenceIngestHandler`, which every REST and MCP document door ends in, refuses a write under it (`reserved_capture_id`, nothing written, the same words whether or not a row exists) unless it changes the row's `lifecycle` alone, with the stored content and every other metadata key sent back unchanged (type-strict). That keeps `save_memory(supersedes=)`, the reconcile and corrections stamps, `retention.restore`'s re-stamp and the documented undo of a stamp working on captures; `POST /documents`, `POST /evidence`, `trellis ingest evidence` and `save_memory(doc_id=...)` refuse every `capture:` id. The backfill also writes only onto rows carrying the sweep's marks (`source_system` equal to the id's source, a `source_path` naming the row's own `session_id`), on both reads, and counts the rest as a new outcome, `not_a_capture` (a row without `session_id` moves there from `transcript_missing`); those marks were caller-writable before, so they are a floor, not proof. `trellis analyze domains` adds a `domain_resolution_audit` block, the check to run before `own_project` (non-capture rows with a record, captures not sweep-shaped); no stored row is rewritten. The restore-form comparison for `domain_resolution` is type-strict (`v: 2.0` no longer passes for a stored `v: 2`). **Serving change:** none. A caller that sends the key on a document write, or writes under `capture:` other than a lifecycle-only change, now gets a refusal instead of a stored row; writes that touch no `capture:` id and carry no key store the same rows and emit the same events as before.

- **Review follow-ups from #1427, #1431, #1434 and #1435: a short failure window, a symlinked `.git`, a boolean version, an unusable seed list made visible, and five test pins.** A failed domain-vocabulary read is now remembered for `VOCABULARY_FAILURE_TTL_SECONDS` (5 s) instead of the 60 s a successful read is reused for, so one transient failure no longer leaves a minute of immutable traces, captures and packs without a `domain_resolution` record; it is still logged once per window. The capture sweep's worktree rule follows a `.git` that is a symlink to a regular gitdir file, opens it non-blocking and checks the descriptor, so a FIFO behind a link, or one swapped in after the check, still cannot block the sweep; `RULE_VERSION` goes to 2 because such a session used to record the worktree's own name. `trellis analyze domains` buckets a `v: true` record as `unversioned`. `trellis analyze value` adds `graph_seed_namespaces_fallback_packs`, the packs in the window built with the default seed namespaces because `TRELLIS_GRAPH_SEED_NAMESPACES` was unusable, with one text line when it is not zero, and `trellis retrieve pack` prints one line when its pack carries that marker; the `graph_seed_namespaces` setting's description now opens by saying it has no effect while `graph_seeding` is off. New tests pin the analyze domains text cap at ten and eleven buckets, `ignored_per_serving` on a non-thin graph cell, ignored ids from a verdictless feedback row in `unanswered-intents`, the "of which ignored" column, and a re-put capture whose target already names another successor (no refusal counted). `FeedbackRecordHandler`'s docstring no longer claims the two feedback families cannot disagree (#1436). Serving change: none; every change is to a record, a report or a description.

- **A save_memory extraction whose reply cannot be read now writes `extraction.failed`, and `trellis analyze health` counts it (#1424).** `build_save_memory_extractor` takes an `event_log` and hands it to its `LLMExtractor`; MCP `save_memory` (`trellis.mcp.wiring`) and the ingest hook (`build_memory_extractor`) pass their registry's. Before, that extractor had no event log, so an unparseable or invalid reply raised, the hook swallowed it, the save reported success and nothing recorded that the memory got no entities. The event payload gains `document_id` (the stored document, ids only, never memory text), set by `LLMExtractor` from its input and by the judged-op correlation failure. The `memory_extraction` block of `analyze health` adds `failures_by_kind`, `lost_extractions`, `lost_documents` and up to 20 `lost_document_ids`, read from those events with `source_hint="save_memory"` (MCP `save_memory`, the ingest hook, corpus sync and conversation ingest). Any such failure in the window warns unless its kind is one of the two that do not by themselves mean a loss (`model_identity_missing`, `judged_op_correlation_failed`, `NOT_A_LOSS_ALONE_KINDS`), so a kind the reader has not heard of counts as lost, and a row whose kind is missing, not a string or blank counts as lost under `(malformed)`. A loss on one of those two kinds' passes is reported by its own row: when drafts survive `apply_memory_draft_policy` and reach the governed write but no command in the batch succeeds, or the write raises, `run_memory_extraction` (the one function MCP `save_memory`, corpus sync and conversation ingest all call) writes `entities_not_written` with the `document_id`, draft and status counts and the distinct fixed `rejection_reason` codes only (a reason not shaped like a code is counted, not printed). The row means no command reported success, which is usually but not always that nothing is in the graph: the executor reports FAILED when a handler's own event emit raises after its node landed. A partial write, where some command succeeded, emits nothing; a pass with no drafts, or whose every draft the policy dropped, emits nothing; the failure read's coverage is merged into the report's `scan`, so a truncated read says so. The count has no denominator: no event records a successful extraction call on this path. The extraction eval's extractor is left without an event log, so eval runs cannot add rows to the health count. Writing the event stays advisory: `emit_extraction_failure` already wraps its emit, an unreadable `EXTRACTION_FAILURE_SAMPLE_CAP` now logs `extraction_failure_sample_cap_unreadable` and applies the default cap instead of raising out of every failure path, and the helper records the sampler's last event id inside the emit wrap, so an event log whose `emit` answers `None` no longer raises out of an extractor that built entities; a raising event log fails neither the save nor the extractor's typed `ExtractionFailureError`. Serving change: none.

- **Review follow-ups from #1428 and #1430: a warning that echoed a refused completion budget, and docs that contradicted the code.** The `completion_tokens_invalid` warning in `write_config.py` logged the raw value it refused; it now logs the variable and a fixed reason (`not_an_integer`, `not_positive`, `above_maximum`), as the `ConfigError`, the `reconcile.degraded` payload and the settings `parse_error` already did. AGENTS.md no longer claims the two feedback families cannot disagree about a rating: `PackFeedback.from_agent_signal` keeps an explicit `success` beside an explicit `rating`, and fails a derived 0.5 that the governed handler passes. The unanswered-intents docstring drops the same claim, says a feedback row with no verdict still contributes its helpful ids, and its limit statement now says an unanswered governed-only pack that served nothing is counted in `unanswered_empty`; two tests pin those edges. The `RECONCILE_DEGRADED` docstring lists `setting` as optional. Serving change: none.

- **The capture sweep judges the same captures at every `checkpoint_every` when it re-puts one stored before the sweep (#1417).** A checkpointing sweep hid every id it had handed to the write seam from later sessions' reconcile, including a pre-sweep capture whose chunks had never landed and which the sweep merely put again. A single pass still saw that capture, so at `checkpoint_every=1` a later near-duplicate of it went unjudged and was written beside it, where a single pass judged it and could drop it on a NOOP. `_SweepWrites` in `trellis_workers/session_capture/capture.py` now files each written id once, at its first checkpoint, as created (absent from the document store at that point, and hidden as before) or re-put (already stored, and left visible); a read that raises files the id as created. `reconcile_pass.adjudicate` takes the re-put ids as `reput_doc_ids` and reads such a row as unlanded in its exact-duplicate branch, as a single pass would, so a second session with the same capture takes the stored verdict at every cadence. An id is filed only the first time it is handed over, so a twin session that writes a created capture again at a later checkpoint does not make it visible; the unread log line `capture_written_id_unread` carries `error_type`. A twin of a re-put capture whose stored verdict supersedes a target keeps that claim once an earlier checkpoint has stamped the target with this capture as its successor, since applying it again is the same link. The #1414 carve-out for a capture this sweep superseded is unchanged. Property tests run session orders at cadences 1, 2 and 100 and compare written ids and their claims, supersession stamps and judge calls. Serving change: none directly; with `TRELLIS_ENABLE_RECONCILE_ON_WRITE` on and a checkpoint falling mid-pass, the sweep now judges a near-duplicate of a re-put capture instead of writing it unjudged, so later packs can serve one fewer duplicate. A SUPERSEDE verdict can now mark a re-put capture superseded, so packs withhold it beside its successor, and a twin of a re-put capture takes its stored verdict instead of being judged again.

- **A restore batch asks the store about each text once, not about 51 times per item (#1401).** `trellis curate restore`'s duplicate-text warning and the `retention_restore_successor_text_live` rule each walked a text's holders with fresh `get_by_hash` calls for every restored item, so a batch of N copies of one text cost about 51·N calls, each scanning every holder. A per-command `_HashHolders` in `retention_handlers.py` now keeps each answer the walk asked for, keyed by content hash and walk step, and both walks read it; after each restore's write the restored row is re-read and compared with the row as read before the write: unchanged, it replaces itself wherever an earlier answer returned it (indexed by row, so a batch of distinct texts stays linear), so a later item sees it live; a restamp, a changed hash or `created_at` (whether or not a walk had returned the row), or a failed re-read clears the cache. The re-read is advisory and wrapped whole: a store error there logs `restore_holder_cache_refresh_failed` with `error_type` only and the batch goes on. Restoring 1,600 identical copies went from 35.1 s and 81,651 calls to 1.3 s and 52; a `confidential` restore of 200 copies beside 400 `restricted` holders from 34.0 s and 90,251 calls to 1.3 s and 452. Hidden holders still cost run time (about 1.1 s in that case, down from about 32.7 s), so the timing channel is reduced, not removed. The cache never outlives the command. The `holders_seen` field of the `restore_successor_text_walk_unsupported` and `restore_successor_text_exclude_ids_ignored` log lines now counts the other holders the caller may read, where it counted every row walked, the restored item and hidden holders included. Serving change: none.

- **A reconcile SUPERSEDE verdict no longer re-points a capture that is already superseded (#1411, #1402).** With `TRELLIS_ENABLE_RECONCILE_ON_WRITE` on, the session-capture reconcile pass could judge a new capture against one already superseded by another; a SUPERSEDE verdict then overwrote that capture's `superseded_by`, losing the link to its first successor and leaving both successors current, and the sweep reported nothing. The pass now shows the judge only `current` captures, plus any this sweep stale-marked itself in `apply_supersessions` at an earlier checkpoint, so a checkpointing sweep is not shown fewer captures than a single pass would be. (A repair stamp made while judging is seen by later sessions at either cadence alike.) `apply_supersessions` no longer stamps a target that is not `current` when the verdict is applied. If the target already names a different successor, usually because two candidates of one sweep claimed the same stored capture, the first claim holds it. If it was archived or deprecated after the judge saw it, it is no longer un-archived. A redaction tombstone or promoted precedent's row is still declined as protected and counted in `supersessions_failed` (#994). Each refusal counts in a new report key, `supersessions_refused`, kept apart from `supersessions_failed` because it is an ordinary outcome and not a defect. The CLI prints it on its own line, not in red. It warns as `supersede_target_already_superseded` (with `existing_successor_id`) or `supersede_target_not_current` (with `target_state`), and the new capture's claim is withdrawn under `stale_recheck`. Re-applying the same link is neither. Two tests now pin the MinHash seed warning `minhash_index_seed_empty`: a bound one row short of the store, and overlapping pages that repeat an archived row and skip a live one.

- **`correction_evidence_uri` is refused on caller document writes, and three correction-successor rules are pinned by tests (#1404).** The key `trellis curate corrections apply` records a proposal's `evidence_uri` under joins `correction_of` and `correction_proposal_id` in `DOCUMENT_POINTER_REFUSALS` (`src/trellis/mutate/evidence_pointer_keys.py`), so MCP `save_memory` and `POST /documents` refuse it whatever its value, and `POST /commands/batch` and MCP `execute_mutation` refuse an `evidence.ingest` that sets it unless the stored row already holds the same value. The apply path still records it: it builds its `evidence.ingest` command and runs it on the executor directly, past no door. New tests fail if `_successor_metadata` resolves the classify-on-write flag without the registry (dropping a `settings.json` override), if the successor carries the target's `content_tags_shadow` or `lifecycle`, or if a secret-scan refusal writes a `CORRECTION_APPLY_STARTED` event. `tests/unit/core/test_secret_scan_core_path.py` drops its identical-results test, which could not fail while the identity test holds. Serving change: none (no reader trusts the key, and no caller or fixture sent it).

- **The CLI tests restore the crash hooks, and the stdlib-logging test helper is pinned (#1408).** Every in-process CLI invocation and `trellis_api.app.console_main` runs `install_crash_withholding()`, which replaces `sys.excepthook`, `threading.excepthook` and `sys.unraisablehook` for the process, and no CLI test put them back, so with `tests/unit/cli/test_serve_bind_check.py` collected first a mutant that drops the CLI's install call failed 1 of the 4 tests that should catch it. The same leak came from 25 other test files (the MCP server's and the session-capture worker's mains, and `tests/unit/api`, which runs before the CLI tests), so an autouse fixture in the root `tests/conftest.py` now restores all three after every test. `tests/unit/test_stdlib_logging_isolation.py` runs `configure_logging()` inside `preserved_stdlib_logging()` and checks root and every uvicorn logger come back unchanged; the helper's docstring now says it does not restore the `asyncio` logger's filters. Two new cases pin that a caret line and Python 3.13's `...<N lines>...` marker are never counted as printed frame source, and two test files use the shared helper in place of their own copies. Serving change: none (tests only).

- **Reconcile judges only a live, current match: archived captures and superseded candidates are passed over (#1402).** The session-capture reconcile pass (`trellis_workers/session_capture/reconcile_pass.py`) loaded every capture under its id prefix, archived ones included, so a near-duplicate of an archived capture was judged against it and a NOOP verdict dropped the new capture unstored. `_load_existing` now skips a row `trellis.retrieve.lifecycle.is_archived` reports, the predicate #1395 and #1400 use on the write tiers; a deleted capture is not listed at all, and the exact-duplicate check still sees archived rows, since re-putting a text-derived capture id would un-archive it. In `save_memory`'s reconcile tier, `_gather_reconcile_candidate` now passes `current_only=True` to `_live_fuzzy_candidate`, which skips a superseded or deprecated row without evicting it, so the judge sees the best `current` match instead of one Phase C would downgrade to an ADD; the deterministic stage 2 still dedups against superseded rows. **Serving change:** a session capture whose only near-duplicate is archived is now stored instead of dropped on a NOOP verdict (session capture runs its judge only with `TRELLIS_ENABLE_RECONCILE_ON_WRITE` on); with that flag on, a `save_memory` whose top MinHash match is superseded is judged against the best `current` match below it, so it can now be dropped by a NOOP verdict where it used to be stored as an ADD, and with no `current` match it is stored with no judge call. The label refusal before the judge moved with the candidate: a labelled save whose top match is superseded and whose next match is `current` at a lower label is now refused, where it used to be stored; a labelled save whose only near matches are superseded at a lower label is no longer refused, and is stored with no judge call. On the session-capture path a SUPERSEDE verdict can no longer name an archived capture and so un-archive it.

- **The restore duplicate-text warning's leak and propagation guards are pinned by tests (#1406).** Tests now fail if the "could not run" warning echoes the exception's message in `warnings` or in the text or JSON output of `trellis curate restore`, if a `KeyboardInterrupt`, `SystemExit` or `GeneratorExit` raised in the warning's walk is swallowed, if `restore_duplicate_text_check_failed` is logged with `exc_info`, if a stored row's text reaches a restore's result, events or logs on the success path, or if the warning's walk runs before the restored row is written. The #1392 entry's serving line now covers the none-live note and the check-error case, and `operations.md` quotes the named lower-bound wording. Serving change: none.

- **Crash-traceback withholding covers threads, unraisable exceptions, exception groups at the CLI and owned asyncio loops, and its post-render guard stops misfiring (#1398, #1394).** `install_crash_withholding()` now also wraps `sys.unraisablehook`, and the CLI's root group calls it on every invocation (after `Typer.__call__` installs typer's hook, so ours wraps it): a `BaseExceptionGroup` the group does not catch, a crash in a thread and an exception raised in `__del__` print withheld when a `StoreDriverError` is in the chain, with unchanged exit codes (a `KeyboardInterrupt` still exits `130`, a group `1`); the group's `except Exception` is not widened. `trellis.logging.install_asyncio_withholding()` adds `StoreDriverTextFilter` to the `asyncio` logger where the entry point owns its loop (the CLI, `python -m trellis_cli.extract_refresh`, `trellis-session-capture`), so "Task exception was never retrieved" is withheld under any handler; `trellis_api.logging.configure_logging` removes it, because uvicorn owns the API's loop and its `ProcessorFormatter` reads `exc_info`. The `trellis-mcp` and `trellis-api` loops are left unwrapped. A raise while writing the withheld traceback in the CLI group or `extract_refresh._main` now writes only `<class>: <traceback withheld: rendering failed>` and keeps exit `1` (`write_withheld_crash_or_marker`, which the hooks now share). The guard skips a rendered line equal to a frame source line only when that line actually prints: each frame is read from `StackSummary.format_frame_summary`, so a line Python 3.13 elides as `...<N lines>...` no longer exempts a leak. It also skips four constant lines by exact equality (the two chain separators, `Traceback (most recent call last):` and libpq's "Is the server running on that host and accepting TCP/IP connections?"), so a hint line shared with an unwrapped error no longer replaces a good traceback; a line that adds a host or port to one of them is still searched. `StoreDriverTextFilter.filter` is now wrapped whole as well: a raise inside it keeps the record and rewrites it to the one-line marker (`<class>: <traceback withheld: rendering failed>`, no `exc_info`), where before `logging` dropped the record, so asyncio's "Task exception was never retrieved" could vanish. Serving change: none.

- **`trellis curate restore` warns when a restored document's text is already held by a live document, and the correction-successor restore rules follow the caller's clearance (#1392, #1397).** Restoring a document that is not a correction successor beside another live document holding the same `content_hash` still succeeds, but the result's `warnings` now says the text is held by more than one live document: it names the live holders at `restricted` (at most 5 ids, the rest counted), counts them below, and says pack-level `semantic_dedup` withholds all but one copy from each pack. The warning walks at most 50 other holders the caller may read per restored item, the `content_exists` bound, so a batch restoring many copies of one text makes a number of `get_by_hash` calls linear in the readable holders, plus one per holder the caller may not read; past the bound its count is stated as a lower bound, and when none of the holders checked is live it says a live copy past them may exist unchecked. Holders the caller may not read are skipped before that count, so the output reveals nothing about them. The warning is advisory: a store error inside it leaves the restore succeeding, with a warning that the check could not run. The successor rule stays unbounded, so archived or hidden copies before a readable live one never let a successor through. Identical text can legitimately live twice (the same boilerplate at two corpus paths), so this is a warning, not a refusal. `retention_restore_successor_text_live` and the new warning both ignore a holder above the caller's clearance (the readability check the restore already applies to the restored row), as `save_memory` dedup does, so neither the refusal, the count nor the warning reveals that such a document exists. When that rule cannot see past the first holder on a store whose `get_by_hash` takes no `exclude_ids`, it still lets the restore through and now says so in `warnings`, not only in the log. A finishing successor that is a redaction's blank row is treated as gone, so `retention_restore_superseded_successor` advises `save_memory(supersedes=)` rather than restoring a row whose restore is refused. `docs/agent-guide/operations.md` no longer claims batch order never changes a restore's outcome; it states the two cases where it does. **Serving change:** a correction successor whose only other live holder is above the caller's clearance now restores, where it was refused; plain restores beside a live duplicate now carry a warning (also when the walk passes 50 readable holders with none of them live, or when the check itself errors, in which case the restore still succeeds); the replaced-successor advice changes for a redacted finisher.

- **A correction's successor is tagged from its own text, records the proposal's `evidence_uri`, and the secret scan lives in core (#1318).** `trellis curate corrections apply` copied the target's `content_tags` and `classified_*` stamps onto the successor, so a correction that changed what an item is about kept the old text's tags. The successor now keeps the target's `title`, `uri` and `domain` (the top-level key and `content_tags.domain`) and gets its other facets, stamps and `auto_importance` from the classify-on-write call a new `save_memory` gets, under the same `TRELLIS_ENABLE_CLASSIFY_ON_INGEST` flag (off by default, when the successor's tags hold only the domain). A proposal's `evidence_uri` is recorded on the successor as `correction_evidence_uri`. The secret scan moved from `trellis_workers.session_capture.secret_scan` to `trellis.core.secret_scan`, so `trellis.feedback.corrections` no longer imports a worker package; the old path re-exports every name, and the patterns and results are unchanged. Serving change: an applied correction's successor may rank and filter differently from its target.

- **`trellis curate corrections apply` no longer advises archiving a document that blocks it as `content_exists`, and `trellis curate restore` refuses a correction successor a later apply replaced or whose text is already served (#1380).** Archiving the other document holding the corrected text never cleared the refusal: an archived document still holds the text, and restoring it later would serve a second copy. The refusal therefore still holds for an archived holder; its JSON gains `existing_archived`, plus `holders` (every document holding the text, found by repeated `get_by_hash` calls with a growing `exclude_ids`, live ones first, at most 50) and `holders_truncated`. `existing_id` now names a live holder whenever one exists, found even past that bound. A store whose `get_by_hash` takes no `exclude_ids` gets the first holder only, with `holders_truncated` true, and the refusal still exits 2. The message says to reject the proposal; if a live holder should replace the target, supersede it with `save_memory(content=..., supersedes=...)`, which reuses the live holder (exact dedup skips archived holders, #1389), archiving any other live holders first and leaving archived ones archived. Only when no holder is live does it advise restoring exactly one archived holder first. Separately, restore of a correction successor follows three rules, judged per item against the store as the batch's earlier items left it, with no override flag. A successor of an applied correction other than the one apply finished with is always refused (`retention_restore_superseded_successor`). Its advice follows the finishing successor: live, nothing needs restoring; archived, restore that one instead; gone, save the text anew with `save_memory(supersedes=)`. Any successor is refused while another successor of the same proposal is live (`retention_restore_sibling_successor_live`), which also covers an interrupted second apply; a rejected proposal's successor restores once none is live, and is served beside the target. Any successor is refused while another live document holds its text (`retention_restore_successor_text_live`), so a successor archived after its text was saved anew is not served twice; documents no correction wrote are not judged by it. The first two rules read the correction's own `CORRECTION_APPLY_STARTED`, `CORRECTION_APPLIED` and `CORRECTION_REJECTED` events. Every apply refusal that advised restoring an archived successor and then archiving the live ones now says to archive them first. At `restricted` the replaced-successor and sibling refusals name the proposal and the other documents, and the same-text refusal names the other documents only. Below `restricted` the sibling and same-text refusals count the other documents, and the replaced-successor refusal names neither the proposal nor the finishing successor and gives no count. **Serving change:** restore of a correction successor other than the one apply finished with is always refused, restore of any successor is refused while a sibling is live, and restore of any successor is refused while another live document holds its text, each of which succeeds today; the `content_exists` change is advice and JSON keys only.

- **Reconcile-on-write no longer refuses or judges against an archived MinHash match (#1396).** With `TRELLIS_ENABLE_RECONCILE_ON_WRITE` on, `_gather_reconcile_candidate` read only the top MinHash match, so an archived candidate reached the label check, which refused a higher-labelled re-save with "already exists at a lower sensitivity", and the judge, while a live lower-ranked candidate was never judged. It now takes its candidate from the same walk as the deterministic stage 2 (`_live_fuzzy_candidate`, factored out of `_live_fuzzy_match`): best first, archived and missing rows skipped and evicted, the first live one wins. A store error on that read fails the save (`fuzzy dedup query failed`, driver text suppressed), as in stage 2. A superseded match is still live in both tiers. With seeding on, when the walk read every stored row and every one was archived, `minhash_index_seed_empty` no longer fires: an info-level `minhash_index_seed_all_archived` reports it instead. A walk whose bound stopped before any live row, and the #402 shape (the listing reads nothing while `count()` is positive), still warn `minhash_index_seed_empty`, which now carries `archived_rows`. **Serving change:** with `TRELLIS_ENABLE_RECONCILE_ON_WRITE` on, a save whose only MinHash match is archived or deleted is stored instead of refused or judged against a dead row; nothing changes with the flag off.
- **Fuzzy (MinHash) dedup no longer lands on an archived or deleted document (#1391).** `save_memory`'s stage-2 index lives in the server process and is only added to, while `trellis curate archive` runs in another process, so a long-lived server kept answering `Fuzzy duplicate` for a re-save of an archived (or deleted) text and stored nothing that would be served. Each near-match above the threshold is now read back when found, best first: an archived one (`trellis.retrieve.lifecycle.is_archived`, the collect seam's predicate) or a missing one is no match and is evicted from the index, and the next candidate is tried; the first live one answers as the top match did before. A store error on that read fails the save (`fuzzy dedup query failed`) rather than being swallowed, as a store error in stage 1 does. The opt-in seed walk (`TRELLIS_MINHASH_SEED_MAX_DOCS`) skips archived rows. Threshold and shingle configuration are unchanged. **Serving change:** a memory whose only near-duplicate is archived, or deleted, is now stored and served, where it was silently dropped as a fuzzy duplicate.

- **Exact-text dedup no longer lands on an archived document (#1389).** `save_memory`'s exact-hash check, the reconcile-on-write tier's two exact checks, `ensure_evidence_document` (behind `save_knowledge`) and the `supersedes=` entity plan read `DocumentStore.get_by_hash` with no lifecycle filter, so a text held only by an archived row answered `Memory already exists: <archived id>` and stored nothing that would ever be served, and a live holder beside an archived one could lose to it. They now go through `trellis.retrieve.lifecycle.live_document_by_hash`, which steps past archived holders (`is_archived`, the collect seam's predicate) with `get_by_hash`'s `exclude_ids`, passed only when non-empty so an older plugin store keeps working. The walk has no bound: archived holders are usually older than the live one, so a walk that gave up early would store a fresh duplicate on every save. The SQLite and Postgres `get_by_hash` return the oldest holder (`created_at`, then `doc_id`) instead of whichever row the plan yields. **Serving change:** a memory or evidence whose text matches only an archived document is now stored and served; `supersedes=` on an entity whose archived evidence document holds the same text now writes fresh evidence instead of being refused with "an entity cannot supersede itself". Restoring an archived holder beside a live one is refused only for a correction successor; any other restore goes through with a warning (#1392), so save X, archive it, save X again and restore the first leaves two live holders: `get_context` serves the newer one (the other is withheld under `semantic_dedup`) and a later save of X answers with the older. The fuzzy MinHash stage is unchanged (#1391): its index and seed walk keep archived rows, so in a long-lived server a re-save of an archived text still answers `Fuzzy duplicate`.

- **A crash traceback printed outside logging no longer prints the driver text below a `StoreDriverError` (#1387).** #1384 withheld it in log lines; an uncaught crash printed it anyway. In the CLI, typer's pretty exceptions print every exception's message even with `show_locals` off, and `Typer.__call__` re-installs typer's `sys.excepthook` on every call, so the root group now catches an untyped crash whose traceback prints a `StoreDriverError`, writes the same withheld plain traceback the log path renders to stderr, and exits `1` (the code an uncaught exception exits with); any other crash still reaches typer's rendering unchanged, and `typer.Exit`/`Abort`/click errors pass through. The `trellis-mcp` and `trellis-api` console-script functions install `trellis.logging.install_crash_withholding()`, which wraps `sys.excepthook` and `threading.excepthook` the same way and defers to the previous hook for every other crash. A `SyntaxError` (or subclass) below a `StoreDriverError` no longer prints its message, file name or source line, which Python builds from its own fields rather than its message; it prints `SyntaxError: <message withheld: below a StoreDriverError>`, in log lines and crash tracebacks alike. A post-render guard fails closed: if the finished rendering still contains the `str()` of any withheld exception (or a withheld `SyntaxError`'s `msg` or source text), of 8 characters or more, the whole traceback is replaced by `<class>: <placeholder>` and a line saying the guard fired. `python -m trellis_cli.extract_refresh` now calls `configure_stderr_logging()` before running, so it no longer renders structlog's default rich traceback with locals. Serving change: none.

- **A logged `StoreDriverError` no longer prints the driver text it dropped (#1384).** A `StoreDriverError` keeps the driver's exception, whose message can quote a DSN or a host, as its `__cause__`, and any log call with `exc_info` (`PackBuilder`'s `strategy_failed`, the `MutationExecutor` panic branch, fastmcp's failed-tool line, uvicorn's "Exception in ASGI application", or any other broad catch around a store call) rendered that whole chain. When the logged exception, or any exception the traceback prints for it (`__cause__`, `__context__` unless suppressed, and the members of any exception group in that chain), is a `StoreDriverError`, the traceback keeps every frame, class name and separator, and each exception printed below it shows `<message withheld: below a StoreDriverError>` in place of its message and notes. What prints above it is kept by design: an outer exception's message (including a raw driver error raised while handling a `StoreDriverError`) and notes added to the `StoreDriverError` itself. Two forms apply it. The structlog processor `trellis.logging.withhold_store_driver_text` runs before the exception renderer in `configure_stderr_logging` (the CLI, the MCP server and the session-capture worker) and in the API's `configure_logging`, JSON and console, whose stdlib bridge covers library loggers that propagate to root; it also adds the error's `error_class` and `retryable` unless the call set them, and treats a caller's `exception=` key as `format_exc_info` does (kept without `exc_info`, replaced with it). The stdlib filter `trellis.logging.StoreDriverTextFilter` covers handlers structlog does not render through: uvicorn's own handlers, which `uvicorn.run` installs over the bridge, via `uvicorn_log_config()` (uvicorn's default config plus the filter, passed by `trellis-api`/`trellis serve` and by `trellis-mcp`'s http transport, so uvicorn's format and access log are unchanged); fastmcp's two `RichHandler`s; and `logging.lastResort`, which prints library records in the processes whose root logger has no handler. Importing `trellis.mcp.app` installs the filter on the process-global `logging.lastResort` as well as on fastmcp's handlers, so it applies to every library that falls back to `lastResort` in that process. A fastmcp failure line carrying a `StoreDriverError` now prints a plain full traceback rather than Rich's three-frame one. Which exceptions count as printed is decided on a `traceback.TracebackException` built the way the renderers build it, with `compact=True` (`traceback.print_exception`, called by both `format_exc_info` and `logging.Formatter.formatException`): an event or record with no `StoreDriverError` in that tree is untouched. Built with `compact=False`, the tree also holds an unprinted `__context__` subtree that could hide a `StoreDriverError` reached by both paths and let its driver text print, which is why the walk does not build it that way. Serving change: none (log text only).

- **`trellis curate restore` reads a graph node above the caller's clearance as missing, and counts a failed re-stamp below `restricted` instead of naming its target (#1383).** Restoring a graph node never compared the node's `data_classification` with the caller's clearance, so a caller below a node's label could un-archive it, after which it was served again to callers cleared for it. The node is now judged by `visible_node`, the rule `get_graph` applies to its entity (`PrecedentClearance.verdict_of`: the node's own label, a malformed one reading `restricted`, and for a promoted precedent its row and source). A node above the clearance is skipped with the same result and events as an id that names nothing, before its history is read, so a precedent the caller cannot read is no longer refused by id. An unlabelled node reads `internal`, as an unlabelled document does, and a public-only caller restores no node at all, as `get_graph` refuses it outright and no pack serves it one. A promoted precedent's document row whose node is above the clearance is skipped the same way. `restamp_failed` joins `target_missing`, `successor_not_live` and `malformed_record` as a skip counted per successor below `restricted`, because a store fault can raise it before the target's visibility is known. **Serving change:** none (refusal shape and access only).

- **Postgres store reads and writes raise a driver error as a type-only `StoreDriverError`, exit 5 and answer 503 or 409 (part of #1364).** The Postgres document, trace and event-log stores let a psycopg error escape their public methods raw, so the CLI printed a traceback and exited 1, and the driver's message, which can quote a DSN, a host or row values, reached the terminal. Each public read and write now takes its connection through `PostgresStoreBase._mapped_conn`, built on one shared helper (`trellis.stores.driver_errors`), which raises `StoreDriverError`, a `StoreError` subclass whose message is `<Store> <operation> failed: <class>`, chained from the driver's error and never carrying its text. It adds `error_class` and `retryable` (`false` for `ProgrammingError`, `IntegrityError`, `DataError`, `NotSupportedError` and their subclasses, `true` otherwise). The event log's own `_mapped_conn` moved to the base unchanged in message and `store`. Opening a store is wrapped the same way, for every store built on `PostgresStoreBase`: opening the pool, waiting for it and creating the schema raise `<Store> open failed: <class>` (a `PoolTimeout` is retryable), and a pool the store opened before the failure is closed. Each store names itself: the graph, API-key and pgvector stores gain a `STORE_NAME` (`graph`, `api_key`, `vector`), so their message reads `Graph store`, `API key store` or `Vector store open failed: <class>` with that `store` key, where it would have read `Postgres store`; a test pins all six. A pool whose close fails after a failed open keeps the open's error and logs only the close error's type, pinned by a test. The registry builds a store on first use, so a database that is down fails inside whichever command first touches the store, which now exits 5 rather than 1 with a traceback (`curate corrections reject` refuses as `successor_read_failed`, as it did before this change caught the raw error). The CLI exits `EXIT_STORE` (5) for it under both formats, its JSON carries `error_class` and `retryable`, and its text says whether retrying can help; REST answers `store_error` with the same keys, at **503 when `retryable` is true and 409 when it is false**, so an SDK client sees `TrellisServerError` (retry) for a transient outage and `TrellisClientError` (do not retry) for a fault the same request cannot get past; every other `StoreError` keeps 500. A trace append's duplicate is still `Trace <id> already exists`. `trellis curate corrections` no longer looks psycopg up in `sys.modules`: `reject`'s `successor_read_failed` refusal is fed by the `StoreDriverError`, keeps exit 5 and its keys, adds `error_class` and `retryable`, and says to fix the cause when retrying cannot help; `apply`'s read of the successors just before its verdict, which exited 1 with a traceback on a store error, now refuses the same way, naming the `successor_id` it wrote, for a wrapped driver error, a raw `sqlite3` error or any other `TrellisError`; its message says the read was of the proposal's successors before the verdict and that re-running apply resumes with that successor and records the verdict. A test pins that apply's warning skips an archived leftover successor. Behaviour changes beyond the boundary: on Postgres, a retrieval strategy's failure telemetry names `StoreDriverError` where it named the psycopg class; the trace-ingest handler's `except StoreError` (a duplicate append racing another writer) now also catches a driver error from `append` and re-reads the trace before re-raising, so a trace that did land answers as already ingested; a failed command's audit event records `error_type: StoreDriverError`, with the driver's SQLSTATE and constraint under `cause` rather than at the top level; and an event-log driver error on REST answers 503 or 409 where it answered 500; when a store fails while it is being constructed, MCP startup, the session-capture worker and the `trellis-api` script now print one type-only line and exit with their typed code instead of a traceback, `RegistryValidationError` and `/readyz` say `open failed: <Class>` instead of the driver's text, and an error from a store's `_init_schema` loses its driver text. Not covered, as follow-ups: the SQLite stores still raise `sqlite3` errors unmapped (retrieval and the egress verdict classify a raw `sqlite3.OperationalError` from a document read by its text, so wrapping it is a serving change), the reads and writes of the graph, pgvector and API-key stores (their construction is covered), and pgvector's extension setup, which runs before its pool opens. Serving change: none (exit codes and error text only).

- **`trellis curate restore` re-stamps a target re-put with the same body, reads an above-clearance document as missing, and `curate restore`/`curate archive --format json` carry every key on failure (part of #1372).** `target_rewritten` let a later `updated_at` alone skip a re-stamp, so a re-put of the same body through `evidence.ingest` (which moves `updated_at` by default) left the target served next to its restored successor. The recorded `content_sha256` now decides alone when the archive event has one; the clock is used only for an event from before the digest was recorded. The archive digest is now `overwrite_record.content_digest`, the function `DOCUMENT_OVERWRITTEN` uses, so one body has one digest in both audit trails (the stored values are unchanged). Below `restricted` clearance `successor_not_live` and `malformed_record` skips are counted per successor like `target_missing`, not named. `retention.restore` now reads each id at the caller's clearance in its handler and skips a document above it exactly as it skips an id that names nothing, instead of Stage 2 rejecting the whole command as a `policy_violation` that told the caller the document exists; the rest of such a batch now restores. A restore of a document above the caller's clearance therefore no longer emits `MUTATION_REJECTED` with a `sensitivity_floor` refusal; it succeeds with the id under `skipped_ids`, as `classification.set` and `retention.archive` do. A failed `curate restore --format json` always carries `restamped`, `restamp_skipped` and `restamp_notes`, and `curate archive --format json` always carries `outcome`, `unsuperseded_target_ids` and the new `cleared_stamps`, each `null` when no audit event records it. The `RETENTION_ARCHIVED` doc comment now documents every payload key, including `cleared_stamps` and its entries, `documents_scanned`, and that the payload holds digests, never text. **Serving change:** a target whose superseded stamp an archive cleared, and that was then re-put with the same body and a later `updated_at`, is now withheld again when its successor is restored; before, it was skipped as `target_rewritten` and stayed served.

- **`trellis curate corrections apply` names a label-mismatched successor instead of refusing it as `content_exists` forever (#1365).** A successor an earlier, interrupted apply wrote stops being the proposal's own when its label falls below the target's (lowered, or the target relabelled higher afterwards). It still holds the corrected text, so every re-run refused with `content_exists`, archived successors included, and the only way out was to reject. Apply now refuses with `successor_label_mismatch` while such a successor is live and no successor is own, naming each (`mismatched_successor_ids`), its sensitivity (`successor_classifications`) and the target's (`target_classification`), with `target_id`, `successor_id` (null) and `live_successor_ids`, and advises archiving each with `trellis curate archive <id> --reason ...` and re-running apply, or rejecting. Apply does not raise the successor's label, which would be an access-policy write. An archived label-mismatched successor of the proposal no longer counts as a document holding the corrected text, so the re-run after the archive writes a new successor under the target's label and finishes; any other document holding the text still refuses as `content_exists`. To see past those rows, `DocumentStore.get_by_hash` gains a keyword-only `exclude_ids` (SQLite and Postgres), pinned by a contract test. **For plugin authors:** a `trellis.stores.document` backend should accept the new keyword-only `exclude_ids` on `get_by_hash`; apply passes it only when it has an archived label-mismatched successor to exclude, so a store without it keeps working until that path is needed, where it raises `TypeError`. When the target is stamped superseded by the mismatched successor, the refusal comes before the re-run checks, since only archiving it clears the stamp; otherwise a failed check is named first. The hedge on a refused apply with no own successor no longer names `content_exists` and says only "it writes a new successor"; a refused re-run check with a live label-mismatched successor says to archive it before re-running apply rather than after finishing, and the label-mismatch refusal promises a new successor only when no own successor exists beside it, and says to restore an archived own successor first, since otherwise the re-run refuses as `successor_archived`. `trellis curate restore` does not take the proposal's apply lock, so the operations guide says not to restore an archived label-mismatched successor while the re-run apply runs. Exit codes are unchanged and do not depend on `--format`. Serving change: none.

- **`eval-judge` gold matching is an optimal assignment, and incremental placement reads tool input and output (#1375).** The greedy matcher took candidates in order and gave each its best remaining gold row, a tie going to the earlier row, so the result depended on the order of both lists: a candidate tying on two rows could take the one another candidate needed, scoring a thorough arm below a terse one. Matching is now a maximum-weight one-to-one assignment (a pure-Python Hungarian in `trellis_workers.model_eval.assignment`, no new dependency) ranking the most pairs, then the highest total score, then, in an incremental case, the most located rows; candidates and gold rows are put in a canonical content order first, so remaining ties do not depend on input order. The greedy figures stay beside the primary ones for one release as `greedy_matched`, `greedy_precision`, `greedy_recall` (and `greedy_candidates_paired_with_unlocated_excluded`) in every `gold` and `intersection` block. Incremental placement looks for a row that salient text does not place in the full text, tool input and output included, split where each falls between the turns; a row salient text places never moves, and the full read is used only when its turns are exactly the parsed transcript's. New placement counters: `gold_rows_kept_by_full_text`, `gold_rows_prior_only_by_full_text`, `transcripts_full_text_unavailable`. The candidates paired with unlocated rows are written to `excluded-candidates-<arm>-incremental.jsonl`. The test guard that the eval binds `distill.UNAVAILABLE_PROMPT_TOO_LARGE` rather than re-typing it now accepts an annotated binding or a `from ... import`, catches a literal split by `+`, `"".join` or an f-string, and says what it found. How the figures move on re-summarising a run: a full case's `matched` can only rise or stay, so its precision and recall can only rise or stay (the assignment has at least as many pairs, over the same denominators); an incremental case's can move either way. A row the full text places in the new part joins `gold_rows` (recall's denominator) and a candidate pairing with it becomes a hit; a row it places in the prior part leaves the unlocated rows, so a candidate that was paired with it and left precision is now a miss. The matcher alone can also move an incremental figure either way with placement unchanged: total score ranks above located rows, so the assignment can trade a located hit for higher-scoring pairs with unlocated rows (recall below greedy), or free a located row greedy gave away (precision above it). A transcript the full read cannot parse (unreadable, turns that disagree, or a tool input nested past the recursion limit) counts in `transcripts_full_text_unavailable`. Offline on saved outputs against a proxy gold (86 rows on 17 transcripts, from human-kept candidates): optimal and greedy figures were identical on all 21 arm runs; at split 0.5, 44 rows kept, 19 prior-only and 23 unlocated with or without the full text, because none of the 23 rows' evidence occurs anywhere in its transcript file (the proxy's evidence comes from judge candidates, which only see salient text). The full read agreed with the parsed turns on all 17 transcripts. Serving change: none (eval only).

- **`trellis curate restore` puts back the superseded stamps a `curate archive` of the restored document cleared, and an archive scan that fails part-way reports the rows it read (part of #1372).** Restoring an archived successor left the target it had replaced unstamped, so both were served. `retention.restore` now reads the `cleared_stamps` of every `RETENTION_ARCHIVED` event for each restored document since the archival it undoes, and writes each stamp back through the governed `evidence.ingest` write supersession uses (metadata only; content, `updated_at` and the embedding are kept) at the caller's clearance. It is on by default, with no flag. A target is re-stamped only when the restored document reads live and the target exists, is not archived, carries no lifecycle record, and has not been rewritten since the stamp was cleared; otherwise it is skipped with a reason (`target_missing`, `target_archived`, `already_stamped`, `stamped_by_other`, `lifecycle_changed`, `target_rewritten`, `target_protected`, `target_redacted`, `successor_not_live`, `malformed_record`, `restamp_failed`) in the `RETENTION_RESTORED` payload's new `restamp_skipped` and, except `already_stamped`, in the result's warnings, and a skip never fails the restore. Below `restricted` clearance a `target_missing` skip is counted per successor rather than named, since a target above the clearance reads as missing. `target_rewritten` compares the target's `updated_at` with the archive event's time and its body with a `content_sha256` that `RETENTION_ARCHIVED.cleared_stamps` now records, because a generic `evidence.ingest` may rewrite content with `preserve_updated_at=true`. Each re-stamp is in `restamped`; a restored document with no archive event (a pruned one), no archival time, or whose event predates `cleared_stamps` re-stamps nothing and is named in `restamp_notes`. `curate restore --format json` carries the three lists, also on a part-way failure, with exits unchanged. Separately, `RETENTION_ARCHIVED.documents_scanned` counted rows only after the scan returned, so a scan that raised after reading pages reported 0; it now counts each row as it is read. The handler docstring and `docs/agent-guide/operations.md` now say that no supersession writer stamps a chunk row, naming the writers, rather than that supersession refuses a chunked document, and the operations guide documents the re-stamp. **Serving change:** restoring an archived successor withholds again the target it had superseded, wherever the target has not been written since the archive; a successor and its target restored in the same batch both serve.

- **Capture health's judge wording says what the code does (#1368).** The funnel note on malformed judge replies said every one was "judged empty and watermarked", but only a full judgement's (no recorded progress) is, and only when the sweep does not error the session; a re-judgement's (an incremental or reset session) is not watermarked, and the next sweep asks again until the retry limit moves the cursor. The note now splits the count with `sessions_judge_malformed_on_rejudge`, in the order full, re-judge, sweeps that predate the split (summed as `sessions_judge_malformed_unsplit`, for which it says nothing about the watermark), then how many hit the retry limit (`sessions_judge_malformed_gave_up`, now summed by the funnel). Each part is clamped per sweep to that sweep's malformed count, so a corrupt payload cannot print parts above the total. The judge-outage `degraded_reason`, the `_judge_outage` and `judge_outage` descriptions, `session-auto-capture.md` and the #1355 entry no longer say the sweep "sent" its sessions to the judge or that "every call failed": `no_client` and `prompt_too_large` sessions are counted in `sessions_judge_unavailable` but never reached it, so two `no_client` sessions are a total outage. The reason now reads "could not judge N of M session(s)" or "could not judge any of its N session(s)", the single-session rule is stated as "could not judge exactly one session and judged none", and a transient cause warns from two lost sessions only when nothing was judged, which is the condition `_judge_outage` tests. Serving change: none.

- **The secret scan matches escaped-JSON, camelCase, dotted and spaced credential names, and a UUID in `{{...}}` or `({...})` (#1370).** The widened `key_value_secret` shapes now read a quote escaped with up to three backslashes on the name and the value, so `{\"access_token\":\"...\"}` and `\"password\": \"...\"` (and once more escaped) are judged like plain JSON; before, they were missed under every keyword. A third level (a quote after seven backslashes) is still missed. A Capitalised keyword after a lowercase letter or digit is matched (`accessToken`, `AccessToken`, `githubToken`, `jwtSecret`, `myApiKey`); a camelCase `...Token` gets cursor and UUID rules like the snake form's, read from its last hump, so a UUID stays exempt under `nextToken` or `clientToken` and is caught under `accessToken` or `refreshToken`, and `nextPageToken` is a cursor. The camel form exempts less, never more: a lowercase run before the cursor word (`xxxcontinuationToken`) or a hump cut off by the 16-character look back is not a cursor. An uppercase run before the keyword (`myAPIKey`) or another case (`githubtoken`) is still not matched. A UUID access or refresh token is also caught after `.`, a space or `__` (`access.token`, `"access token"`, `access__token`). Any run of `{` and `(` around a UUID is unwrapped, so `{{uuid}}` and `({uuid})` are judged as the bare UUID. The access/refresh prefix keeps no left boundary, by choice: `preaccess_token` keeps a UUID in scope, the safe direction, and the `#:` comment on `_OAUTH_TOKEN_PREFIX_RE` now says so. A value runs to the next space or quote, so an exempt pair could swallow a later pair on the same line (`?pageToken=x&db_password=...`, and the snake `?page_token=x&...` before this change); when a match is not a hit the search now resumes after its name, so the later pair is judged, however many exempt pairs come first. To keep that linear, a value is read up to 256 characters. A longer value is judged on its first 256 by their shape alone: the value exemptions (a reference, no letter, built of words, an identifier, a tag, a path) describe a whole value, so a value cut at 256 is not exempted by them, and a 260-character path or word slug followed by a random tail is still a hit. As a result a word slug, identifier, path, digit run or `$REF` value longer than 256 characters under a credential name, or a value whose code punctuation falls after character 256, is now a hit where it was exempt (a path over 256 characters ending in `.pem`, for one). The `token` name rules still apply to a cut value. Every new pattern stays linear: about 0.8 s at 1M characters and 1.6 s at 2M on the worst case found (a short camelCase `...Token=` name repeated 28 times, then a space, over and over), about 5× `main`. Over `src/`, `docs/`, `tests/` and an installed site-packages tree (about 4 million lines), the change adds 9 hit lines and removes none, the same 9 with or without the 256-character read, all from the camelCase names: 8 credential-shaped example values in one package's bundled API examples and 1 string in another package's source. Serving change: capture drops slightly more candidates, and `propose_correction` and `eval-judge` refuse or drop slightly more, on lines holding these name and value shapes, or such a pair after an exempt one with no space between, and on a value over 256 characters whose first 256 have the credential shape.

- **`eval-judge` incremental cases: a candidate that restates an unlocated gold row no longer counts against precision (#1356).** Placement leaves out a gold row whose evidence is found in neither part of the split, which is every row quoting tool output, since salient text drops tool I/O. A candidate restating such a row was still scored, as a miss, so an incremental case that a full case scored at precision 1.0 scored 0.0, and an arm that said nothing about those facts beat a thorough one. The matcher now pairs candidates with the unlocated rows in the same greedy pass, after the located rows (a tie goes to a located row); a candidate paired with one leaves both denominators and is counted as `candidates_paired_with_unlocated_excluded` in the incremental `gold` block and in `incremental_intersection`. Pairing stays one-to-one, so a second candidate restating the same row is a miss, as in a full case. The `placement` counters in each arm's incremental block now cover only the transcripts that arm completed, so `gold_rows` plus the two excluded counts adds back to their gold rows before exclusion; before, they were global. Evidence is still placed against salient text. Tests pin a transcript whose own text differs from its gold row in case and punctuation, that the eval holds no literal copy of `distill.UNAVAILABLE_PROMPT_TOO_LARGE` (the old `is` check passed on an interned copy), and that an empty transcript's incremental case is `skipped_empty`. Re-summarising an existing run changes only its incremental blocks, in either direction: precision rises where a candidate now paired with an unlocated row was a miss before, and falls (from m/a to (m−1)/(a−1)) where it was a hit on a located row that it scores strictly higher against an unlocated one, which also lowers recall; recall never rises. Full-case figures and the golden files are unchanged. Known limits, filed as follow-ups: with an exact score tie the greedy matcher can pair a candidate with the located row another candidate needed, as the full-case matcher already can, so a terse arm can still edge a thorough one; and a candidate repeating a prior-part fact whose evidence quotes tool output is now neutral on precision rather than a miss, which `repeat_rate` does not catch either. Serving change: none (eval only).

- **The secret scan catches a UUID-valued access or refresh token and a braced UUID credential (#1363).** After #1361 a UUID was exempt under any name ending in `token`, which included `access_token` and `refresh_token`, and some OAuth providers issue UUID-shaped ones. A UUID stays exempt under other `token` names (`client_token`, `next_token`, `csrf_token`, `GITHUB_TOKEN`), but a snake- or kebab-case name ending in `access_token` or `refresh_token` (any case or prefix, quoted or not) keeps it in scope; camelCase (`accessToken`), escaped-JSON (`\"access_token\"`), `access.token` and `access__token` names are still not matched, as before. A `{uuid}` value is now judged as the bare UUID, so `"api_key": "{uuid}"` or `DB_PASSWORD={uuid}` is caught and `"client_token": "{uuid}"` stays exempt; before, the brace put the value outside the credential shape under every quoted or prefixed name. Over `src/`, `docs/` and an installed site-packages tree (about 3.6 million lines) the change adds no hit. The bounded `connection_string` pattern still misses a `%`-encoded DSN password over 256 characters; that gap is now documented at the pattern, and no second check is added. Serving change: capture drops slightly more candidates, and `propose_correction` and `eval-judge` refuse or drop slightly more, on lines holding a UUID-valued access or refresh token or a braced UUID under a credential name; 0 hit lines added or removed over the measured corpora.

- **Capture judge-outage health: a single transient failure no longer warns, and a billing or auth failure partway through a sweep warns in that sweep (#1355).** A newest sweep that could not judge exactly one session and judged none is an outage only when the cause is `billing` or `auth`; a single `timeout`, rate limit or connection failure is retried by the next sweep, and because the unjudged session stays un-watermarked, a cause that persists meets a second session as soon as one more arrives. A sweep that judged some sessions is now an outage when its dominant failure cause is `billing` or `auth`, since neither clears on retry; before, it read `ok` with a note and warned one sweep later. Its `degraded_reason` gives the sessions it could not judge, out of how many, and the sessions answered, counting a never-judged session's malformed reply once: it is already in `sessions_triggered`, so the sweep payload gains `sessions_judge_malformed_on_rejudge` for the malformed replies that are not, and a sweep from before it that had both triggered and malformed sessions reads "at least". A tie for the dominant cause goes to `billing` or `auth`, and a total `billing` or `auth` outage now says, as the partial one does, that the failure does not clear on retry rather than that the sessions are retried on the next sweep. Every other cause, `bad_request` included, is let pass for a single lost session and warns from two when nothing was judged. `trellis analyze health` now escapes the capture section's `degraded_reason` in the no-rate branch and every capture note, both of which can carry a per-reason key from a sweep payload, so `[red]` or `:smile:` prints literally. The judge cost estimate is no longer described as a floor: OpenAI- and litellm-routed `prompt_tokens` include cached tokens billed at a discount, so the estimate can exceed the real cost; and a price of `-0` is rejected as not non-negative, so the estimate is never `-0.0`. Tests now pin the `sessions_judge_malformed` condition, the degraded line printed beside a measured rate, the absence of `exc_info` on `distill_model_error`, `inf` prices and the absence of a warning for an unset price. Serving change: none.

- **The model-eval runner keeps the rows of calls that finished before a crash or an interrupt, and writes rows as calls complete (#1325).** With any arm above `concurrency: 1`, `run_stage` submitted every case before writing a row, and on an exception or Ctrl-C it cancelled queued calls, waited for calls in flight and re-raised without writing the ones that had finished, so calls already paid for left no row and a re-run made them again. Rows are now written between submissions as calls complete (a slow `prepare` delays them; nothing finished is lost on a crash), and on the way out of a failed concurrent run every call that completed, before or during the wait for calls in flight, is written before the error re-raises; a call whose runner raised writes no row, so a re-run retries it, and a write that fails during that cleanup is logged (`model_eval_unwritten_call`) without masking the run's own error. `docs/agent-guide/model-eval-stages.md` no longer says a missing key fails the run before any call: it fails it before any of that arm's calls, and another arm's calls may already have been made, their rows kept. New tests pin both failure paths, the streaming, and that the capture judge's `write_summaries` writes identical files whatever order rows arrive in. Serving change: none (eval only).

- **`trellis curate corrections`: a refused apply names every live successor, and `reject` refuses a failed read instead of raising (#1360).** When earlier interrupted applies of one proposal each left a successor that is not archived, a refused `apply` named only the newest, so archiving `successor_id` as advised left the others served. Every refusal that follows an interrupted apply (a failed re-run check on a resume or on a first apply, and `successor_archived` on either path) now carries `live_successor_ids` (every such successor, oldest first), and the message names each of them once, says how each is served (in the target's place or beside it) and says to archive each one to withdraw the correction, or, to finish it, to archive the others afterwards, since finishing leaves them served beside the superseded target; `successor_id` is the own successor a finishing apply would stamp (on a resume the stamped one, otherwise the newest own one, archived or not), or null for one of two causes (`successor_archived` is then false): no successor is own, when finishing writes a new one unless a successor still holds the corrected text (one whose label was lowered, or a target relabelled above it), which the re-run `apply` then reports as `content_exists`, and the message hedges its "writes a new successor" accordingly; or the target is missing, so ownership cannot be judged, when the message says only to restore the target and re-run `apply`, claims nothing about which successor finishing uses, advises archiving nothing on the finish route (the withdraw route still names every live successor) and the archive rule does not apply yet. A successful `apply` now prints `live_successor_ids` and, when an earlier interrupted apply left another successor served beside the superseded target, a `warning` naming it and saying to archive it (text output too), so the finishing apply names what the missing-target advice defers to it. Otherwise the rule is to archive every id in `live_successor_ids` other than a non-null `successor_id`, so a successor whose text or label was edited since is named among those to archive after finishing, never as the one finishing serves, and the message says to restore a successor only when it is the own one. The first-apply `successor_archived` refusal now carries `target_id` like every other post-interrupt refusal. The resume path had the same newest-only behaviour and is fixed the same way, including a resume refused over an archived stamped successor while another stays live. A store error while `reject` reads those successors (`TrellisError`, `sqlite3.Error`, or `psycopg.Error` when that driver is loaded; anything else still propagates) is now a refusal with `refusal: "successor_read_failed"` in text and `--format json` alike, the proposal still pending. An `sqlite3.Error` or `psycopg.Error` exits 5 (it used to exit 1 with a traceback); a `TrellisError` keeps the exit the CLI boundary already gave it through `exit_code_for` (5 for a store or config error, 2 for a validation error, 3 for a policy violation, 4 for an idempotency error, 1 otherwise), now with the `refusal` key; the message names the error's class, and its text only for `TrellisError` and `sqlite3.Error`, since a driver's text can quote a DSN, once only, and says to re-run `reject` once the store answers for an exit-5 failure, that the read was refused and to fix the cause for exit 2 to 4, and that the error is unexpected and to file a bug naming its class for exit 1; the proposal stays pending as before. A new resume-path test kills the surviving mutant that dropped the "…served beside it" clause. `docs/agent-guide/operations.md` states that `successor_id` rule and its two null causes, the success payload's `live_successor_ids` and `warning`, says to archive every id in `live_successor_ids` other than a non-null `successor_id`, and adds the exit-5 row. Serving change: none; only CLI messages, JSON keys and the exit on a store failure change.

- **The secret scan's `connection_string` pattern runs in linear time, and a UUID-valued credential is caught unless its name ends in `token` (#1357, #1359).** The pattern's unbounded scheme was retried from every start position of a long run of letters, digits, `+`, `.` or `-`, so a 200,000-character line of one letter took about 43 s to scan, and an unbounded password did the same on a line of repeated `x://u:p`. The scheme is now bounded to 32 characters and the password to 256. A longer scheme is still caught when a letter falls within its last 32 characters. `key_value_secret`'s widened shapes exempted a UUID value under every keyword, so `"api_key": "<uuid>"` or `db_password: '<uuid>'` passed. The UUID exemption now applies only under the keyword `token`, so `"client_token": "<uuid>"` stays clean, and so, by design, do `access_token` and `refresh_token` UUIDs. Values just outside the UUID, upper-identifier and lowerCamel exempt shapes are pinned as hits. **Serving change:** the capture sweep drops, and `propose_correction`'s `secret_detected` refusal refuses, a line holding a UUID under a credential name other than `token`. The bounds lose two cases. A DSN password over 256 characters is no longer caught by `connection_string`: a random one is still caught by `high_entropy_string`, but a low-entropy one, such as a `%2F`-encoded password, is caught by nothing. A scheme whose last 32 characters hold no letter (`a` then 32 digits) is also no longer caught.

- **`trellis curate corrections apply`: a resumed apply re-runs the proposal checks, and a re-filed rejected proposal says why (#1318).** An `apply` that wrote and stamped but lost its verdict was finished by recording the verdict without re-checking the target, so a target chunked or rewritten since, or text a newer secret-scan rule matches, was applied anyway. The resume now runs the same checks as a first apply (`correction_refusal(resuming_successor=...)` excuses only the superseded stamp this proposal's own earlier run left) and refuses the same way: exit 2, the check's `refusal` name, proposal still pending. Because the earlier run's successor and stamp stay, that refusal does not say "nothing was written": it carries `target_id`, `successor_id` and `successor_archived`, says whether the successor is served in the target's place, and gives the steps to finish or withdraw the correction; a failing check is reported before an archived successor, so the advice is never to restore a successor the next apply would refuse. An apply that is not a resume but follows an interrupted one (the successor was written but never stamped, or an archive of the target replaced the stamp) and fails a check names that successor the same way instead of saying nothing was written, preferring the newest one not archived, and says whether it is served beside the target or on its own. `reject` still writes only its verdict, and now prints `live_successor_ids` (the non-archived documents an earlier apply of the proposal wrote, every one of them) and, when there are any, a warning that says what is served and that rejecting does not withdraw them. No governed command archives a single document today, so the warning and the docs say to archive them directly in the document store. `reject` reads the successors before it writes the verdict, so a failed read leaves the proposal pending. A target archived since was already refused, because archiving replaces the superseded stamp the resume path looks for; a test now pins it and that the refusal names the live successor. MCP `propose_correction` given the text of a rejected proposal still writes nothing and returns normally, and its reply now says the id comes from the item and the text alone, whatever the `reason`, and to change `corrected_content`; the id scheme is unchanged. New tests pin that `correction.propose`, `correction.apply_start` and `correction.resolve` are unreachable from MCP `execute_mutation` and REST `POST /commands/batch` (all three are non-destructive, so the missing handler is the only guard), that the apply lock is released after an apply that succeeds, refuses or raises and after a reject, and that the successor carries no `importance_scored_at`. `docs/agent-guide/operations.md` gains a `trellis curate corrections` section with each refusal's exit code and JSON shape, `apply_in_progress` (exit 4) and the refused resume included, and how to recover from a refused resume. Serving change: none; a refused resume records no verdict, so the proposal stays pending, and leaves the successor and the superseded stamp the earlier run wrote as they were.

- **`key_value_secret` now matches a prefixed credential name and a quoted one.** The pattern required the keyword as a whole word, and `_` is a word character, so `MY_SERVICE_API_KEY=...`, `GITHUB_TOKEN: ...` or `db_password: ...` never matched, and neither did a quoted name such as `"api_key": "..."` (JSON, a Python dict), since the closing quote sat between the name and the `:`. Such a line was caught only when the entropy heuristic saw it, which it never does after a `:` with a value under 20 characters. Both shapes now match when the keyword ends the name (`api_keys`, `api_key_id`, `TOKEN_TYPE`, `max_tokens`, `monkey` and `turnkey` do not; the keyword matches in any case, so `apiKey`, `authToken`, `clientSecret` and `secretKey` match, but not after a lowerCamel prefix such as `githubToken` or `myApiKey`) and the value looks like a credential: after trailing punctuation and a closing backtick are trimmed, it must be six or more characters drawn from letters, digits and `+ / = _ - $ ! @ # % ^ & ~` (so an attribute access, a call, a subscript, a type annotation, a `${{ ... }}` or `${NAME:-x}` template, a `<placeholder>`, `[REDACTED]` or `****` is not a value: any value holding `.`, `*`, `?`, `(`, `[`, `{`, `<`, `|` or `:` goes unmatched), hold a letter (so a number, date or timestamp is not), not be a `${NAME}`, one-case `$NAME` or `%NAME%` reference, not be built of words (#1328's rule with a four-letter word, so `required` or `test-api-key` is not), not be a variable name, a placeholder, a lowerCamel name, a YAML tag, a UUID or a lowercase path (a one-case `api_key`, `API_KEY`, `gh_tok`, `sk-abc123` or `ghp_xxx`; `nextToken`; `!vault`, `!secret`, `!GetAtt`; `/etc/jwt/k1`; so `{"X-API-Key": api_key}`, `mqtt_password: !secret mqtt_pw`, a `"client_token": "<uuid>"` request id and a botocore paginator's `"input_token": "nextToken"` are not hits), and, for `token`, not sit under a cursor or tokenizer prefix (`next_`, `continuation_`, `eos_`, `pad_`, `per_` and the like). The added pattern has no repeated group before the keyword: an earlier draft's `(?:[A-Za-z0-9]+[_-])*` prefix backtracked quadratically, so a 200,000-character `snake_case_` line took about 90 seconds to scan, reachable through `propose_correction`, which scans its input uncapped; it now takes well under a second (pinned by a timing test). The original shapes keep no exemption (`password: placeholder` is still a hit), and a plain `api_key: value` and a `-` prefix such as `db-password:` already matched. The entropy heuristic is unchanged. Limits, stated: a word-built value in an added shape (`"password": "Winter2024"`), a one-case `word_word9` value, a UUID used as a credential, or one holding any character listed above gets only the entropy check it got before (#1329). Serving change: the capture sweep can now drop a candidate it wrote before (one assigning a credential-shaped value to a prefixed or quoted credential name below the entropy gate), and `propose_correction`'s `secret_detected` refusal and `eval-judge` share the scanner, so they refuse the same new lines.

- **A captured memory's `metadata.source_path` is documented as a label, not a path.** The capture sweep stores `session/<session_id>#<n>` there, which resolves to no file; `session-auto-capture.md` now lists the metadata a captured memory carries and says to find its transcript by `metadata.session_id`, and the `DocumentMetadata` table in `schemas.md` says `source_path` is not always a path. The key is not renamed, because rows already written carry it (#1329). Serving change: none.

- **Capture health degrades when the sweep's judge is down, and says why (#1329).** A sweep whose every judge call failed on an exhausted credit balance logged only the exception class, counted the sessions in `sessions_judge_unavailable` and left `trellis analyze health` at `ok`, because earlier sweeps kept the window's `capture_rate` up. Each failed judge call now gets a closed-set reason from the provider's status code (`billing`, `auth`, `rate_limited`, `overloaded`, `bad_request`, `server_error`, `timeout`, `connection`, `prompt_too_large`, `no_client`, `other`; `classify_judge_error` in `trellis_workers.session_capture.distill`), carried as `DistillResult.failure_reason` beside the unchanged `unavailable_reason`. The `distill_model_error` log line adds `reason` and `status_code`; the provider's message is read only to tell a billing 400 from another and is never logged or stored. The sweep summary and `CAPTURE_SWEEP_COMPLETED` carry `sessions_judge_unavailable_by_reason`. When the most recent non-dry-run sweep in the window sent at least one session to the judge and none came back judged or malformed, the capture section reads `degraded` with `judge_outage: true`, `judge_outage_cause` (the largest by-reason count) and a `degraded_reason` naming the cause, and health turns `warn`; the window's rate is still reported beside it. An older event without the by-reason key reads "cause not recorded". A partial outage stays `ok` and is reported as summed by-reason counts and a note. The sweep also reports `judge_cost_estimate_usd`, `judge_cost_basis` (`configured_prices` or `unpriced`) and `judge_cost_note`, priced only from `TRELLIS_CAPTURE_JUDGE_INPUT_USD_PER_MTOK` and `TRELLIS_CAPTURE_JUDGE_OUTPUT_USD_PER_MTOK`; with either unset or invalid the estimate is `null` and the note names the knob, and reasoning tokens, already inside the output tokens, are not priced twice. The `analyze health` exit code is unchanged and does not depend on `--format`. Serving change: none.

- **`domain` has one definition in the instruction texts agents are served.** It names the project or system the work belongs to (a repository, service, dataset or product name), never a kind of work. The `get_context` docstring gave `"platform"` and `"data"` as examples, `save_experience`'s example trace used `"domain": "bugfix"`, the system prompt asked for `domain=<area, if you know it>` and the shipped retrieve and record skills used `"backend"` and a list of work areas, and agents copy examples. The MCP server instructions, the `system` and `claude-md` prompts (`trellis_wire.loop_text.DOMAIN_MEANING`), the `get_context`, `get_lessons`, legacy context, `save_experience` and `save_knowledge` docstrings and the `retrieve-before-task` and `record-after-task` skills now say so, with project-shaped examples. The `claude-md` section gains a `Trellis domain for this repository: <repo-name>` line for `context.domain`, so a repository declares its domain once. The texts also stop presenting `domain=` on `get_context` as harmless: the server instructions called it "safe to pass", true only of memories with no domain, since one tagged with a different domain is dropped. They now say so and say to omit it to search across projects; the `system` prompt's and `claude-md` section's `get_context` calls no longer pass it, and the `retrieve-before-task` skill leaves it off by default. Reads are scoped as before. The `system` and `claude-md` prompts and the `trellis-loop` skill now name `find_entity` and `propose_correction`. The recorded MCP tool roster (`tool_roster_origin_main.json`) changes only in those argument descriptions. The `link-evidence` skill gets the same fix, and the `trellis-loop` and `link-evidence` skills are bumped. The agent guide, `integrate-your-agent.md` and the README still carry kind-of-work examples (#1344). Serving change: instruction text agents see changes (both holdout arms equally); no retrieval code changes. An agent that follows the `system` prompt now passes `domain=` less often than it did on `main`, so its packs can hold more other-project items.

- **`eval-tags` no longer logs a key typed into `api_key_env`.** With the variable unset, the registry's `llm_api_key_env_unset` debug event names it, so at `TRELLIS_LOG_LEVEL=DEBUG` a key typed into an arm's `api_key_env` reached stderr. The tag stage now refuses an unset variable before the registry runs, through `refuse_unset_api_key_env` in `trellis_workers.model_eval.contract`, shared with the extraction stage; the embeddings stage already checked it and builds its client without the registry. Serving change: none.

- **A model-eval arm-file error no longer echoes text typed as a key or an unknown field name.** `describe_unusable_file` printed pydantic's error position as is, and a position holds a dict key (a `domain_keywords` key) or an unknown field's name exactly as typed, so a key typed there reached stdout, stderr and the JSON error of `eval-judge`, `eval-embeddings` and `eval-tags`. A position segment is now printed only when it is a list index or a word the file's schema declares (a field name or alias, a union tag, a `Literal` value), and as `<key>` otherwise. Serving change: none.

- **A fresh install's API server no longer answers 500 to every request.** `opentelemetry-api` 1.46.0 made the arguments of `get_logger` after the name keyword-only, and the ASGI telemetry in `fastapi` 0.165 passes them positionally, so with both installed each request raised `TypeError`, `/healthz` included. `opentelemetry-api` is now declared with a temporary `<1.46` cap, to be removed once a `fastapi` release calls it by keyword. Serving change: none.

- **The secret scan no longer blocks a memory for naming a file, an identifier or a Trellis id.** The `high_entropy_string` heuristic reads `/`, `_`, `-` and `=` as part of one token, so a long path, a `SETTING_NAME=value` pair or a `pack_id=<ULID>` scored above its 4.0 bits/char threshold and the whole candidate was dropped: 172 of this repository's 1,933 tracked file paths tripped it. A token is now out of scope when every part between those separators is word-shaped (one case, Capitalised or CamelCase letters with optional trailing digits, a number, or a ULID) and at least one part is a real word (`secret_scan._is_built_of_words`); one part that mixes case and digits keeps the whole token in scope, and an unbroken run of more than 16 same-case letters is not a word. After the change 17 of the 1,933 paths still trip it, each on a part that is not word-shaped. On 200,000 random tokens per shape the verdict is unchanged for base64, URL-safe, prefixed-key, base32, lowercase-and-digit and unbroken single-case tokens, and 16 of 177,731 mixed-case letter-only tokens are released. A `NAME=value` token is never exempt when the text before its last `=` contains `pass`, `pwd`, `secret`, `token`, `key`, `cred`, `salt` or `signing` (a substring match, so an ordinary setting such as one ending `_TOKENS` stays blocked when long enough): `key_value_secret` does not match a prefixed name such as `DB_PASSWORD`, so the entropy heuristic is the only check such a line gets. Stated limits: letters of one case shape in separated groups of 16 or fewer now pass even when random, as does a passphrase of joined dictionary or CamelCase words outside a credential-named assignment (the old rule caught 5% of four-word and 25% of six-word passphrases); a ULID is exempt, so a ULID used as a bearer token passes; a bare hex key passes, as before; an opaque mixed-case id that is not a credential is still blocked. The named classes (`key_value_secret`, `bearer_token`, `op_ref`, `pem_private_key`, `connection_string`, `aws_access_key_id`) are untouched. The scanner is shared, so `propose_correction`'s `secret_detected` refusal and `eval-judge` follow the same rule. Serving change: none to what is served today; memories that name files or settings are now stored by the capture sweep instead of dropped, so they can be served later.

- **Four session-capture follow-ups.** The judge's `memory_type` is kept only when it is `semantic` or `procedural` (`distill.MEMORY_TYPES`) and read as `semantic` otherwise, so the stored field can no longer carry model text the secret scan never saw. A session whose retrieval result printed a pack line that did not parse (`pack_ids_unparsed`) is no longer read as a session served no pack: the sweep's egress check withholds it from a non-local judge (`sessions_skipped_egress_withheld`) and, on a local route, stamps its memories `restricted`, as for a pack event with no readable item list; `eval-judge --egress-labels` already did. The `llm_client_built` and `embedder_client_built` info logs no longer carry `masked_key`, the last four characters of the API key. `docs/agent-guide/session-auto-capture.md` now describes the pre-flight window check (`TRELLIS_CAPTURE_JUDGE_CONTEXT_TOKENS`, `distill_prompt_exceeds_window`) in place of a post-hoc `usage.prompt_tokens` check that no longer exists, and names the routed judge rather than "the local model". Serving change: none; memories from a session with an unparsed pack line on a local route are labelled `restricted`, so callers below that label are not served them.

- **`trellis curate corrections apply`: one apply per proposal at a time, and the successor keeps the target's shape (#1318).** Two `apply` runs of one proposal started together could both apply it and write two successors. `apply` now holds an exclusive, non-blocking `flock` on a per-proposal lock file under `<stores dir>/locks/` for its whole run; a second process is refused before it reads anything, as `apply_in_progress`, exit 4 in text and `--format json` alike, with nothing written. The kernel releases the lock when its holder exits, so a crashed apply leaves nothing to expire. It covers processes that share a stores directory, not hosts that share only a remote operational database. Ownership of the successor still comes only from `CORRECTION_APPLY_STARTED`. The successor now carries the target's `title`, `uri`, `domain` and `content_tags` (less `signal_quality` and `importance_scored_at`, which grade the old text), so a corrected memory ranks and filters as the one it replaces; its label is copied as before and nothing else is. It is a content write (`preserve_updated_at=False`). Serving change: none until a reviewer runs `apply`; the successor then filters by the target's domain and tags instead of none.

### Added

- **`trellis analyze replay --affinity-boost` prices ranking a caller's own-session and own-project session captures higher (report-only).** Over the flat, attributed, non-holdout packs and with the reproduction checks of `--feedback-prior`, it multiplies the recorded score of every recorded candidate (served, or cut by the token walk or `max_items`) that is a session capture from the pack's own session by `--session-boost` (default `1.5`, the feedback prior's ceiling) and from its own project by `--project-boost` (default `1.15`, one plus the authority boost's default weight), both when both hold, and re-runs the item cut, the token walk and graduated disclosure. The pack's session is its caller-supplied `session_id`, its project the one its `domain_resolution` record names, else its `project` stamp; a capture's session is `metadata.session_id` on a sweep-shaped row and its project its own `domain_resolution`, both read from the document store as it is now. Unknown on either side never matches. The report gives coverage on both sides, baseline and counterfactual items, bodies, pointers and helpful / unhelpful / unjudged items and tokens, own-session and own-project captures moved from cut to served and back, `newly_served` (counted unjudged, not a gain) and `session_dedup_note`. It combines with no other arm (exit `2`). No serving flag exists for it. Serving change: none.

- **`trellis admin reextract-memories` repairs memories whose entity extraction was lost.** A memory whose extraction failed is stored with no entity, and saving it again cannot repair it because the exact-hash dedup answers "already exists". The command selects `--doc-id` (repeatable) and/or `--lost`, which reads what `analyze health` reports as lost through the same function (`lost_memory_documents`, uncapped, honouring `--days`), with `--limit`. It is a dry run unless `--apply`: the dry run builds no extractor, calls no LLM and writes nothing, and reports the spend basis as a document count and total characters. Each applied document goes through `run_memory_extraction` with the stored content, the conversation participant names for a conversation, and `requested_by="cli:admin-reextract-memories"`, so the draft policy, the governed executor batch and `extraction.failed` are the save path's own; the document row is never rewritten. Only memories are eligible (a `memory.stored` event names the id); a chunk, a capture, an archived, superseded or labelled document is refused with a reason code. Every memory-extraction pass whose governed batch had a command succeed, on each save path and here, now writes one new `extraction.succeeded` event naming the document (counts and labels only), so there is one more event per successful memory extraction. `analyze health` stops counting a document as lost only once such a row is strictly newer than its newest loss row; a later `entity.created` linked to the document clears nothing, because `save_knowledge` evidence, a caller `entity.create`, another memory's reply or a carried-forward upsert can each write one. A document that is lost is eligible whatever links to it; one whose own extraction succeeded is `skipped_not_lost`, which is what makes a second run a no-op; one with neither record is `skipped_has_entities` when an entity already links to it (an anchor node at its id, an edge on it, or a node whose `document_ids` names it). `--force` overrides both skips. Per-document statuses are `would_reextract`, `reextracted`, `skipped_not_lost`, `skipped_has_entities`, `refused_<reason>` and `failed_<kind>`; any failure exits `5` in both formats and the run continues past it, and `totals.sent_documents` counts only documents handed to the extractor. Concurrent `--apply` runs are not locked. The `memory_extraction` block adds `lost_by_kind`, `repaired_documents` and `repair_scan`; the warning's kind list now reads `lost_by_kind`. `CONVERSATION_PARTICIPANT_NAMES` names the tuple conversation ingest already passed. Serving change: none from merging; running `--apply` writes graph entities and edges for the selected memories, which the graph axis can then serve.

- **Session captures record the project they came from, and packs record how their domain resolves, without changing either.** The session-capture sweep adds `metadata["domain_resolution"]` to each memory it writes: the project the session ran in (the last component of the launch directory, read from the transcript's `cwd` and accepted only when it encodes to the transcript's project directory; a worktree reads as its repository) resolved through the trace-side resolver and its cached vocabulary, plus `project_from` and a rule version `v`. A session started in a home directory (any directory whose parent is named `home` or `Users`), a mount root or a generic container directory, or whose `cwd` is missing or does not match, records `raw` and `resolved` as `null` with the reason as `how`. `PACK_ASSEMBLED` gains `domain_resolution` beside `domain` on flat and sectioned packs (`null` when no domain was sent). `trellis analyze domains` reports captures by `how`, by `resolved` and by rule version, and packs by `how`, with `unrecorded` and `no_domain` buckets (text mode shows ten buckets per line, JSON all). The pack record is visible to admin-scope callers of `GET /api/v1/events` and `GET /api/v1/packs/{pack_id}`, not in the `POST /api/v1/packs` response. `domain_resolution` joins the serving boundary's deny-list, every step is wrapped so it cannot fail a capture write or a pack, and the judge's prompt is unchanged. See `docs/agent-guide/schemas.md`. Serving change: none. A capture's `domain` and `content_tags` are unchanged, no reader consults either record, and the key is stripped before any pack item. No shipped writer put the key on a document before this change; a caller-written document that already carried a `domain_resolution` metadata key was served with it and now has it stripped.

- **`trellis analyze unanswered-intents` splits the unanswered packs into helpful cited, none helpful and empty.** Graders rate the share of a pack that was useful, so a pack that served one helpful item among filler and a pack that served nothing useful both counted as unanswered, and the headline rate could not tell a precision problem from a retrieval miss. Each group and `totals` now carry `unanswered_helpful_cited` (a served item is named helpful; an upper bound on partly answered packs, not a count of them, with `unanswered_helpful_cited_single` for those naming exactly one), `unanswered_none_helpful` (items served, none named helpful) and `unanswered_empty`, which sum to `unanswered`; `answered`, `unanswered` and `ungraded` keep their values. Helpful ids are the union over every feedback row naming the pack, as unhelpful ids already were, so a later governed grade, which carries no item ids, does not erase an earlier row's; an id the pack did not serve never counts. Two new `limits` counters flag grading anomalies: `answered_without_helpful` and `decided_success_contradicts_rating` (a deciding row whose explicit `success` disagrees with its `rating`, which `PackFeedback.from_agent_signal` keeps as sent). The text output prints both. Serving change: none (report only).

- **`trellis curate archive <doc_id> --reason ...` archives one document through the governed pipeline, and withdraws it as a successor (#1358).** No governed command archived a single document, so a correction successor left live by an interrupted apply could only be withdrawn by a direct store write, and the superseded stamp naming it then kept refusing a new correction of the target as `target_superseded`. The new `retention.archive` operation (handler `RetentionArchiveHandler`, built by `build_curate_executor`) writes the same `Lifecycle(state="archived")` record as `retention.prune`, through one shared helper, so `curate restore` un-archives it. In the same command it removes the lifecycle record of every visible document stamped superseded by exactly that id (removed, not set to `current`, which prune reads as "keep"), so that document is served again and can be corrected; a stamp naming another successor is untouched. An already-archived document is not rewritten (`outcome: already_archived`) but still has any stamp naming it cleared; a missing document, or one above the caller's clearance, is refused at exit 2, a policy deny at exit 3, with the same exit in text and `--format json`. Every accepted command emits `RETENTION_ARCHIVED` with `unsuperseded_target_ids` and `cleared_stamps` (each removed lifecycle record), and a command that fails part-way still emits it, with `outcome: not_written` unless the archive write succeeded and an `error` class name. `curate restore` un-archives the document but does not put back the superseded stamps archive cleared; those are recorded in the event's `cleared_stamps`. The operation is destructive, so the generic `POST /commands/batch` and MCP `execute_mutation` surfaces accept it only from an `admin` caller; like prune and restore it has no dedicated REST or MCP route. `curate corrections reject`'s warning and every refused-apply message now name `trellis curate archive <id> --reason ...` instead of a direct store edit, and `docs/agent-guide/operations.md` gains a `trellis curate archive` section. Serving change: none by default; archiving a named document withholds it as any archival does, and clearing a stamp re-serves the document it named, which stays served after a `curate restore` of the successor (restore does not re-stamp it).

- **`eval-judge` can judge a transcript as the sweep judges a session that grew.** `--case-kinds full,incremental` adds an incremental case per transcript: it is split at `floor(turns × --split-fraction)` (default 0.5, clamped to leave a turn on each side, so always on a turn boundary), and the later turns are judged with the earlier ones as the read-only `<already_captured>` block, built by production's `plan_judge`, `slice_digest` and `build_distill_messages`. Call rows record `split_turn`, `turns_total` and `prior_context_chars`. Each candidate gets a model-free repeat check against the prior block: an evidence quote found only there is a repeat, one found in the new turns is not, and otherwise the share of the title and memory's words found only in the prior block decides at `REPEAT_PRIOR_ONLY_SHARE` (0.5). The summary keeps full cases at its top level, as before, and puts incremental ones in a separate `incremental` block with `repeat_rate` and gold placed by evidence, compared case-folded as the gold matcher compares it: a row quoting the new turns is kept, one quoting only the whole prior part is left out (`gold_rows_prior_only_excluded`), one quoting neither part is left out and counted (`gold_rows_unlocated_excluded`), and one with no or short evidence is kept and counted (`gold_rows_unplaceable_kept`); plus an `incremental_intersection` (#1324). The prompt is the sweep's byte for byte only at the default `salient_chars` and `prompt_variant`, and the split is a fraction of turns, not where a real first judgement stopped. Every summary block also counts prompts over the arm's declared `context_tokens` as `skipped_exceeds_context`; they were already never sent and already outside both gold denominators, and the outcome keeps its name, `unavailable: prompt_too_large`, now a constant `distill.UNAVAILABLE_PROMPT_TOO_LARGE` the eval imports. The model-eval guide says when to choose `per_arm` over `per_call`: a localhost stub put a fresh client at ~2-3 ms a call, so speed never calls for it (#1329). The eval-judge golden files gain the new columns, additively. Serving change: none.

- **An API key may carry a default `domain` for the traces it writes.** A trace written with the key over MCP `save_experience`, MCP `execute_mutation` `trace.ingest`, REST `POST /traces` or a `trace.ingest` command in REST `POST /commands/batch` whose `context.domain` is missing or blank is stored with the key's domain and `metadata["domain_source"] = "api_key_default"` (a different `domain_source` the caller sent is kept as `domain_source_unverified`, or the first free `domain_source_unverified_N` when the caller sent that key too); a domain the caller set always wins, and the CLI, stdio MCP and auth mode `off` hold no key, so they fill nothing. Set it with `trellis admin api-keys create --default-domain X`, change or remove it with `trellis admin api-keys set-defaults KEY_ID --domain X` / `--clear` or `PUT /api/v1/api-keys/{key_id}/defaults`, and `POST /api-keys` takes `defaults: {"domain"}`. Every change is the new governed operation `api_key.update` through `build_api_keys_executor` and emits `api_key.updated`; listings show the default. Values are 1 to 120 characters after stripping with no control or separator character (CLI exit 2, REST 400); the CLI exit code does not depend on `--format`. This is the `defaults` block of parked draft #1192 reduced to `domain` (decision-ledger D-6); its other fields, rotation, expiry and the MCP read tier are not included. The API-key table gains a nullable `defaults` column on the next open of the key store (SQLite `ALTER TABLE`, Postgres `ADD COLUMN IF NOT EXISTS`), so a pull is a migration; existing keys read as having no default, and a stored block this build cannot read, or whose value the write path would refuse, loads as no default with a warning rather than failing the key. The fill runs before the `domain_resolution` record, so that record (and `save_experience`'s "is new here" note) describes the filled domain; the fill is advisory and wrapped whole, so it never fails a write. See `docs/agent-guide/operations.md`, "Per-key default domain". Serving change: No retrieval code changes. Setting a default on a key makes that key's later traces domain-tagged (the embedded trace document carries the domain, and precedent distillation keys on it), so reads scoped to a different domain stop returning them. With no default set, serving is unchanged. Do not set a default on a production key before the holdout readout (2026-12-23), for the same reason as D-5.

- **`trellis-session-capture eval-precedent`, a precedent-distillation stage on the model-eval harness.** It evaluates `distill_trace_local`, the one precedent call production makes to a model per trace (the `precedent_distill` consumer behind `trellis worker distill-precedents-local`); the miner's group call is manual-only and returns legacy objects, so it is not the subject. Given a sample JSONL of traces (`{id, trace, expected}`, `expected` being `{verdict: lesson|no_lesson, lessons?: [{kind: do|avoid, terms}]}`, with optional `sensitivity` and `metadata`) and an `eval-extraction` arm file, each arm runs production's distiller (prompt, strict parser, restated-intent drop and confidence cap unchanged) through a `LocalModelRunner` built from the arm with no store and no event log, and is scored on what the call is for, whether a run teaches a reusable lesson: verdict accuracy as production records it (a lesson only when a record survives the drops) with a bootstrap 95% interval, the 2x2 confusion matrix, `false_lesson` (a noise candidate) and `missed_lesson` counts and rates, the model's own verdict accuracy, and, where a row lists lessons, one-to-one lesson matching by kind and terms, a maximum matching independent of order (precision and recall); unparsed replies, errors and timeouts are counted, not scored, and `accuracy_as_served` reads them as `no_lesson`. A trace production would not send (`deterministic_covered`, `no_content`) is `skipped` with no call. Egress as in `eval-extraction`, with an unlabelled trace judged `restricted`. An arm not declared `local: true` is refused before any row runs (exit 1, naming the arm), as the production worker stops when `precedent_distill` refuses a non-local route; production's per-call refusal is still caught as a second line. Production sets no timeout on this call; `--timeout` (default 60s) bounds each eval call. Resume and arm-file refusals as in `eval-extraction`. `test_llm_egress_rule.py` rosters the entry (`_EVAL_PRECEDENT`) under `_ask_local` and the extraction stage's client wrapper. Serving change: none — offline eval only.

- **`trellis-session-capture eval-pack-judge`, a pack-judge stage on the model-eval harness.** Given a sample JSONL of judged items (`{id, intent, item_text, expected}`, `expected` one of `helpful`/`unhelpful`/`unsure` in any case, with optional `sensitivity` and `metadata`) and an `eval-extraction` arm file, each arm asks production's shadow pack judge its one question (`_ask_judge` in `trellis.learning.pack_judge`, called as `judge_window` calls it, with the prompt, elision limits, temperature, answer cap and `parse_label` imported unchanged) on a client the registry builds for the `pack_judge` consumer, and is scored on agreement with the expected label: agreement with a bootstrap 95% interval, the 3x3 confusion table, precision and recall per label, production's `cohens_kappa` over the helpful/unhelpful cells, parse failures (counted, not scored) and `agreement_as_served` counting an unparsed reply as a miss; a `common` block repeats the label figures over the rows every arm scored. `prompt_fingerprint()` and `PROMPT_VERSION` are recorded on every call row and in the report, so a resume under a changed prompt is refused. Egress as in `eval-reconcile`: an unlabelled row is judged `restricted` and reaches only a `local: true` arm. `test_llm_egress_rule.py` rosters the entry (`_EVAL_PACK_JUDGE`) under `_ask_judge` and the extraction wrapper. Nothing in `trellis.learning.pack_judge` changed. Serving change: none — offline eval only.

- **A trace records how its domain resolves, without changing it.** MCP `save_experience` and `execute_mutation(operation="trace.ingest")`, REST `POST /traces` and CLI `trellis ingest trace` add `metadata["domain_resolution"] = {raw, resolved, how}` to a trace that has a `context.domain`, with `how` one of `empty`, `exact`, `normalised`, `alias` or `new`. The resolver (`trellis.classify.domain_resolution.resolve_domain`) is deterministic: it matches a known name exactly, by normalised spelling, or through an approved `classify.domain_aliases` / `domain_alias` overlay entry (an exact alias key wins over a normalised match), and a similar name, prefix and suffix included, is only suggested. Known names are alias targets, the keyword classifier's domains and the stored distinct trace domains (`count_by_domain`), less stored spellings of alias keys (an alias target always stays), cached per registry for 60 seconds. A caller-supplied key is never overwritten, and a resolver failure skips the record and never fails the write. `save_experience` appends one ` | ` note to its reply line when a domain is new and has close existing names, so the trace id stays the first token after `Trace saved:`. A `trace.ingest` command in the generic REST `POST /commands/batch` route records it too (with the per-key default domain change); the `trellis demo` seeder does not yet. See `docs/agent-guide/schemas.md`. Serving change: none. `context.domain` is stored as sent and no reader looks at the record.

- **`trellis-session-capture eval-reconcile`, a reconcile-verdict stage on the model-eval harness.** Given a sample JSONL of memory pairs (`{id, new, candidate, expected}`, `expected` one of `ADD`/`UPDATE`/`SUPERSEDE`/`NOOP` in any case, with optional `similarity`, `sensitivity` and `metadata`) and an `eval-extraction` arm file, each arm runs production's `judge_reconcile` (prompt and parser unchanged) as `save_memory` calls it, on a client the registry builds for the `reconcile` consumer, and is scored on the verdict: accuracy with a bootstrap 95% interval, the 4x4 confusion matrix, precision and recall per verdict, wrong-SUPERSEDE and wrong-NOOP counts and rates, mean confidence of correct and incorrect verdicts, judge fallbacks by reason (counted, not scored) and `accuracy_as_served` reading a fallback as ADD; a `common` block repeats the verdict figures over the rows every arm scored. Egress, resume and arm-file refusals as in `eval-extraction`. The extraction stage's client wrapper now accepts `timeout=None`, and its route and client helpers gain consumer-taking forms (`route_is_local`, `build_client_for`). `test_llm_egress_rule.py` rosters the entry (`_EVAL_RECONCILE`). Serving change: none.

- **`trellis-session-capture eval-extraction`, an extraction stage on the model-eval harness.** Given a sample JSONL (`{id, text, expected}`, with optional `sensitivity`, `participant_names` and `metadata`; `expected` lists `entities` as `{name, entity_type?, aliases?}` and optionally `edges` as `{source, target, edge_kind?}`) and an arm file, each `llm` arm runs production's memory extractor (`build_save_memory_extractor`, the path MCP `save_memory` and corpus sync run, with `MEMORY_EXTRACTION_V1` and its parser unchanged) on a client the registry's own provider code builds for the arm, called as `run_memory_extraction` calls it, and is scored against `expected`: entity precision, recall and F1 by normalised name (`normalize_entity_name`; an alias counts as a match; one-to-one, so a duplicate draft is an extra), type accuracy on matched entities, edge precision, recall and kind accuracy on directed `(source, target)` pairs whose endpoints both resolve to expected entities, and counts of unsupported entities and edges, each mean with a seeded bootstrap 95% interval and an empty denominator reported as `null`, beside parse failures, salvaged replies, `failure_kinds`, calls, tokens, latency and estimated cost; a `common` block per arm repeats the figures over the rows every arm scored. Two views are reported: `raw`, the extractor's result before the memory draft policy and the write path, and `policy_kept`, the drafts that policy would keep, computed from its own participant predicate because the policy logs the names it drops. There is no deterministic arm, since no shipped deterministic extractor reads prose; the extractor's alias-match stage answers no match because the eval opens no graph. Egress as in `eval-tags`: an unlabelled row is judged `restricted` and reaches only a `local: true` arm, and a withheld row is counted, never sent or scored. A resume refuses a changed sample file or a changed arm. No arm-file text, typed as a value, a dict key or a field name, is printed or logged by a load or build error, and a failed call prints and logs nothing from the row. `test_llm_egress_rule.py` rosters the stage's entry (`_EVAL_EXTRACTION`, via `may_send`) and its client wrapper; `test_json_response_rule.py` exempts that wrapper, whose reply `LLMExtractor` parses. Nothing in `trellis.extract` changed. Serving change: none.

- **`trellis-session-capture eval-tags`, a tag-agreement stage on the model-eval harness.** Given a sample JSONL (`{id, text, expected}`, with optional `sensitivity` and `metadata`; `expected` names any of `domain`, `content_type`, `scope` and `signal_quality`, and a facet it leaves out is not scored for that row) and an arm file, each arm tags every row and is scored per facet against `expected`: exact-match `accuracy`, `coverage` and `accuracy_when_answered` for the three single-valued facets, and for `domain` the per-row `exact_set`, `precision` and `recall` (values passed through the enrichment parser's `normalize_tag`), each mean with a seeded bootstrap 95% interval, beside parse failures, `failure_kinds`, tokens, latency and estimated cost; a `common` block per arm repeats the figures over the rows every arm scored. Two arm kinds: `deterministic` runs `build_ingestion_pipeline` (optional `domain_keywords` standing in for `classify.domain_keywords`; no model, no key, priced at 0), and `llm` runs production's `LLMFacetClassifier` over `EnrichmentService` (its prompt, parser and defaults, called as the shadow pass calls it) on a client the registry's own provider code builds for the arm, wrapped only for a timeout, a clock and an exception reduced to its class name. That classifier maps a reply to `domain` alone, so an `llm` arm's coverage of the other three facets is 0. Facets are scored as the classifier returns them, before `signal_quality` is defaulted to `standard` and before classify-on-write drops `domain`. Egress as in `eval-embeddings`: locality from the arm's `local` read through `EgressGate.for_route`, each row through `may_reach_route`, an unlabelled row judged `restricted`; a withheld row is counted and never sent or scored, and the deterministic arm sees every row. A resume refuses a changed sample file or a changed arm (`kind`, `domain_keywords`, `model`, `base_url`, `provider`, `local`, `reasoning_effort`); the prompt's text is not fingerprinted. No arm-file value is printed by a load or build error, including an unknown `kind`. `test_llm_egress_rule.py` rosters the stage's entry (`_EVAL_TAGS`, via `may_send`) and its client wrapper. `test_json_response_rule.py` exempts that wrapper, which hands the reply untouched to `EnrichmentService`'s own `parse_json_response`. Nothing in `trellis.classify` changed. Serving change: none; offline eval tooling only, and production tagging is unchanged.

- **`trellis-session-capture eval-embeddings`, an embeddings recall stage on the model-eval harness.** Given a corpus JSONL (`{id, text}`, optional `sensitivity`), a queries JSONL (`{query_id, text, relevant_ids}`, optional graded `relevance` and `sensitivity`) and an arm file (model, OpenAI-compatible `base_url`, `api_key_env`, `local`, optional `dimensions`, `batch_size`, `concurrency`, prices), each arm embeds the corpus once in batches, embeds each query, ranks by cosine similarity in memory and reports recall@k (`--k`, default 5,10,20), MRR and nDCG@10 with seeded bootstrap 95% intervals, beside tokens, latency and estimated cost. Relevant ids missing from the corpus are counted per query and per run and leave the denominators; a query with none present is `skipped`. Arms are also scored on the common set, the queries every arm scored `ok` (`common` per arm, `common_queries` in the report), because a withheld query leaves only its own arm's denominator. Egress reuses production's gate: locality is read through `EgressGate.for_embedder` and each row and query passes `may_reach_route`, an unlabelled one judged `restricted` (stricter than production's `internal`); withheld rows are counted and never sent, a relevant id withheld from an arm is a counted miss for it, and a withheld query is an outcome. The harness gains an optional per-arm corpus step (`CorpusStep` on `EvalStage.corpus`, with `CorpusBuilder`): batches run before any case through the same loop into `corpus_calls.jsonl`, resume batch by batch, and are checked for a changed arm or setting before any call; an arm with a failed batch, or whose `CorpusStep.check_ready` reports a problem, runs no case while the other arms continue; `CorpusStep.settings` names the run settings batch rows record. The corpus digest is recorded on every row and the queries digest on query rows only, so a changed corpus is refused on resume and a changed queries file neither refuses nor re-embeds a corpus. Every `ok` batch's vector file must be present and hold the ids its row embedded; otherwise that arm fails by name (`corpus.vectors_error`) instead of reading the loss as withholding. Vectors go to `vectors/<arm>/<batch>.npz`, owner-only, in an output directory refused inside a git work tree. `test_embed_egress_rule.py` now counts `embed_batch` as an embedder call and rosters the eval's one sender (`_EVAL_EMBEDS`, with its reason) and its gate builder. In this stage and the judge stage, neither an arm-file load error nor a client build error prints a value from the arm file: a load error names the field and rule, or a YAML/JSON position and a fixed phrase (`describe_unusable_file`), and a missing key names the arm and `api_key_env`, never the variable's name, so a key typed into an arm file is not printed; otherwise it is unchanged (golden files and `test_stage_contract.py` pass as before). Serving change: none; offline eval tooling only.

- **An `evidence.ingest` that replaces an existing document is recorded as an overwrite (#1319).** A write at an id that already holds a document stays allowed, and when it changes the content or any metadata value the handler now emits a `document.overwritten` event beside `MUTATION_EXECUTED` (whose payload is unchanged). The record carries the doc id, command id, operation, `requested_by` (and `requested_by_claim`), whether content changed as SHA-256 digests of the old and new text, and the sorted names of the metadata keys added, removed and changed, never text or values. A byte-identical re-put stays silent; the classifier's two freshness stamps inside `content_tags` (`classified_at`, `importance_scored_at`) are ignored when comparing, and every other value counts. A flagged re-ingest over a redaction tombstone is recorded with `replaced_redaction_tombstone: true`; the tombstone guard is unchanged. The record reuses the row `put_document` already reads for that guard (`DocumentWriteResult.prior`), so no write gains a store read, and it is advisory: a row that cannot be compared is recorded as `diff_state: "unresolved"`, and a failed emit is a result warning. `trellis analyze health` reports the window's count as `write.overwrites` and on its `Writes:` line, never as a warn reason. Serving change: none.

- **`trellis_workers.model_eval`, a per-stage offline model-eval harness.** The loop of `trellis-session-capture eval-judge` is now shared: a stage supplies a sample builder (cases with stable ids), a runner (one arm on one case, returning a named outcome, token and reasoning-token usage, latency and a reported cost) and a scorer, and `run_stage` runs every arm on every case, resumes by skipping `(case, arm)` pairs already in the calls file, refuses a changed arm fingerprint or run setting, writes owner-only JSONL with the same core call columns for every stage, and summarises cases, outcomes, tokens and cost per arm. The shared `EvalArm` carries only a name, a concurrency limit and prices, so an embeddings arm fits; an optional per-arm `concurrency` (default 1, never fingerprinted) runs arms in thread pools. The capture judge is the first stage: its CLI, flags, files and fields are unchanged, pinned by golden files generated from the previous code. With an arm above `concurrency: 1`, every arm runs in its own pool, a full arm never holds up another, and rows land in completion order; label-store egress reads are serialised. Log events renamed: `judge_eval_call` is now `model_eval_call` (with `stage`, `arm` and `outcome`; it no longer carries `candidates`), and `judge_eval_torn_row_skipped` is now `model_eval_torn_row_skipped`. See `docs/agent-guide/model-eval-stages.md`. Serving change: none; offline eval tooling only.

- **MCP `propose_correction` and `trellis curate corrections`.** An agent that finds a served item wrong or outdated calls `propose_correction(item_id, corrected_content, reason, pack_id="", evidence_uri=None)` (scope `ingest`, so an `external` key is refused). It runs deterministic checks, each refusal named (`blank_field`, `unsafe_character` for a NUL byte or lone surrogate, `reason_too_long`, `pack_id_too_long` and `evidence_uri_too_long` past 2048 characters, `target_missing`, `target_chunk`, `target_archived`, `target_superseded`, `content_identical`, `content_near_identical`, `secret_detected`, which scans `corrected_content`, `reason` and `evidence_uri`) with nothing written; a target above the caller's clearance is answered exactly as a missing one. An accepted proposal is one `correction.propose` command through `MutationExecutor` (policy gate included, at the caller's clearance) that emits `CORRECTION_PROPOSED` carrying the proposal id, target id, pack id, reason, proposer, content digest and length, the target's sensitivity label, and the text. It is idempotent on (target, digest). The text lives only in that event, so it is never servable. `trellis curate corrections list [--status]`, `show`, `apply` and `reject --reason` review proposals; status is derived from `CORRECTION_APPLIED` / `CORRECTION_REJECTED`. `apply` re-runs the checks, stores the text as a new memory through `evidence.ingest`, stamps the target superseded through the `save_memory(supersedes=...)` path and resolves the proposal once. Before writing, `apply` records `CORRECTION_APPLY_STARTED` (`correction.apply_start`, `{proposal_id, target_id, successor_id}`) naming the fresh id it then writes under; a document is the proposal's own successor only if such an event names its id, its content matches the proposal's digest and its label is not below the target's. Document metadata (`correction_proposal_id`, `correction_of`) is a note for people and decides nothing, and the agent-facing document doors refuse both keys: `save_memory` and `POST /documents` whatever the value, `execute_mutation` and `POST /commands/batch` unless the stored row already holds that value (as for `evidence_ref`). A document already holding the corrected text is reused only when it is the own successor; any other is refused as `content_exists`, naming its id, with the proposal left pending. An `apply` that stamped the target but did not record its verdict is completed by re-running it, unless that successor was archived since (`successor_archived`, proposal left pending); a target stamped by any other document is `target_superseded`. `show` lists the declared ids as `apply_started_successor_ids`; `reject` writes only its verdict. `CorrectionValidator` is an unimplemented seam for an automatic reviewer. No new table or column. Serving change: none until a reviewer runs `apply`, which uses the existing supersede path.

- **MCP `find_entity` looks graph entities up by name.** `get_graph` needs an entity id, and over MCP an agent could only learn one from a pack item. `find_entity(query, node_type=None, limit=10, max_tokens=1500)` lists matching entities, one line each (id, type, name, a short description), with the matching and withholding of `GET /api/v1/graph/search`: the page-and-count walk moved from the API package to `trellis.retrieve.node_search`, and both surfaces call it, so an entity one withholds the other neither lists nor counts. Refused to an external key, as `get_graph` is. The MCP server instructions and the `get_context` / `get_graph` descriptions mention it. Serving change: none; packs are unchanged.

- **Per-tier `reasoning_effort`, an Anthropic workspace header, and capture-judge prompt and completion knobs.** A tier may set `reasoning_effort`. Effort is bound to the model, not the endpoint, so a tier sends only the value it sets itself and never inherits the parent's, even when it keeps the parent's endpoint; an unrouted consumer keeps the parent's, as before. A new `workspace_id_env` key (parent or tier) names an env var whose value is sent as the `anthropic-workspace-id` header. The key travels with the credential unit: a tier with its own key inherits none, and a tier without one may not set it. It is refused on a non-Anthropic route and fails closed with `ConfigError` when the named variable is unset or blank; an MCP consumer whose route names it never falls back to the env-var client, which would send no header. `trellis admin llm-routes` shows both. `TRELLIS_CAPTURE_PROMPT_VARIANT` selects a `distill.PROMPT_VARIANTS` prompt for the sweep's judge; an unknown name raises before any session is judged. `TRELLIS_CAPTURE_COMPLETION_TOKENS` sets the judge's completion cap and the window pre-flight's reserve (default 1200); a set value that is not a positive integer raises before any session is judged. `trellis-session-capture eval-judge` keeps its per-arm values. Serving change: none; capture write path only, every default unchanged.

- **`verbatim_evidence` prompt variant for `trellis-session-capture eval-judge`.** An eval-only entry in `distill.PROMPT_VARIANTS`: the production judge prompt with the `attributed` rule and the `evidence` field changed to require an exact, contiguous quote copied character-for-character from the session text (20 to 300 characters, no paraphrase, no ellipsis, no added citation), omitting a candidate that has none. It is derived by string replacement that raises at import if the replaced text is absent. The arm summary gains `evidence_check_meaningful`, `true` only for a variant that asks for a quote (`judge_eval.QUOTE_EVIDENCE_VARIANTS`), because under `default` the verbatim `evidence_check` and `grounded_rate` measure nothing. Serving change: none; the production prompt is byte-identical (`test_distill_parity.py` unchanged).
- **`trellis-session-capture eval-judge`.** An offline harness that runs the session-capture judge and its gates (`parse_session`, `distill_session`, then the new public `capture.gate_candidate`, which the sweep's `_gate_candidates` now calls) over a transcript directory once per arm (model, OpenAI-compatible endpoint, key env-var name, salient window, context window, prompt variant, `local`), and writes `calls.jsonl`, `candidates.jsonl` and `summary-<arm>.json` with gate verdicts, `evidence_grounded`, `evidence_in_window`, within-arm duplicates, failures, timeouts, latency and token usage; an optional `--gold` JSONL adds deterministic precision and recall. Resumable (each call row carries an `attempt_id` and an arm-config fingerprint; candidate rows of an interrupted attempt are not counted, and resuming an arm whose config changed exits 1), `--max-transcripts`, per-call `--timeout`; skips ephemeral-project transcripts as the sweep does unless `--include-ephemeral`; refuses an output directory inside a git work tree and writes its outputs owner-only. A candidate any secret scan blocks (the production gate, or an eval-only scan of `memory_type` and `signal`) has every model-authored string nulled. Gold precision and recall count only transcripts the judge answered, report the rest per outcome, and add an `intersection` view over the transcripts every arm completed; evidence under 20 characters is `evidence_too_short`, neither grounded nor a gold match. Egress: by default (`strict`) no store is opened and a transcript that named a pack is withheld from a non-local arm; `--egress-labels` applies the sweep's own `_session_egress_verdict` over the configured stores, read-only, failing closed. Writes nothing to any store. `build_distill_messages` and `distill_session` gain keyword-only `salient_chars`, `context_tokens` and `system_prompt` parameters whose defaults keep the production prompt byte-identical (pinned by `test_distill_parity.py`); `DistillResult` gains `usage`. Serving change: none.
- **`trellis analyze memory-yield --capture-breakdown`.** An opt-in block, `capture_breakdown`, splits the `worker:session-capture` documents created in the window, with the per-path counts (created, served, servings, helpful and unhelpful grades and servings, mixed, never served, tokens), by session kind (`subagent`, `top_level`, `unknown`, read from the capture worker's `metadata.subagent`, else an `agent-` prefix on `metadata.session_id`) and by duplication (`near_duplicate`, `singleton`, `unchecked`), plus the cross of the two. Duplication comes from the new public `trellis.analyze.near_duplicates.embedding_close_pairs`, which shares the near-duplicates pair predicate (`_candidate_pairs`) and clustering but loads vectors in its own loop, so unlike near-duplicates its population includes archived, superseded and noise documents; it runs over the capture documents only (`--capture-threshold`, default 0.90, finite with 0 < t <= 1; the newest `--capture-max-docs`, default 5000 and at least 1, are probed and the rest reported as `unchecked`; a bad value exits 2 in either format). A document whose own neighbour query raised is `unchecked`, not `singleton`, unless another document's probe paired it, and the block reports `neighbor_queries_failed`. A `singleton` may still have a missed partner, through the top-k bound or one older than the max-docs bound. Without a vector store nothing is probed and `over_bound` is 0. The block reports pair and cluster counts split by same versus different source session. Held-out packs are dropped as in the rest of the report; the block prints counts only. Without the flag the output is unchanged and the key is absent. Read-only: the vector store is read with `get` and `query`, and nothing is written under `--no-meta-trace`. Serving change: none.
- **REST pack responses and `trellis retrieve pack --format json` carry the nearby section.** `POST /api/v1/packs` and `POST /api/v1/packs/sectioned` gain an optional `nearby` field (`NearbyResponse` in `trellis_wire`: the `pack.metadata["nearby"]` block, rendered `markdown` included), `null` when the pack has none, as for the other optional response fields. The SDK's `nearby_of` reads it, so `TrellisClient`, `AsyncTrellisClient`, the hooks and the skills now print the section over REST; it falls back to `metadata["nearby"]` only when the top-level key is absent. The CLI's JSON adds the same `nearby` key and its text mode prints the section after the items. Public-only and held-out packs still carry none. `API_MINOR` is unchanged: the field is optional and an SDK reading an older server prints no section, as before. Serving change: with `TRELLIS_NEARBY_SECTION` off (the default), one new `null` key on these JSON responses and nothing else.
- **An optional evidence exemption for the relevance cutoff (`relevance_cutoff_evidence_exempt`, `TRELLIS_RELEVANCE_CUTOFF_EVIDENCE_EXEMPT`, default `off`), and `trellis analyze replay --relevance-cutoff --evidence-exempt` to price it.** With the cutoff in `shadow` or `on`, an item the floor fails is kept when the feedback prior's ledger holds net positive evidence for it (positive evidence above unhelpful, from at least two distinct packs; the evidence is global across intents, so one fetch never exempts), whatever `feedback_prior_mode` is. The ledger is read at most once per pack build. Exempted ids count toward `min_keep` first; they are not in `cut_items` or `rejected_items` and never in the nearby section. `PACK_ASSEMBLED.relevance_cutoff.evidence_exempt` records the count, ids and per-id evidence (in `shadow`, what `on` would exempt); a held-out pack keeps the configuration only. Public-only packs are never gated. The replay judges each pack only on evidence recorded before it, with the live window's pack-time bound and scan limit; it cannot price the exemption's self-feeding effect. Also: nearby labels and titles now backslash-escape `\ * [ ] < >` and a word-boundary `_` (identifiers such as `pack_builder.py` keep their spelling) and strip backticks, and a build with the nearby section off no longer computes what it would leave unlisted. Serving change: none while the flag is off (no key added, no evidence read); when on, items with net positive feedback evidence are no longer cut.
- **An optional "Nearby" section for what the relevance cutoff removed (`nearby_section`, `TRELLIS_NEARBY_SECTION`, default `off`).** With the cutoff in `on` and something cut, the pack lists the cut items after its items, grouped by domain, else source system, else item type (at most 5 groups, 5 ids each, about 200 tokens), with up to two titles per group and one `get_items(item_ids=..., pack_id=...)` line. It lists only cut items the pack could have served (not ones the structural or meta-activity filter or session dedup would reject, counted in `not_listed`), and the cap is enforced by trimming the first group. The block, with its rendered `markdown`, is at `pack.metadata["nearby"]`, which the core and SDK formatters both print; `PACK_ASSEMBLED.nearby` records it without the text. The REST pack responses do not carry it yet. A fetch of a listed id counts as fetch evidence for `feedback_prior_mode` and as `fetch_joined_nearby` in `analyze value`. Public-only and held-out packs never carry it, nor, while the holdout is live, a served pack with no items. Off, or on without the cutoff cutting, changes nothing served or recorded. The cutoff now also counts an item as returned by an axis whose score was non-finite, by its declared source.
- **Native per-strategy scores survive fusion, and an optional relevance cutoff uses them (`relevance_cutoff_mode`, `TRELLIS_RELEVANCE_CUTOFF_MODE`, default `off`).** Every candidate's `score_breakdown` now carries `native_<strategy>`, the score its strategy produced before fusion, through dedup, RRF and MMR to `PACK_ASSEMBLED.injected_items[]` and each `rejected_items[]` row (`native_scores`). This is telemetry only: scores, order, text and the served set are unchanged, and the public path drops the keys. `shadow` and `on` add a gate after the class prior that withholds an item only the semantic axis returned when its native similarity is below `TRELLIS_RELEVANCE_CUTOFF_SEMANTIC_MIN` and/or `TRELLIS_RELEVANCE_CUTOFF_SEMANTIC_RATIO` (no defaults; unset reads `unconfigured`), keeping at least three candidates; cuts are recorded as `below_relevance_cutoff`. `trellis analyze replay --relevance-cutoff [--semantic-min] [--semantic-ratio]` prices it per served item; packs without native scores count as unpriced.
- **`trellis analyze unanswered-intents --group-by intent|domain|family`.** Grouping by normalised request text left almost every group with one pack, since agents rarely word a request the same way twice. `--group-by domain` keys on the pack's recorded `domain` (packs with none group under `(no domain)`, counted and never dropped); `--group-by family` keys on the deterministic intent-family rule set of `trellis.learning.intent_families`, loaded the way `trellis analyze intent-families` loads it, and never on the payload's legacy `intent_family` field. In both modes the group label is the key (a domain or family name, not user content, so `--redact-intents` leaves it and no intent text is printed) and each group adds `distinct_intents`, so a reader sees whether a bucket is one need or many; the report adds `group_by`. `summarize_unanswered_intents` takes `group_by` and `rule_set`. With the default `--group-by intent` neither new key appears and the output is unchanged. An unknown value exits 2 on every `--format`. No model or embedding is consulted. Serving change: none.
- **An optional feedback-driven rank prior, `feedback_prior_mode` (`TRELLIS_FEEDBACK_PRIOR_MODE`, default `off`), and `trellis analyze replay --feedback-prior` to price it.** In `on`, an item's post-fusion score is multiplied by `1 + 0.5*(pos - unhelpful)/(pos + unhelpful + 2)`, where `pos` is the distinct packs that cited it helpful or fetched it and `unhelpful` the distinct packs that cited it unhelpful, over 90 days of feedback and `PACK_ITEMS_FETCHED` events with held-out packs dropped. An item with no evidence, or whose factor is exactly 1.0, is untouched, and a score is lowered only when at least two packs cited it unhelpful and those outnumber its helpful citations plus fetches, so one unhelpful grade never demotes (a stricter rule than the demotion gate's, with the code constant as its floor, not the gate's env-tunable threshold). `shadow` records the factor as `score_breakdown["feedback_prior_shadow"]` and changes no score or order. Evidence comes from a bounded in-process EventLog scan cached for 600 s; a failed or capped read serves the pack unadjusted and says so in a new `PACK_ASSEMBLED.feedback_prior` block, which is absent when off. The replay arm scores each recorded pack only on evidence recorded before it was assembled, never its own grades, and reports coverage, moves, servings demoted and promoted, cited items gaining or losing a body or being dropped, and the token effect. Public-only packs are never adjusted, in any mode: that path reads no evidence and changes no score, order or key, and `PUBLIC_PACK_SERVED` is unchanged, because the evidence is how non-public callers graded items and the served order alone would disclose it.
- **An optional post-rerank authority boost, `authority_rank_mode` (`TRELLIS_AUTHORITY_RANK_MODE`, default `off`), and `trellis analyze replay --authority-rank` to price it.** When on, an item from a promoted precedent (form `precedent` in the reserved `precedent://learning/` id namespace) or a curated graph node has its post-fusion score multiplied by 1.15, on flat, sectioned and public-only builds; the item records `score_breakdown["authority_boost"]` and the event gains an `authority_rank` block. Reference-form and high-signal items are recognised signals with no default weight. Nothing is ever scaled down, and an item scored at or below 0 is left alone. With the flag on, a held-out pack's `withheld_from` rows record the boosted would-be pack, so turning it on during a holdout changes what the holdout records. The replay arm re-ranks served rows by their recorded fields, re-runs the item cut, token walk and graduated disclosure, and reports re-ordered packs, body/pointer moves and how cited items moved; unserved candidates are not re-scored. Serving change: none while the flag is off (the default); when on, items from promoted precedents and curated graph nodes rank higher. Not to be enabled before it is measured with `trellis analyze replay --authority-rank`.
- **An optional provenance line on served pack items (`TRELLIS_PACK_PROVENANCE_LINE`).** A new setting, `pack_provenance_line` (`off` by default, or `on`), makes the MCP flat and sectioned pack replies add one line under each item shown with a body, such as `Provenance: reference document; 12 days old (source clock); via keyword`: where the item came from (document form, else source system, else session capture, else curated graph node), the age of the stamp recency scoring read when that stamp is on the item, and the retrieval axis (an item the semantic axis served gets no age, since its stamp may be the vector row's embed time). It states provenance, not correctness, and shows no score. One-line pointers and index mode get no line, the line counts against the reply's token budget (the builder's `budget_trace` does not price it; `PACK_ASSEMBLED` is unchanged, and reply-size telemetry such as `token.tracked`'s `response_tokens` reflects the longer reply), and stored values are stripped to a short single-line label. The wording is `trellis_wire.provenance.format_provenance_line`; the SDK formatter does not use it, since REST items carry neither the form nor the age. Serving change: none while the flag is off (the default); when on, each bodied pack item gains one provenance line.

- **`PACK_ITEMS_FETCHED` tells a withheld id from a missing one (#1264).** MCP `get_items` answers an id the caller may not read (a node or document labelled above the caller, or a withheld promoted precedent) exactly as a missing id, and recorded both under `not_found_item_ids`. The event now also lists the withheld ones under `withheld_item_ids`, a subset of `not_found_item_ids`, which keeps its meaning. The event is read through admin-scoped routes, and an admin key is cleared for `restricted`. On this event the key means clearance or precedent refusals only, unlike the `withholding` block on `PACK_ASSEMBLED`. A public-only caller's graph and trace ids are never looked up, and for that caller a stored document row that fails to parse is recorded as not found, so neither is counted as withheld. Rows written before this lack the key. Tests now cover graph-search paging below `restricted` on the `created_at` and `node_type` sorts in both directions, and a graph-store contract case pins the edge set `get_subgraph` returns. **Serving change:** none; the `get_items` reply and every pack are unchanged.
- **A reviewer can decline a learning candidate, and loop health sizes the Review queue.** `POST /api/v1/learning/candidates/{candidate_id}/decline` records a `REVIEW_DECISION_RECORDED` event (`surface: "learning_promotion"`, `action: "decline"`) with the reviewer key and writes nothing else. `GET /learning/candidates` keeps a declined candidate listed and adds `last_declined_at` to every candidate. The Review view has a Decline button and shows "declined on" on the card. The agreement metric on the loop-health row now counts a decline as a disagreement (latest decision per candidate wins), so its rate is no longer capped at `1.0`. It stays display only: auto-promotion, the promote gate and every other decision path ignore declines, and a test pins that the auto-promote decision is identical with and without them. `GET /api/v1/loops` gains `review_backlog`, one row per Review kind (tuner proposals, learning candidates, schema-evolution candidates, code proposals) with a pending count and the oldest pending item's age. A kind whose source is not written or cannot be read reads `null` and says which, never `0`. Each row says whether a reviewer can resolve it in the Review view (`actionable`: tuner proposals and learning candidates). Schema-evolution and code-proposal rows count items drafted in the scanned window (`scan_limit`), and no action clears them. The new `GET /api/v1/review/backlog` returns the actionable rows alone and runs no event scan for the other two kinds. The Review nav badge reads that route and totals tuner proposals and learning candidates, where before it counted tuner proposals alone. An unwritten learning artifact adds 0. An unreadable source or a capped read shows `N+`. A decline never retracts a promotion. Fixed in passing: the promote event's `candidate_ids` named approved rows the run then refused; it now names only accepted ones, and the refused ones go to `refused_candidate_ids`. Serving change: none.
- **`trellis analyze near-duplicates`: a read-only count of stored documents that say the same thing in different words.** Ingest dedup is an exact hash plus character-trigram MinHash, so a reworded fact passes it. The command pairs whole documents (chunks excluded; archived, superseded, noise and unembedded documents skipped and counted by class) whose stored embeddings reach a cosine threshold (`--threshold`, default 0.90 and 0.95), and splits each threshold's pairs into lexical (the shipped ingest MinHash predicate already catches them) and paraphrase residue, with documents in residue, connected-component clusters, a per-source-system breakdown and a sample of pair ids with cosine (never text). Vectors are read through the `VectorStore` ABC as one `get` plus one bounded `query` per document (`--neighbors`, default 20) under a `--max-docs` cap (default 5000, reported when hit), so counts are a lower bound; the output states what it cannot tell (same fact versus update or contradiction, outcome effect, unembedded documents, uncalibrated thresholds). It writes nothing with `--no-meta-trace`. Serving change: none.
- **Graph search counts and deep graph reads agree with what they withhold (#1264).** `total` on REST `GET /graph/search` and the `GET /graph/search/facets` counts no longer count a node whose own `properties["data_classification"]` is above the caller's clearance, so the counts no longer state that something matches (paging still lets a caller infer it, because `offset` counts withheld matches and `total` does not; a known limit, see #1264); they are subtracted exactly as a withheld promoted precedent already was (#1080), with nothing reporting the subtraction, and a type left with nothing is not listed. `offset` still counts stored matches, so a page holding a withheld match is short and stepping `offset` by `limit` serves each readable match once. With `depth` above 1, MCP `get_graph` and REST `GET /entities/{id}` no longer return a node whose every path from the root within `depth` runs through a withheld node (a labelled node or a withheld precedent), nor an edge between such nodes; a node also reached through readable nodes is still returned (`PrecedentClearance.withhold_from_subgraph`). **Cost:** for a caller below `restricted`, each search and facets request walks every match of `q` once (`ceil(matches/500)` `search_nodes` calls), where before it walked only `precedent` nodes; a label is read from the row, so no document read is added for an ordinary node. **Serving change:** none to packs; the three responses above change only for a caller below `restricted` and a graph holding a withheld node. A cleared caller and auth off read exactly as before.
- **`trellis analyze memory-yield` counts traces.** Traces are the most common write and were outside the report's universe. A new `traces` block counts the traces recorded in the window and how many were ever served, graded helpful, unhelpful or both (`mixed`), served but ungraded, or never served, overall and by `outcome.status` (`success`, `failure`, `other`). A trace is credited only through the two forms whose id names it: its `trace-summary:<id>` document or vector row and its `trace:<id>` Activity node, with servings per form reported. Precedents and extracted entity nodes are not spread over traces. Counting follows the document rows: per `(pack_id, item_id)`, held-out packs and their feedback dropped. The block is a second view and is not added to `totals`: summary documents written in the window stay owned by their document row (`worker:embed-traces`), `servings_counted_as_documents` says how many of the block's servings those are, and `limits.unattributed_servings` falls by exactly the rest. Every other existing field is unchanged on the same input. The trace read is capped by `--limit`, and `traces.truncated` reports a cut. `summarize_memory_yield` takes an optional `trace_store`; without one the block is `null`. The text output prints counts and labels only. Read-only: no event, no store write. No serving change.
- **Observation, measurement and precedent listings withhold a node labelled above the caller (#1264).** REST `GET /observations` and `GET /measurements` and MCP `query_observations` now ask `PrecedentClearance.verdict_of` about each matched node, as the #1029 graph doors do, and leave out a node whose own `properties["data_classification"]` is above the caller's clearance (a malformed record reads `restricted`; properties that are not a mapping are withheld as unreadable). The precedent listing (REST `GET /precedents` and `GET /precedents/domains`, MCP `get_lessons`) judges the promotion's current node by the same label in `PrecedentClearance.barred_events`, before the `limit` cap, and records the reason in the gate's withheld-precedent `counts`. A node without the key is never judged, so a store with no labelled node answers exactly as before. These responses carry no total; `count` on `GET /precedents` and the domain counts are computed from the served rows, so they agree with them. `GET /measurements` is rostered `gated` instead of `no-document-content`. **Serving change:** none to packs; the five responses above change only for a node carrying the key, for a caller below `restricted`, and an observation or measurement page can now hold fewer than `limit` rows.
- **A node's sensitivity label is never lowered by a later write and never set above the writer's clearance (#1260).** A node label lives only as the raw `data_classification` record in the node's property bag, and `entity.create` over an existing id, `observation.record` and `measurement.record` replace that bag while `entity.update` merges into it, so a refresh that left the key out erased a label an earlier write set. All four writers now keep a stored record that is stricter than the supplied one (or that the command leaves out); a stricter supplied record replaces it, and at equal rank the supplied record wins. A stored malformed record, which reads `restricted`, is carried unchanged. Only the sensitivity level decides which record wins; what the winner carries from the other record is under Fixed (#1265). `entity.create` and `entity.update` refuse a supplied label above the executor's clearance with nothing written, answered as the sensitivity floor's policy rejection (`refuse_written_node_label` in `trellis.mutate.sensitivity_floor`, beside `refuse_written_label`); the message names the entity and neither label. The record verbs build their bag from fixed fields, so they have no caller-supplied label to judge. A node that never held the key gets none. A graph-store contract case pins that a nested mapping property round-trips on every read method and through history. No serving change: no shipped writer sets the key, and no retrieval code is touched.
- **Direct graph reads withhold a node labelled above the caller (#1029).** A graph node whose own `properties["data_classification"]` is above the caller's clearance was already withheld from that caller's pack, but every direct graph read served it whole. `PrecedentClearance.verdict_of` now judges a node it is handed by that label, so MCP `get_graph` (root and neighbours, with their edges), `get_items` and `get_file_context`, and REST `GET /graph/search`, `GET /entities/{id}` (root and neighbours) and `GET /graph/history` (any labelled version bars the history) answer for such a node as for a missing one. A node without the key is never judged by this step, so a store with no labelled node answers exactly as before. Known gaps: `total` and facet counts on graph search still count a labelled node (except a promoted precedent node, which `total` leaves out); the observation and measurement reads (`GET /observations`, `GET /measurements`, MCP `query_observations`) and the precedent listing do not judge a node's key and serve a labelled node whole. **Serving change:** none to packs, whose path asks `verdict_of` with an id only, so pack selection, order and the `PACK_ASSEMBLED` payload are unchanged; direct graph reads and `get_file_context` change only for a node that carries the key, for a caller below `restricted`.
- **`trellis analyze health` reports the labels captured memories inherited, by level (#1237 F3).** The capture section sums `memories_label_inherited` and `memories_label_inherited_by_level` from the `CAPTURE_SWEEP_COMPLETED` events in its window into three new `capture.funnel` fields (`memories_label_inherited`, `memories_label_inherited_by_level`, `sweeps_reporting_label_inheritance`) and, when any memory inherited a label, prints a `labels:` line such as `3 of 7 written memories inherited a label (1 confidential, 2 restricted)`. It is a count of stamped writes in the window, not of rows now stored. Sweeps from a build before #1236 carry no counter and read 0; the line says `reported by k of n sweeps` when some sweeps did not report it. Dry runs stay excluded, and a malformed level map is skipped rather than raised. Read-side only: no new event, and the capture state, rate and notes are unchanged. No serving change.

### Changed

- **Every CI job has a `timeout-minutes`, and a test still running after 600 s dumps every thread's traceback (#1407).** A hung test held a runner until GitHub's 6-hour job limit, with the check pending the whole time. Each job's timeout is about 2.5 times its p95 over its last 40 successful runs (11 for the release workflow), rounded up to 5 minutes with a floor of 10: Tests 70, the release workflow's test legs 125, live-infra 20, everything else 10. `claude.yml` has no successful run to measure and gets 60. `cold-install` drops from 20 to 10 and `upgrade-check` from 30 to 10 under the same rule. `faulthandler_timeout = 600` in the pytest ini (built into pytest, no new dependency) names the hung test in a traceback dump, under `-n auto` too; it does not stop the test, and the job timeout ends the job. Serving change: none.
- **`AGENTS.md` is the agent instruction file of record, and `CLAUDE.md` is a one-line stub that imports it.** The repository's rules moved from `CLAUDE.md` to `AGENTS.md`, the name Codex, Cursor and Grok Build read, and `CLAUDE.md` now holds only `@AGENTS.md` so Claude Code loads the same text. The stub is a regular file and not a symlink, because a harness that reads both names would load the rules twice. `tests/unit/test_agents_md_budget.py` (renamed from `test_claude_md_budget.py`) applies the 24,000-byte budget to `AGENTS.md`, keeps that budget under the 32 KiB at which Codex stops reading, and fails if `CLAUDE.md` is anything but the stub. The docs link rule scans `AGENTS.md`. Docstrings, comments, the pull request template and the current docs that cite a rule now name `AGENTS.md`, which changes one `ValueError` message in `semantic_seeds.py` and one description in `docs/api/v1.yaml`. Dated plans, ADR prose and earlier entries in this file keep the old name, and `docs/design/claude-md-rationale.md` keeps its filename. The text that tells an adopter what to add to their own `CLAUDE.md` (`trellis admin show-prompt`, the `trellis-loop` skill, the getting-started pages) is unchanged. `.agents/skills` is a symlink to `.claude/skills`, so a harness that looks there finds the project skill.
- **Examples, agent-guide samples and the `link-evidence` skill use the canonical entity types and edge kinds.** The generic agent examples (`examples/sdk_local_demo.py`, `examples/hooks_generic_workflow.py`, the LangGraph and OpenClaw integrations, `examples/mcp_claude_code.md`) and the request samples in `docs/agent-guide/playbooks.md`, `operations.md` and `schemas.md` now pass `SoftwareApplication`, `Concept`, `dependsOn`, `partOf` and `appliesTo` instead of `service`, `pattern`, `entity_uses`, `entity_depends_on`, `entity_part_of` and `precedent_applies_to`. The `link-evidence` skill (1.3.1) stops suggesting the non-canonical `system` and `runbook` and points at the descriptions the `save_knowledge` tool text lists; its golden in `tests/unit/mcp/golden/loop_text_surfaces.json` changes with it. Domain-specific examples (custom extractors, dbt, Unity Catalog, OpenLineage, Obsidian, the source-modeling cookbook) keep their own types. No tool default, parameter or validation changes; legacy aliases are still accepted. No serving change.
- **The holdout decision matrix reads the result as the pre-registration does.** [`holdout-decision-matrix.md`](docs/design/holdout-decision-matrix.md) said a guardrail could be "clean" or "breached" by its interval, and made a breach a harm outcome. The pre-registration lists the guardrails as reported and never decisive, and `trellis analyze holdout` gives each one per arm with no interval, so that rule could not be applied. The page now says the primary's interval alone picks the outcome and the guardrails qualify its wording; names the good side (fewer turns, an interval below zero); states what the result covers (tasks that retrieved, the pack as deployed, the sessions in the window, with `descriptive.top_parent_share` and `inference.top_stratum_weight_share` quoted beside the estimate); lists the two runs of the read, the primary and the pre-registered `--itt` sensitivity run, and what to do on a refusal; says the seal must be set in every process that can run the command; and records the SHA-256 of the pre-registration text, which is kept privately. `docs/ROADMAP.md` gate N4 gains the `--itt` run. Documents only: no code, no holdout setting and no figure changes. No serving change.

### Fixed

- **The nightly session-capture sweep judges only what a continued session added, and reports the judge's token totals.** The watermark cursor held only `(mtime, size)`, so any append made the sweep re-parse a session and judge it from its first turn; the salient-text cap keeps the head, so the judge re-read the opening it had already distilled, re-wrote those facts in new words (content-hash deduplication does not catch a paraphrase) and never reached the new turns past the cap. Over five nightly runs 13 of 51 judged sessions were judged on more than one night and wrote 370 of 565 memories; in one blind-graded pair from consecutive nights, 9 of 13 first-night facts were written again. The cursor now also records the number of turns the judge read and a fingerprint of them (`JudgeProgress`, in the existing version-1 watermark file; no migration). A grown session is judged from that turn on, behind at most 1,500 characters of earlier text marked as read-only context (`sessions_judged_incremental`); a shrunk or rewritten transcript is judged in full (`sessions_judge_reset`); growth under 500 characters is skipped and counted (`sessions_skipped_little_new`) with its progress kept and its cursor unmoved, until the file has been idle for 12 hours, when the remainder is judged; a change that adds no turn is never judged; a session never judged, or with a cursor from before this change, is judged exactly as before. Progress counts only turns shown in full (a first unread turn longer than the cap counts, and is counted in `turns_truncated`), never moves on a reply that does not parse (a grown session's cursor stays too, so the next sweep retries, at most three sweeps running, then `sessions_judge_malformed_gave_up`), and is saved after the session's memories are written, so a crash re-judges. **Still not read:** one sweep reads at most one cap's worth of a session, and unread turns are picked up only when the file next changes, so the tail of a long session that never changes again stays unread, as before. Transcript text cannot close the read-only block, and every line the incremental prompt adds is charged against the cap. The sweep summary and `capture.sweep_completed` event gain `judge_calls_with_usage`, `judge_input_tokens`, `judge_output_tokens` and `judge_reasoning_tokens`; no price is known for the sweep's route, so no cost is estimated, and the reconcile judge is not counted. **Behaviour change:** this changes which memories the nightly capture writes. The full-judge prompt is byte-identical (`test_distill_parity.py` unchanged). Serving change: none.
- **`trellis-session-capture eval-judge`: every second judge call no longer fails as `model_error`, and a reasoning model's cap is configurable.** The eval reused one client per arm while `distill_session` runs each call under its own `asyncio.run`, so a pooled connection bound to the previous, closed loop failed the next call (`RuntimeError: Event loop is closed`); each (transcript, arm) call now builds a fresh client, and an arm's first build still exits `1` on a missing key before that arm is called. `distill_session` gains a keyword-only `max_tokens` (`None` is `DEFAULT_COMPLETION_TOKENS`, 1200, as before; it is both the completion cap and the window pre-flight's reserve), and arms gain `max_tokens` (default 1200, positive, in the arm fingerprint only when not the default, so existing output directories still resume). A reply with empty or whitespace content stays `malformed` but its call row carries `empty_content: true` and `parse_error: "empty_content: the reply had no content"`, and summaries count `empty_content_replies`. `distill_model_error` now logs the exception's class name (`error`), never its message. The sweep passes no new argument (`test_distill_parity.py` unchanged). Serving change: none (offline harness; one production log field added).
- **ArcadeDB's first-create settle keeps the duplicate row an edge already hangs from, and waits between settle re-reads (#1232).** When the engine let two first creates of one id both commit, the settle step kept the row with the earliest `valid_from` and deleted the other. An edge written in that window attaches to the row reads show, the one with the later stamp, and ArcadeDB refuses a plain `DELETE` of a row with a relationship, so both rows stayed current. The settle now reads which duplicate rows a relationship touches; when exactly one does, it keeps that row and deletes the rest, so one current row remains and no edge is lost. A relationship counts whichever way it points and whether or not it is closed (`valid_to` set), because ArcadeDB refuses the delete either way. The kept row can be the later creator's, so its properties and `valid_from` win and an `as_of` between the two creators' stamps finds no row. When an edge lands after a writer's edge read, that writer's delete is refused; it now reads rows and edges once more and picks again, so it answers `True` only if its own row is the one kept. Before, both writers could be told `True` while one writer's row had been removed and its fields lost; the writer told `False` now re-applies them through the update branch. With more than one row current, a writer answers `True` only when its own delete went through in the round that picked its row; a final refused delete or a failed re-read answers `False`, so the writer re-applies as an update (one extra version) instead of being told it created a row another writer may remove. The warning carries `settle_round`. With edges on more than one row both rows still stay, and the `node_first_create_duplicate_settled` warning now carries `rows_with_edges`. A failed edge read keeps the earlier behaviour and logs `node_first_create_duplicate_edge_read_failed`. The settle re-read's retry, which re-ran at once, now waits 10 ms and then 50 ms before its two re-runs, taken from the edge write's endpoint backoff. Serving change: none.
- **The Review backlog's learning row says when its decision read was capped.** The learning row counts promotable candidates with no recorded review decision, reading the newest 5,000 learning-promotion decision events. Past that cap the oldest decisions were not read, so a candidate they decided counted as pending, and the row still reported `truncated: false` and `scan_limit: null`, so the Review nav badge overcounted without its `+`. The decision read now asks for one event past its cap (`read_learning_decisions_bounded` in `trellis.learning.review_decisions`, beside `read_learning_decisions`, which keeps its return type), so exactly 5,000 decisions is not a cut. The learning row now always reports `scan_limit` as the decision-event cap (5,000; the candidate artifact itself is read whole) and `truncated: true` when more decisions exist, which the badge already renders as `N+`. On this row a truncated count can overcount rather than being a floor. `summarize_review_backlog` takes a `decision_limit`. Serving change: none.
- **ArcadeDB's first-create retry is visible, and its settle re-read no longer reports a committed create as failed (#1232).** When `create_node_if_absent` retries on ArcadeDB's generic engine code (`Neo.DatabaseError.General.UnknownError`), it now logs `arcadedb_first_create_generic_fault_retried` at WARNING with the node id, attempt and error code (the edge path already warns on the same code, and also logs the message), because that channel also absorbs faults that are not races. A lost duplicate-key race, and every retry on Neo4j and the portable store, stays at debug. Which errors are retried is unchanged. The re-read that runs after a first create commits (`_settle_first_create`) now reads again, up to the same three attempts and never re-running the create, when ArcadeDB fails it with the generic code. Before, that error reached the caller after the node was written. Nobody has seen that fault on the re-read against a live server, so the retry is a precaution, and it logs `bolt_first_create_settle_read_retried` at WARNING. Measured against `arcadedata/arcadedb:26.8.1`, 30 loops of the live race checks raised the generic error 16 times, all on attempt 1. In none of those 16 did the raising writer's own row exist, so a retry that answers "already present" did not hide a create that had happened. Serving change: none.
- **A concurrent `create_node_if_absent` on ArcadeDB no longer raises when it loses the first-create race.** The loser's re-run re-read the id while the winner's commit was landing, and ArcadeDB could resolve the `node_id` index entry to a record it could not yet load (`RecordNotFoundException` in the server log); the caller saw a bare `Neo.DatabaseError.General.UnknownError`. The ArcadeDB store now re-runs that error too, matched on the generic code and on the first-create statement's own text, within the existing three-attempt bound. Because only that statement's errors reach the check, any fault ArcadeDB raises while executing it and echoes is re-run, race or not; a permanent one is raised unchanged after the third attempt. This was the live-infra ArcadeDB failure in `test_concurrent_first_creates_write_one_row` and `test_concurrent_re_creates_after_a_purge_write_one_row` since #1284. The live race check now reports a failing error's class, code and message. Neo4j is unchanged. Serving change: none.
- **A node label that wins keeps the other record's regulatory tags and jurisdiction (#1265).** The node-label rule (#1263) compared two sensitivity levels and wrote the winning record whole, so a refresh supplying `{"sensitivity": "confidential"}` over a stored `{"sensitivity": "confidential", "regulatory_tags": ["phi"]}` left no tags, and a writer cleared to `restricted` could replace a stored record with `null`. Now, as `classification.set` carries a document's fields across a relabel, when both records name a level the winning one (still chosen by sensitivity alone) carries the union of both records' `regulatory_tags` (stored first, then the supplied record's new ones, each once) and, when it names no `jurisdiction`, the other record's; when both name one the winner's stands. `classified_by` and every other field stay the winner's. Two limits remain: a stored `regulatory_tags` or `jurisdiction` that is not a list of strings is not unioned, so a supplied winner with a well-formed list replaces it (a supplied winner holding a malformed value is now refused; next entry), and no governed write removes a tag from a node whose stored record names a level above `internal`, because a record with fewer tags is unioned back. A supplied record that names no level (`null`, a non-object, an unknown level) over a stored record that names one and holds tags or a jurisdiction is refused with nothing written (`node_label_discards`), on `entity.create` and `entity.update`; over one that holds neither it is written as before. A write that supplies no `data_classification` key, and a node with no stored label, behave exactly as before (a test replays such writes under the old and new rule and compares every version). The success events (`ENTITY_CREATED`, `ENTITY_UPDATED`, `MUTATION_EXECUTED`) name no label and are unchanged; a refusal is a `MUTATION_REJECTED` with `error_code` `node_label_discards`. No serving change: nothing reads a node's `regulatory_tags` or `jurisdiction`, and no retrieval code is touched.
- **A winning node label with a malformed `regulatory_tags` or `jurisdiction` is refused instead of discarding the stored value (#1287).** After #1265 a supplied record that won or tied on sensitivity but held `regulatory_tags` (or `jurisdiction`) as `null`, a string or a list with a non-string could not be unioned, so `{"sensitivity": "confidential", "regulatory_tags": null}` over a stored `{"sensitivity": "confidential", "regulatory_tags": ["phi"]}` succeeded and left no tags. **Behaviour change for writers:** `entity.create` and `entity.update` (single commands and batches alike) now refuse such a write with nothing written, `MUTATION_REJECTED` with `error_code` `node_label_discards` as the level-less record is refused, the message naming the entity and the field, but only when the stored record holds that field non-empty and the supplied value differs from it, so an `entity.update` without the key or an identical re-create over a malformed stored field still succeeds. A supplied record that leaves the field out takes a stored list of strings, and a malformed stored value is not carried and is dropped without refusal, as before; a malformed field over a stored record that holds nothing there is written as supplied, the malformed value included, as before; a stricter stored record is kept as before. No shipped writer sends a malformed tags field on a node. `observation.record` and `measurement.record` never supply a label and are unaffected; the invariance test now replays them over tagged record nodes and compares events as well as versions. Serving change: none.
- **Graph search pages over the rows the caller may read (#1264).** For a caller below `restricted`, REST `GET /graph/search` now walks every match of `q` (and `node_type`) in the requested sort order and serves `results[offset:offset+limit]` of the readable ones, with `total` the readable count, so `offset` and `total` count the same set. A node labelled above the caller or a withheld promoted precedent inside the offset window no longer shortens a page, and a short page followed by a non-empty one no longer shows that a withheld match exists; the web UI's pager, which stops at `total`, now reaches the last readable row. Page, `total` and `GET /graph/search/facets` share one predicate (`PrecedentClearance.verdict_of`), so a node under `precedent://learning/` stored as another type, when withheld, is now left out of the counts as well as the page (before, #1080 left it out of the page but still counted it). **Cost:** one walk of every match per search or facets request for a caller below `restricted` (`ceil(matches/500)` `search_nodes` calls), independent of `limit`. **Serving change:** graph search page contents and `total` for callers below `restricted`; no pack-assembly change, no store change. A `restricted` caller and auth off make the same single store call as before.

- **Concurrent `create_node_if_absent` calls for one absent id write one node on Neo4j and ArcadeDB (#1232).** On the Bolt graph stores two first creates that started together could both write, leaving two current rows. A first create's `version_id` is now derived from the node id and the count of its rows, so the existing `node_version_unique` constraint admits one writer; the others re-run the statement, see the winner's row and return `False`, as a serial second create does. ArcadeDB, whose commit check can miss a duplicate (#1078), also re-reads the id after a won create and keeps one row. Only the first version's id changes shape (`first-<sha256>-<n>` instead of a ULID), and only on the Bolt stores; later versions, existing rows and the SQLite and Postgres stores are unchanged. A plain `upsert_node` of the absent id racing `create_node_if_absent` is still not arbitrated on the Bolt stores. The concurrent-create contract case now runs on both Bolt legs. Serving change: none; production runs the Postgres graph backend.
- **A Unity Catalog volume or function record is counted, not minted as a table, and a table exported without columns is counted (#1198).** A `VolumeInfo` or `FunctionInfo` record carries `catalog_name` and `schema_name`, so the Unity Catalog extractor read it as a table and minted a `dataset` node for it. A record carrying `volume_id` or `volume_type` (or under a `volumes` wrapper) is now counted in `skipped_rows` as `volume_records`, and one carrying `function_id` or `routine_body` (or under a `functions` wrapper) as `function_records`; neither mints a node. A table record with no `columns` list (an export made with `omit_columns`) is still minted as before, without `column_count` / `column_names`, and is now counted as `tables_without_columns` so the operator sees the run dropped column facts. No serving change: only what one extractor mints from its input.
- **A local `EgressGate` reads served labels through one non-local twin for its lifetime, and `judge_served` states what a store-less gate answers (#1237 F1, F4).** A local gate built a new twin, with a new parent cache, on every `judge_served` call, so a session capture re-read a chunk's parent once per pack it was served; the twin is now built on first use and kept, as a non-local gate keeps itself. The docstring now says that a gate built without a document store answers every non-empty id `UNREADABLE` with `inherited="restricted"`, which session capture holds rather than stamps, and a test pins it on both routes. The verdict, label and `unreadable` flag returned are unchanged for the same store state; only the number of store reads on a local route falls. No serving change.

## [0.12.0] - 2026-11-13

Adds reference documents. Two entries change what a pack serves: a document stored with the
`reference` form and a summary is served as that summary (#1250), and a moved corpus file keeps
its archived or superseded state (#1132).

### Added

- **Reference documents: a caller-written summary is embedded and shown in a pack, the full text stays in the row and a link points at the original (#1250).** `save_memory(content=<full text>, summary=<short summary>, uri=<link>)` stores one row: `content` is the body, `metadata["summary"]` is the summary, `metadata["uri"]` is the link, and `document_form` is stamped `reference` when a summary is given and no form is named. A row that has the `reference` form, a non-empty string `summary` of at most the 8,000-character embed cap and is not a chunk (`trellis.retrieve.reference.summary_of`, the one predicate) is embedded from its summary instead of the first 8,000 characters of the body (`build_vector_row`, so the live hook, the evidence handler and `trellis admin reindex-vectors` agree), and its pack excerpt is cut from the summary on the keyword, semantic and public-only reads; keyword search still matches the body. A pack shows one line under the excerpt (``Summary only. Source: `<uri>`. Full text: get_items.``) and `get_items` leads the full text with the `Source:` link. The summary is not copied into the vector row's metadata or a keyword item's metadata; an `excerpt_source: "summary"` marker is carried instead, and a stored value under that key is ignored. The evidence handler (so `save_memory` and `POST /evidence`) refuses, with nothing written, a `reference` whose `summary` is not a string, is empty, or is longer than the 8,000-character embed cap. `summary` and `uri` are typed on `DocumentMetadata`, `trellis ingest evidence` now stores the evidence's `uri`, and the MCP server instructions gain one sentence. The rule is about the row, not the writer: any non-chunk row carrying both the `reference` form and a string summary within the cap, including one already stored and a corpus file whose frontmatter names both, is read this way, so such a row's keyword excerpt changes at deploy and its embedding at its next re-embed. A document without both (a `summary:` or a `uri` alone, another form, a chunk, a summary over the cap) is unchanged. `save_memory(summary=)` refuses a `metadata` form other than `reference`, naming it, and records each summary or disagreement refusal as a `WRITE_REJECTED` event; `POST /vectors` builds a stored document's row (excerpt, marker, `uri`) from the document, so a caller cannot undo or forge it. The holdout and the shape of `PACK_ASSEMBLED` rows are untouched.
- **The `link-evidence` skill says how to keep a whole document (#1250).** A new section covers saving a report or paper as a reference document (`save_memory(content=, summary=, uri=)`), reading the full text back with `get_items`, and anchoring it to an entity; the skill's description names documents so it is offered for them. Skill version `1.3.0`. No serving change.

### Fixed

- **A withheld promoted precedent's id is no longer named in another node's pointers on a graph read (#1232, item 1).** The node carries no label, so `document_ids`, `evidence_ref` and `lifecycle.superseded_by` kept the id of a precedent whose source the key may not read, on `GET /graph/search`, `GET /graph/history`, `GET /entities/{id}`, MCP `get_graph` MCP `get_items` on an entity id, `GET /observations` and MCP `query_observations`. `conceal_node_pointers` and `conceal_graph_pointers` take an optional `precedents` judgement (the one the precedent read doors use) and drop such an id for a key that cannot read it; a cleared key still sees it. The judgement is memoised per request: one graph-node read and one document read per distinct precedent named, none for one the request already judged, and none for a `restricted` caller. Pack contents are unchanged.
- **A refused `evidence_ref` write no longer reveals that a pointer exists (#1057).** A different value on a node whose stored `evidence_ref` the caller cannot read now gets the unreadable wording a node with no pointer would get, not `node_evidence_ref_changed`. A caller that can read the document keeps the precise `changed` refusal, and sending the stored value back is still accepted. A caller who guesses the full stored id still has it accepted unread, the accepted posture of the `evidence.ingest` 409. A stored pointer to a promoted precedent is judged by the same precedent verdict as the reads, so a key that cannot read the precedent is not told the node "may not change" a pointer it cannot see. A `null` `evidence_ref` from a key that cannot read the stored pointer is accepted as the no-op a pointerless node gets (same reply on both), and the stored pointer is left as it was, on `entity.create`, `entity.update` and `observation.record`; a key that can read it is still refused.
- **A moved or renamed corpus file keeps its lifecycle state: archived and superseded documents stay withheld (#1132, item 2; serving change).** `ingest-corpus` re-keys a file whose bytes reappear under a new path, and the new row carried only this run's metadata, so a document retention had archived, or a reconcile verdict or `supersedes=` had stamped superseded, came back as current. A move now carries the stored `lifecycle` record whole onto the new parent row, under this run's metadata as an update merges it, and each chunk row takes the record of the old chunk with the same index (a move re-chunks the same bytes). Only that key is carried onto a chunk; its tags are rebuilt as before. `preserve_updated_at` stays `False` on the new row, because a new id is an insert and the flag is moot there. **Serving: a moved file that was archived or superseded stays withheld from a pack (reasons `archived`, `superseded`); before this it was served again as current.** A file that was current is served as before. The successor's `supersedes_doc_id` is not repointed (no seam writes it, and the vector row does not mirror it): it keeps naming the deleted id, and nothing that decides what is served reads it. A moved file that is itself a successor leaves its loser's `superseded_by` naming the old id; that case is unchanged and still open. A person-set label can still be lowered by a file's own frontmatter or an operator `--tag`, by design (item 1, unchanged). Holdout is untouched. See [`trellis ingest corpus`](docs/agent-guide/operations.md#trellis-ingest-corpus).
- **A feedback `pack_id` now has one stored form, and the readers that compared it raw read old rows the same way (#1130).** `trellis curate feedback` and `POST /feedback` always stripped `pack_id`; MCP `record_feedback`, `POST /packs/{pack_id}/feedback` and the SDK recorded it as given, so a padded id reached the JSONL row and the event and `analyze_effectiveness`, `analyze_advisory_effectiveness`, the quality-dimension evaluator and the advisory generator dropped the row where the learning join kept it. `PackFeedback.from_agent_signal` and `feedback.recording.record_feedback` now record the stripped id (a blank one is an absent one), and those four readers strip through `trellis.feedback.attribution.event_pack_id` before comparing, so feedback already recorded with a padded id counts. No pack changes; the holdout is untouched.
- **ArcadeDB edge writes re-run a transaction the server reports as never begun (#1118).** `Neo.ClientError.Transaction.TransactionNotFound` with the message `Transaction not begun` failed one racing bulk-versus-single edge write in a live-infra run. It is a `ClientError`, so the driver's managed retry does not re-run it; `upsert_edges_bulk` had no retry of its own and `upsert_edge` matched only the `EdgeClaim` duplicate-key shape of that code. Both now re-run the whole write, bounded at three attempts, on that exact code and message. A duplicate-key violation on the same code, any other `ClientError` and every non-ArcadeDB backend still raise at once. The failure did not reproduce in 103 loops (1,030 races) of the race check, so this is a fix by reading the retry paths, not by reproduction. A pack serves the same items either way.

## [0.11.1] - 2026-11-10

The first published release since 0.9.0. The v0.11.0 tag's publish run failed at
`mypy src/` and never reached PyPI, so 0.11.1 ships everything listed under 0.11.0,
0.10.1 and 0.10.0 below, plus this fix.

### Fixed

- **`schema_migrate` no longer indexes a `None` row when reading the stored schema version (#1244).** `_PostgresDb` read `cur.fetchone()[0]` without a check; it now returns `None` when the query yields no row. Behaviour is unchanged for a store that has a version row.
- **Type Check installs `.[dev,all]`, the same extras as the release workflow (#1244).** With `.[dev]` alone psycopg was not installed, mypy treated the cursor as `Any`, and the error above passed Type Check and failed the v0.10.0 and v0.11.0 publish runs instead. `make install-dev` and the setup line in `CLAUDE.md` now install the same extras.

## [0.11.0] - 2026-11-10

Tagged but not published: the publish run failed at `mypy src/` (see 0.11.1).
Neither 0.10.0 nor 0.10.1 reached PyPI either (0.10.1 was prepared but never
tagged), so 0.11.0 carries both sections below as well as this one.

**Upgrading:** the MCP server now runs on `fastmcp` 4 and `mcp` 2 (see Changed). A
health check that sends `ping` at protocol `2026-07-28` must use `server/discover`.

### Added

- **`trellis curate rejudge-withheld`: a sweep that re-judges memories reconcile-on-write stored under `egress_withheld` (#1134).** With the reconcile route not declared local, `save_memory` stores a pair with a side labelled above `internal` as a plain ADD marked `skipped` and nothing ever revisited it, so both rows stayed current. The sweep finds those memories from their `RECONCILE_DEGRADED` events, asks the egress gate again for each pair as it stands (a pair still not permitted stays pending, is counted and is not sent) and judges the rest with the existing `judge_reconcile`. The candidate is re-found through a MinHash index at the write path's threshold and filtered by the write path's own clearance test; the threshold matches but the seeded population can be wider, so the sweep may pick an older candidate the write path never saw. Verdicts go through the write path's seams, replace the `skipped` marker so a row is not judged twice, and emit `MEMORY_OP_JUDGED`: SUPERSEDE stale-marks the older row (never a delete), UPDATE links it, NOOP is recorded and stamps nothing, and a promoted precedent's row is never stamped. Report-only by default and it never calls the judge: it counts the pairs `--apply` would judge as `would_judge` (same name in the JSON and the text report), so it spends no model call and sends no text off-host; `--apply` judges and writes. A SUPERSEDE whose stamp raises takes its claim back to `skipped`, so the pair is found again. The exit code is non-zero only for an operational failure, identical in both formats. Not scheduled. Serving does not change until the sweep is run with `--apply`.
- **`trellis analyze session-repeats`: a read-only measurement of how often a session is re-served a near-duplicate sibling (#1208, last item; builds no fix).** Session dedup suppresses by item id and content hash, and MinHash semantic dedup collapses a cluster only within one pack, so a later pack of the same session can serve a different member of a cluster an earlier pack served. The command reads `PACK_ASSEMBLED` (held-out packs dropped, sectioned packs read through their item rows, packs without a session id ignored) and classifies each later-pack item against the session's earlier packs inside `--window-minutes` (default the session-dedup window) as an exact repeat, a near-duplicate sibling (the pack builder's own `SemanticDedupConfig` and excerpt cut), a chunk sibling, fresh, or unreadable (never guessed), with counts and estimated tokens per class, the near-duplicate share, and the top 5 sessions as counts under an opaque hash. The text report prints no session id, item id or document text; JSON carries item ids. It writes nothing with `--no-meta-trace`. Serving change: none.
- **A memory distilled by session capture inherits the strictest sensitivity label of the documents its session was served (#1227, refs #1135).** An unlabelled document reads `internal`, so a memory distilled from a session served a `confidential` document was served to a caller cleared only to `internal` and sent to a non-local enrichment or mining route. `worker capture-sessions` now computes the strictest label above `internal` over every item of every pack the session was served (same id union and chunk-to-parent resolution as the egress screen, one read shared with it) and stamps the memory before the write with `classified_by: ["session-inherit"]`, on every route; a local route still distils the session. Only the sensitivity is inherited, not `regulatory_tags`, and a stored label is never lowered. It fails closed: an item that cannot be judged stamps `restricted`, and a store that could not answer holds the session un-watermarked (`sessions_skipped_egress_unreadable`) rather than writing the memory unlabelled. A dry run reports and writes nothing. The capture report gains `memories_label_inherited` and `memories_label_inherited_by_level`, and a `labels inherited:` text line. Unchanged when nothing served is above `internal`. Memories already written are not restamped, and `get_items` / `get_file_context` reads are still not followed (#1151). `EgressGate.judge_served` is the new shared read.
- **A trace summary follows a cited document relabelled after its vector exists (#1208, follow-up to #1212; does not close it).** The pass never rewrites a summary whose trace has a vector, so labelling a cited document `confidential` later left the summary at its old label and served it to a caller who cannot read the document it digests. `worker embed-traces` now ends each pass (at most once per `restamp_interval`, one hour; at once after `--reset-watermark`; counted only under `--dry-run`) with a restamp sweep (`trellis_workers.trace_embed.restamp`) that raises a stored summary to the strictest label its citations now give, through the governed executor with an `embed="none"` handler. Raise only: a label a person set is never lowered (a person's label below the new one is raised in place), and a citation relabelled down leaves the stamp. The vector row stays and gets the new label mirrored. An unreadable citation is counted (`restamp_unreadable`) and retried, even beside a citation that would raise the summary, and makes the pass `partial` with a non-zero exit. The first sweep after upgrading runs at once over every stored summary; per sweep it reads each summary, its trace and every citation (N·k reads, nothing cached across summaries). Serving change: a summary whose cited document is relabelled upward is now withheld below the new label (`rejected_items`, reason `sensitivity`). Regulatory tags are not inherited (no gate reads them). `PACK_ASSEMBLED` and the holdout are untouched. The `restamped_at` key is additive in the watermark file (version stays 1). Also: `TraceSummaryIngestHandler._judgement` starts fail-closed instead of `None` (the old fallback branch was unreachable, proved by a mutant), and two test files move from a bare `CliRunner` to `IsolatedCliRunner`.
- **`GraphStore.create_node_if_absent`: a create that writes only if no version of the id is current.** It is the create-side partner of `update_node_if_current`, and returns whether it wrote. SQLite does it as one `INSERT ... SELECT ... WHERE NOT EXISTS`, Postgres as `INSERT ... ON CONFLICT (node_id) WHERE valid_to IS NULL DO NOTHING` against the unique current-version index, and the Bolt stores (Neo4j, ArcadeDB) as one Cypher statement. The Bolt engines enforce no uniqueness on a current version, so there two creators that both see no row and start together can both write; the contract suite pins that with `ATOMIC_CREATE_IF_ABSENT = False` on those two legs and runs the concurrent-creator case on SQLite and Postgres. Six new contract cases cover it; the Postgres and Bolt statements run in the live-infra contract legs, which the local suite deselects. The method is abstract on `GraphStore`, so an out-of-tree graph backend must now implement it.
- **`OpenLineageExtractor` Unity Catalog follow-ups: one node per table within a batch, `--unity-catalog-scope`, and honest skip counts (#1198, items 1-6 of the #1209 list; the placeholder race and the `uc_column` opt-in stay open).** (1) Before drafting, the extractor maps every resolved dataset's storage `(namespace, name)` to its table, and a mention of exactly that location with no Unity Catalog identity (a job that names the path, not the table) now lands on the table's placeholder too, wherever it falls in the batch, counted as `uc_storage_redirected`; a location that two mentions resolve to different tables stays on its storage-path node and is counted as `uc_storage_ambiguous`. The match is exact, with no case folding, and it covers one batch: the extractor is pure and does not read the store, so across batches the `openlineage_dataset` alias is the only link and nothing is redirected. On a store that holds older OpenLineage nodes for the same location, the alias stays bound to the old node (aliases bind if absent and never rebind), so a later alias lookup of the storage identity still returns the old node. (2) `trellis ingest openlineage` and `trellis extract refresh --type openlineage` take `--unity-catalog-scope`, passed to `OpenLineageExtractor(unity_catalog_scope=...)` and normalised as the catalog side normalises its namespace; the other `extract refresh` types refuse it, a blank or hostless value is refused (exit `2` on `ingest`, `1` on `extract refresh`, on both formats), and the JSON summary carries `unity_catalog_scope`. (3) A bare `unitycatalog://` namespace, primary or symlink, is counted as `uc_namespace_without_host`, not as an unparsed name. (4) An unreadable name is counted once per dataset, under its first unreadable place, and not at all when another identifier on the same dataset resolves. (6) A dataset whose primary namespace is the scope string a table id carries (`unity_catalog` by default, or the configured scope) is read as that table's identity, with placeholder semantics, because its verbatim id `dataset:unity_catalog:<name>` is a table's id and a full draft there would overwrite the catalog's record; its name is case-folded like any table's, and one that is not `catalog.schema.table` keeps its node and is counted as `uc_primary_unparsed`. Graph only; no pack-assembly change. See [Recipe 5](docs/agent-guide/source-modeling-cookbook.md#stable-identity).
- **`OpenLineageExtractor` joins a dataset that carries a Unity Catalog identity to its Unity Catalog table node (#1198, first item only).** Both extractors now build the table id, the case-folded and unquoted three-part name, the scope and the name-only placeholder properties through one helper (`trellis_workers.extract.unity_catalog_identity`), so they cannot drift. `OpenLineageExtractor` reads a table identity from the dataset's own `unitycatalog://<host>` namespace, from a `symlinks` identifier with such a namespace, or from a `TABLE` symlink in the fixed `unity-catalog` namespace that openlineage-spark **1.51.0 or later** puts on Databricks datasets (storage location as the primary id, the table only as the symlink). The scope for the last is the new `OpenLineageExtractor(unity_catalog_scope=...)`, default `unity_catalog`, which is what a Unity Catalog extractor with no namespace uses. A resolved dataset is written as a create-if-absent placeholder at the table's id (`stub`, name-only properties, and `physical_uri` when the scope has a host), with the storage identity as an `openlineage_dataset` alias and the lineage edges aimed at the table; dataset facets are not copied onto it. A name that is not exactly three non-empty parts is counted in `skipped_rows` (`uc_symlink_unparsed`, `uc_primary_unparsed`) and the dataset keeps its storage-path node. Datasets with no Unity Catalog identity are unchanged: verbatim, case-preserved ids (an `s3://` path keeps its exact case), same properties and facets, and jobs are untouched. **A Databricks team should leave the Unity Catalog export `namespace` unset, or pass the same value as `unity_catalog_scope`**, or the two extractors write different ids. **Existing OpenLineage nodes keep their storage-path ids and are not migrated:** a re-run adds the table node and edges beside them. A `unitycatalog://` scope is now normalised the same way on both sides (scheme and host lowercased, `:443` and a trailing `/` dropped, another port kept), so `UnityCatalog://Host:443/` and `unitycatalog://host` are one scope. A namespace that carried an explicit `:443` or an upper-case host therefore mints different ids than the unreleased extractor did a commit ago; nothing shipped under the old ones. Serving: graph nodes and edges change for OpenLineage datasets with a Unity Catalog identity; no pack-assembly code changes. `OpenLineageExtractor.version` is `0.2.0`.
- **`trellis admin install-hooks` and `trellis admin install-agent-rule`: the Claude Code hook set as one installable module.** A standard-library module (`trellis_cli.hooks`, console script `trellis-hook`) holds three hooks: a pre-work nudge (`UserPromptSubmit`, `SubagentStart`), a first-edit soft deny (`PreToolUse` on `Edit|Write|MultiEdit|NotebookEdit`) and a grading ask (`Stop`, `SubagentStop`, default 10 tool uses). They decide from the transcript Claude Code names on stdin and nothing else (no store, network or Trellis config), fail open on any error, a missing, oversized or slow transcript, or `TRELLIS_HOOKS_DISABLED=1`, never exit 2, and keep one-time state as empty marker files under `TRELLIS_HOOK_STATE_DIR`. The soft deny ships on for subagents (`--edit-deny subagents`; `all` adds the main session, `off` omits it); grading counts only `helpful_item_ids` and `unhelpful_item_ids` as attribution, so feedback without item ids does not silence the ask. The agent-facing text is new constants in `trellis_wire.loop_text` (`HOOK_PREWORK_NUDGE`, `HOOK_EDIT_DENY_REASON`, `HOOK_TRACE_ASK`, `HOOK_NOT_WARRANTED`, `hook_grading_ask`); no existing constant or golden changes, and `tests/unit/mcp/test_hook_text_claims.py` checks every call the text prints against the real tool signatures. `install-hooks` merges the entries into a `settings.json` idempotently (`--scope user|project` or `--settings PATH`, `--grading-threshold`, `--edit-deny`, `--dry-run`, `--uninstall`, `--format json`): foreign keys and hooks are preserved, our entries are found by their command, a malformed file is refused and left alone (exit 2), and a write is atomic with the previous content kept as `<file>.trellis-bak`. `install-agent-rule --agents-dir DIR` appends the agent rule to each `*.md` definition in a marker-delimited block (`--dry-run`, `--uninstall`, byte-exact removal). An install then uninstall of the hooks preserves the settings content, and the bytes only for a file already in the installer's layout (`json.dumps` with the detected indent): the first install re-renders the file, an empty `hooks` container that existed before is dropped, and `<file>.trellis-bak` holds the previous write only. A hook recognises a retrieval only from an MCP server whose registered name contains `trellis`; under another name the edit deny and the nudge fire and the grade ask never does. A transcript that is not a regular file (a named pipe, say) reads as unknown and is never opened, and a subagent id that already starts `agent-` also finds `<id>.jsonl`. The hooks raise retrieval rates, so a deployment that runs a holdout should install them at a window boundary; no pack, served item or existing text changes. See `docs/agent-guide/operations.md` and `docs/getting-started/integrate-your-agent.md`.
- **The retrieve / record / grade loop text has one source, and `TRELLIS_GRADING_TRAILER` (`grading_trailer`, off) adds a one-line grading hint to pack replies.** `trellis_wire.loop_text` holds the loop as named fragments and renders the MCP server instructions, the `system.md`, `claude-md.md` and `agent-rule.md` prompts, the `trellis-loop` skill and the pack footers (core and SDK). The shipped files are generated by `scripts/generate_loop_text.py` (`--check` exits 1 on drift) and `tests/unit/test_loop_text_generated.py` fails when one differs from the render. Every rendered surface, tool descriptions and the `get_context` / `search` / `get_items` replies included, is byte-identical to the build before the change, pinned by `tests/unit/mcp/test_loop_text_surfaces.py` against a golden captured from the old code. On, the knob appends `*Grade this pack: `record_feedback(pack_id="...", rating=..., helpful_item_ids=[...], unhelpful_item_ids=[...])`.*` to a pack reply (flat, index, sectioned, empty, and `get_items` given a well-formed `pack_id`); the line carries no caller text and a failure building it returns the reply unchanged. The minimal call (`pack_id` plus item ids, no rating) already worked on MCP, REST and the SDK and is now pinned by tests and documented; a call that cites only unhelpful ids and no rating still records `rating` 1.0, and changing that waits for the serving readout, so the trailer names `rating`. See `docs/agent-guide/operations.md`.
- **`UnityCatalogExtractor`: a deterministic extractor for a Databricks Unity Catalog JSON export, wired into `trellis extract refresh --type unity-catalog`.** Reads the catalogs, schemas and tables list responses (wrapper or bare list), `system.access.table_lineage` / `column_lineage` rows and a lineage-tracking response, from a file or a directory, and emits `uc_catalog`, `uc_schema`, `dataset` and structural-leaf `uc_column` entities with `contains` edges and downstream-to-upstream `depends_on` lineage. A table's id is shared with `OpenLineageExtractor` through one identity helper, so an OpenLineage dataset that carries the table's Unity Catalog identity lands on the same node (see the OpenLineage entry below). The namespace is part of every id: choose it before the first run. Pure and offline; output is sorted and byte-identical across input orders; a table, column, schema or catalog that the export names but does not hold (a lineage endpoint, or the parent of a record) is a name-only `stub` placeholder written with `if_absent`, so every edge joins two nodes, the Bolt stores accept it, and a partial run (tables only, lineage only) does not overwrite what a fuller run wrote (barring the race below), while the real record replaces a placeholder whole in either order (with one exception: in the read-then-write window a placeholder can replace a real record written concurrently, until the next run that holds the record, see the `EntityDraft.if_absent` entry); `system` and `__databricks_internal` are left out by default. A malformed export, input nested too deeply to read, and a bare column- or table-shaped record that is not a catalog are typed refusals with the same exit code on both formats. Recipe 5 of the source-modeling cookbook now describes what is built.
- **`UnityCatalogExtractor`: skipped rows are counted in the result, and column fan-out is bounded (`--max-columns-per-table`, default 200).** `ExtractionResult` gains an additive `skipped_rows` map (reason to count, `{}` by default). The extractor reports every input row it reads and does not use: `lineage_without_two_tables`, `column_lineage_without_two_columns`, `lineage_item_without_tableInfo`, `self_lineage`, `column_lineage_with_columns_off` and the two bounds below. `trellis extract refresh` prints it in text (`Skipped rows:`, only when non-zero) and in JSON (`skipped_rows`, always present), the exit code is the same on both formats, and the dispatcher adds the map to its existing `EXTRACTION_DISPATCHED` event only when it is non-empty, so a run with nothing skipped emits the payload it always did. It is not a new probe, and `trellis analyze health` does not read `EXTRACTION_DISPATCHED`; read `skipped_rows` from the refresh JSON. The table entity now carries `column_names`, its column names in position order, so a table can be found by a column with the DSL `contains` operator (`docs/design/adr-source-modeling-discipline.md` §2.2). Two bounds keep a very wide table from becoming thousands of nodes: at most `max_columns_per_table` `uc_column` nodes are minted from a table's own column list (default `DEFAULT_MAX_COLUMNS_PER_TABLE` = 200, in position order, chosen because the ADR names no number: an ordinary table stays whole and an outlier of several thousand columns is cut; the CLI option `--max-columns-per-table N` and `UnityCatalogExtractor(max_columns_per_table=N)` change it, and `N` below 1 is refused on both formats), counted as `columns_over_cap`; `column_names` holds at most `max(N, 1000)` names, counted as `column_names_over_limit`. `column_count` stays the full count. A column that column lineage names is always minted, as a placeholder if the table's record does not hold it, so no `depends_on` edge loses an end; a column the record holds past the cap is minted from its record (shown name and type, not a placeholder) and leaves the `columns_over_cap` count, so the count is only the columns no node stands for. The cap bounds the table's own column list, not lineage. A table at or under the cap gains `column_names` and nothing else, pinned by a test; because that key is new, the first rerun over a graph written by the previous release reports every table as changed. `alias.upsert` now reads `if_absent` as exactly `True`, as `entity.create` does (below), so a string `"false"` passed through MCP no longer leaves a binding in place. `--max-columns-per-table` is refused with the other extractor types. The cookbook's Recipe 5 and `docs/agent-guide/operations.md` describe both.
- **`EntityDraft.if_absent`: a create-if-absent for placeholder entities.** `entity.create` with `if_absent` true writes the node when its id is missing and leaves it alone when it exists: no write, no new version, no alias, no `ENTITY_CREATED` event (the executor still records `MUTATION_EXECUTED`, with a "left alone" message). It needs a caller-supplied `entity_id` and is refused without one (`entity_create_if_absent_needs_id`); the existing-precedent guard is not bypassed. `result_to_batch` forwards `if_absent` only when it is set, so a draft without it produces exactly the command it did before, and `entity.create` without it is the upsert it always was. The wire `trellis_wire.extract.EntityDraft` does not carry it. The check and the write are two steps (the graph store has no atomic insert-if-absent), so two writers racing on one missing id can both create it, and in that window a placeholder can replace a real record written concurrently, which stays missing until the next run that holds it. With `TRELLIS_KNOWLEDGE_LINK_OR_MINT` on, a draft's `alias.upsert` commands are separate commands and still run after a skipped create (they bind if absent and never rebind). The arg takes effect only when it is exactly `True`: see Changed.
- **`trellis worker distill-precedents-local`: local-model precedent distill and merge as logged judged ops (dry run by default, candidates still never served).** Two router consumers, `precedent_distill` and `precedent_merge`, refuse any route not declared `local: true` (`route_not_local`, typed, counted, no call made) and run the egress gate. `precedent.distill` (`precedent-distill/v1`) takes a trace the deterministic tier does not cover and returns `local_model` records through a strict JSON parse (anything else is `unparsed`, never repaired); `precedent.merge` pairs candidates by intent family and trigger or entity overlap and, on a `same` verdict, records a new candidate whose evidence is the union and whose additive `evidence.merged_from` names both parents, never deleting or rewriting a recorded one. Each model call emits one leak-safe `MEMORY_OP_JUDGED` event in dry-run and `--apply` alike (`distillation`, or `reconciliation` for a pair). `precedent.candidate` now accepts a `local_model` record only from this command's `requested_by` and only when the event log holds the judged op that produced it (`distillation`/`lesson` about the cited trace, or `reconciliation`/`same` about the merged pair), because `requested_by` is a caller-set string on MCP and REST; the lookup is keyed by subject and source, and the refusal quotes no record text. The merge pool is the newest 200 recorded candidates, reported as `merge_pool: {read, limit, truncated}`. Judged `trace` and `precedent_pair` subjects read as `unservable`, not `never_served`. The egress gate is defence in depth behind the locality check and does not fire on a local route. An empty `merged_from` is left out of the id hash, so no existing candidate id changes.
- **`trellis worker distill-advisory-precedents`: stored `ANTI_PATTERN` advisories as candidate precedents (recorded, never served).** A pure mapper (`trellis.learning.advisory_candidates`) turns one stored advisory into at most one `PrecedentRecord` at the `deterministic` tier: `advisory_anti_pattern` gives an `avoid` on an item whose packs succeeded less often than the packs without it. `APPROACH` advisories are not mapped, because they are a retrieval-axis association, not an agent lesson. `because` states the counts as an association, not a cause; evidence carries the advisory id and the pack ids it cites, and confidence is capped at 0.5. Suppressed and retired advisories, other categories (`APPROACH` included) and advisories without a subject, a pack pointer or a usable effect are skipped with a counted reason. The command is a dry run by default (counts and ids only, no advisory text) and `--apply` records through the governed `precedent.candidate` operation; it is not wired into any nightly script. A finding already recorded under another id (the same advisory with moved counts) counts as `finding_recorded`, not as new. `PrecedentEvidence` gains `advisory_ids`, hashed into the candidate id only once it is non-empty, so every existing candidate keeps its id. `trellis curate evaluate-precedent-gate` adds `stage1.advisory_source` beside the trace source's counts, whose keys are unchanged; the advisory source reads every stored advisory, so `--days` does not bound it (the text report says so and warns when the advisory file loaded only in part). Advisory generation, storage and serving are untouched. See `docs/design/adr-precedent-record.md`, "Advisory source".
- **`TRELLIS_KNOWLEDGE_LINK_OR_MINT` (`knowledge_link_or_mint`, off): `save_knowledge` mints a missing `domain:<slug>` node and attaches to a same-named note, and extractors bind external identities as aliases.** On, `save_knowledge` mints the domain node through the executor (type `Concept`, slug from `normalize_slug`) and links `appliesTo`; a note whose normalised name already resolves to a current note of the same type gets one `entity.update` that appends the new evidence document (and sets `evidence_ref` if the node has none) instead of a duplicate node, and writes none of the caller's properties; `relates_to` also resolves a raw id through the `dbt`, `openlineage_dataset`, `openlineage_job` and `unity_catalog` aliases (or `<source_system>:<raw_id>`; Unity Catalog ids are matched case-insensitively and unquoted, bound and looked up through one function, `normalize_alias_raw_id`); and an unresolvable reference is reported by count and position, never echoed. `EntityDraft.aliases` and `EntityRule.alias_source_system` let `result_to_batch(..., bind_identity=True)` emit bind-if-absent, never-rebound `alias.upsert` commands (dbt `unique_id`, OpenLineage `namespace/name`, any Unity Catalog `catalog.schema.table`) and pass the result's tier on each edge as `extractor_tier`; `alias.upsert` gains an opt-in `require_entity`, and `link.create` forwards an `extractor_tier` arg when one is given. A `domain:` prefix on a domain value is stripped before the slug is taken and another namespace prefix mints nothing; the mint is keyed by the domain id and never replaces an existing node; a resolved `relates_to` is reported by position, not echoed. Off, every write and reply is byte-identical to before, pinned by a differential golden. A minted domain node changes graph seeding, so the default stays off until the serving readout; see `docs/design/adr-knowledge-link-or-mint.md`.
- **`trellis curate evaluate-precedent-gate` and a pure stage-2 activation test (report only).** The precedent gate becomes two stages: stage 1 mints a candidate when it is new (dedup only), and stage 2 activates a target when it has at least 3 helpful citations, fewer unhelpful than helpful, at least 2 distinct helpful sessions, a within-pack permutation P below 0.05 and a lift of at least 1.2 over its pack baseline. The permutation null shuffles the helpful labels within each pack, so pack sizes and citation counts are fixed and a target is not credited for sitting in small, heavily cited packs; it has a fixed seed and a generator of its own. The command runs the distiller dry over the window's traces (would-mint, duplicates, by rule, skips and drops) and tests the same candidates `auto-promote-candidates` evaluates, reporting each gate's pass count, the overlap, per-criterion attrition and the two gates' differences, plus `candidates_recorded` and `candidates_with_servings` (recorded candidates are never served, so the second is expected to be 0). Held-out packs and the feedback naming them reach no count and the output says how many were dropped; a capped scan is stated; the output is counts and candidate ids only. It serves, promotes, demotes and writes nothing, and emits no event. The criterion is an experiment: see `docs/design/adr-precedent-record.md`, "Stage 2 activation criteria". Also `trellis worker distill-precedents` now reports `dropped` counters for over-long entity ids and for failed approaches beyond the cap; an `avoid` whose shown arguments equal the working call's names the first differing key; integral floats compare equal to integers; a trace whose arguments cannot be encoded is skipped as `invalid_record` instead of raising; and the candidate id now hashes the record's model dump, so a field added to the record changes the id without a hand-kept list. Ids of records with today's fields are unchanged.
- **`trellis admin migrate`, Postgres in `trellis admin backup`, and a team compose deployment.** `trellis admin migrate` reports each store's schema version, the version this build targets and the steps pending, and writes nothing; `--apply` records the baseline for a store that has no record and runs its pending steps, each step and its version row in one transaction (a failed step leaves the store at the version it had), and a second `--apply` changes nothing. A store with no record is read from its table shape as version 1. It is explicit only: no store open, in the CLI, the API or the MCP server, records a version or runs a step (pinned on every opening surface, and by a source scan that lets only the migrator and its command name it), the version table `trellis_schema_migrations` exists only after a first `--apply`, and the existing schema-fingerprint check is unchanged. The report is the default (there is no `--dry-run`), the exit code does not depend on `--format`, and `--apply` records a meta-Activity unless `--no-meta-trace`. `migrate-graph` and `migrate-provenance` still move data and are untouched. `trellis admin backup` now dumps each distinct Postgres database (`postgres` and `pgvector` backends) with `pg_dump --format=custom` to `OUTPUT/postgres/postgres-<planes>.dump`: the connection string reaches `pg_dump` through libpq environment variables, never its argument list, and the password is not printed, logged or written to the manifest. The string is parsed by libpq's own parser (`psycopg.conninfo.conninfo_to_dict`, so an unencoded `?` or `#` in a password, quoting and multi-host URIs mean what they mean to a connection; it needs `psycopg`, which the `cloud` extra installs), a parameter the command cannot pass on is refused by name and never by value, every secret-bearing parameter (`password`, `sslpassword`) is redacted from `pg_dump`'s error text, the child's environment carries no inherited `PG*` variable (so a stray `PGHOSTADDR`, `PGSERVICE` or `PGOPTIONS` cannot redirect the dump), and a dump that runs longer than an hour is killed and reported `failed` with reason `timeout`. A missing `pg_dump` is its own status, `tool_missing` (exit 5), not `skipped` or `failed`; `--skip-postgres` leaves the Postgres stores out on purpose (status `skipped`, reason `skip_postgres_flag`, no dump attempted) and that choice alone does not make the run incomplete or an error, while a skipped neo4j graph or a non-empty local blob directory still does. In `trellis admin migrate`, a Postgres store reads `absent` when none of its own tables exist (the stores of one plane share a database, so another store's tables no longer make an empty one look `unrecognized`), and its report runs in a read-only transaction. A team compose deployment ships in `docs/deployment/` (`docker-compose.team.yml`, `config.team.yaml`, `.env.example`, `team-compose.md`): Postgres with pgvector, the API and the MCP server behind required API keys, with the backup, restore, migrate and upgrade steps. Its compose file is checked with `docker compose config`, which CI does not run. See `docs/agent-guide/operations.md`, "`trellis admin migrate`" and "`trellis admin backup`".
- **`PrecedentRecord`, a deterministic trace distiller and `trellis worker distill-precedents` (candidates are recorded, never served).** A precedent becomes a structured lesson (`situation`, `action` do/avoid, `because`, `evidence`, `confidence`, `provenance_tier`, `distiller_version`, `lifecycle: candidate`, every text field bounded) filled by a pure distiller over one trace: a failed step followed by a success of the same step gives an `avoid` and a `do`, a failed or partial outcome with a summary gives an `avoid`, a smooth run gives nothing, and a candidate that only restates the intent is skipped with a reason. A failed step whose arguments equal the step that worked is a transient retry and gives no `avoid` (skipped as `transient_retry`); each distinct failed approach gives one `avoid`; a trace whose records fail the schema's bounds is skipped as `invalid_record` instead of stopping the run. A candidate id hashes a canonical encoding of the record's evidence and content, so a forged record cannot take the id of a real one, and the governed operation records only the `deterministic` provenance tier for now. The new governed operation `precedent.candidate` emits exactly one `PRECEDENT_CANDIDATE_MINED` event and writes to no document, graph or vector store; its idempotency key is the candidate id, so a rerun records nothing new. The command is a dry run by default (counts and ids only, no trace text) and `--apply` records; it is not wired into any nightly script. No pack, `get_lessons`, route or promotion read serves a candidate, because each asks for `PRECEDENT_PROMOTED` rows (pinned by tests). Promotion code is untouched and activation is deferred. See `docs/design/adr-precedent-record.md`.
- **`trellis analyze intent-families`: an offline relabel of served packs under a software-work family set (measurement only).** An ordered, deterministic, word-boundary rule set (`review`, `bugfix`, `performance`, `refactor`, `investigate`, `data`, `docs`, `maintenance`, `ops`, `test`, `feature`, `design`, fallback `general`; the first match wins and names its rule id, past tenses land with the bare verb, and the bare nouns `dependency`, `upgrade`, `plan`, `error` and `failure` are not keywords, only phrases that name the work such as "update dependencies" or "errors in") is overridable per deployment under `retrieval.intent_families` in `config.yaml`, and a malformed block raises `ConfigError` instead of reading as the defaults; the error names a position or a count and never a value or a key you typed, and a block is capped at 500 rules and 50 keywords per rule and compiled once. The report gives, per new family, packs, graded packs, helpful and unhelpful citations, a helpful rate with a pack-cluster bootstrap 95% interval (`interval_method: "pack_bootstrap_95"`; withheld, with a stated reason, below 20 graded packs), the mean pack rating and the top rule ids, plus the fallback share and a legacy-by-new cross-tab. Citations join as `analyze value` joins them: a cited id counts only if the pack served it, helpful wins over unhelpful, and ids the pack never served are counted apart as `cited_not_served`; sectioned packs without rows are counted as `sectioned_packs_excluded`. It prints no intent text, drops held-out packs, and exits the same on every `--format`; also `GET /api/v1/analyze/intent-families`. `normalize_intent_family` and everything that calls it are unchanged, and an import-graph test keeps serving and learning from importing the new module, its command or its route, or naming its config key. `StoreRegistry.retrieval_config` now returns a deep copy. See `docs/agent-guide/operations.md`, "`trellis analyze intent-families`".
- **`trellis analyze replay --entity-requires-description` and `--min-distinct-words N`: two
  removal-only replay arms that price withholding title-only stubs.** Each reports served, removed
  and `unresolved` servings and tokens, split helpful / unhelpful / unjudged per `(pack_id, item_id)`
  like `--class-prior`, and combines with it. Neither predicate is recorded in `PACK_ASSEMBLED`, so
  the stores answer: a graph entity is judged as served, its node read from the graph's version
  history at the pack's `occurred_at` (a stub that gained a description later is still a stub, and a
  node hard-deleted or minted after the serving is `unresolved`), while the word arm reads a document
  as it is now, since the document store keeps no history. The report's `judged_on` and notes say
  which; a scan that hit its limit says so too. A refusal names the CLI flags. Replay only: serving
  is unchanged and a default `ReplayPolicy` replays byte-identically.

- **`analyze value` reports implicit signals and disclosure tiers, report-only.** An `implicit` block adds items fetched through `get_items` (joined by pack and item, every unjoined fetch counted by reason), the fetched-and-unjudged tokens, P(helpful | fetched) beside the base rate (withheld below 30 fetched-and-graded servings) and packs re-retrieved in the same session within 30 minutes, a weak pack-level hint. A `by_tier` block splits served tokens into `body`, `pointer` and `unknown`, read from what the pack recorded and never inferred from rank. Neither feeds the useful-token fraction, `analyze trend` or any demotion path; every existing field is unchanged. Also in `GET /api/v1/analyze/value`.
- **`trellis analyze pack-judge`: an offline relevance judge for served pack items, and a
  calibration report against agent feedback (shadow only).** The judge phase (`--out`) asks a
  model, built through the `llm:` router as the new `pack_judge` consumer so any
  OpenAI-compatible `base_url` works, whether each item in the window's non-held-out packs
  helps its intent, and appends one id-and-label JSONL row per `(pack_id, item_id)` (no intent
  or item text; resumable by pair, prompt version and model; nothing written to any store).
  The calibrate phase (`--judged`) joins those rows to `FEEDBACK_RECORDED` through the typed
  pack-row reader and reports the confusion matrix, overall and unhelpful-side agreement,
  Cohen's kappa, coverage and the judge-implied useful-token fraction beside the agent-graded
  lower bound, refusing below 30 graded items, and printing no kappa when fewer than 30 of
  them are items the judge committed on (`unsure` is left out of kappa). Nothing it writes
  feeds serving, tags, demotion or promotion. On a route not declared `local`, a pack that
  served a withheld or unreadable document is withheld whole (every item
  `unjudgeable: pack_egress_withheld`, none sent), since the intent sent beside any item
  would name it. An `unjudgeable` pair is asked about again on the next run, and a route that
  names no model needs `--model-id` (exit `2`). See `docs/agent-guide/operations.md`,
  "`trellis analyze pack-judge`".
- **`trellis analyze trend` reports the loop week by week.** One read-only row per ISO week (`--weeks` 1 to 26, optional `--until`; the current week is marked `partial`), composed from the existing readers: pack value, serve attribution, judged outcomes, capture rejection rate and retrieval adoption, plus a follow-up retrieval rate with the `retrieval_phase` mix and the precedents served under `precedent://learning/`. `builds[]` splits the series at `write_provenance` changes (a null commit stays null) and a graph-shape row gives the semantic-edge and isolated-node shares. Held-out packs are dropped, the holdout outcome is never read, and a scan that hits its cap marks the week `truncated` and exits 5. JSON, a Rich table and `--format markdown`; also `GET /api/v1/analyze/trend`. The windowed readers gained optional `since`/`until` with unchanged defaults.
- **`get_lessons` can emit a gradable `PACK_ASSEMBLED`, behind `TRELLIS_GET_LESSONS_PACK_EVENT`
  (default off).** With the knob on, a call that serves lessons writes one event
  (`surface: "get_lessons"`, `injected_items[]` for the served precedents) and its reply ends
  with the `pack_id` and served ids so `record_feedback` can name them. The event is never
  drawn for the pack holdout (no `holdout` key, `variants: {}`), and the knob reads as off
  while `TRELLIS_PACK_HOLDOUT_RATE` is above zero. Off, the reply is unchanged and nothing is
  written. Also settable as `get_lessons_pack_event`.

- **`trellis analyze health` reports whether agents retrieve at all.** A new `retrieval`
  section (`--format json` key `retrieval`) counts the sessions the capture sweep parsed in
  the window and how many of them were served at least one pack, from the
  `CAPTURE_SESSION_PACKS` events the sweep already writes; it adds no probe and no setting.
  Below 10 captured sessions it reports `insufficient_data` and withholds the rate, and never
  warns; at or above 10 it turns `warn`, with a named reason, when fewer than half of them
  retrieved. Exit codes are unchanged. See `docs/agent-guide/operations.md`, "Retrieval
  adoption in `trellis analyze health`".
- **Every `PACK_ASSEMBLED` row now names the experiment arm it was assembled under.** A new
  `variants` key, a `{experiment: arm}` mapping on both the flat and the sectioned payload,
  lets a reader tell which arm of each running serving experiment produced a pack once
  several run at once. Today the only experiment is the pack holdout: `{"pack_holdout":
  "held_out"}` or `{"pack_holdout": "served"}` while `TRELLIS_PACK_HOLDOUT_RATE` is above
  `0`, and `{}` at `0`. It restates the holdout draw and takes none of its own: pack items,
  order, rendered text, budget and the draw itself are unchanged, and later flags register in
  `trellis.core.variants.active_variants`. Documented in `docs/agent-guide/operations.md`.

- **The pack-holdout outcome can be sealed until a pre-registered horizon, by code.**
  `TRELLIS_HOLDOUT_READOUT_AFTER` (an ISO-8601 date or timestamp, UTC when naive; unset
  means no gate) makes every surface that computes an outcome-derived holdout figure refuse
  until that instant: `trellis analyze holdout` (`--by-commit` included) exits `3` with
  `status: "refused"`, the horizon and a pointer to `--operational` (the same exit in text and
  json), and `GET /api/v1/analyze/holdout` answers `409` `holdout_readout_sealed`, which the
  Reports tab shows as its failure text. The gate, `require_readout_open()`, sits in
  `trellis.analyze.holdout_gate` and runs before any event is read, so the refusal carries the
  horizon and nothing about the arms, and it writes no event. A malformed value fails closed
  (`ConfigError`: exit `5`, REST `409` `config_error`). `trellis analyze holdout --operational`
  is never sealed. Surfaces call `analyze_holdout_gated`;
  `tests/unit/analyze/test_holdout_gate_rule.py` fails when a surface reaches the outcome
  around it. No computed figure changes. A new
  [decision matrix](docs/design/holdout-decision-matrix.md) says what each result commits the
  project to.

### Changed
- **The MCP server accepts protocol revision `2026-07-28`; the dependency floors move to `fastmcp>=4.0,<5.0` and `mcp>=2.0,<3.0` (#1243).** claude.ai sends `Mcp-Protocol-Version: 2026-07-28`, and `mcp` 1.x refused every such request with HTTP 400 `Unsupported protocol version` before it reached a tool, so a `save_memory` call from claude.ai with no retry was lost. `mcp` 2.0 is the first release that accepts the revision and `fastmcp` 4.0 the first on `mcp` 2. `2025-11-25` clients (`initialize`, then calls) are unchanged. At `2026-07-28` the transport is stateless, every request carries `params._meta` with the protocol version and client capabilities and an `Mcp-Method` header, and `ping` is not a method (it answers `-32601`): use `server/discover` as the liveness probe. Tool auth is unchanged: the same bearer keys, the same `trellis_scope` check per tool, `401` without a key. One wire change: the `public_read_busy` refusal raised by the middleware now reaches the client as a JSON-RPC error with code `PUBLIC_READ_BUSY` and `data` (`reason`, `retry_after_seconds`), instead of `isError` tool text; the message text is the same. Code that imported `McpError` from `mcp.shared.exceptions` must use `MCPError` (`MCPError.from_error_data(ErrorData(...))` for the old shape). The lock also drops `keyring` and `matplotlib` and adds `starlette` 1.x through fastmcp's own dependencies. `tests/unit/mcp/test_protocol_version_2026_07_28.py` drives the HTTP app at both revisions.

- **`trellis extract refresh` prints skipped-row counts by reason with no total (#1198).** The `uc_storage_redirected` and `uc_storage_ambiguous` reasons count rows written to the table, not skips, and one mention can count under two reasons, so a sum misread a fully redirected batch as all skipped. The JSON `skipped_rows` map is unchanged. The cookbook now says to pass `--unity-catalog-scope` whenever the Unity Catalog export set a `namespace`, since a dataset whose namespace equals the export's lands as a full draft on the table id without being counted.
- **A document labelled above `internal` is no longer sent to an embedder unless `embeddings.local: true` declares it local (#1133).** The same predicate and failing-closed gate that chat and generate routes use now stand in front of every embed of stored content: the ingest hook (`save_memory`, `ingest`, the evidence, precedent and redaction writers, `ingest-corpus`, `ingest-conversations`), the evidence handler's strict mode, `worker embed-traces` and `admin reindex-vectors`. A trace summary carries no label of its own, so the worker and `reindex-vectors --force` judge it by the documents its trace cites in `evidence_used` (as precedent mining does): one cited document labelled above `internal` keeps the summary off the embedder, and one that could not be read holds the worker's cursor (`partial`). A withheld document is stored with no vector row, so keyword and graph retrieval still find it and only the semantic axis cannot (a trace withheld on its citations stores no summary at all); a chunk is judged by its parent. The skip is counted: an `embed.withheld` event for an inline write (read by `trellis analyze health`), and a per-job count (`skipped_egress_withheld` / `skipped_egress_unreadable`, `embed_skipped_egress_*` for the corpus sync reports), with a store that could not answer kept apart from a label that said no. The declaration is config only (`embeddings: {local: true}`, validated as an `llm:` route's `local` is); the block has no environment overrides and the setting is not write behaviour. Query embedding of a caller's intent is not gated, and a vector row written before a relabel is not removed. **Serving:** this changes what a pack can serve only on a deployment whose embedder is not declared local and that holds labelled documents; a deployment that declares `local: true` is unchanged. **Rollout:** a deployment that runs a local embedder without declaring it will stop embedding its labelled documents after upgrading; add `local: true` to its `embeddings:` block before pulling. `build_vector_row` now requires an `egress=` gate. See [Keeping labelled content off a hosted model](docs/agent-guide/operations.md#embedding).
- **`record_feedback` with neither `rating` nor `success` derives the rating from the cited ids instead of recording a success (#1194).** The MCP tool, `POST /packs/{pack_id}/feedback` and `TrellisClient.record_feedback` used to record `success: true`, `rating: 1.0` for any such call, including one citing only `unhelpful_item_ids`. The rating is now the helpful share of the named pack items (`len(helpful) / (len(helpful) + len(unhelpful))`, distinct ids), and `success` follows from it through `SUCCESS_RATING_THRESHOLD` (0.5): unhelpful-only is `0.0` and a failure, one helpful and one unhelpful is `0.5` and a success, helpful-only is `1.0`. `followed_advisory_ids` and `ignored_item_ids` do not count in the share. A derived rating is marked `rating_derived: true` in the `FEEDBACK_RECORDED` payload and the `pack_feedback.jsonl` row (the key is absent otherwise) and survives `trellis admin reconcile-feedback`; the MCP reply says "derived from the cited ids". An explicit `rating` or `success` is recorded as sent, with no marker. A call naming no pack item (bare, or advisory-only) has nothing to derive from and keeps recording a success. `PackFeedbackRequest` and `PackFeedbackResponse` are unchanged, so an older SDK is unaffected. Pack contents, order and text are unchanged; the change moves the `success` and `rating` of `FEEDBACK_RECORDED` events for calls that omitted both.
- **`get_items` echoes `pack_id` into its markdown header only when it is a well-formed pack id.** The value comes from the caller and was copied unchanged, so a newline or a link rendered as markdown. A malformed id is now left out of the header (the fetch is not refused); `trellis_wire.loop_text.is_pack_id` is the test the grading trailer already applied.
- **`entity.create` reads `if_absent` as exactly `True`.** The check was truthiness, so the string `"false"` (MCP `execute_mutation` passes args through unchanged) suppressed a write. It is now `command.args.get("if_absent") is True`: `"false"`, `"true"`, `0` and `1` all take the ordinary upsert, tested for each. `result_to_batch` still sets it only to `True`, so extraction is unchanged. The alias handler's own `if_absent` argument was left truthy here and is made exact in the Unity Catalog follow-up above.
- **`UnityCatalogExtractor` no longer sets `allow_structural_leaf` on `uc_column`.** `uc_column` is not in `ENTITY_TYPE_ANTI_PATTERNS`, so the opt-in did nothing; the column is still a `node_role="structural"` leaf and no entity, edge or id changes.
- **Cookbook and CHANGELOG corrected on three points.** A placeholder can replace a real record written concurrently in the read-then-write window, until the next run that holds the record; with link-or-mint on the draft's alias upsert still runs after a skipped create; and `physical_uri` and every other property are last-writer-wins between the Unity Catalog and OpenLineage extractors when both write one node. The OpenLineage id re-key and a conditional store write that closes the race stay open under #1198.
- **`trellis admin backup` no longer reports a Postgres or pgvector store as `skipped`.** It is dumped, `failed` (no DSN, or the dump broke) or `tool_missing` (no `pg_dump` on `PATH`); the last two make the backup exit 5. Stores on other non-SQLite backends (`neo4j`, `arcadedb`) are still `skipped`. The schema-fingerprint mismatch message no longer says "there is no migration command": it says no command converts the store and that `trellis admin migrate` applies the steps a build ships but does not clear the mismatch.
- **`trellis.mcp.server` is split by tool family, behind a façade.** The 5,500-line `server.py` became `mcp/boundary.py`, `rejections.py`, `app.py`, `wiring.py` and `mcp/tools/` (ten modules, none over about 1,030 lines); `server.py` keeps `main`, signal handling and the re-exports, so nearly every name still imports from it (the registry and extractor state, which a function rebinds, and the two `_build_llm_client*` builders now live on `wiring` only), and the 18 tools list in the same order with the same schemas. A move only; a test that patches a server name now patches the module that reads it, and moved code logs under its new module's name.

- **`trellis.mutate.handlers` is a package, one submodule per handler family.** The 5,400-line
  `handlers.py` became `mutate/handlers/` (`precedent`, `classify_rules`, `graph`, `redaction`,
  `retention_handlers`, `factories` and seven smaller modules, plus `_common` for the helpers
  two families share). Every name the module exposed still imports from `trellis.mutate.handlers`,
  pinned by a surface test. A move only: no handler, signature, event payload or class name
  changed. A test that patches a handler-module name now patches the submodule that uses it.

- **The seven pack-size, excerpt and disclosure knob resolvers live in `trellis.core.knobs`.**
  `get_context_max_tokens`, `get_context_max_items`, `search_max_tokens`,
  `rest_pack_max_items`, `rest_pack_max_tokens`, `disclosure_body_items` and
  `excerpt_max_chars` were resolved by private functions in the MCP server, the REST retrieve
  route and `builder_factory`, and the settings route imported the MCP server's private ones to
  report them. All of them are now public `resolve_*` functions in one module that every caller
  imports, and a test fails if a `trellis_api` module reaches a private name in
  `trellis.mcp.server`. No behaviour change: same env vars, settings keys, defaults, resolved
  values and warning event names, and no pack serves differently.

- **One typed reader for a pack's served rows and for a feedback row.**
  `trellis.feedback.pack_rows` reads `PACK_ASSEMBLED.injected_items[]`
  (`iter_served_rows`, `served_rows_from_payload`, `has_served_rows`, yielding
  `ServedRow`) and both `FEEDBACK_RECORDED` families (`feedback_row`,
  `iter_feedback_rows`, yielding `FeedbackRow`; the governed family's attribution
  fields are empty, never invented). The two policies every hand-written reader had
  to decide, whether to skip a sectioned pack and whether to drop a held-out one, are
  required keyword arguments with no default. Pack telemetry, the learning join, the
  precedent evidence gate, the judged-outcome serving index, pack-value, pack replay,
  write-health and the explore route's attributable test now read through it. Reader
  side only: every migrated caller states the policy it already had, so no output
  changes for a payload the writers emit, and serving is untouched. A payload from
  outside the writers can differ in one narrow way: a value of the wrong type in a
  typed field (a non-string `strategy_source`, say) reads as absent rather than being
  passed through. `tests/unit/test_injected_items_reader_rule.py` fails on a new
  hand-written read of `injected_items` outside a short allowlist.

### Fixed

- **A restamp write whose citation becomes unreadable mid-write no longer leaves the summary `restricted` for good (#1208, item 3; refs, does not close it).** The restamp sweep judges a stored trace summary's citations, then raises it through `TraceSummaryIngestHandler`, which judges them again inside the write. If a citation became unreadable between the two reads, the handler failed closed and stamped `restricted`, and a raise-only sweep never lowers a label, so the summary stayed `restricted` although the sweep had justified only the label it read. In `embed="none"` mode (the restamp's handler) an unreadable re-read now keeps the label the sweep judged: `_label_for_write` returns the metadata the sweep passed (already stricter than the stored label, never lowered, and a label a person set above it still refuses the write) and the result carries a `restamp_citations_unreadable` warning. The sweep counts that summary under `restamp_unreadable` as well as `restamp_raised`, so the pass is `partial` and the next sweep re-judges it; a citation raised in between is caught there, because a sweep only raises. When the re-read is clean the handler's own, fresher verdict wins, as before. The first write and the pass (`embed="strict"`) still stamp `restricted` for an unreadable citation, because the pass's retry replaces that stamp. A refused raise (for example a person labelled the summary above the sweep's label in between) stays `restamp_failed`, with a `failures` entry. Serving: unchanged in normal operation; in the race window only, a summary is written at the label its citations justified when the sweep read them instead of `restricted`. `judgement_unreadable` is the one predicate the sweep and the handler share. `PACK_ASSEMBLED` and the holdout are untouched.
- **Pack-tool set pins and a long grade line (#1205 follow-ups listed in #1208; no serving change, no change to what the pack holdout counts).** (1) Session capture's `_PACK_TOOLS` is pinned to the server's tagged pack-returning tools, like the hooks' `PACK_TOOLS`: `tests/unit/mcp/test_hook_text_claims.py` fails unless it equals the tagged set less `get_lessons`, which it leaves out on purpose. Recognising `get_lessons` replies there would raise a session join's `retrieval_results` (and, with `TRELLIS_GET_LESSONS_PACK_EVENT` on, `pack_ids_unparsed`, because the footer is not read), and `analyze holdout` sorts sessions by those counters, so it waits for the readout. (2) The claims test no longer trusts the tag alone: it calls every registered tool through the in-memory client and fails when a tool whose reply prints a `**pack_id:**` line is untagged; it found none today. (3) The Stop hook no longer asks again about a pack that a `record_feedback` call over `MAX_LINE_BYTES` had graded: the line is still never parsed, but its first bytes, already read, are checked for the call and its `pack_id`, and the call is applied as a grade (`TranscriptFacts.skipped_feedback_calls` counts them). An over-long grade whose result errored is taken as made, a quieter hook rather than a repeated ask.
- **`save_knowledge(supersedes=N)` leaves a trace-summary evidence document alone instead of stamping `N` and then failing (#1076 residual; no serving change on a deployment without `trace-summary:` rows).** When `N`'s `evidence_ref` named a row under the trace embed worker's `trace-summary:` prefix (which `save_knowledge` accepts), the plan found nothing wrong, `N` was stamped, and the stamp on the summary row was then refused by the reserved-prefix write guard. The call raised `failed to supersede trace-summary:...; supersession applied: N; no entity was created; re-send the same call to finish`, and every re-send failed the same way while `N` stayed withheld. The supersession plan now treats that document as a skip, like a chunked one: `N` is stamped, the summary row is not touched, and the reply says `Evidence document trace-summary:... left unchanged (it belongs to the trace embed worker)`. The skip is read on the id alone, before the lookup, so it does not depend on whether the row exists. The write guard is unchanged: a caller still cannot write or stamp a `trace-summary:` row, and `save_memory(supersedes=...)` still refuses such a target. Where trace-summary rows exist, `N` is withheld in favour of its successor and the worker's summary stays servable; nothing else a pack serves changes.
- **Trace-embed residuals (#1208, no serving change): a blank trace no longer pins a retry-list slot, a symlink loop at the watermark path no longer escapes `save()`, and three knob descriptions stop citing the serving freeze.** (1) A trace that renders to nothing even with step errors on (a blank intent, no outcome summary and no step errors, which `ingest trace` stores because `Trace.intent` has no minimum length) kept a retry-list slot for ever, so every pass reported `retry_pending` and exited 1. No setting and no later pass can change what it renders to, since the renderer reads only the immutable trace, so the pass now counts it under `skipped_empty` once and moves the cursor past it; an existing list that holds one loses it on the first pass. A trace that is empty only because of `--no-step-errors` stays listed, as before. The report keys and the watermark bytes are unchanged. (2) `atomic_write_text` called `Path.resolve()`, which raises `RuntimeError` for a looping symlink before Python 3.13, and that escaped the watermark's `except OSError`. It now raises `OSError` (`ELOOP`) with the message and the cause kept, for every caller (the watermark, the policy store, the advisory store). (3) `TRELLIS_KNOWLEDGE_LINK_OR_MINT` and `TRELLIS_GRADING_TRAILER` said to leave the knob off "until the serving freeze lifts", in `write_config.py` and in the settings registry text that the settings surfaces show. The freeze lifted on 2026-11-05; both now say the knob is off by default and why. Defaults and behaviour are unchanged.
- **Trace-embed follow-ups from the retry list (#1208 follow-up, no serving change).** (1) `worker embed-traces` reports `retry_missing`, the listed traces the trace store no longer had; the only record was the `trace_embed_retry_trace_missing` warning, which no shipped configuration prints. The key is in the JSON report, the text report gets a `retry list:` line, and the pass is `partial` with a non-zero exit for the one pass that finds the loss, in both `--format`s (a store lost a record that cannot be deleted by any normal operation; the next pass is clean). (2) `skipped_empty` stays on the retry list: what a trace renders to depends on `--no-step-errors`, so it is not a permanent refusal, and a pass without the flag embeds a trace whose only prose is a step error. A test now pins that, and the code comment says why. (3) The watermark is saved through `trellis.core.atomic_write.atomic_write_text`, so the file is fsynced before the rename and the directory after it; the file format is unchanged, a failed write is still logged and not raised, and a new file is mode 0644 where it was 0600. (4) The grading-trailer test docstring and the loop-text section of `operations.md` no longer call the loop-text golden frozen: it changes only on purpose, by hand, in the same change.
- **Only the promotion writes under `precedent://learning/`: `entity.create` there needs the promotion's mark, and `POST /vectors` refuses the namespace (#1080 residuals).** Two doors still let a caller write into the id range a promoted precedent owns. `POST /vectors` stored a row at a `precedent://learning/` id that named no document, and the precedent read gate served it at `internal` with the caller's own text, a spoof of a promoted precedent rather than a leak. It is now a 422 for every caller (admin and auth `off` included) in the route's first pass, so a refused batch stores nothing, the way a `trace-summary:` id already is. The promotion's own vector row is written in process by `put_document` and the embed hook, never through this route, so it is unaffected. `entity.create` of a `precedent` at a namespace id was still allowed when the command left out `source_excerpt_status`; it is now refused with `precedent_namespace_via_entity_create` unless the command carries the reserved `learning_promotion` mark, whatever the type and whether the id is absent or holds a node. The narrower codes keep their place and win: an existing precedent's lifecycle or retype (`entity_create_over_existing_precedent`, `entity_create_retypes_existing_precedent`), then `precedent_excerpt_status_via_entity_create`, then `precedent_namespace_type_via_entity_create`. An `if_absent` placeholder over an existing node still writes nothing, and `entity.update` of an existing precedent (the `document_ids` attach, a property edit, `save_knowledge(supersedes=)`) needs no mark, as before. The only shipped `entity.create` at a namespace id is `submit_learning_promotion`, which sends the mark; its callers (`trellis curate promote-learning`, `trellis curate review-ready --approve`, `POST /admin/promote-learning`, the auto-promoter) all go through it. Serving does not change: nothing a pack, listing or search serves is read differently.
- **`if_absent` reports "left alone" as a field, not as the start of a sentence (#1208 follow-up).** `link_or_mint_entity` decided that `entity.create` with `if_absent` had found a node already there by testing `result.message.startswith(...)`, so rewording the message would have turned every left-alone into a write. The handler now records the outcome on the command under the new reserved metadata key `handler_outcome`, the executor copies it (only a value from the closed `HANDLER_OUTCOMES` set) to `CommandResult.metadata["outcome"]`, and the reader checks that. The message is unchanged. The key joins the reserved set refused at `POST /commands/batch` and MCP `execute_mutation`, so a caller cannot plant an outcome, and the executor drops a stale one before each run. `CommandResponse` has no metadata, so the wire shape is unchanged; `docs/api/v1.yaml` changes only in the prose listing the reserved keys. Serving change: none.
- **The Postgres inspect behind `admin backup` and `admin migrate` follows the whole `search_path` (#1208 follow-up).** It listed `pg_tables` rows of `current_schema()` only, the first schema on the path, while the stores' unqualified table names and `schema_version` resolve through the full path. A deployment that keeps its tables in a later schema on the path read as empty. It now lists the base and partitioned tables `pg_table_is_visible` reports, leaving out `pg_catalog` and `information_schema`. A unit test pins the SQL; the live Postgres leg (`test_postgres_ops_live.py`) was not run for this change. Serving change: none.
- **A live Postgres case runs the schema inspect against a `search_path` (#1208 follow-up 4).** `TestPostgresInspectFollowsSearchPath` in `tests/unit/ops/test_postgres_ops_live.py`, already run by the `live-infra` leg that sets the `postgres` marker, creates three throwaway schemas and checks that a store whose table is in the second schema on the path reads present while the first is empty, that a table in a schema off the path reads absent, that a view earlier on the path shadows the table behind it, and that the version record comes from the schema the path reaches first. Replacing `pg_table_is_visible` with the old `current_schema()` predicate fails the first case. Test-only: no workflow path or floor row changed. Serving change: none.
- **The trace nesting bound counts pydantic models, sets and frozensets (#1208 follow-up).** The write-time check from #1203 descended into dicts, lists and tuples only, but the stores write with `model_dump_json()`, which turns a model into an object and a set into an array, so a payload nested through them passed a bound it exceeds as JSON. The walk now descends into a model's field values and into a tuple, set or frozenset, still iteratively. Serving change: none.
- **A derived even split, and a grade naming only ignored items, no longer record a win (#1208).** When `record_feedback` gets neither `rating` nor `success` (MCP, `POST /packs/{pack_id}/feedback`, `TrellisClient.record_feedback`), a *derived* rating must now be strictly above `SUCCESS_RATING_THRESHOLD` (0.5) to count as a success, so one helpful plus one unhelpful id, or one id named in both lists, records `success` false at `rating` 0.5 (still `rating_derived: true`). An explicit `rating` of 0.5 keeps the inclusive threshold. A grade naming only `ignored_item_ids`, with no followed advisory, records `success` false and payload `rating` 0.0 with no `rating_derived` marker, where it recorded a win at 1.0. A call naming no pack item, advisory ids only included, is unchanged. The CLI and `POST /feedback` family is unaffected (explicit rating). Serving change: none. Learning-loop inputs change: these rows now count as failures in pack-level success (attribution rate, effectiveness, advisory scoring); no item is demoted by it, since demotion needs per-item `unhelpful` citations.
- **`entity.create` and `entity.update` keep the precedent type honest: no retype to precedent over a stored `source_excerpt_status`, and no other type under `precedent://learning/` (#1080 residuals).** Two ways remained to put a node where the serve-time precedent check does not expect it. A node created as a non-precedent type with `source_excerpt_status` set (an ordinary property there) could be retyped to `precedent` through `entity.update`, which carries the stored bag forward, so a caller-set value ended up on a precedent where serving trusts it; the update is now refused when the node it would retype already holds the key (`precedent_retype_excerpt_status_via_entity_update`), judged on the version the write replaces. And a node under `precedent://learning/` stored as another type is left out of a `/graph/search` page without being subtracted from its `total` or the facets; `entity.create` now refuses any type but `precedent` at such an id (`precedent_namespace_type_via_entity_create`), and `entity.update` refuses a write that would leave a node there with another type (`precedent_namespace_type_via_entity_update`). Both are typed refusals (`REJECTED`, with a `mutation.rejected` event) and both exempt only the reviewed promotion's command, which carries the reserved `learning_promotion` metadata key from the earlier entry; the namespace prefix is the one `is_promoted_precedent_document` reads. A node already stored under the namespace as another type is left as it is, and `entity.update` now refuses to edit it unless the edit retypes it to `precedent`. That retype is not a cleanup: it leaves a precedent with no promotion event and no document row, which the listings withhold below `restricted` (#1080 item 4b). Not changed here: two first creates of one absent id on the Bolt backends, a withheld precedent's id in another node's `document_ids`, and the read cost of `/graph/search`. **Serving change: none** (write-side refusal only).
- **A promotion built during an outage is no longer read as a redaction, and a precedent with nothing left to judge it by is withheld below `restricted` (#1080 items 3 and 4b, serving change; #1080 stays open).** (3) A promotion built while the document store could not answer takes the neutral name a labelled source earns, with `source_excerpt_status` `lookup_failed`. `_source_redacted` read a neutral name beside any status other than `source_labelled` as a redaction's mark, so promoting the same candidate again once the store was back (the source unlabelled, or relabelled down) was refused as `refused_redacted` although nothing had redacted it. `lookup_failed` is now exempted with `source_labelled`, so the marker is no longer read beside it, since it records an outage and says nothing of the source's label history, and a real redaction still answers through the tombstone on the source. No stored row is rewritten; the read side already judged a `lookup_failed` node by its source's current label (only `source_labelled` is exempt there) and a test now pins it. (4b) The event log is immutable, so a `PRECEDENT_PROMOTED` event outlives its node, its document row and a source id its payload may never have carried; with all three gone the listing found no label, an id with no row reads as readable, and the row was served at `internal`. `PrecedentClearance.barred_events` now withholds it below `restricted` under the unreadable reason, the one a failed lookup uses (`counts["unreadable"]`). Only a learning promotion (`precedent://learning/`) whose row the store answered with none, naming no source, with no node; a trace precedent, a row with a node, a named source or its own document row, and every `restricted` read are served as before. Doors: `list_precedents` (so `GET /precedents` and MCP `get_lessons`) and `GET /precedents/domains`; the CLI reads at `restricted` and is unchanged. Serving change: that one state is withheld from a key below `restricted`; no pack changes (by-id, search and pack paths judge a node or a row and are untouched). `PACK_ASSEMBLED` and the holdout are untouched.
- **A trace the embed worker cannot embed yet no longer pins its cursor (#1208, no serving change).** A trace held for retry (a cited document no store could answer for, an executor failure, a summary with nothing to render) used to hold the `(created_at, trace_id)` cursor behind it, so every pass retook the same oldest `--max-scan` slice, newer traces were never reached, the backlog grew past `max-scan` x 20 and every pass then refused with `TraceEmbedScanLimitError`. The cursor now moves past a held trace and the trace goes on a bounded retry list (100, `RETRY_LIST_LIMIT`) in the watermark file. Every pass attempts the listed traces first and takes one off the list when it embeds or meets a permanent outcome (withheld, redacted, invalid, or gone from the trace store); one still unreadable stays listed. The report and the JSON payload carry `retry_pending`, `status` is `partial` and the CLI exits non-zero while it is above zero, and the text report prints a `retry list:` line. A full list holds the cursor as before, and no trace is dropped to make room. `--dry-run` writes no list and `--reset-watermark` clears it. A watermark holding a non-empty list is written as format version 2 (an older build rescans from the start rather than skipping rows); an empty list stays version 1. Which summaries get vectors, and when, is unchanged.
- **An unclean restamp sweep waits its interval before the retry (#1208 follow-up).** A sweep that met an unreadable citation or a refused raise cleared its mark, so while one citation stayed unreadable every `worker embed-traces` pass ran a full sweep (N summaries by k citation reads) instead of one an hour. It now marks its time as a clean sweep does; the report stays `partial` with a non-zero exit, and the summary is retried by the next sweep, up to `restamp_interval` later (at once after `--reset-watermark`). Serving change: none beyond that delay (a summary whose citation was unreadable keeps its old label up to an hour longer before the retry can raise it).
- **`entity.create` (over an existing id and the `if_absent` placeholder), `observation.record` and `measurement.record` write only over the version they read, and `entity.create` no longer lets a caller stamp a precedent's `source_excerpt_status` (#1057, #1198, #1080; none closed).** Each read the node, ran its checks, then replaced the whole bag with an unconditional `upsert_node`, so a write that committed in between was lost: an `entity.update` that set a first `evidence_ref` (the carry-forward and the changed-value refusal ran on a row that no longer held it), and a real create overwritten by an `if_absent` placeholder that left `{stub: true, name}`. They now use the compare-and-set `entity.update` uses (`update_node_if_current`, or `create_node_if_absent` for an absent id): a conflict re-reads the node and re-runs every check, an `if_absent` that finds a node on the re-read writes nothing, and a node that changes on each of five attempts fails the command. Separately, `entity.create` now refuses `properties.source_excerpt_status` on an existing precedent, on a `precedent`-typed node and at an id under `precedent://learning/` (`precedent_excerpt_status_via_entity_create`, with a `mutation.rejected` event), the way `entity.update` already did, because a serve-time check trusts that stamp to exempt a precedent from its source's label. The reviewed promotion writes through `entity.create`, so its command carries a new reserved `Command.metadata` key, `learning_promotion`: `POST /commands/batch` refuses it from a caller (400, like the other reserved keys) and MCP `execute_mutation` has no caller metadata, so no agent-facing door can set it. Residuals: on the Bolt backends two first creates of one absent id that start together can still both write, and a precedent can still be created as another type and retyped with `entity.update`. The `source-modeling-cookbook.md`, `operations.md` and `adr-knowledge-link-or-mint.md` sentences that documented the placeholder race as unfixed now describe the conditional write. Serving change: none.
- **A moved or renamed corpus file keeps its sensitivity label (#1132, serving change).** `ingest-corpus` re-keys a file whose bytes reappear under a new path, and `_apply_record` wrote only that run's own metadata for the new row, so the `data_classification` stored on the old row (set with `trellis curate classify-sensitivity` or `classification.set`) was dropped: after a rename the document read as unlabelled to every gate, was served below its label, and its text could reach the extractor and an embedder not declared local. A move now carries the stored `data_classification` record whole (`regulatory_tags`, `jurisdiction` and `classified_by` come with it; a present but malformed record is carried as it stands and still reads as `restricted`), under this run's metadata, so a label the handler or operator supplies in the same run wins exactly as it does when an update merges the stored metadata. That precedence has no do-not-lower rule on either path, and this change adds none. **Serving: a moved document labelled above `internal` is now withheld from a pack below its label and from an embedder or extractor not declared local, where it was served and sent before; an unlabelled moved document is served and sent as before.** Only that key is carried: a move still rebuilds `content_tags` (a `signal_quality: noise` demotion on the document or its chunks is not carried), `lifecycle` and any other key an earlier run or another tool wrote on the old row, where an update keeps them. The `ingest conversations` reader and session capture never detect moves, so no other path has this shape. Holdout is untouched. See [`trellis ingest corpus`](docs/agent-guide/operations.md#trellis-ingest-corpus).
- **Two more write paths that could act on another item by id are closed: a graph node's `evidence_ref`, and a vector row at a graph node's id (#1057, not closed by this change).** (1) `entity.create`, `entity.update` and `observation.record` keep `evidence_ref`, but a value the caller supplies must now name a document that exists and that the caller may read at its clearance, and a node that already holds one keeps it. A refusal is a typed `REJECTED` command carrying `node_evidence_ref_unreadable` (a missing document and one above the clearance get the same words), `node_evidence_ref_not_a_string` or `node_evidence_ref_changed` (any different value, `null` and `""` included; sending the stored value again is accepted even if its document is gone), raised before any node version, alias or event is written and never echoing the stored value. It applies on `POST /commands/batch`, MCP `execute_mutation`, `POST /entities`, `POST /observations` and MCP `record_observation`, whose handlers now take the caller's clearance. An upsert that leaves the key out keeps the pointer the node holds: `entity.create` over an existing id and a re-recorded observation or measurement id carry a non-empty stored `evidence_ref` into the new version, so a re-extraction that used to lose it now keeps it and supersession can resolve where the pointer used to be lost. Behaviour change: an observation's `evidence_ref` was an unchecked string and is now a document id, so `record_observation(evidence_ref=...)` naming no readable document is refused. (2) `POST /vectors` at an id that names a current graph node and no stored document, where the row is a second copy of the node and the pack builder judges the higher-scoring copy's metadata: `node_role`, `node_type`, `agent_id`, `document_form`, the flat `content_type`, `excerpt` and `content` must each equal what the node says of itself or be left out, else a 422 naming the row and key and nothing from the batch is stored. A row that repeats the node, or carries none of those keys, is stored as it was. An id that names a stored document keeps taking that document's identity (the flat `content_type` case is already covered by `TestVectorsRowTakesItsDocumentsIdentity`), and an id that names nothing is stored as sent. Writes only, with no retrieval-code change; no change to what any pack serves for an honest writer (the honest-write tests compare the stored row). Still open on the issue: refusing a graph-node id collision for a document (a vector-backing node has no marker) and judging the dedup winner per copy. See `docs/agent-guide/operations.md`.
- **A trace summary the embedder egress gate declines is now stored, without a vector (#1208, items 1-5 and the test-order leak; the rest of that list stays open).** Egress governs what is sent, not what is stored, and the trace-embed worker used to screen a trace before the governed write, so a trace citing a labelled document left no summary document at all. `TraceSummaryIngestHandler` now overrides `_embed_strict`: the summary is written first, then judged by `EgressGate.summary_verdict` (its own label, then the documents its trace cites; a trace the store cannot load is unreadable), and a non-permitted verdict is recorded as `embed.withheld` and leaves the document with no vector row. The worker's pre-screen remains for `--dry-run` only. **Serving: keyword and graph search can now find those summaries; only the semantic axis cannot.** Holdout is untouched. `worker embed-traces` still holds its cursor on an unreadable verdict and retries it; a withheld one advances, so a stored-without-vector summary gets its vector from `trellis worker embed-traces --reset-watermark` once the citation is relabelled or `embeddings: {local: true}` is declared. Also: (2) a trace held on an unreadable verdict emits one `embed.withheld` event per document per day, not one per pass (`UNREADABLE_REEMIT_AFTER`), and `trellis analyze health` counts `unreadable` by distinct document, so a held summary is one fault however many passes retried it; (3) the health hint now says what each kind of document needs (a `trace-summary:` id is retried by the next worker pass, others are embedded when rewritten or by `admin reindex-vectors`) and no longer says the document has no vector row "until rewritten"; (4) a withheld own label wins over an unreadable citation, in the worker, the dry run and `admin reindex-vectors --force`, which now share `EgressGate.summary_verdict`; (5) a redacted summary counts as `skipped_redacted`, never as `skipped_egress_withheld`, in the live pass and the dry run. `admin reindex-vectors` still leaves a `trace-summary:` id with no vector to the worker. See [Embedding](docs/agent-guide/operations.md#embedding).
- **A trace summary inherits the strictest label among the documents its trace cites (gate finding on #1212, #1208).** Storing the summary of a trace that cites a labelled document (previous entry) re-opened a serving path: the summary carried no label, an unlabelled document reads `internal`, and a caller cleared only to `internal` was served the digest of a `confidential` document with `rejected_items` empty. `TraceSummaryIngestHandler` now stamps the summary before the write with the strictest label above `internal` among the documents it cites (`data_classification.classified_by == ["trace-summary:cited"]`), through a new `EvidenceIngestHandler._label_for_write` hook that the core writer leaves as a no-op. **Serving: such a summary is withheld below the cited label (reason `sensitivity` in `rejected_items`) and served at or above it.** The label is read in the same pass as the egress verdict (`EgressGate.judge_summary`, one read of the citations for both), on a local embedder too, because serving clearance does not depend on where the vector is computed. A citation or trace that cannot be read stamps `restricted` and still holds the cursor (the verdict stays `unreadable`; the stamp does not turn it into a withheld one that is never retried). The stamp is derived on every write, so a rewrite (the retry of an unreadable one, `--reset-watermark` after a relabel) replaces it up or down and removes it once nothing cited is above `internal`; the overwrite rule is waived only for a stamp carrying that `classified_by`, so a label anyone else set is still never lowered. A store where nothing cited is labelled gains no key. A summary that already has a vector is not rewritten, so relabelling a cited document afterwards does not change its stamp. The stamp carries the sensitivity only, not regulatory tags or jurisdiction. Holdout is untouched. See [Embedding](docs/agent-guide/operations.md#embedding).
- **Test-order leak: structlog capture.** `tests/unit/retrieve/test_withholding_strategy_boundary.py::TestTheOnlyObservableTheDropHas::test_the_structural_filter_logs_what_it_removed` captured no records when it ran after `tests/unit/workers/learning/test_miner_egress.py` or `tests/unit/workers/session_capture/test_distill_egress.py` in one process. Both modules imported the bare `CliRunner` from `tests/unit/cli/test_worker.py`; invoking it left structlog's global configuration pinned to the stream click had closed (the defect `IsolatedCliRunner` exists to prevent, #377). They now use `IsolatedCliRunner`. Test-only.
- **A promoted precedent is judged by its source's label on every route it is served, not only the listings (#1080, serving change).** `GET /entities/{id}`, `GET /documents/{id}`, `GET /search`, `POST /packs` (and sectioned packs, at the collect seam so every strategy is covered) and `GET /precedents/domains` now ask the same predicate the listings use (`PrecedentClearance`): a precedent whose own row or whose `source_item_id` is above the caller's clearance is withheld, never rewritten, unless it was promoted under the source-label rule and holds nothing of its source. A lookup that fails withholds and is counted apart (`sensitivity_unreadable` in a pack, `precedent_source_lookup_failed` in the log). A pack to a caller below a source's label loses that precedent; with no labelled sources, or a cleared caller, packs are unchanged. The listings, entity versions and the MCP doors followed in the next entry.
- **A promoted precedent is judged by its source's label on the remaining read doors (#1080, serving change; the issue stays open).** `GET /documents` (the list and the `q` search), `GET /graph/search` (the entity listing), `GET /graph/history` (a node's versions), MCP `get_items`, `get_graph`, `get_file_context` and `search` now ask `PrecedentClearance`, as the by-id reads, `GET /search` and packs already did, and a pack built by a caller that wires no document store withholds a promoted precedent as `sensitivity_unreadable` instead of passing it through. **Serving: a promoted precedent whose own row or whose source is above the caller's clearance is now withheld on these doors too (a listing leaves it out and does not count it in `count` or `total`; a version history and `get_items` answer as for a missing id; `get_graph` leaves out a withheld neighbour with the edges that touch it); a store with no labelled document is served exactly as before, and a `restricted` caller or the trusted stdio MCP is not judged.** The door names in the #1080 list map to `GET /graph/search` and `GET /graph/history?entity_id=`. `GET /graph/search` leaves a withheld precedent out of `total` and `/graph/search/facets` out of its counts, so a page can be shorter than `limit`; `GET /graph/history` judges every version and answers 404 if any is barred, since an older version can carry a source the re-promoted newest does not. Known gaps: a precedent's chunks are judged on their own row only, as on `GET /search`; a withheld precedent's id can still appear in another node's `document_ids`; a node under `precedent://learning/` stored as another type is left out of the page but not subtracted from a count. Added reads are at most one graph-node read and two document reads per distinct precedent a request meets, each judged once (a request that meets none adds none), except that `/graph/search` and its facets judge every `precedent` node matching `q` to correct their counts. Holdout is untouched. See [`trellis retrieve precedents`](docs/agent-guide/operations.md#trellis-retrieve-precedents).
- **`entity.update` refuses a caller-set `source_excerpt_status` on a precedent (#1080).** A promotion states it and serving trusts it to exempt a precedent from its source's label, so the handler rejects the write with `precedent_excerpt_status_via_entity_update`, as it does `properties.lifecycle`.
- **Recency decay reads one clock per search.** The keyword, semantic, graph and observation axes each read the current time once per row, so two items whose other scores tie were aged against different instants, and a slow step between them could put the older one first. Each search now reads the clock once and ages every row against it. This changes what a pack serves only in the order of items whose scores were otherwise equal. It made a golden reply test fail on a loaded CI runner. A test in `tests/unit/mcp/test_access_log.py` that bounded a client's first call at 2 s is widened to 10 s, because a loaded runner's first call took 1.66 s while the client warmed up; a hung emit still fails it at 30 s.
- **Packaged hooks (#1199): the first prompt of a fresh session is nudged, `get_lessons` and `get_items` count as retrievals, one huge transcript line cannot outrun the 0.8 s budget, and `stop_hook_active="true"` reads as active.** At `UserPromptSubmit`, a `transcript_path` that is named but whose file does not exist yet now reads as a session that has retrieved nothing, so `trellis-hook prework` nudges on prompt 1 instead of waiting for prompt 2 (only `ENOENT` counts: a file that exists but is unreadable, a symlink loop, a parent that is a file and a directory stay unknown and silent, and the edit guard and the grade ask still read a missing file as unknown). `PACK_TOOLS` gains `get_lessons` (its `pack_id` footer, printed only behind `TRELLIS_GET_LESSONS_PACK_EVENT`, is also read from the end of a reply longer than the 16 KiB header window, on a line that starts with the label) and `get_items`. The MCP server tags every pack-returning tool with `PACK_TOOL_TAG` (`returns-pack`, in `trellis.mcp.app`; it shows in the tool's metadata and changes no schema, description or reply), and `tests/unit/mcp/test_hook_text_claims.py` compares the hook's literal set to the tagged tools, so a tagged tool the hook does not know fails the test; the hook keeps a literal because it must start without importing the server. A transcript line over `MAX_LINE_BYTES` (1 MiB) is skipped without being parsed and counted in `TranscriptFacts.skipped_lines`, and the clock is read at least every 4 MiB as well as every 256 lines. `stop_hook_active` counts as active when it is the bool `True` or the string `"true"` in any case (the fail-safe reading: a second pass taken for a first would block the model twice in a row); every other value is not active, as before. Hook text is unchanged and no pack, served item or reply changes. See `docs/agent-guide/operations.md`.
- **`admin backup` and `admin migrate`: four follow-ups.** (1) A connection string libpq refused, such as `host=h password=abc def=xyz` (an unquoted space ends the password, and libpq reports `def` as an unknown option), no longer puts that name in the reason: a name is shown only when it is a real libpq keyword, and an unrecognised one is reported as "connection string names a parameter libpq does not recognise". A real libpq keyword `pg_dump` cannot take (for example `keepalives`) is still refused by name. (2) A password under 4 characters is removed from `pg_dump`'s error text only where it stands alone, so a one-character password no longer rewrites every such letter and leaves the error unreadable; longer secrets are removed wherever they occur, as before. (3) `--skip-postgres` turning off the check that a run which copied nothing is an error is now stated in `docs/agent-guide/operations.md` and pinned by a test; the behaviour is unchanged. (4) `admin migrate` reads a store whose only leftover is a table of its own that is not a baseline marker (for example `entity_aliases` alone for the graph) as `unrecognized`, not `absent`, and the Postgres inspect reads `pg_catalog.pg_tables` for the current schema, so a view named like a store table no longer reads as the store and a role without privileges on a table no longer reads it as missing. Nothing is stamped in any of these cases. None of this changes what a pack serves.
- **`save_knowledge` link-or-mint follow-ups: the domain mint is a create-if-absent, `alias.upsert` binds Unity Catalog ids in their normal form, and the normaliser refuses empty parts and ignores space around dots (no change to what any pack serves).** The domain mint now carries `if_absent`, so a `domain:<slug>` node a trace wrote after the existence check is left alone and linked to instead of having its properties replaced, and the reply no longer says `Domain minted` for it; the idempotency key still covers retries and serial saves, and the docstring and docs say plainly that `if_absent` narrows a read-then-write window and does not make it atomic. `normalize_alias_raw_id` (`unity_catalog`) drops whitespace around a part and around the dots (`Main . Sales` is `main.sales`, which is also what `UnityCatalogExtractor` builds from the same record), and a value with an empty part (`.a.b`, `a..b`, ```` ``.a.b ````) is malformed and returned as given, so an empty quoted part no longer collides with the verbatim `.a.b`; the extractor now refuses a table name with a blank part. `AliasUpsertHandler` passes a `unity_catalog` `raw_id` through that function before binding, so a direct `alias.upsert` of `Main.Sales.Orders` is found by the `save_knowledge` lookup; the extractor's own drafts are already in normal form and bind as before. The docs now say an attach's only *property* write is the one `entity.update`, and that `domain` and `relates_to` links still run.
- **A trace that nests more than 100 levels deep is refused at `append`, so a stored trace can always be read
  back; and `TestSessionDedup::test_an_ordinary_session_does_dedup` no longer flakes (no change to what any
  pack serves).** A payload roughly 200 levels deep passed validation and `TraceStore.append` stored it, but
  `query` and `get` then failed to load the row (the JSON reader stops at about 200 levels, the serializer at
  about 255), and the failure surfaced per row far from the write. `append` now checks `steps[].args`,
  `steps[].result`, `outcome.metrics` and `metadata` against `MAX_TRACE_PAYLOAD_DEPTH` (100, in
  `trellis.stores.base.trace`) through `check_trace_nesting`, on the SQLite and Postgres stores alike, and
  raises a `ValidationError` with code `trace_too_deep` that names the field and the bound and never echoes
  the value. MCP `save_experience` raises a `failed to store trace` error, `POST /api/v1/traces` answers 400,
  and `trellis ingest trace` exits 2 in text and json alike. The check sits on the write path, not on
  `Trace`, so rows stored before it still load. A payload so deep that the JSON parser itself gives up now
  gets a `trellis analyze health` hint naming the nesting bound rather than the trailing-comma one. The
  flaky test asserted the second pack was empty, but the 30 near-identical `h-bulk-*` documents tie on every
  axis except a per-row clock, so semantic dedup keeps a different one of them from call to call and the
  second pack can serve a sibling the first never held. It now asserts the two packs share no item, and a
  second test forces the tie order. Session dedup itself is unchanged.
- **A sensitivity label can no longer be applied to an id that is not a live document, and the graph-read
  concealment pins are tightened (no change to what any pack serves).** A pack, a document read and an
  `external` key judge an id by the document row at that id, so a label written for a graph node, a
  trace or a deleted document was accepted and did nothing. Both label verbs already answered
  `target_not_found` for such an id (a `REJECTED` result with a `MUTATION_REJECTED` audit event; HTTP 400
  on the REST routes; a non-zero CLI exit on either `--format`); tests now pin that on every door (the two
  REST routes, `POST /commands/batch`, MCP `execute_mutation`, both CLI commands) for each id kind, with a
  live document still labelled normally, and the operator docs state the policy, including that a label
  already stored on a non-document id stays inert and is never migrated. Honouring labels on nodes and
  traces is named as separate, later work. Also pinned: a concealed edge's top-level `evidence_ref` reads
  `null` (never a missing key) and the stored edge is not mutated; a precedent whose source document is
  relabelled after promotion is withheld from `GET /precedents` and `get_lessons`, and its
  `source_item_id` is dropped from `GET /entities/{id}`, below the label. Known gap, pinned as strict
  expected failures: the promotion's own text (the node's name and description, and the document stored
  at the precedent's id) still names the source's id, title and opening excerpt after a relabel, so
  `GET /entities/{id}`, `GET /documents/{id}` and `get_items` serve them to a `read` key. A pack-equality
  test shows refused label writes leave a pack unchanged for a client with and without a clearance limit.

- **`test_external_key_hidden_corpus.py` no longer fails about one run in six (test-only).**
  `pub-drain` and `pub-promote` in the shared public corpus score alike on every axis, so the
  row write clock ordered them, and each row reads its own `datetime.now()`: a stalled scoring
  loop reversed them in one world and not the next (a clock race, not hash order). `seed_public`
  now stamps them a day apart in `created_at`, which outranks the row clock. Nothing under
  `src/` changed.

- **The two commonest trace-shape mistakes are repaired at the write boundary instead of
  rejecting the whole trace.** A step `result` sent as a bare string becomes
  `{"summary": <the string>}`, and a `context.repo` key moves to top-level `metadata["repo"]`.
  Nothing else is repaired: any other non-object `result` still rejects, as does a
  `context.repo` that would overwrite a different `metadata["repo"]` or land in a `metadata`
  that is not an object, and a trace with one repairable and one unrepairable mistake rejects
  for the unrepairable one only, with the same paths as before. `Trace`, `TraceStep` and
  `TraceContext` gain no field and `extra="forbid"` is unchanged, so the stored trace is
  canonical. MCP `save_experience`, `POST /api/v1/traces` and `trellis ingest trace` share
  one repair (`trellis.schemas.trace_repair`), run before the command is built, so the
  executor and its policy gate see the repaired trace. The repair is visible, not silent:
  `save_experience` and `trellis ingest trace` say in one line how many fields were repaired
  and how to send them next time (the CLI's `--format json` output gains a `repairs` list of
  `{path, rule}` items), and each accepted repaired write emits one `write.coerced` event
  carrying the surface, that list and the trace id, with no content. `trellis analyze health`
  counts coerced calls per rule beside rejections (`coerced`, `coerced_by_rule` and
  `coercion_rate` in `--format json`); a coerced call is an accepted call, never a
  rejection. `POST /api/v1/traces` keeps its response shape, so its only trace of a repair is
  the event. `execute_mutation` and `POST /commands` with `trace.ingest` are not repaired.

## [0.10.1] - 2026-11-04

0.10.0 was tagged but never published: its release build failed type-checking on
Python 3.12. 0.10.1 is 0.10.0 plus the fixes below. It was never tagged either; its
contents ship in 0.11.0.

### Fixed

- **The package type-checks on Python 3.12 and 3.13 with numpy 2.5.** numpy 2.5.4's
  stubs reject a no-argument `ndarray.max()`; the holdout analysis now calls
  `np.max(...)`, which computes the same value. The type-check workflow now runs on
  3.11, 3.12 and 3.13 like the release workflow, so a version-specific error fails
  the pull request instead of the tag.
- **An image built from an exactly tagged commit names its commit.** `make
  docker-build` derived its version from `git describe`, which prints only the tag
  on a tagged commit, so the write-provenance stamp read `commit: null`. The sha is
  now appended as a PEP 440 local segment (`0.10.1+g<sha>`).

## [0.10.0] - 2026-11-04

### Added

- **A document's regulatory tags can be set without changing which documents a key can read.**
  `trellis curate tag-regulatory <doc_id> --tag pii [--tag phi ...] [--clear]` and
  `POST /api/v1/documents/{doc_id}/regulatory-tags` run the governed
  `classification.tag_regulatory` operation, which writes only the `regulatory_tags` field of
  the stored classification record (lower-cased, de-duplicated, sorted; open vocabulary; at
  most 32 distinct tags, counted after normalisation on every surface) and leaves
  `sensitivity`, `jurisdiction`, `classification_version` and `classified_by` as they were.
  A document with no record gets one at `internal`, the level it already read, with
  `classified_by: ["regulatory-tag"]`, which `trellis classify label-candidates` still scans:
  tagging a document is not labelling it. It refuses, with nothing written, a `public`
  document (an `external` key reads one only while its record is exactly the public record,
  so a tag would withhold it), a record that cannot be read, and a chunk id. Which documents a
  key can read is the same before and after on every other label. Like every metadata-only
  write (a relabel included), re-writing the row can reorder documents whose ranks tie
  exactly, so a pack at a per-strategy fetch boundary can serve the other tied item.
  `classification.set` keeps a record's tags (when they validate) on a relabel to a level other than `public` and
  refuses a relabel to `public` while tags are present, so a tagged document cannot be
  relabelled `public` until `tag-regulatory --clear` runs. The operation is also reachable
  through MCP `execute_mutation` and `POST /commands/batch` with the caller's clearance; there
  is no dedicated MCP tool.

- **API keys can be listed, minted and revoked from the REST API, the UI and MCP.**
  `GET`/`POST /api/v1/api-keys` and `DELETE /api/v1/api-keys/{key_id}` (admin scope), a
  **Keys** tab in the web UI with scope presets, a one-time token display and a
  typed-confirmation revoke, and the MCP tools `list_api_keys` and `revoke_api_key`. There is
  deliberately no MCP tool that mints a key. Mint and revoke are governed operations
  (`api_key.mint`, `api_key.revoke`), so a denying policy blocks every surface, and each emits
  an `api_key.minted` / `api_key.revoked` event, the CLI's included; the payload names the key
  id, name, scopes and actor and never the token, secret or hash. Scope validation is one shared
  parser (`trellis.auth.parse_scope_list`), so `read,admin,external` is refused identically
  everywhere. A caller cannot revoke the key it is authenticated with (the CLI still can). An
  `external` key is refused on all of it. No change to the `trellis_api_keys` table.

  **Behaviour to know before deploying.** (1) Mint and revoke over REST need an
  identified admin credential: a stored key that holds `admin`, or the shared
  `TRELLIS_API_KEY` secret. The anonymous caller of `optional` mode, which otherwise
  holds every scope, gets 403 pointing at `trellis admin api-keys`; `off` mode ignores a
  presented key, so there every REST caller is anonymous and the 403 points only at the
  CLI. The MCP `revoke_api_key` needs a stored admin key and does not accept the shared
  secret. A stored admin key cannot revoke itself; that is the whole last-admin guard,
  so the shared secret and the CLI can remove the last admin, unsetting the secret
  afterwards leaves no REST or MCP admin, and two admins revoking each other at once can
  reach zero. (2) A store failure on the audit write does not change the outcome: the key
  operation answers success with the warning `audit_event_not_recorded` (a mint still
  returns its token), and warnings now reach the REST body, the CLI text and JSON, MCP
  and the UI. A failure the executor's emit guard does not list, such as a broken import,
  still answers an error after the write has committed, so a mint can leave a live key
  with no token returned; list and revoke it. A true server fault answers 500 with no
  exception text. (3) The CLI
  succeeds and warns when `events.db` is corrupt, so a compromised key can still be
  revoked. A corrupt `policies.json` is the exception: it fails closed (CLI exit 5, REST
  409, the message names the file), and until that file is fixed no surface can mint or
  revoke. (4) A key name is 1 to 120 characters with no control character, on every
  surface. (5) Key operations are neither an accept nor a reject for capture health. (6)
  **Deploy order:** once an `api_key.*` event exists, an older build's `GET /api/v1/events` answers 500 on the unknown event type; redeploy every server before
  minting or revoking through the new build. A policy denial answers 400, like the other
  write routes.

- **Per-key access log: what did this key read, and when did it last run?** Off by
  default; `TRELLIS_ACCESS_LOG=1` (settings key `access_log`; only `1`, `true`, `yes`, `on`
  enable it) writes one `access.key_read` event per authenticated read by an API key, on REST
  (every `GET /api/v1/...` plus `POST /packs` and `POST /packs/sectioned`, answered 200) and
  on MCP (each tool registered at the `read` scope). A row holds the key id, the surface,
  the route template or tool name, the count of items it could name and the first 25 ids,
  with `item_ids_truncated` beside them: on REST the items in the answer's body, on MCP the
  pack ids the answer printed (a formatter that runs out of token budget drops the rest, and
  those are not counted). Ids come from an allowlist of item-serving REST
  routes and from ids the MCP tools already hold, kept only if the answer prints them; any other route or tool records
  `item_count: null`. It holds no document text, query or intent text, or secret. A call
  with no key id (auth mode `off`, an anonymous call, the legacy shared secret, stdio)
  records nothing. Rows are written after the response by one bounded background writer
  (1024 entries, 16 MiB, drop-and-count when full), so a slow store delays rows and never
  reads. `trellis admin access-log [--hours] [--key-id] [--format json]` and the admin-only
  `GET /api/v1/access-log/keys` read it back as one row per key (an `external` key is
  refused the route); unrecorded reads leave an `access.log_failed` event, shown as
  `failure_signals`, `dropped_reads` and `failed_reads`. **Rows have no retention path**:
  nothing deletes events, and a row is about 1.6 KB on SQLite, so 1,000 reads a day is about
  590 MB a year. The new `access_log` field joins every event's `write_provenance.env_flags`,
  so `env_flags_digest` changes once for every process after upgrade, whatever the flag's
  value. Retrieval, `PACK_ASSEMBLED` and every pack are unchanged. See
  `docs/agent-guide/operations.md`.

- **The Memories tab shows a document's sensitivity label and relabels it.** The list has a
  Label column and the detail view a badge and a "Relabel as" control that calls the existing
  `POST /documents/{id}/sensitivity`, showing the server's refusal text (a key without the
  `mutate` scope, a label above the key's clearance, a store fault). An unlabelled document is
  badged "unlabelled (internal)" with a title saying an `external` key cannot read it, and a
  bare `{"sensitivity": "public"}` that an `external` key does not read is badged as such.
  Lowering a label, or making a document readable by `external` keys, asks first and names who
  can read it before and after; raising applies at once. A chunk is badged with the label it
  reads (its parent document's, raised to its own), and a stored record that cannot be parsed is
  badged "corrupt label (reads as restricted)". To make that possible for every key,
  `GET /documents` rows and `GET /documents/{id}` carry `label` (`sensitivity`, `stored`,
  `corrupt`, `external_readable`), computed from the stored row before an `external` key's
  metadata is cut down, for rows the caller may already read; `external_readable` is the same
  test the read gate applies, so it is false for a chunk. The "readable by" wording holds when
  auth is required; with auth off every caller holds every scope. No pack, search or write
  route changes.

- **An `external` key reads only what someone labelled `public`.** `trellis admin api-keys
  create --scopes read,external` mints a key whose clearance is a new lowest rung, `public`.
  A pack, search, `GET /documents` or `get_items` serves it only a stored document labelled
  `public`; an unlabelled document reads `internal` and is withheld, so the default inverts
  for this one key. A graph node, trace, precedent, observation, advisory or capture banner
  cannot carry a label and is never shown to it: those REST routes answer 403 with the
  reason, the matching MCP tools raise a policy-denied error saying the same, and `get_items`
  answers a graph or trace id as it answers a missing one. `external` grants no write, is only
  valid as `read,external` (the CLI refuses it beside any other scope and stores nothing),
  and a stored key that holds it beside a higher clearance reads at `public`. The case of an
  `external` scope is ignored, so a stored list `["read", "External"]` is the same key;
  a single string `"read,external"` is neither scope (the key has no `read`, clearance
  `internal`, and every route answers 403).
  With `TRELLIS_METRICS_PUBLIC=false`, `/metrics` answers this key 403; the default leaves
  `/metrics` open to every caller, this key included.

  What the key receives does not depend on anything it may not read, and every rule below
  applies to this key alone. **The public path never ranks a hidden row.** The label is a
  query predicate, so a document the key may not read is not in any result set and is in no
  score's statistics. `DocumentStore.list_documents` gains an optional `filters` keyword (the
  semantics `search` already had: equality on a top-level metadata key, in the query; `None`
  keeps every existing caller's SQL and result), on the SQLite and Postgres stores. The
  keyword axis does not call the store's `search` (a full-text index covers every row, so a
  query word would be looked up among rows the key may not read): it reads the newest 2000
  public documents with `list_documents`, keeps a document that holds any query word (ASCII
  whole words, case-insensitive, the first 20, which is how the stores' own full-text query
  reads), and ranks them by BM25 computed over those rows alone (ties by `doc_id`). The
  stores' tokenizer is not reproduced (no stemming, no unicode folding). `GET /search`,
  `GET /documents?q=` and a pack all read through that one function, and a pack's two axes
  share one read.
  The semantic axis never calls `VectorStore.query` (two backends filter after an
  over-fetch, so a hidden row still pushes a public one out): it reads the public document
  ids, fetches each stored vector with `VectorStore.get`, computes cosine locally, and skips
  a row whose vector is missing, unusable or the wrong width. Only those two axes run for this
  key, by allow-list: a graph or plugin strategy is not asked, so a strategy added later fails
  closed. One that did not run is listed in `axes.failed`, and `axes.graph` reads `"absent"`.
  The gates (archived, noise, supersession, class prior) still run over the public candidates.

  **One predicate decides "public", on every surface.** A document is public to this key
  when its stored label is exactly the record `classification.set` writes for `public`
  (`public_label_record()`; no tags, no jurisdiction, classifier `caller`, version `1`).
  The store filter and the per-row gate (`DocumentClearance.permits`, for a public-only
  clearance) both call it, so `/search`, `GET /documents` with and without `q`, a lookup by
  id and a pack fail closed the same way; every clearance above `public` keeps its result
  unchanged. Relabelling a document `public` (`POST /documents/{id}/sensitivity`,
  `trellis curate classify-sensitivity`) now writes that exact record, or refuses with
  `classification_public_discards` and writes nothing when the earlier record holds
  regulatory tags, a jurisdiction, another classification version or a field the schema does
  not know (it replaces `classified_by` and does not refuse over it); it never reports
  success on a document that is still not served. A corpus file's `sensitivity: public`
  frontmatter is stored bare and is not enough: it is served to no external key until a
  person runs `trellis curate classify-sensitivity <doc_id> --sensitivity public`. A test
  pins a record written out by hand against both the filter and the gate, so bumping
  `classification_version` or adding a `DataClassification` field fails a test, with
  instructions, instead of turning every stored row into an empty 200.

  **Public reads are bounded.** A public read lists and tokenises up to 2000 whole documents
  however narrow the question, so a process runs at most 2 at once
  (`MAX_CONCURRENT_PUBLIC_READS`) and refuses the rest at once, never queued:
  `PublicReadBusyError`, HTTP 429 with `Retry-After: 1` (in the OpenAPI spec), and on MCP an
  error result reading `public_read_busy: ... (retry_after_seconds=1)`. Only public reads take
  a slot, so a key above `public` is never counted and a refusal says nothing about hidden rows.
  The limit caps the amplification, not the cost of one read: on a synthetic SQLite store of
  2000 documents of about 20 KB, one external `/search` takes about 1.2 s and an internal
  `GET /documents/{id}` that takes 3 ms idle completes about 4 to 5 a second, not 40, while four
  external loops run, at a limit of 2 or of 1 alike (`operations.md` has the figures).

  An item's text and metadata are read from the stored document row, never from the vector
  row, and cut as a pack cuts them; an item with no stored row is withheld. Metadata is an
  allowlist, `title` and `document_form`, so a key a writer adds later is not served until
  someone lists it. A chunk is never served (a pack, `/search`, `GET /documents`,
  `get_items`), and a chunk id answers as a missing id. No count sees past the filter:
  `withholding` keeps its keys and reads zero, `rejected_items` is empty, `candidates_found`
  counts only what passed, and no MCP surface prints a `**Withheld:**` line. A document row
  carries no `rank`. `/api/version` gives the key the anonymous answer. Its pack draws no
  holdout, reads and writes no session dedup, and emits `pack.public_served` (pack id, served
  item ids, count, key id) instead of `PACK_ASSEMBLED`; the key cannot write a feedback row, so
  no reader waits for one.

  Limits of the read, all in `operations.md`. A document labelled `public` whose record
  carries anything beyond the exact record is not served (it fails closed). A caller's filters
  (`domain`, tag filters) are matched against a public document's own stored `domain` and tags,
  which the response drops, so a filter can test those fields of a document labelled `public`.
  A public document whose embedding is older than its text lets the old words move its semantic
  rank. Documents the corpus ingest split into chunks have chunk vectors and no parent vector,
  so the semantic axis cannot read them (`axes.semantic` reads `ran`); the keyword axis still
  finds them. The ceiling is the newest 2000 public documents, a function of public rows alone;
  above it older public documents are out of reach of both axes and `total_exact` is `false`.
  A stored row whose `metadata_json` is not JSON, or is JSON that is not an object, is withheld
  from a public read and every other row is served; the SQLite store records it as a
  `public_read_unparseable_row` warning, the event a by-id read of the same row uses. One
  `VectorStore.get` per public document on a networked backend is reasoned, not measured.
  A by-id read (`GET /documents/{id}`, `get_items`) of a row whose metadata cannot be parsed
  answers a public-only key exactly as a missing id (a hidden corrupt row cannot confirm a
  guessed id); a store fault still answers 500 and a key above `public` is unchanged. Status
  and body do not depend on hidden rows apart from a store fault; response time does (SQLite,
  `/documents?limit=5` over 200 public rows: 6.2 ms with none hidden, 432 ms with 100,000).

  A differential test builds stores that hold the same public documents, one also holding
  documents the key may not read, and asserts every REST and MCP surface the key can reach
  answers alike (the whole payload, apart from ids drawn per call and clocks). Its worlds
  include a hidden document holding a public word, 1, 5 and 40 hidden documents that match
  nothing, hidden rows with a malformed `auto_importance`, a hidden document whose vector is
  the query's own, 3000 hidden rows beside 2200 public ones (more than one read holds; three
  worlds, none and one repeating each word), and a hidden row whose stored metadata is not
  JSON, `[1]`, `null`, `"str"` or `5`, with and without the queried words in its text; the walk
  covers `POST` bodies for the pack and sectioned routes. A `read` key is run through the worlds
  that must differ, so no pair passes for free. A runtime walk of the real app's routes and the
  server's registered tools, resources and prompts requires each to be rostered by its full
  module path and for the number of routes it was read for, which the two source rules cannot
  do for a route added with `add_api_route`, `@app.get` or `mcp.tool(fn, ...)`. A test names
  `record_feedback` and `save_knowledge` and checks `["read","external"]` is refused both.

  No other caller changes. The test in `test_public_clearance.py` that compares a non-public
  caller with and without the new branch is a weak check: it patches the dispatch predicate
  to the value it already has for those callers, so it shows that those callers take no public
  branch and that a build agrees with itself, and it would not notice a change made inside the
  non-public path. The comparison that would is a base-versus-head run of the packs and
  `PACK_ASSEMBLED` payloads, made outside the suite.

  It does not protect anything an existing key reads, nothing labels a document `public`
  for you, and a `public` label is still a human decision. It is enforced only under auth mode
  `required`; with auth `off`, or `optional` and no key sent, nothing is enforced, and
  trusted-local and stdio MCP callers read at `restricted`. A scoped token set as
  `TRELLIS_API_KEY` is granted every scope over REST (the shared-secret check comes first)
  while MCP keeps the token's scopes. It does not equalise timing. A title is served as
  stored and uncapped (`metadata.title`), markup included; the MCP index lines flatten its
  whitespace and cut it to 80 characters, nothing else.
  `tests/unit/test_sensitivity_rest_roster_rule.py` and
  `tests/unit/test_sensitivity_surface_rule.py` fail a new read route or tool that is
  neither refused nor listed as answering to this key. The ADR sentence saying there is no
  `public` clearance tier is corrected.

- **`live-infra` runs the Postgres event log contract under a non-UTC session.**
  `tests/unit/stores/contracts/test_postgres_event_log_session_zone_contract.py`
  runs `EventLogContractTests` against `PostgresEventLog` on a connection opened
  with `options=-c timezone=America/Los_Angeles`, and adds one case that reads
  `SHOW TimeZone` so a connection that dropped the option cannot pass the suite
  as a UTC run. The existing Postgres event log contract runs under the server's
  default session, UTC, where a naive and an aware UTC value are the same
  instant whether or not the store converts, so a regression in
  `_bound_instant` passed it. The new file needs no workflow edit, because
  `live-infra` already selects `tests/unit/stores/contracts/` and the file
  carries the `postgres` marker the job sets. It has a row in
  `scripts/check_live_floor.py`'s `FLOORS`, so a run that skips it fails the
  job rather than leaving it green. Test-only: nothing under `src/` changes.

- **`trellis analyze holdout` reads as the one-shot readout.** With
  `--by-commit`, each build's row carries the served-minus-withheld mean
  difference (null when an arm is empty), builds serving fewer than 5 withheld
  tasks pool into one `other` row, and the table is labelled descriptive and
  non-decisive. `inference.top_stratum_weight_share` reports the heaviest
  stratum's share of the estimator's weight. A read given `--until` whose
  capture sweeps have not settled past it is refused. It publishes an
  allow-list, not the report with fields nulled: `status` `window not settled`,
  what the caller asked (outcome, rate as given, `--until`, the window bounds,
  ITT and the settle allowance), the planned MDE and N, `settled_window`
  (`checked`, `settled: false`, `reason`, `needs_sweep_after`, `latest_sweep`)
  and one note naming `--operational`. Every other key is absent, not null.
  The evidence is gathered first, so the funnel counts and the task units are
  computed and then discarded, none of it published; the descriptive block,
  the by-build table, the guardrails, the power figures and the inference
  never run. A figure added to the report later cannot reach a refused read,
  and the refusal does not move with a task's outcome, its pack calls or its
  tool-call count. It is not free of behaviour: `needs_sweep_after` is one
  timestamp read off the latest unfinished join, `latest_sweep` moves with the
  sweeps' own times (not with the sessions they parsed), and `reason` carries
  no count but moves with which sources have an in-scope task, the sweep times
  and, as one constant clause, whether an in-scope task is unfinished. A join
  needs an outcome block to be in scope, read as presence only, so a missing
  block can turn a refusal into a full report; that is accepted, because the
  analysed set never holds such a task and capture always writes the block. A
  checked read whose event scan was truncated is refused too, with one constant
  clause naming `--limit` and no count; whether a scan truncates still moves
  with row volume. A checked read that finds several holdout rates names them
  without row counts. `--by-commit` on that read prints the refusal, not a table;
  `--operational` is the early check and gives per-build counts with no settled
  window. A read with no `--until` is unchanged in JSON, and its text prints a
  `window not checked` line. The window is also unsettled
  while an in-window, in-rate task is
  unfinished (a join stamped after its source's last sweep), and only sources
  with such a task are waited on, so a retired source does not hold the read
  open. A capture sweep that parsed no session and lost some to an error no
  longer counts as a completed sweep, in this report and in `--operational`.
  `--by-commit` keys a row on the commit, so one commit under two versions is
  one row naming both, in the full read and in `--operational` alike. The
  agent-type secondary is marked pre-registered, and the analytic MDE and
  N-for-a-10%-effect now size at the analysed `--rate` instead of assuming a
  50/50 split (`analytic_mde` takes a `share`, default 0.5, so existing calls
  are unchanged). The primary estimator, strata, exclusions, assignment and
  serving are untouched; `--operational` prints none of the new figures.

- **Precedent mining and session distillation ask the egress predicate.** Two senders that
  `trellis.llm.egress` rostered as exempt now go through it. `trellis worker mine-precedents`
  leaves a failure trace out of what the model sees when any document in its `evidence_used`
  is labelled above `internal` and the `precedent_mining` route is not declared local; the
  skip is counted as `skipped_egress_withheld` in the JSON report (dry run and live) with an
  `egress_withheld:` text line. Such traces take no seat among the 20 shown to the model, but
  they do count against `--limit`, because the filter runs after the scan stops, so a store
  whose newest failures are labelled can report fewer traces than it holds. A run where every
  failure trace found was kept back is outcome `all_withheld`, not `no_failures`, and
  `below_min_traces` says (`below_min_traces_due_to_egress` in JSON) when withheld traces are
  what put it under the minimum. Session capture does not distil a session whose served packs
  (the transcript's pack ids, read through their `PACK_ASSEMBLED` events) named such a
  document while the `session_capture` route is not declared local:
  `sessions_skipped_egress_withheld`, an `egress_withheld:` line, the session left
  un-watermarked so a sweep over a local route distils it, and not counted as a judge outage.
  **A store that could not answer is not a label.** A document row, a chunk's parent, or a
  pack event that a store raised on, or a gate handed no document store, is counted apart as
  `sessions_skipped_egress_unreadable` / `skipped_egress_unreadable`, logs a warning, makes the
  run `partial`, and fails a strict run (the capture sweep's `TRELLIS_CAPTURE_STRICT`,
  `mine-precedents --strict`); a mine run where every trace was unreadable is `all_withheld`.
  A pack event is read from `injected_item_ids`, `injected_items[]` and `sections[].item_ids`
  together (a sectioned pack written before `injected_items[]` existed carries only the
  section ids); an event that records none of them, or whose lists are malformed, is a
  permanent fact of an immutable event, so the session is withheld (counted as withheld, never
  failing a strict run) and not reported as an outage. A pack that truly served nothing
  (`injected_item_ids: []`) is permitted. A row whose stored bytes do not parse (a pack
  event's payload that is not a JSON object, a document's metadata that is not JSON) is
  withheld too, as is a chunk whose parent row does not parse, because none of them parses on
  a retry. `CaptureFunnel`
  gains the two counts, so `analyze health` reports sessions kept off the route instead of
  calling them sampled out (two zero-valued keys appear in the funnel payload even when
  nothing is withheld; no existing value or text changes). A trace or transcript carries no
  label, so the label is propagated from the documents it cites or was served; gating on the
  route alone would have withheld unlabelled content too. `EgressGate.stored_verdict(doc_id)`
  reads a document's row by id and answers `permitted`, `withheld` or `unreadable`.
  **Unchanged when nothing is labelled, or the route is declared local:** the prompts sent, the
  digest, the candidates and the mined events are byte-identical (tests compare both against
  an ungated run), and a local gate reads nothing. Three cases keep content off a route that
  is not local with nothing labelled: a chunk-shaped id whose parent row is gone (as since
  #1129, where retrieval would judge it by the chunk's own label) and a pack event with no
  readable item list, both counted as withheld because neither passes on a retry, and a store
  that could not answer, or a gate handed no document store, counted as unreadable; so a
  session that was served such a chunk is withheld
  on every sweep, and one withheld session is re-read and re-counted by each sweep with no age
  bound. `PrecedentMiner` now requires its `egress=` gate, and the rule test rosters
  `PrecedentMiner(` and the `_ask_llm` sender (its exempt roster is empty). **Not covered:** a
  pack id the transcript parser could not read, a pack whose event the log no longer holds, a
  trace that summarises a labelled document without citing it, and the MCP `get_items` /
  `get_file_context` calls (their results carry no pack header, so a transcript cannot name
  the documents they returned) are sent as before. No file under `src/trellis/retrieve/`
  changed.

- **Content labelled above `internal` no longer reaches a chat or generate LLM
  route that is not declared local, on the paths listed here.** One predicate, `trellis.llm.egress` (`may_reach_route` for a
  label, `EgressGate` for a stored document, a chunk judged by its parent's
  label as retrieval judges it, and a chunk whose parent row is absent
  withheld), answers "may this content reach this route?"
  and only these paths ask it: `trellis worker
  enrich`, `trellis classify shadow` (`shadow_classify_stale`), the MCP
  reconcile-on-write judge, the session-capture reconcile pass, and memory
  extraction in `save_memory`, `trellis ingest-corpus` and
  `trellis ingest-conversations`. **Embedding is not gated:** stored content,
  labelled content included, still goes to the configured embedder, and an
  operator with a hosted embedder must treat that as egress. A route is cloud unless it says otherwise:
  set `local: true` in the `llm:` block, or in a tier under `llm.tiers`
  (a tier that keeps the parent's endpoint inherits the parent's declaration; a
  tier that moves `provider` or `base_url` does not). `local` is on the route,
  not a write-behaviour knob, and `trellis admin llm-routes --format json`
  reports it. `local: true` is the operator's statement about where the
  endpoint sends content, and only the presence of a URL is checked: it is rejected
  (`llm.local`, `EXIT_STORE`) on a route that names `openai` or `anthropic` with no
  `base_url`; a vendor URL written out, or any other provider name, passes, and a
  local router that forwards to a hosted model is not local.
  A document whose label cannot be read is skipped, not sent.
  Skips are counted under the named reason `egress_withheld`, never only
  logged: `skipped_egress_withheld` in the JSON report of `worker enrich` and
  `classify shadow`, `candidates_skipped_egress_withheld` in the session-capture
  report, `egress_withheld` as a reconcile fallback reason (not a judge
  failure), and `extraction_skipped_labelled` in the corpus and conversation
  sync reports; each text report prints a matching line when the count is
  non-zero. Unlabelled and `internal` documents are sent as before, prompt included,
  with two exceptions: a chunk-shaped id with no parent row is withheld whatever
  its own label, and an unlabelled memory whose nearest stored row is labelled
  is not judged by reconcile. `tests/unit/test_llm_egress_rule.py` is a tripwire for the
  common shapes of a new sender (it derives `.generate(...)` sites off `src/` and
  requires each to be rostered behind the predicate or exempt with a reason);
  the behaviour tests beside each sender are the guard, and the test's docstring
  names the evasions it does not catch. **Effects on what is served, by path.**
  Enrichment and shadow tags on a labelled document stop updating on a route that
  is not declared local; whatever tags it already carries keep being served
  unchanged. `ingest-corpus` sent the text of a labelled document (its label from the handler, or stored on the row and kept by an update) to the extractor
  before and no longer does, whatever the route is declared (the entities land in
  the graph, which carries no label), so such a document stops minting graph
  entities, which feeds the graph axis. With
  `TRELLIS_ENABLE_RECONCILE_ON_WRITE` off nothing changes; with it on and a route
  not declared local, a pair with a labelled side is not judged, the new memory
  is stored as a plain ADD and both rows stay current, so a pack can serve the
  old fact (a pair the judge would have called NOOP stores a second row too).
  Nothing re-judges a withheld pair later. The label is read when a job scans, so
  a relabel between scan and send is not re-read. A labelled document served to a
  session can reach a transcript, be captured unlabelled and become an
  enrichment candidate; that path is not gated. Precedent mining (`_ask_llm` in the learning miner) also sends stored trace summaries to a chat or generate route without asking the predicate. A moved or renamed corpus file loses a label set on the stored row (an update merges stored metadata, a move does not), so every gate, the read gate included, treats it as unlabelled until it is labelled again; a handler that supplies the label on every run keeps it. `trellis admin check-extractors`
  no longer reports an env-key fallback for a route declared local. No file
  under `trellis.retrieve` changed.
- **`trellis classify label-candidates` points a person at documents they may
  want to label.** A read-only scan counts matches of four plain patterns (an email
  address, a US/Canada phone number with separators, a US SSN shape and a
  Luhn-passing card number) and reports the document id, the rule and a count per
  finding. It never prints the matched value, an excerpt or the text around it, in
  JSON, text or logs, and it writes no label, tag, event or queue row; the label is
  applied through `trellis curate classify-sensitivity`. Documents that already
  carry a `data_classification` record are skipped and counted, chunk rows are not
  read, and `--limit` (default 5000) bounds the scan, with `stopped_at_limit` and
  `status: "partial"` saying so. A miss proves nothing and this is not a PII
  guarantee: the rules over-report on shapes such as `icon@2x.png` and 13-digit
  millisecond timestamps, and their precision on a real store is unmeasured.
  `regulatory_tags` is not read or written. No dependency was added.

- **`scripts/upgrade_check.sh` and `.github/workflows/upgrade-check.yml` test
  upgrading and rolling back a SQLite store.** The script installs the previous
  release (the newest release tag that is an ancestor of HEAD and not HEAD
  itself, read from git) and the candidate into separate fresh venvs, then, over
  one set of scratch stores: the previous release writes a document, a trace,
  two entities and an edge, a pack and pack feedback and reads them back; the
  candidate reads them, writes a second set, reads both and runs
  `trellis admin health`; the previous release reads both sets again. Fields the
  script wrote are compared with what it wrote, and fields the build chose
  (content hash, timestamps) must not change between reads by either build. The
  first failure names its step and exits non-zero. The workflow runs on `v*`
  tags, nightly and on demand, with no `pull_request` trigger, and does not gate
  `publish.yml`. Postgres and the other cloud backends are not covered.
  `docs/deployment/runbook.md` gains an "Upgrading" section, linked from
  `RELEASING.md`, that states what the script proves, and that the only
  compatibility refusal is the registry's schema fingerprint, which no release
  has bumped and the script does not exercise.

- **`trellis analyze learning-candidates` says what its candidates are.** `--format json`
  reported only `candidate_count`, which includes every `investigate_noise` row, so a long
  list could not be told apart from a backlog of promotable knowledge. The JSON now also
  carries `by_recommendation_type` (a count per `recommendation_type`; a type with no
  candidate is absent) and `promotion_ready_count` (how many pass `is_promotion_ready`, the
  predicate the digest and `curate review-ready` already use), both over the `candidates`
  list the command prints. The text output prints the same, and now says `0 candidates
  promotion-ready` where it used to print nothing. The count describes one run's list: a
  different `--min-support` or `--days` changes it, `--output-dir` only chooses whether the
  review commands read that run's file, and the count is narrower than what `curate
  promote-learning` accepts, so the help text and the operations guide say so. No existing
  key, candidate or promotion changes. The text table now escapes the recommendation and
  item type it prints, so a type containing `[...]` is no longer deleted by Rich. That also
  fixes an exit code: such a type could make the text output exit 1 where `--format json`
  exited 0, and both now exit 0.

- **`trellis analyze holdout --operational` reports the experiment's health
  without reading an outcome.** A pack holdout needs a check that it is running
  (arm counts and their ratio, the funnel, covariate coverage, per-build
  counts) that does not expose the results it is meant to leave blind. The flag
  emits a separate report model with no outcome-mean, estimate, interval,
  p-value, power, MDE, guardrail or covariate-fit field, no cut-off, analysed or
  post-hoc count, and no pack row count. It does not scan `PACK_ASSEMBLED`: it
  reads the capture joins, the capture sweeps and, for each join, the one pack
  row its first pack id names, fetched by id, so later packs, the number of
  packs and the volume of pack rows never enter it. A test enforces that with
  an event log that allows only the join and sweep events and a first pack by
  id, and hands the report join and sweep payloads that serve only the keys
  the report reads (`retrieval_results`, `retrieval_errors` and
  `pack_ids_unparsed` only from a join that names no pack) and refuse the rest,
  `len`, `repr` and `==` included. That bounds the fixtures' reads, not the
  store: a reader of the events can still read them. Every figure depends only
  on values fixed when a task's first pack was assembled (that pack's time, arm
  draw, build and rate, and, from the session's anchor join, the earliest that
  names a pack, the agent type, brief and the two timing flags set before the
  first retrieval) and on capture sweep times. Nothing read is a later pack,
  the pack count, a re-emitted join's contents, a session's length or an
  outcome value, so reports over several windows, or stored nightly, do not
  vary with them; they do vary with when a join was written, below. Joins and
  sweeps are paged to completion,
  so `--limit` with `--operational` is a usage error (exit 2). One exception is
  disclosed: whether a join carries an outcome block (presence only; a join
  without one is dropped before eligibility). Stated limits: a session with no
  join that names a pack, or no first-pack row, is windowed on its join time
  and counted pooled; a join that names no pack and is too close to a window's
  end to have settled is missing from that night's report and skipped in the
  next (the session has a join before its start), so a stored nightly series
  undercounts it, by join time and not by any treatment value; a task whose
  anchor join is written after its settling sweep (a retried parse error, a
  failed join write, a `--rejoin-since` backfill) counts from the night the
  join exists, and a night asked about again shows a larger `eligible` only if
  a sweep ran between the first pack's settling time and the join's write; and
  a page or more of joins stamped at one instant exits 2 where the full report
  exits 0. A task is
  admitted and windowed on its first pack, so operational `eligible` can differ
  from the full report's on the same night.
  The arm-ratio check runs on `assigned`, the first pack of each admitted join
  at the rate. The inference options are validated as for the full report, so an
  invalid one exits alike with and without the flag; the exit status differs
  across modes for `--limit`, a later pack at another rate and a page of tied
  joins, and is the same across `--format`. With `--by-commit` the
  table is eligible-task counts per build and arm. Default output and exit codes
  are unchanged, and there is no REST or OpenAPI surface for the flag yet.

- **MCP `record_feedback` says when a cited id's credit cannot be confirmed.** The reply keeps its first
  line and gains a further `note:` line when the call names a pack and cites an id in
  `helpful_item_ids` or `unhelpful_item_ids` that the pack did not serve (the first ten, the rest
  counted), or names a pack with no assembled-pack record. `ignored_item_ids` are not checked,
  because the learning join never credits them. The ids are
  still recorded as cited. The event, the `pack_feedback.jsonl` row, the exit status and the
  attribution refusals (flag on or off, unknown packs still failing open) are unchanged. A pack
  that records no served ids gets no note, and the note reads no item a pack held back, so a
  held-out pack answers as an empty one does. A served id the caller may not read counts as
  unserved, and a pack whose served ids are all unreadable reads as unknown to a caller who cites
  nothing as to one who cites. A read that failed says nothing: with the event log unreadable, or
  a served id's readability check failing, there is no note. Ids in the note are clipped to 100
  characters and shown with non-printable characters and backticks replaced by `?`.
  `trellis.feedback.attribution.lookup_pack_membership` is the lookup behind it; unlike its
  siblings it raises on a failed read, so that `None` keeps meaning "no such pack".

### Fixed

- **SQLite outcome store and graph store compare time by instant, not as
  text.** `SQLiteOutcomeStore.query(since=..., until=...)`, `count` and the
  `ORDER BY` behind `limit=` compared `occurred_at` as the writer's
  `isoformat()` text, and `OutcomeEvent.occurred_at` accepts a naive datetime or
  any offset that `append` writes as given, so a `-11:00` outcome that was newer
  than `since` was dropped, a `+14:00` one fell outside `until`, a bound in
  another zone sat on the wrong side of the instant it names, and `ORDER BY`
  with `limit` kept the rows with the smallest digits, not the oldest. The store now filters and
  orders on a generated `occurred_at_utc` column, added to an existing file on
  open without rewriting a stored row, through the shared
  `trellis.stores.sqlite.instant`. It carries three indexes: one on the
  instant, one led by `params_version` (the rollback check) and one led by
  `component_id` (the metrics command), because a virtual column is evaluated
  per row wherever no index covers the read. Outcomes at one instant now come
  back in insertion order on every plan (`rowid` ends the `ORDER BY`), because
  without it a read that scans `idx_outcomes_scope` and then sorts hands the
  sort its rows in scope order, so which rows a `limit` kept from a tie would
  depend on the plan.
  The migration is best effort, as the event log's is: a read-only file or one
  under another connection's write lock opens as before, warns
  (`outcome_schema_migration_skipped`, `outcome_index_creation_skipped`) and
  reads through the same expression unindexed. `append` still writes the text
  it is given. `SQLiteGraphStore` needed no column: every `valid_from`,
  `valid_to` and `created_at` it writes is `utc_now().isoformat()`, so the
  stored side is always one offset, and only the caller's bound was wrong. A
  `-11:00` `as_of` returned the wrong version (or none), a naive `as_of` sat
  below the `+00:00` stamp it equalled, and `compact_versions(before=...)` in
  another zone cut at the digits of its offset, deleting history a `+14:00`
  cutoff should keep or keeping history a `-11:00` cutoff should delete. The
  bound is now converted to UTC before it is compared (`utc_stamp`), in
  `get_node`, `get_nodes_bulk`, `get_edges`, `query`, `get_subgraph`,
  `resolve_alias` and `compact_versions`; the SQL text and its plans are
  unchanged. A test pins the premise, that no writer stamps another offset, so
  a writer that did would fail it. On UTC-only data nothing moves: 56 outcome
  `query` shapes (single and combined filters, `since`/`until`, limits of 1 to
  1000, 300 outcomes on 12 instants) returned the same ids in the same order as
  before, `count` agreed on 10 shapes, and 18 aware-UTC `as_of` probes and 18
  `compact_versions` dry runs of the graph store agreed. Two things do change.
  A naive `as_of` or `before` is now read as UTC, as the trace and event log
  stores read one, and so is inclusive at the instant a version starts
  (`valid_from == as_of` is visible; before, the stored `+00:00` suffix made the
  text longer than the naive bound and it was not). The Postgres graph store
  binds datetimes and is not changed (it reads a naive one in the session's
  zone, as the Postgres event log does), and the Bolt stores are not touched.

  **Upgrade note.** The first open of an existing SQLite outcome store builds
  the column's three indexes while holding the write lock: 7.4 s on a
  million-row file (351 MB growing to 463 MB), against 2.7 s for the single
  instant index alone. Another process writing to the file waits for the build
  and fails with `database is locked` once one build outlasts its 10-second busy
  timeout. That would be at about 1.4 million rows if the build scales
  linearly; only the million-row figure was measured. Take the first open after
  upgrading a store of that size with no writer running. Read-only commands do
  this migration too when the file allows it; under a held lock they skip it
  and warn. Reads at a million rows (median of five, ms, before / after):
  `params_version` plus a 30-day `since`, limit 1000, 84.7 / 20.4; its `count`,
  65.5 / 0.7; one `component_id` with a 30-day `since`, limit 5000, 234.9 /
  126.4; one `component_id`, no time bound, limit 1000, 120.6 / 20.4; a time
  bound alone, limit 1000, 18.9 / 21.8; no filter, limit 1000, 22.7 / 17.6.
  One read is slower: `component_id`, `domain`, `intent_family` and `phase`
  with a 30-day `since`, limit 5000, went from 22.7 to 39.5 ms, because the
  planner now takes the component-led index and scans about 55 thousand rows
  where it used to take `idx_outcomes_scope` and sort a short list. Appends
  carry three more indexes: one run at light load measured 536 and 553 µs per
  event before and after, and interleaved runs under a load average near 4
  measured 1.0 to 1.2 ms before and 1.3 to 1.7 ms after, so expect the cost of
  an append to rise by a third or more on a loaded host. The graph store is
  unaffected by any of this.

- **The Memories tab's label control no longer refuses a repair, and its chunk wording
  names only what is known.** (1) `classification.set` to `restricted` over a record that
  cannot be parsed (a string, an unknown level, no level, `null`) answered `Classification
  unchanged` and wrote nothing, because such a record already *reads* `restricted`; the
  page told the operator it could not be done, and the label stayed `corrupt` for good. It
  now writes a clean record through the same governed write as any relabel
  (`put_document(..., preserve_updated_at=True)`, so recency does not move, with a
  `... (unreadable record replaced)` message). Fields of the old record that validate are
  kept; the rest are dropped and not kept anywhere. A row whose `metadata` is not an object
  still fails, and the page now says so. A
  record that states the level is still a no-op, and `public` over a record carrying tags
  is still refused (`classification_public_discards`). A readable-as-`restricted` row
  serves exactly as before: the effective label is `restricted` before and after. (2) A
  chunk whose own record is corrupt is no longer told to "choose another label" (a chunk
  cannot be relabelled, and relabelling its parent does not replace its record). (3) A
  chunk that reads `restricted` is no longer said to read its parent's label: the server
  reports a restricted parent, a parent whose record cannot be parsed and a parent it could
  not read alike, so the badge names all three. (4) `GET /documents/{id}` on a chunk reads
  its parent twice for a key below `restricted` instead of four times: the read gate and the
  `label` block now share one `DocumentClearance`. No change to what any key may read.

- **MCP `revoke_api_key` and `list_api_keys` no longer hand a store's error text to the
  caller.** An exception that escaped either tool (a store or event log that would not
  open, say) was answered with `Revoke failed: <its text>` or `Listing failed: <its text>`,
  and the text sanitizer lets a host, a user or a file path through. Each tool now answers
  `status: error` with one fixed message, like REST's server fault, and for an exception
  that escapes the tool the class goes to the server log only. A driver error caught
  inside the revoke handler still answers `status: failed` with
  `Execution failed: <its class name>`, which names the class and no driver text. The
  operations guide's API-key errors list also gains the 409 a stored admin key gets for
  revoking itself.

- **A stored row whose metadata is JSON but not an object no longer fails every
  document read by a `read` or `confidential` key.** `metadata_json` of `[1]`,
  `5`, `"str"` or `true` parses, so the store returns it, and
  `DocumentClearance.sensitivity` raised on it (`dict(5)`): `GET /documents`
  (with or without `q`), `GET /search` and `GET /documents/{id}` answered 500 for
  those keys while one such row existed, whoever it belonged to. The row holds no
  label the gate can read, so on a direct read it now reads `restricted`, the same
  fail-closed reading a present-but-malformed label record gets. A `read` or
  `confidential` key is served every other row and not this one (by id: 404, as a
  missing id answers); a `restricted` or `admin` key is served it, as it is every
  row; an `external` key never was. A list of pairs with a key that is not a string
  (`[[1, 2]]`) failed the same way and reads the same way. Nothing else does:
  `null`, an empty value (`[]`, `""`, `0`, `false`) and a list of string-keyed pairs are
  judged as they always were, and the `label` of such a row is unchanged too. A chunk of such a
  row reads `restricted` as its parent does: before, it was judged on its own label,
  so a list with `include_chunks=true`, a search and a by-id read served it to a
  `read` key while the parent was withheld. That tightens by-id as well (it answered
  200 for such a chunk). The `label` that `GET /documents` and `GET /documents/{id}`
  attach for a `restricted` or `admin` key reports such a row as `sensitivity:
  restricted`, `corrupt: true` (it said `internal`, a clearance that cannot read it).
  The same change stops the MCP `get_items` call and the overwrite refusal raising
  on one such row (each now judges that id as `restricted`), and the graph and REST
  pointer concealment (a node, a version list, an observation) now drops a pointer
  that names one for a key below `restricted` instead of raising. A precedent
  listing no longer blanks every row it judged in the same batch when one source
  is such a row: only that source's precedent is withheld, where a readable one
  beside it was withheld too.
  A pack is unchanged, and so is the one place it reaches this gate: a served item
  whose `supersedes_doc_id`, `updates_doc_id`, `evidence_ref` or `source_item_id`
  names such a row still raises at `internal` and `confidential` and keeps the
  pointer at `restricted`, as it did. That is deliberate, for the measurement
  freeze, and it is the one failure kept; the pack path passes
  `fail_closed_on_unreadable_label=False`. The egress gate passes it too, so its
  verdicts do not move. Pinned by a test that builds packs through `builder_factory`
  for an unscoped caller over each shape, with and without a pointer to it.
- **A by-id read by an `external` key answers 404 for a row whose `metadata_json`
  is bytes that are not UTF-8 or an integer past `json.loads`'s digit limit.**
  `GET /documents/{id}` and `get_items` answered 500 for such a row where the list
  already withheld it, so a key could tell a row from a missing id.
  The by-id read now treats `UnicodeDecodeError` and a `ValueError` whose text is the
  digit-limit message as the row's own; any other `ValueError` is still a store fault
  and still answers 500. The egress verdict does not use this test, so it is unchanged.
  Not covered: `get_file_context` raises `AttributeError` on a row whose metadata is
  `5`, before and after this change. Also not covered: a key above `public` still answers 500 for such a row, because the store cannot return it; a public row whose own text
  column is not UTF-8 still fails every external list, search and pack.
- **A row whose event type this build does not know no longer fails every read
  that reaches it.** A newer build can append an `event_type` an older one lacks,
  and both event logs turned the stored string into `EventType(...)` strictly, so
  `GET /api/v1/events` (and any read with no `event_type` filter) answered 500 until
  the older server was redeployed. `SQLiteEventLog` and `PostgresEventLog` now leave
  such a row out of `get_events` and log `event_log.unknown_event_type_skipped` at
  warning level: the operation, the number of rows skipped, and the stored type
  strings with a count each (at most 10 types, each cut to 64 characters). It never
  carries a payload, entity id or any other field. `get_event` reads such a row as
  absent (`GET /api/v1/events/{id}` answers 404) and logs the same way. Nothing
  deletes or rewrites a row. A page that held a skipped row is read again restricted
  to the types this build knows, so `limit` still returns up to `limit` readable rows
  and `scan_events` still reads a full page as possibly truncated; a page with no
  such row sends the one statement it always did. A read that names an `event_type`
  is unchanged. A field of a readable row that fails to parse still raises, as it
  did. **`count()` is unchanged and counts every stored row**, so an unfiltered
  `count()` (and `total` in `GET /api/v1/events`) can exceed the rows `get_events`
  returns, and `scan_events` with no `event_type` over-reports `matched` and `dropped`
  by the skipped rows; every shipped caller names a type. The response says nothing
  else about a skipped row, so the Events tab can show "2 of 3" with Older enabled, or
  its empty message beside "0 of N" when every row is unknown. This helps only builds that
  carry it: an older build still raises on a type it does not know. The
  Postgres statements are covered by a no-database test of what is sent and returned
  and by new cases in the live contract suite, which run against a real server only in
  the live-infra job.
- **A flaky test: a session-dedup test compared two pack id lists in order.**
  `TestSessionDedup` in `tests/unit/mcp/test_external_key_events.py` asserted that two
  ordinary-key packs for the same query held identical id lists. The documents that rank
  below the public ones tie on every axis, and what orders them is each row's own clock
  reading in `_apply_recency_decay`, so a stall between two rows reorders them (and can
  change which of the tied bulk documents is served). Two CI runs failed this way, on
  Python 3.11 and 3.12, with the same three documents in a different order. The tests now
  compare which documents were served, and the test about what an external pack records
  compares the public documents only. Test-only: no change under `src/`, and no pack
  changes.
- **A document row whose metadata cannot be read no longer fails every read by
  an `external` key on SQLite.** The label predicate the public path runs
  through `DocumentStore.list_documents` raised on a row whose `metadata_json`
  is not JSON, is JSON that is not an object (`[1]`, `null`, `"str"`, `5`), is
  not UTF-8, has bytes after a NUL, is JSON5 rather than JSON, or is nested past
  the parser's limit, so a pack, `GET /search` and `GET /documents` answered 500
  for every external key while one such row existed, whoever it belonged to. It
  also read a JSON string whose text is the public label record as that record,
  so such a row matched the filter (the later per-row gate withheld it). The
  public filter is now a `trellis.stores.base.document.ReadableMatch`, a dict
  that only a readable row can match: the SQLite store parses the column as the
  read that follows does (`json.loads`), withholds a row that does not parse as an
  object, serves every other row (a row holding `NaN` is readable), and records
  each withheld row as a `public_read_unparseable_row` warning (the event a
  by-id read of the same row already uses). **Not covered:** a row labelled
  public whose `doc_id`, `content`, `content_hash`, `created_at` or
  `updated_at` is not valid UTF-8 still makes every external read answer 500
  while it exists, on SQLite as before.
  Postgres needed no change for unreadable metadata: its predicate is
  `metadata -> key = value`, which is NULL, not an error, on a row that is not
  an object. Every other read is unchanged, row by row: a plain dict filter, a
  scalar filter, no filter and every call by a key above `public` answer as
  before, including the malformed row. `ReadableMatch` is a `dict`, so a store
  that does not know it behaves as it did.


- **`trellis admin draft-promotion-adr` no longer reads a broken `--output` as
  free.** The overwrite check used `Path.exists()`, which answers absent for a
  symlink loop, a dangling link and a path under a regular file, so the command
  went on to write and died with a Python traceback in both formats. A path with
  anything at it is now present: without `--force` the run is refused ("Refusing
  to overwrite existing ADR", exit 1, as for a regular file). That now includes a
  dangling link, which used to be written through when its target directory
  existed and to crash when it did not. With `--force`, a write that
  fails answers `Could not write the ADR at <path>: <reason>` (text), or
  `{"status": "error", "message": ...}` under `--format json`, and exits 2
  (`EXIT_VALIDATION`); both formats exit alike. A forced write through a dangling
  link whose target directory exists still creates the target.

- **The Postgres event log reads a naive timestamp as UTC, whatever the
  session's time zone.** `PostgresEventLog` bound a naive `datetime` as it
  came, which psycopg sends as `timestamp` and the server reads in the
  session's time zone. Under any session but UTC a naive `occurred_at` was
  stored hours away from the instant its digits name, and a naive `since` or
  `until` named another instant, so the same naive value meant different
  things to SQLite, to the trace store and to this log. Against a scratch
  Postgres 16 in `America/Los_Angeles`, a naive event stamped
  `2026-03-04T05:06:07` was stored as 13:06:07 UTC, an `until` at 05:06:07Z
  missed it, `count(since=...)` read one of two events, and two event log
  contract cases failed (the naive `occurred_at` and the naive-and-aware
  ordering ones); all 53 contract cases passed under `UTC`, and under
  `America/Los_Angeles`, `Pacific/Kiritimati` and `Pacific/Pago_Pago` once the
  binds below were in. `append` now binds a naive `occurred_at` and
  `recorded_at` as UTC, `get_events` a naive `since` and `until`, and `count` a
  naive `since`, on the trace store's rule (`as_utc`). An aware value reaches
  the driver as the very object it was, so a deployment whose callers pass
  aware datetimes sees no change; it is not passed through `as_utc`, which
  clamps a stamp at the edge of `datetime`'s range where the server today
  stores the instant it was given. Rows already stored under a non-UTC
  session are not rewritten. `EventLog.get_events` now says both backends read
  a naive bound or `occurred_at` as UTC; that replaces the last sentence of the
  SQLite entry below, which called the Postgres case unchanged. Reads still
  have no tie-break: `ORDER BY occurred_at` on Postgres orders events at one
  instant as the plan happens to, where SQLite uses insertion order. That
  stays out of this change on purpose, because the session dedup read keeps
  the newest `limit` `PACK_ASSEMBLED` rows of a session by that order, so a
  tie-break could change which tied rows survive the cut, which ids are
  deduplicated out of the next pack, and so what a pack serves. The new
  mocked-pool test (`tests/unit/stores/test_postgres_event_log_binding.py`)
  runs wherever psycopg is installed; `live-infra` runs the contract suite
  under the server's default session, which is UTC, and under
  `America/Los_Angeles` too (see the session-zone contract entry under Added).

- **Docs no longer say the eval harness is in this repo, or that roadmap gate N3
  is open.** `docs/design/eval.md` described `eval/runner.py`, `eval/scenarios/`
  and a CI smoke test under `tests/unit/eval/` as living here; the harness moved
  to the `trellis-evals` repo on 2026-07-12 and this repo keeps only
  `eval/reports/`. The page now says so and marks each command as run from that
  repo. `plan-evaluation-strategy.md` and `plan-real-corpus-eval.md` carry the
  same path note the other stamped plans do, and
  `docs/agent-guide/program-convergence-eval.md` and one path in
  `operations.md` name the repo. ROADMAP gate N3 said #194 stays open; it closed
  2026-10-29, and the gate now states its acceptance command and a dated run.
  Docs only; no code, test or served pack changes.

- **SQLite event log time bounds compare `occurred_at` by instant, not as
  text.** `get_events(since=..., until=...)`, `count(since=...)` and the
  `ORDER BY` behind `order=` and `limit=` compared the writer's `isoformat()`
  text, so an event stamped `-11:00` that was newer than a `since` bound read
  as older and was dropped, a `+14:00` event fell outside an `until`, and a
  bound given in another zone, or a naive stamp, sat on the wrong side of the
  instant it names. `EventLog.get_events` now documents inclusive by-instant
  bounds, and `SQLiteEventLog` filters and orders on a generated
  `occurred_at_utc` column with two indexes, added to an existing file on open
  without rewriting a stored row: one on the instant and one led by
  `event_type` (Postgres already has the matching `(event_type, occurred_at)`
  index). A read that names an event type, such as `count`, the session dedup
  and the recency lookups, is a range scan on the second. A read that filters
  on `source` and then compares or orders the instant has no index led by
  `source`, so it evaluates the expression per matching row: 122 ms before and
  598 ms after on a million-row log. Events at one instant now come back in
  insertion order (newest first for `order="desc"`) on every plan; before, the
  order among them depended on the plan, so a `desc` `limit` that cuts a tie
  can return other rows of that tie than it did. The migration is best effort,
  as the trace store's is: a read-only file or one under another connection's
  write lock opens as before, warns (`event_log_schema_migration_skipped`) and
  reads through the same expression unindexed. The expression, the bound and
  the migration now live in `trellis.stores.sqlite.instant`, which
  `SQLiteTraceStore` uses unchanged in behaviour. `idx_events_occurred_at`
  stays, because an earlier build expects it; `append` still writes the text it
  is given, so `get_event` returns the `occurred_at` it was handed, naive or
  offset. Eight by-instant cases join the event log contract suite, so Postgres
  runs them under `live-infra`. The Postgres backend binds a naive datetime
  without normalising it, which psycopg sends as `timestamp` and the server
  reads in the session's time zone, so the naive case holds there under a UTC
  session only; it is not changed here.

  **Upgrade note.** The first open of an existing SQLite event log builds both
  indexes while holding the write lock, about 5 to 7 seconds per million rows
  (5.2 s at one million, 15 s at three, 37 s at five with a cold cache).
  Another process writing to the file waits for the build and, once one
  build outlasts that writer's 10-second busy timeout, fails with
  `database is locked`: no failure at three million rows (longest stall 7.7 s),
  three at five million. Take the first open after upgrading a log of several
  million rows with no writer running. `trellis analyze` and every other
  read-only command do this migration too when the file allows it; under a held
  lock they skip it and warn. Postgres is unaffected.

- **A refused command under `--format json` answers with one JSON object, not a
  Rich line.** `trellis extract refresh` (all eight refusal branches),
  `trellis classify shadow` and `trellis worker enrich` / `mine-precedents`
  without a usable LLM client, `trellis worker tune` on a malformed
  `learning.auto_promote` config, and `trellis analyze replay` on a
  `--graph-selection` conflict or a rejected replay policy each printed prose and
  exited non-zero, so a caller parsing stdout got a decode error instead of the
  reason. They now emit `{"status": "error", "message": ...}`, the shape their
  neighbours use. Exit codes are unchanged, and the human-format text is
  byte-identical. The three LLM-client and config helpers keep their signatures:
  they read the running command's `--format` through
  `trellis_cli.output.active_output_format`, which answers `text` outside a
  command. `trellis admin migrate-graph`'s config-file, step and capacity
  refusals were left as prose; the next entry covers them.
- **The remaining refusals under `--format json` answer with one JSON object
  too.** `trellis admin migrate-graph` (its five `--from-config` / `--to-config`
  refusals, a source over `--max-nodes`, and a run a store error aborted),
  `trellis admin show-proposal` and `trellis admin list-proposals` on a blank id
  or a non-positive `--limit`, `trellis admin draft-promotion-adr` on an unknown
  candidate or an existing output file without `--force`, and the learning
  parameter file guard shared by `trellis analyze learning-candidates` and
  `trellis worker curate` each printed prose on stdout and exited non-zero. They
  now emit `{"status": "error", "message": ...}`. An aborted `migrate-graph`
  run also carries the next step under `hint`, where text prints it as a second
  line, and still carries no `copy_scope`. The proposal commands add
  `"error": "validation_error"` so their existing `error` key stays populated.
  Exit codes are unchanged by this entry (`migrate-graph` config file `2`, step
  abort `5`, the others `1`); a source over `--max-nodes` changes in the entry
  under Changed. The human-format text is byte-identical. One success path
  changes: `draft-promotion-adr --force` under
  `--format json` no longer prints its "Overwriting existing file" line ahead of
  the JSON object, which made stdout unparseable at exit `0`; the warning is
  still logged and text still prints it.
- **`trellis admin quickstart` stops on a config path it cannot read instead of
  initializing over it.** `config.yaml` as a dangling or looping symlink read as
  absent (`Path.exists()` answers `False` on `ENOENT`/`ELOOP`/`ENOTDIR`), so the
  first-run branch wrote a config through the link and reported success, and a
  `config_dir` that is a file crashed on the mkdir with a traceback. The check is
  now `path_is_present`, and the registry's own read raises the `ConfigError`
  that names the file. **Exit code change, in those cases only:** `0` (link) or
  `1` (file) becomes `5` (`EXIT_STORE`), in both formats.


- **`upsert_edges_bulk` on ArcadeDB keeps its returned ids when the post-commit
  recount read fails (closes #1078).** The one read that finds triplets with
  more than one current row ran outside the per-triplet handling, so a failure
  there raised from a batch that had already committed: the caller lost every
  id and no duplicate was repaired. It now follows the repair beside it: the
  failure is logged as `edge_duplicate_current_recount_failed` (`path`, `edges`,
  `error_type`), the batch returns the ids it committed, and a duplicate that
  read would have found stays until the triplet is next written, when the
  ordinary recount repairs it. `upsert_edge` still raises from its recount, as
  its write has not returned.


- **Broken relative links in `docs/` are repaired, and a test keeps them
  repaired.** Twenty-five links outside `docs/archive/` pointed at a path or
  heading that no longer exists (eval-harness files that left the repository,
  a deleted worker module, a renamed heading, a `../` count one short, and
  `path.py:12` line suffixes that GitHub reads as part of the filename). Each
  is fixed, or unlinked where its target was removed on purpose.
  `tests/unit/test_docs_links_rule.py` fails on a relative link or in-page
  anchor that does not resolve in `docs/` (outside `docs/archive/`), `README*`
  or `CLAUDE.md`. Archived documents are history and keep their links as
  written; `docs/archive/README.md` says so.
- **`trellis admin quickstart` no longer reports `ok` on a `config.yaml` the
  registry refuses, `trellis admin migrate-graph` no longer tracebacks on a
  graph store that will not open, and `trellis admin serve` reads
  `TRELLIS_API_PORT` the way `trellis serve` does.**
  - Quickstart answered `stores_already_initialized` from the file's presence
    alone, so an unknown top-level key or an unresolved `${VAR}` exited `0`
    with `status: ok`, wrote `.gitignore` and printed a register command for a
    server whose every later command exits `5`. It now loads the registry for
    the config directory first: the refusal is a `ConfigError`, exit `5`, in
    both `--format`s, before anything else is written.
  - `migrate-graph` let the sqlite backend's own errors out of
    `_load_graph_store_from_yaml` (`sqlite3.DatabaseError` on a file that is not
    a database, `OSError` on an unwritable or impossible path, `TypeError` on a
    `db_path` of the wrong type) as a traceback and exit `1`, for the source
    and the destination alike. They are now a `StoreError` (or a `ConfigError`
    for the wrong-type case), exit `5`, in both formats. A driver error we do
    not recognise is named by class only; its text can quote a host or a row.
  - `trellis admin serve` took `TRELLIS_API_PORT` through Typer's `envvar=`,
    so a non-integer value exited `2` with a usage error while `trellis serve`
    and `trellis-api` exited `5`. It now goes through `resolve_api_port` and
    exits `5` with the same message; `--port` still beats the variable. The
    runbook's `TRELLIS_API_PORT` row is corrected to match.

- **MCP `save_memory` refuses a `lifecycle` or `evidence_ref` in its `metadata`
  argument** (`INVALID_PARAMS`, whatever the value, nothing written, `data.field`
  names the key). The tool stored the caller's metadata as given, so a
  `lifecycle` written at a graph node's id withheld that node, and an
  `evidence_ref` made the memory the successor another item's `superseded_by`
  resolves to. It is the rule `POST /documents` already holds (#1082), taken from
  the same table. It judges only what the caller sent, so `supersedes=`, a
  reconcile SUPERSEDE verdict and `save_knowledge` write as before. Rows already
  stored are not re-judged. Still open under #1057: a graph node's
  `evidence_ref` through `entity.update` and `observation.record`, identity keys
  on `POST /vectors` rows at an id naming no document, the graph-node id
  collision, and dedup-winner judging (a serving change).

- **On Postgres, `upsert_nodes_bulk` no longer closes a newer node version with
  an earlier timestamp.** It read the clock before its transaction, so a
  concurrent `upsert_node` that committed in between left a current row the
  bulk `UPDATE` then closed with a `valid_to` earlier than that row's own
  `valid_from` ([#1106](https://github.com/ronsse/trellis-ai/issues/1106)). No
  `as_of` query could see the closed row, and the bulk version's `valid_from`
  sat before the version it replaced. The write now locks the current rows
  (`FOR UPDATE`, in `node_id` order) and reads the clock after the lock, as
  `upsert_node` does, and takes `created_at` from the locked rows. A bulk write
  that loses a race to a concurrent create or update still raises `StoreError`
  and rolls back. `upsert_edges_bulk` was checked for the same defect and does
  not have it: it already reads the clock after its edge locks, and a test now
  pins that.

- **On Postgres, `bind_alias_if_absent` no longer takes an alias from an owner
  that a concurrent write has just re-versioned.** On the conflict path it read
  the owner's current node row with `FOR SHARE`. If another transaction had
  closed that row and committed while the read waited, the read returned
  nothing, because the new version is not visible to the same statement, and an
  empty read was taken as "the owner is gone": the alias was rebound to the
  claimant and the call returned `REBOUND`
  ([#1107](https://github.com/ronsse/trellis-ai/issues/1107)). An empty read is
  now repeated in a new statement before the owner is treated as gone. An owner
  with no current row at all is still replaced.

- **A `TRELLIS_API_PORT` that is not a port number is a one-line configuration error
  from `trellis serve` and `trellis-api`, and no longer takes down every `trellis`
  command.** `trellis_api.app` ran `int()` on the variable at import, and
  `trellis_cli.main` imports it for every command, so a value like `abc` ended
  `trellis serve`, `trellis admin stats --format json` and the rest in a `ValueError`
  traceback with exit `1`. The port is now resolved when a server starts
  (`resolve_api_port`): an empty variable is the default `8420`, a flag beats it, and
  anything that is not an integer from 0 to 65535 raises `ConfigError`, which
  `trellis serve` prints and exits `5` on, as it does for any configuration error, and
  `trellis-api` prints to stderr and exits `5` on. `trellis serve` has no `--format`
  option, so its exit does not vary by format. `trellis admin serve` is unchanged: it
  still reads the variable through its option and rejects a bad value as a usage error,
  exit `2`, where before it never got that far. On `trellis serve`, a bad value beside
  `--port` is ignored, as a flag beats the variable.

- **The Precedents tab reads the learning-candidates route's `status: "error"` as the
  Review tab does, and a failure shows its reason.** The empty state's line about
  waiting candidates said "could not be checked just now" for every error answer and
  for a failed request alike. The two "nothing written yet" codes
  (`learning_artifacts_dir_missing`, `learning_candidates_missing`) now read as no
  candidates awaiting a decision and keep the server's hint; any other code, or a
  request that failed, reads "could not be checked" followed by the hint and code, or
  the request's message. The two tabs share one list of codes. The REST response is
  unchanged.

- **`SchemaFingerprintMismatch` no longer tells an operator to "Run migrations".** No
  such command exists (`docs/deployment/runbook.md`, "Upgrading", says so). The message
  now says the store was last written under a different backend or schema version, and
  names what can be done: set the store's `backend` back to the recorded one, run the
  build that wrote the store, or restore a backup taken before the change. It adds that
  `TRELLIS_SKIP_FINGERPRINT_CHECK=1` starts without the check and does not convert the
  store, where it used to call that a way to "bypass during a migration window". The
  check itself is unchanged.

- **An attribution refusal now puts the ids it promises in the text the client receives.**
  With `TRELLIS_REQUIRE_PACK_ATTRIBUTION` or `TRELLIS_REQUIRE_BODIED_ATTRIBUTION` on, MCP
  `record_feedback` refused an uncited call and said the served ids were available, but they
  rode only the error's `data`, which FastMCP drops before a client sees the result. The message
  now ends with the ids (`Served ids:` for the pack gate, `Ids still owed a verdict:` for the
  bodied gate), capped at 20 with the count of the rest stated. They are the ids the caller may
  read, so a pack's items above its clearance are neither listed nor counted. Each id is
  clipped to 100 characters, and a non-printable character or backtick in one becomes `?`,
  so a stored item id can neither lengthen the text nor write a line of its own; the pack id
  the refusal names is echoed as given. `data` and its 60-id cap are unchanged, and no refusal is added or removed.

- **The Review tab reads a fresh deployment as an empty queue, and a real failure there shows
  its reason.** `GET /learning/candidates` answers `status: "error"` when no writer has
  produced the artifact yet (`learning_artifacts_dir_missing`, `learning_candidates_missing`),
  and the UI drew that as a failure: a red `!` on the count badge and an error body. Those two
  codes now render as an empty state that keeps the server's hint (the directory looked in and
  how to fill it) with a count of 0. `learning_candidates_unreadable`, `stores_dir_unconfigured`
  and any code the page does not know still render as errors, and the error body now carries the
  hint: it read `Failed to load undefined: undefined` since `reviewError` took a label, because
  one call site still passed it a string. The REST response is unchanged (same `status`, `code`
  and `hint`, so the OpenAPI spec and the CLI are untouched); a client that needs "not written
  yet" still reads `code`. The Precedents tab's one line about waiting candidates still reads
  `status: "error"` as "could not be checked" (fixed in the entry above).

- **`trellis admin serve` reads `TRELLIS_API_HOST` and `TRELLIS_API_PORT`, and the
  deployment docs describe the scoped-key auth that is built.** The operator
  runbook listed both as server settings, and `trellis serve` and `trellis-api` honour them,
  but `admin serve` ignored both and bound `127.0.0.1:8420`.
  It now takes them as the option defaults: a flag beats the variable, an empty variable is
  the default, and a port that is not an integer is a usage error (exit 2) instead of being
  ignored. **Behaviour change:** a deployment that sets either variable for another
  process in the environment `admin serve` runs in used to get the loopback default and now
  gets the address the variable names. The fail-closed bind check runs on that address
  exactly as on a flag, so `TRELLIS_API_HOST=0.0.0.0` without `TRELLIS_AUTH_MODE=required`
  (or `TRELLIS_API_ALLOW_INSECURE_BIND=1`) now refuses to start with `ConfigError`, exit 5,
  where it used to start on loopback. With neither variable set nothing changes, and no
  default, auth mode or check changed. The operator runbook's auth section now starts from
  `TRELLIS_AUTH_MODE=required` and `trellis admin api-keys create` and says which scope the
  scheduled loops need (`admin`); it also warns that a scoped token exported as
  `TRELLIS_API_KEY` is read as the legacy shared secret and gets every scope. The runbook's
  reconcile section names `trellis admin reconcile-feedback` where it said there was no CLI,
  and its examples call the client-side variable `TRELLIS_ADMIN_KEY`. The setup-decisions
  page marks the scoped-credential, UI, readiness/metrics, ArcadeDB-credential and
  data-classification rows **Now**, as built, and no longer calls scopes inclusive (only
  `admin` implies the others). The ECS runbook's task definition sets
  `TRELLIS_AUTH_MODE=required`, which the image's `0.0.0.0` bind needs to start. The README
  endpoint table lists `POST /api/v1/packs/{pack_id}/feedback`, the route that takes
  per-item attribution, where it listed `/api/v1/feedback`, which needs a `target_id`.

- **`trellis admin migrate-graph` now says what it copies and what it leaves behind.** The
  command reads current rows and writes them through the destination's `upsert_*` methods, so a
  node with three SCD-2 versions arrives with one, the destination sets each row's timestamps
  and mints every edge and alias id, edges and aliases are read through the current nodes (one
  attached to an id with no current node is never read), and no store but the graph is touched.
  A clean run reported `status: ok` and said none of that. A run that finishes now states it,
  in both formats and whether or not anything was lost. `--format json` gains one key,
  `copy_scope`: `current_rows_copied` (nodes, edges, aliases written, or that would be
  written under `--dry-run`), `source_version_rows_not_copied` (the source's closed rows,
  counted with `compact_versions(dry_run=True)`, which deletes nothing) with
  `source_version_rows_counted`, `current_edges_not_reached` (the source's current edge count
  less the edges the run read) with `current_edges_not_reached_counted`, `unreached_note`
  (aliases have no count), `timestamps_preserved: false` with a note, and `not_moved`
  (documents, traces, event log, vectors, blobs, feedback). A source that cannot give a count
  reports `null` and a `false` flag, never `0`. Existing keys keep their meaning, `status` is
  still `ok` on a clean copy, and exit codes are unchanged and independent of `--format`. The
  text form prints six lines after the summary. A run that aborts on a store error (exit 5)
  prints text in both formats, no JSON and no `copy_scope`, and the destination may hold a
  partial copy; a source over `--max-nodes` exits 1 before writing anything. A re-run adds
  missing rows and neither updates nor removes existing ones, and `--dry-run` creates the
  destination database. The help, README, `docs/agent-guide/operations.md` (a new
  `migrate-graph` section, including the exit codes as observed through the entry point, two of
  which end in a traceback) and the deployment pages that send a reader from SQLite to another
  backend state the same limits. Checked sqlite to sqlite only: the Postgres and Neo4j paths
  were not run, and ArcadeDB inherits the Bolt `compact_versions`, which has no ArcadeDB test and
  no live run here. It adds no migration command and changes nothing about
  what is copied or any exit code.

- **`StoreRegistry.validate()` no longer builds a store whose URI its own pre-flight refused.**
  A Postgres store configured with a `dsn` the check rejects (`postgres:///db`, `://host/db`)
  was still constructed, so `validate()` waited out the connection pool's 30 s timeout and
  added a second `PoolTimeout` entry for a store the `ConfigError` had already named. The
  aggregate now names that store once, from the URI check, and returns without connecting.
  The checks that precede the constructor still run for it (unknown backend, a missing driver
  package, a config key the backend does not accept); a connection or schema error that only
  the constructor raises is reported once the URI is fixed. The skip is keyed by store, so a
  store carrying the same string under a backend that accepts it, and a store another
  pre-flight check names, are built as before. The `RegistryValidationError` type, the
  `(store_type, exception)` pairs and the `ConfigError` text are unchanged; its "for N
  store(s)" count is of entries, so it is one lower for such a store.

- **The `analyze holdout --by-commit` help and `holdout.py` docstring no longer
  say the table has "no estimate".** It prints each arm's outcome mean per
  build; what it omits is an interval and a p-value. `analyze value`'s help no
  longer says the system has no withhold arm and points to `analyze holdout`.


- **`worker mine-precedents` counts failures against `--limit` and no longer mints duplicates
  on a rerun.** The miner read the newest `--limit` traces and only then kept the
  failure/partial ones, so a run of recent successes hid every older failure and the command
  reported nothing found (`--dry-run` shared the shape). `--limit` now counts failure/partial
  traces: the store is read newest first in widening reads (the first at least 100 wide, then
  doubling) until it holds enough to analyse (`max(min(--limit, 20), --min-traces)`, since at
  most 20 are shown to the model), the store ends, or the new `--scan-cap` (default 5,000
  traces) is reached. The read has no cursor because `until` is inclusive and traces can share a
  `created_at`; a scan that reaches the cap reads up to three times `--scan-cap` rows in all.
  Both formats carry an `outcome` that says why a run produced nothing: `no_failures` (the
  store was read to its end), `read_bound_hit` (the cap stopped the read short of what it
  wanted, so older traces were not read; not the same as none), `below_min_traces`,
  `skipped_unchanged`, `no_candidates` (the model returned none) and `llm_error`, with
  `traces_examined`, `scan_cap` and `read_bound_hit`; text output names every outcome,
  including those two. `failure_traces_in_scope` is the failures found (at most `--limit`),
  and the read stops once it has enough to analyse, so it is not a count of the store's
  failures. A malformed model reply still raises.
  `--limit` below `--min-traces` is refused (exit `2`, both formats) and so is `--min-traces 0`;
  zero failures found is `no_failures` whatever the minimum is. A failed model call reports
  `status: "partial"` beside `outcome: "llm_error"` in JSON; the exit is `0` for every outcome
  in both formats unless `--strict` is given, which exits `1` on `llm_error` in both. The
  default exit is unchanged from before, a choice that can be revisited.
  Each mined candidate event now records `source_digest`, a digest of the (at most 20) newest
  failure traces the model was shown and the `--domain` scope, plus `mining_run_id` and
  `run_candidate_count`. A run's events are written only after every item in the reply has
  validated, and a later run skips only when some one run has all its declared events among
  the newest 200 for that digest, so a run cut off by a failed write is retried and a run of
  more than 200 candidates mines again each time. A skip asks no model, writes nothing and
  reports `skipped_unchanged` with `already_mined_candidate_ids`, in text and JSON;
  `--dry-run` reports it as `would_mine: false`. A new failure among the newest 20 changes the
  digest, so the next run mines again. A new success does not, unless it pushes a failure out of
  the read window; the shrunken set is a different input and mines again. Failures beyond the
  newest 20 are not paged. The key is the input, not the output: two candidates with different
  wording are never judged to mean the same thing; `no_candidates` and `llm_error` write nothing,
  so they leave nothing to skip against and every scheduled run pays for the call again; and
  candidates minted before this change carry no digest, so the first rerun over the same
  failures mints once more.
  `PrecedentMiner.mine` and `.plan` return the report the command prints.
  `generate_precedent_candidates` still returns a list of candidates, but `limit` changed
  meaning (it counts failures, not traces read, and at most 20 are analysed), it raises
  `ValueError` for a `limit` or `scan_cap` below 1, and it returns `[]` on a skip, the same
  `[]` as a run that found nothing.

- **Entity retention no longer stalls behind rows it cannot select.** `retention.prune`
  (`trellis curate prune`) read the newest `max_items` graph nodes and only then applied
  its criteria, so archived, too-young and wrong-state rows used up the window and a
  prune found nothing while eligible nodes sat further back, still reporting
  `scan_truncated: false`. The scan now depends on the criteria. A pass that names
  `--unconfirmed-mints` first makes one store-side read of the unconfirmed mints, at most
  `MAX_ENTITIES_SCANNED` (20,000) of them; on SQLite and Postgres plain nodes cost that read
  nothing. A pass that also names a selectable lifecycle state (`draft`, `deprecated`,
  `superseded`) and still has room under `max_items` then pages the graph (`search_nodes`,
  newest first, 500 a read) until it has `max_items` candidates or has read 20,000 distinct
  nodes, because the store cannot filter on lifecycle. So a pass naming both keeps the mints'
  priority and reach (they are read first and the paging skips what that read already
  counted), and a pass naming a lifecycle state alone only pages. `current` or `archived`
  beside `--unconfirmed-mints` selects no state, so that pass takes the mint read alone. The
  newest rows use the paging budget first, so a graph above the cap can stay truncated
  however often the pass is run. On the Bolt backends (Neo4j, ArcadeDB) the mint read is
  weaker: `query` reads the newest `limit * 4` nodes before it filters, so 100 plain nodes
  ahead of one mint at a cap of 20 give no candidate with `scan_truncated` false and the
  mint unread. That comes from reading the code, not from a live Bolt run.
  On the entity plane `scan_truncated` is `true` when rows may have been left unread: the
  cap was reached, the walk's read budget ran out, or the store's total contradicted its
  pages. A pass that names only `--unconfirmed-mints` has read every mint when it is
  `false`, never the whole graph, and on Bolt `false` does not prove every mint was read. A
  pass that pages and finds fewer than `max_items` candidates has read the whole graph only
  when it is `false`. The document plane is unchanged and can also read `true` when the
  corpus holds exactly `MAX_DOCUMENTS_SCANNED` documents. The audit payload gains
  `scan_truncated_planes`. The operator message keeps `scan capped at … documents` for the
  document plane. For the entity plane it says `entity scan stopped early` and names the
  three causes (the cap, the read budget, store totals that disagreed), because the cap is
  only one of them, and it no longer says "re-run to continue", because archived rows keep
  using scan budget.
  A node deleted between two reads of the walk no longer hides the one behind it; the walk
  steps back and re-reads, so it can take more than the 40 reads a clean 20,000-node walk
  needs, and stops at a budget of 160 reads (`4 * MAX_ENTITIES_SCANNED // 500`). Two narrow
  windows remain, both needing a concurrent write and both failing safe to the next pass: a
  deletion behind the cursor paired with an insert ahead of it between two reads leaves the
  total unchanged, and a deletion between the count and the page select of one
  `search_nodes` call is seen a read late and stepped back from the wrong start, so a live
  row can be missed with `scan_truncated` false (reproduced on a fake store only).
  `entities_scanned` counts the distinct rows read: the mint rows on a mint-only pass, each
  node the walk read on a lifecycle pass, and each row once when both reads reach it. It
  used to add the rows of the mint query to the rows of the lifecycle window, so a mint in
  both counted twice. A pass whose documents already fill `max_items` no longer adds an
  entity past it (three noise documents and one old mint at `max_items=3` selected four
  before, and select three now). A later prune may see more candidates than before; nothing
  in this repository runs it on a schedule, and `max_items` still bounds what one pass
  archives.

### Changed

- **BREAKING: `trellis admin list-proposals` (a `--limit` below 1, reached by a
  direct call of the command body) and `trellis admin show-proposal` (a blank or
  whitespace-only id) exit 2, not 1.** Both are a refused request, as
  `generate-proposals --dry-run` is, so they now answer with `EXIT_VALIDATION`
  in both formats (the JSON payload is unchanged: `{"status": "error", "error":
  "validation_error", ...}`). `list-proposals --limit 0` on the command line
  already exited 2 (Typer's `min=1` refuses it before the command runs), so for
  a shell caller only `show-proposal ""` and a whitespace-only id move. An id
  that names no proposal still exits 1: the lookup ran and found nothing. A
  script that treated exit 1 from either call as "the request was refused" must
  read 2; none in this repository does.


- **BREAKING: `trellis admin generate-proposals --dry-run` exits 2 and answers
  as an error.** The generator has no dry-run mode, so the flag was refused with
  a yellow warning and exit 0, which a caller that asked for a preview read as
  success. It now exits 2 (`EXIT_VALIDATION`; was 0) without running the
  generator, prints the same sentence as a plain error line in text, and under
  `--format json` prints one `{"status": "error", "error": "validation_error",
  "message": ...}` object (was a prose line on stdout, so the stream did not
  parse). The `--dry-run` help says so. A script that passed the flag and
  treated exit 0 as success must drop it.

- **`trellis admin migrate-graph` exits `2`, not `1`, for a source with more
  current nodes than `--max-nodes`.** Breaking for a script that branches on the
  code. Old `1`, new `2` (`EXIT_VALIDATION`), in both formats. `1` is the
  "unexpected error, file it with a traceback" code
  (`docs/design/adr-cli-exit-codes.md`), and this is a deliberate refusal of the
  arguments given: re-run with a larger `--max-nodes`, as for the command's other
  input refusals, which already exit `2`. It is not `5`:
  `MigrationCapacityExceededError` is a `RuntimeError`, not a `TrellisError`, and
  no store or backend failed. Every other `migrate-graph` exit code is
  unchanged (`0`, `2` for a config file, `5` for a step failure or a bad
  backend); nothing was written before the refusal, as before.

- **The repeated-rejection health signal is rated against each tool's attempts and
  no longer asserts a cause.** `trellis analyze health` warned once any `(kind, loc)`
  reached three rejections, with no denominator, so a busy, healthy tool stayed at
  `warn` for good; it counted error elements rather than calls (one bad trace with
  many steps was many collisions); and its reason said the schema and its docs or
  skill disagree. It now counts distinct rejected attempts and warns only when the
  tool has at least 10 attempts in the window and the rejected share is above 5%
  (named constants in `trellis.ops.write_health`, starting points rather than
  tuned values). The floor can hide a low-volume total failure, which the docs now
  say. The reason lists the schema, its docs, the rejection hint and caller
  payloads as possibilities and says the cause is not established. Each
  `repeated_collisions` row gains `tool`, `tool_attempts` and `rate`, and rows are
  per tool; file conditions keep warning on recurrence alone. The default label is
  "repeated rejection", not "schema collision".
- **What counts as an attempt is stated per tool.** `save_experience` is rated on
  `trace.ingest` accepts and `trace.ingest` executor rejections only, so a refused
  extraction command is not a refused call. `mcp:record_feedback` has an accepted
  call after all, the `FEEDBACK_RECORDED` event it emits with `source="mcp"`, so it
  is rated against that and its rejections instead of being left unrated. A
  `save_memory` call that answers a duplicate stored nothing and left no accepted
  event, so a healthy tool read as mostly failing; it now emits a new `WRITE_NOOP`
  event (`tool` and a closed `reason`, no content and no id) that the report counts
  as an attempt, and `analyze health` prints that count. Replies, stores and return
  values are unchanged, and a failed emit does not change the reply. Rows written
  before the event existed are not there to count, so the `save_memory` rate
  overstates until the window rolls past them.
- **`trellis analyze health` reports how many rejected MCP writes were followed by
  an accepted call.** New `WRITE_RECOVERED` event and `recovery` block
  (`recovered_share`, `pending_rejections`, `by_tool`). It is an approximation that
  can sit on either side of the truth, stated beside the number: a rejection is
  paired with the next accepted call of the same tool within 120 seconds, held in
  process memory only, and keying per tool is a choice (a stdio server serves one
  process per client; an authenticated HTTP request carries a key id the pairing
  does not use). "Accepted" means the call returned without raising. Rejections
  still inside the window when the report is read are counted as pending and left
  out of the share, and a rejection older than the window is not carried forward to
  be claimed by a later accepted call. MCP boundary `WRITE_REJECTED` rows written by
  this build carry `recovery_window_s`; older rows are left out of the denominator
  and a window of only older rows reports `recovered_share: null`. What a capture
  surface accepts is unchanged.
- **`trellis analyze health` prints a bracketed rejection location as written.** A
  taxonomy row such as `extra_forbidden@[red]steps[/red]` lost its text to Rich's
  markup; the row is now escaped.

- **BREAKING: `trellis admin health` exits 5 when a SQLite store file is damaged
  or cannot be opened.**
  A file that is present but is not a database (random bytes, a truncated or
  mangled file) used to read `true` and exit 0, so a monitor on the exit code
  never fired; the commands that open it printed a Python traceback. Each store
  file that exists is now opened read-only and immutable (`mode=ro&immutable=1`:
  no lock, no `-wal` or `-shm` file, never created, including the target of a
  dangling symlink) and read once. A damaged one is `DAMAGED` in text output,
  listed in a new `damaged` object in `--format json`, and exits 5 (`EXIT_STORE`)
  in both formats. A path that is there but cannot be opened read-only (a file
  this user may not read, a directory, a symlink loop, a symlink to a missing
  file) reports `could not be opened read-only` and exits 5 too, so a monitor
  that runs as a different user from the store's owner gets 5. A missing store
  file still exits 0, because `trellis admin init` creates no store file and every
  store is created on first use. New `--require-stores` exits 5 on a missing
  SQLite store file for a monitor that runs against a deployment already in use.
  A store on another backend is never a failure. An empty file is a valid empty
  database and passes. The probe reads each file's first page: a file truncated
  by less than a page, a good first page with the rest zeroed, and a good main
  file beside a garbage `-wal` read healthy. It holds no lock, so a read beside a
  writer's checkpoint or `VACUUM` can fail on a healthy file; a failed read is
  retried up to 3 times, 0.1 s apart, and a file is reported damaged only if all
  fail. That lowers the rate and does not remove it, and a repeat run settles it.
  In one bounded stress against a synthetic WAL file (one writer at a time, about
  15 s per run: automatic checkpoint, truncating checkpoint, schema churn, three
  runs of `VACUUM`), about 661,000 probes saw 309 failed reads on healthy files,
  and one probe, under the `VACUUM` writer, still reported damage.
- **`trellis admin reconcile-feedback` finds the log without `--log-dir`, and no
  longer reports a clean pass for a log it did not find or could not read.**
  `--log-dir` is now optional and defaults to `<stores_dir>/feedback`, the
  directory the MCP tool and the REST route write `pack_feedback.jsonl` to.
  Before, it was required, and the data directory the docs named held no log, so
  the command scanned zero rows and printed `"status": "ok"`. A directory with no
  `pack_feedback.jsonl` now reports `"status": "no_log"` with `log_path` and a
  message in both formats, and every report carries `log_path`. When a
  `pack_feedback.jsonl` exists in the data directory instead, the default's message
  names it and says `--log-dir <data_dir>` reads it; the default still reads only
  `<stores_dir>/feedback`. **BREAKING:** `--log-dir` pointing at a directory
  without the file exits 2 instead of 0 (the default directory with no log still
  exits 0), so a scheduled job that passed the data directory now fails until it
  drops the flag. The docs' CronJob and checklists, the GitHub Actions example
  (`examples/integrations/github-actions/curation.yml`) and the built-in
  `reconcile-feedback` scheduled job no longer pass `--log-dir`. **BREAKING:** a log
  that is there but cannot be read (a dangling symlink or a symlink loop, a
  directory, a file this user cannot open) now reports `"status": "unreadable"`
  with `log_path` and exits 5 in both formats; it used to read `ok` with zero rows
  (dangling symlink, loop) or print a traceback and exit 1 (directory, no
  permission).
- **`trellis-mcp` with an invalid `TRELLIS_MCP_TRANSPORT`, and `trellis serve` or
  `trellis admin serve` over an unparseable `config.yaml`, exit 5 with the error
  instead of a Python traceback** (exits 1 and 3 before). `trellis serve` and
  `trellis admin serve` print one line on stdout. `trellis-mcp` writes two lines
  to stderr: its start-up log line, then the error. `trellis-api` writes its
  start-up log lines (three JSON lines in a bare install) and then the error. The
  REST server now parses `config.yaml` before handing control to uvicorn, so the
  typed error reaches the CLI boundary (and `trellis-api`'s wrapper) rather than
  failing inside uvicorn's startup.
- **A missing optional backend's install advice works without a source
  checkout.** `BackendNotInstalledError` told a wheel install to run
  `uv pip install -e ".[extra]"`, which fails outside a checkout. It now says
  `pip install 'trellis-ai[extra]'` and, for a checkout, `pip install -e ".[extra]"`.

- **BREAKING: a misspelled `config.yaml` is refused instead of running on SQLite.**
  A file that starts today can stop starting, including on a harmless stray key
  such as `version: 1`; rename it `x-version` to keep it. Loading
  `config.yaml` used to ignore an unknown top-level key (`knowlege:`, `storage:`),
  and logged a warning for a store name no plane has, a store under the wrong
  plane, or the removed flat `stores:` block, then served every store from the
  SQLite default. Each of those now raises `ConfigError` naming the file and every
  offending entry at that level, so the CLI exits 5 (`EXIT_STORE`), the REST layer answers
  409 `config_error` when it surfaces inside a request, and the API refuses to start.
  The accepted top-level keys are `knowledge`, `operational`, `embeddings`,
  `retrieval`, `llm`, `classify`, `learning`, `data_dir`, `default_domain`,
  `default_agent` and `format`, plus any key starting with `x-` (an anchor holder,
  as in Compose). The message lists them. Keys are echoed only when they are plain
  names. A plane whose value is not a mapping (`knowledge: [graph]`) is still a
  warning, not a refusal.
- **A plane DSN that no store reads now warns.** Setting `TRELLIS_KNOWLEDGE_PG_DSN`
  or `TRELLIS_OPERATIONAL_PG_DSN` does not select Postgres: only a store whose
  backend is `postgres` or `pgvector` reads it. When the variable is set and no
  store of that plane uses either backend, the registry logs
  `registry_plane_dsn_unused` once per plane per process, naming the plane, the
  variable and the file, never the DSN. A plane with at least one Postgres store
  stays silent, since a plane may legitimately run some stores on SQLite.

- **The AST rule tests share one parse per source.** `ast.parse` called from test
  code is now memoised by its source text (`tests/ast_rules.py`, installed from
  `tests/conftest.py`), so the rules that scan `src/` stop re-parsing it in every
  test. Only callers under `tests` get a shared tree: pytest's assertion rewriter,
  `ast.literal_eval`, `scripts/` and `src/` keep the real `ast.parse`. Shared
  trees must not be edited, and a session fixture plus
  `tests/unit/test_ast_parse_memo.py` fail the run if one is. That check found one
  existing rule, `test_error_describe_not_quote_rule.py`, rewriting a tree in
  place through `ast.NodeTransformer`; it now transforms a copy. Test-suite
  change only; nothing under `src/` is touched.

- **CI's Tests workflow runs pytest under `pytest-xdist` (`-n auto`).** The
  `dev` extra gains `pytest-xdist>=3.5`; the flag is on the `tests.yml` step
  only, so `make test` and a bare `pytest` stay one process. Same legs, same
  selection. A parametrized sensitivity REST write test used a bare `object()`
  sentinel with `ids=repr`, so its test id carried a memory address that differed
  per process, and xdist aborts at collection when two workers disagree about
  which tests exist; the sentinel now has a stable repr.
- **`pytest` no longer inherits `-v` from `addopts`.** CI and `make test` pass
  `-v` explicitly, so their output is unchanged; a bare targeted run prints a
  dot per test instead of a line per test. Pass `-v` for the old output.

### Added

- **The capture join's `outcome` counts a session's calls to Trellis's own tools.**
  `outcome.memory_tool_calls` is the number of `tool_use` blocks, among
  `tool_calls`, whose MCP server name holds `trellis` (`mcp__trellis__*`, a
  connector or plugin carrying it in a longer name), so a tool added later is
  counted without a list to edit. A record written into the file again counts
  once, as `tool_calls` does; a `Bash` call to the `trellis` CLI and a tool on a
  server without the word in its name are not counted. A session that made no Trellis call
  reads `0`; a join written before this key lacks it, which reads as unknown.
  `trellis-session-capture --rejoin-since` fills it on joins already written,
  from unchanged transcripts, with no change to what it selects: the join
  differs from a new parse by the key, so it is written again. A sweep that
  parses a changed transcript does the same. The rule is a substring of the
  server part, so a third-party server carrying the word is counted too. Only
  captured: no report or analysis reads the count, and a join carrying the key
  reads the same as one without it. The rejoin itself stamps each join anew, so
  its sessions read as unfinished in the holdout report until a later sweep
  settles them, as with any rejoin. Nothing about packs or serving changes.

- **`trellis admin backup --output DIR` copies the SQLite stores while they are in use.** A plain copy of a store's `.db` file loses the writes still in its write-ahead log and passes `integrity_check` anyway; this command copies each store with SQLite's online backup API instead. The set of stores comes from the registry's config resolution, not a filename glob, and the policy file and the feedback audit log are copied too. `manifest.json` records per store the file, size, row count per table, the `integrity_check` of the copy and the Trellis version. A store on another backend is reported `skipped` with a pointer to its own dump tool, other files under the stores directory are listed in `not_copied`, and any skipped or failed store exits `5` in both `--format` arms. A non-empty `--output` is refused (exit `2`). There is no restore command: the procedure, including the rule that a `data_dir` in `config.yaml` beats `TRELLIS_DATA_DIR`, and a restore drill are in `docs/agent-guide/operations.md`.

### Changed

- **A wrong MCP tool argument is now answered from the tool's own schema, and a
  rejected write is recorded.** FastMCP validates a call's arguments before the
  tool body runs, so a misspelt or mistyped argument came back as pydantic's own
  text: no accepted parameter named, the caller's value quoted, and no
  `WRITE_REJECTED` event because the body never ran. A middleware now rewrites
  that failure: `unknown argument item_ids; record_feedback accepts [...]; did
  you mean helpful_item_ids, ...?`, `missing required argument trace_json`, and,
  for an object passed as `trace_json`, an instruction to pass a JSON string. The
  accepted names are read off the live tool schema, and no value the caller sent
  is repeated. The call is still rejected exactly as before: no alias is
  accepted and nothing is coerced. `save_experience`, `save_knowledge`,
  `save_memory` and `record_feedback` also emit `WRITE_REJECTED` for this class
  (source `mcp:<tool>`, kinds from the existing taxonomy), the four tools that
  already record their body-level rejections; `record_observation` and
  `execute_mutation` get the message but no event, and a read tool likewise.
  **The reported rejection rate will rise** once these rows appear, because a
  previously invisible class now counts toward it (and toward `trellis analyze
  health`'s warning threshold and the capture-health banner's three-rejection,
  zero-accepted condition on a capture surface).

- **A trace field rejected on one model that another declares is told where it
  belongs.** The `extra_forbidden` hint advised free-form `metadata` for any
  unknown field, so a caller who sent `domain`, `agent_id`, `started_at`,
  `summary` or `status` at the top level followed it, kept the trace valid and
  left `context.domain` (or the other declared field) empty. The hint now finds
  the rejected name on a model reachable from `Trace` (read off the live
  models, not a roster) and names that path, for example `domain belongs at
  context.domain`; `artifacts` is pointed at `artifacts_produced`. A field no
  model declares keeps the `metadata` advice. `Trace` and `TraceStep` still
  reject every unknown field.

- **`save_experience`'s `trace_json` description shows a complete trace.** The
  example now carries step `args`, a `result` object with a `summary`, a step
  recorded in `error`, and `outcome.status` with `outcome.summary`, and one line
  lists every step field. The `record-after-task` skill's gotcha table gains the
  `action` and `observation` step keys. The example's lead-in is now "Example
  valid trace:".

### Fixed

- **SQLite trace queries compare `created_at` by instant, not as text.** The
  column holds the writer's `isoformat()` string, so a trace stamped with a
  non-UTC offset sorted and filtered by its digits: `query(since=...)` dropped
  a `-11:00` trace that was newer than the bound and `ORDER BY` put zones out of
  order. `TraceStore.query` now documents by-instant, inclusive bounds with a
  naive stamp read as UTC, and `SQLiteTraceStore` filters and orders on a
  generated `created_at_utc` column plus index, added to existing files on open
  without rewriting any stored row. The key applies any offset Python can write
  to the column text (sign, hours, minutes, seconds); an offset with its own
  fraction moves it by under a second. Text Python cannot write is keyed
  deterministically, by its raw digits for `2026-03-04T05:06:07.123+00:00` (so
  it stays in a bounded query rather than disappearing) but not always:
  `2026-03-04T05:06:00.5+5:0` becomes `2026-03-04T05:06:00.5+5:00`. A literal
  `now` in an old row is kept away from `strftime`, which would otherwise refuse
  to evaluate the column and fail every open. New rows are written as UTC text,
  and a stamp `datetime` cannot name in UTC is clamped to its edge in the
  column; `trace_json` keeps the original. The migration is best effort: a
  read-only file, or one another connection holds the write lock on (including
  an exclusive lock that also refuses the follow-up re-read of the columns),
  still opens and `query` evaluates the same expression inline, unindexed, until
  a later open succeeds (the attempt waits 250 ms, not the connection's ten
  seconds). Known limits: an old row past what `datetime` can name in UTC
  (`0001-01-01T00:00+05:30`, `9999-12-31T23:00-05:00`) can be missed by
  `query(since=<its own stamp>)`, and rows this build appends are unaffected
  because their stamp is clamped first. `trace_json` keeps an offset only to the
  minute, as it always has, while the key keeps the second, so an offset with
  seconds can make the embed walk skip a row within a minute of it; whole-minute
  offsets are unaffected. The trace schema rejects such a string, and only an
  in-process `datetime` with a sub-minute `tzinfo` writes one.
  `idx_traces_created` stays, because an older build expects it, and
  `SCHEMA_VERSION` is not bumped, matching the graph store. The trace-embed
  worker and its cursor order and bound by instant too, so one naive trace among
  aware ones no longer raises `TypeError` out of the pass on any backend;
  `as_utc` clamps a stamp `datetime` cannot name in UTC (`datetime.min` at
  `+05:30`) to the edge instead of raising `OverflowError`. The Postgres trace
  store now binds `as_utc(...)` on `append` and `query`, so a naive stamp is
  stored as UTC whatever the session time zone (no change under a UTC session;
  stored rows are not rewritten). A cursor file written by this build holds an
  aware stamp, so an older build reading it against a store whose traces are all
  naive raises `TypeError`; that matters only where an older checkout shares the
  cursor file. The event log has the same text comparison on `occurred_at`
  (`stores/sqlite/event_log.py`); it is not changed here.

- **A `data_dir` in `config.yaml` quietly beat `TRELLIS_DATA_DIR`, so a restored
  store or a cloned config could write into the original while the copy looked
  untouched.** The precedence is unchanged and intended: an absolute `data_dir`
  in `config.yaml` wins over the variable. What was missing was any sign of it.
  When the variable is set and names a different directory, building the store
  registry now logs a `registry_data_dir_env_ignored` warning to stderr, once per
  process, naming the `data_dir` key and both paths. `admin health` shows the
  same two paths in a `data_dir_disagreement` field (JSON) or two lines under the
  table (text). The same directory spelled another way (trailing slash, symlink,
  `..`) does not warn, and neither stdout nor an exit code changes. "Stores not
  initialized at PATH" now names the `data_dir` key when that key supplied the
  path, and no longer offers `admin init` as the only remedy: for a moved or
  restored store, change `data_dir`, since `init` creates an empty `stores/`
  at the configured path. The docs that implied the variable selects the data
  directory (`mcp-claude-code.md`, `scheduled-curation.md`, `running-trellis.md`)
  are corrected.

- **The session-capture sweep keeps its progress as it goes.** `run_capture`
  held every record until the end of the run and saved the watermark last, so a
  kill, or one store error, discarded all the judging done so far and the
  `CAPTURE_SWEEP_COMPLETED` event never fired. Judged sessions are now written in
  batches of `checkpoint_every` (default 5, a keyword of `run_capture`): the
  batch's records land, then supersessions and training pairs, then the cursors
  and the watermark, in that order, so a cursor is never saved before its records.
  A record that fails to write counts its session in `sessions_errored` and leaves
  it un-watermarked for the next sweep; the other records and sessions continue,
  and the sweep event still fires with the errors counted. `sessions_errored`
  therefore also counts store errors after the transcript parsed, so under strict
  mode `trellis-session-capture` can now exit `EXIT_SESSIONS_ERRORED` for a store
  error, which it could not before. A NUL character in a judged field of the reply
  no longer reaches the store (SQLite keeps it, and a Postgres text column
  refuses it); it is stripped where the reply is parsed. `CORPUS_SYNCED` now fires
  once per batch rather than once per sweep. `sync_records` gains optional
  `on_record_error` and `minhash` arguments; without them it behaves as before.

  A failed batch is retried correctly, not just retried:
  - A session with a record that failed to write emits no training pairs in that
    run; its retry emits them once the session completes, so a retry cannot
    count a landed record's pair twice.
  - A stored parent no longer counts as a landed record by itself, here and in
    corpus sync. The parent is still written before its chunks, but the sync's
    same-hash skip and reconcile's exact-duplicate drop now also read the chunk
    rows the write would produce (`record_landed` in `trellis.ingest_corpus.sync`)
    and treat the record as landed only when each `#chunk-i` row exists with its
    span's text. A record that died between two chunk writes is written again by
    the next sync or sweep, where it used to be skipped as already stored with its
    chunks missing, so a retry now lands memories a failed sweep used to drop. A
    record that does not chunk reads no extra row. No retrieval code changes.
  - Repairing a document whose content is unchanged keeps the parent's
    `updated_at` (a metadata-only write), so a repair does not move its recency;
    a chunk the repair restores gets a fresh stamp, and an edited document is
    stamped as before.
  - A document that shrank leaves no surplus chunks behind a crash. The delete
    probes upward from the new chunk count until a row is absent and runs top
    down (a redaction tombstone is kept), and `record_landed` also reads from the
    new count upward, so a record with surplus rows is written again. A clean
    chunked record costs one more read; a record that does not chunk costs none.
  - Changing `CHUNK_TARGET_CHARS`, `CHUNK_MAX_CHARS`, `CHUNK_OVERLAP_CHARS` or the embed cap now
    rewrites every chunked document once at the next sync, because the chunk
    check recomputes spans.
  - With reconcile on, a supersession that raised, or was lost to a kill, is
    applied by the retry: an exact-duplicate no-op whose stored document names a
    `supersedes_doc_id` that is not yet marked superseded now marks it. A raise
    while applying supersessions no longer blocks the batch's training pairs; the
    sessions that claimed a supersession stay un-watermarked. The repair leaves an
    archived, superseded or deleted target alone, so it cannot return an archived
    document to packs or count a target deleted after a good supersession as a
    failure.
  - With reconcile on, a record whose own parent row is stored but not landed is
    no longer judged again. It keeps the verdict that row was stored with
    (`reconciliation`, `supersedes_doc_id`, `updates_doc_id`), is written again,
    and its supersession is applied, to a target that still reads as current
    only (an archived, superseded or deleted one is left alone, as in the repair
    above, and a deleted one counts no failure). Before, a judge that answered
    no-op dropped the record with its chunks missing and the session was
    watermarked, and a retry with no judge lost the supersession the first run
    had claimed.
  - Limit: a process kill between a batch's records and its training pairs loses
    that batch's keep pairs when reconcile is on, because the retry no-ops those
    records. It is bounded by `checkpoint_every` sessions and costs training
    data only. With reconcile off, a kill between the pairs and the watermark
    save emits that batch's keep pairs a second time. A kill between a chunk's
    write and its embed leaves that chunk without a vector row, which the
    row-based check does not see. A retry whose judge words the memory
    differently does not find the stored one as an exact duplicate, so the
    supersession repair does not run for it. A retry of a never-announced
    document emits `MEMORY_STORED` with action `update`, not `new`. A kill before
    the whole-document vector delete leaves the stale vector row; a crash during
    a move leaves the old parent until a prune; a document that shrank to no
    chunks and was killed before its chunks were deleted keeps them until its
    next update.

  A clean run writes the same records and documents (metadata and lifecycle
  included) and the same report at any `checkpoint_every`, with one exception:
  `distill_unavailable` warnings are added while sessions are judged and
  near-duplicate warnings when a batch is written, so a run that has both lists
  them in a different order. It emits the same events for each document, but not
  in the same sequence: they interleave batch by batch instead of arriving in
  blocks, and `CORPUS_SYNCED` fires once per batch that writes a record rather
  than once per sweep. The sweep's own flushed
  memories stay hidden from later sessions' reconcile, so which memories are
  written and how they are judged do not change. A dry run still makes one pass
  and saves nothing.


- **The SDK sent an id containing `#`, `?`, `/` or `%` unencoded, so the server
  could answer for a different row.** `TrellisClient` and `AsyncTrellisClient`
  interpolated the id into the path of `get_entity`, `get_trace` and
  `record_feedback` as it was given: `get_entity("tbl#col")` requested
  `/entities/tbl` (a `#` starts the URL fragment) and returned that entity with a
  200, `get_trace("t?1")` returned trace `t`, and `a/../b` was collapsed to `b`
  before it was sent. Every path id now goes through one `path_id()` helper
  (`trellis_sdk._http`) that encodes it as a single path segment, and
  `tests/unit/sdk/test_path_id_rule.py` fails when a client builds a path from an
  unencoded value. An id that was already legal in a path (`entity:abc`, `a+b`)
  keeps its wire form. A `/` in an id is now sent as `%2F`, which the server
  decodes before it routes. A trace id or pack id containing `/` still cannot be
  routed, because `GET /traces/{trace_id}` and `POST /packs/{pack_id}/feedback`
  are not `:path` routes; the SDK now sends it as one segment, so a trace id
  reads as not found and a pack id raises, instead of reaching a different
  route. No server change.
- **On Postgres, a node, alias or stale-owner replacement queued behind a lock
  could stamp its version earlier than the version it was waiting to close.**
  `upsert_node` (through `_write_node_version`), `upsert_alias` and
  `bind_alias_if_absent` each read the clock before acquiring their row or
  advisory lock, the order [#768](https://github.com/ronsse/trellis-ai/pull/768)
  fixed in `upsert_edge`: a queued writer's
  `valid_to` could land before the winner's `valid_from`, so an `as_of` read in
  that gap served two current-looking versions of one node or alias. All three
  now read the clock after the lock is granted, matching `upsert_edge`.
  `upsert_nodes_bulk` reads its existing rows with no lock at all and is
  unchanged here.

- **A body that is not valid UTF-8 answers 422, not 500.** Pre-existing, and
  distinct from #741: a body sent with no JSON content type (`text/plain`, say)
  reaches the validation error with the raw, undecodable bytes as `input`, and
  `jsonable_encoder`'s default `bytes` encoder is a strict `.decode()`, which
  raised `UnicodeDecodeError` and the catch-all answered `500 internal_error`.
  The API's 422 handler, which every request-validation error goes through, now
  renders undecodable bytes with `backslashreplace` instead of raising. A body
  sent with a JSON content type was already unaffected: FastAPI's own routing
  turns that decode failure into a 422 or 400 before this handler runs.

### Added

- **`trellis analyze holdout --by-commit` tabulates each arm per serving build.**
  A holdout window can span several deployments, and a serving change that lands
  mid-window mixes builds inside each arm. With the flag the report gains
  `by_commit`: one row per build, in first-seen order, with the build's first and
  last pack time and each arm's task count and mean outcome over the same
  analysed tasks the estimate uses, plus `units_spanning_builds` for tasks whose
  packs came from more than one build (counted once, under the first pack's
  build). A build is named as `trellis analyze health` names it. The table is
  descriptive: no p-value, interval or verdict per build. Without the flag the
  JSON, text and REST payloads are unchanged.

- **`trellis-session-capture --rejoin-since ISO` back-fills stale pack joins
  without a watermark reset (refs #1044).** A `CAPTURE_SESSION_PACKS` join written
  before `retrieval_timing` and `covariates` existed read as `unknown` to the pack
  holdout's pre-treatment exclusion until its session was parsed again, and a
  session whose file never changes is not. The flag re-parses every transcript
  modified at or after an ISO-8601 instant (a naive value is a usage error),
  ignoring the watermark, and writes a join only where it differs from the
  session's latest. It builds no judge, distils nothing, writes no memory,
  emits no `CAPTURE_SWEEP_COMPLETED` and leaves the watermark file alone;
  `--dry-run` reports the same counts and writes nothing. A rewritten join is
  stamped when written, and the holdout reads that stamp, so a rewritten session
  reads `unfinished` until a completed sweep at least `--settle-hours` later (run
  the rejoin 3 or more hours before the nightly sweep), and the main-session
  rollup and the join scan see it at the new time. Any session error exits 3.
  The report names the `source_system` it wrote under, so a dry run shows a
  shell that differs from the sweep's; choose an instant at or before the
  analysed window's start, since a later one decides only sessions that ended
  after it.

- **Holdout secondary-analysis reporting and bounded REST `limit`s (follow-up to
  #1044).** `GET /api/v1/analyze` now describes the holdout report's
  covariate-adjusted secondary fits (brief length, then brief length with agent
  type): that they are not decisive and what a `not_measurable` fit means. In
  `trellis analyze holdout`'s text output a refused fit used to stop after its
  reason, so a reader could not tell a fit with too few tasks from one with
  none; it now also prints `n_used` and `n_missing_covariate`, and the arm
  balance R2 when the refusal came after it was computed. JSON is unchanged.
  Five REST reads took a `limit` with no bounds, so `limit=0`, a negative value
  or a huge one reached the store unchecked: `GET /search`, `GET /traces`,
  `GET /proposals`, `GET /schema-evolution/candidates` and `GET /code-proposals`
  now take `ge=1, le=500` and answer 422 outside it, like the routes beside
  them. Defaults are unchanged; no SDK method or UI call passes a value over
  500.

- **`POST /api/v1/evidence` and `POST /api/v1/documents` take
  `reingest_redacted` (part of #1034).** A REST caller had no single-route way to
  bring a redacted id back: the refusal over a tombstone
  (a 400) named a CLI flag and a command field the
  routes cannot take. Both routes now accept an optional boolean
  `reingest_redacted` in the body and pass it to the governed `evidence.ingest`
  command, which writes the row and stamps `reingested_after_redaction` as the
  CLI's flagged path does. Setting it needs the `mutate` scope on both routes
  (on `POST /evidence`, an `ingest`-only key that sets it is a 403 with nothing
  written), the bar `POST /commands/batch` already set, so the flag gives no
  key a way back it lacked. Absent is the write it was, byte for byte, and
  false is the same as absent; a value that is not a boolean is a 422 with nothing written (on
  `POST /documents` a non-boolean `reingest_redacted` used to be ignored). The
  refusal message now also names the field. A reused `idempotency_key` answers
  as the write it first named, so a flagged retry needs a fresh one. A chunk id
  never reaches the flag: the reserved-shape check refuses it (400) for every
  key. The flag does not bypass the
  clearance rules: a flagged write over a labelled tombstone, or a tombstoned
  chunk of a labelled parent, by a key that may not read it is still the overwrite
  refusal (409), and a cleared key must still carry the label. A real tombstone
  carries no label of its own (a redaction blanks every metadata key but a class
  label), so those are the shapes that can reach it. This supersedes #1039's
  note that `POST /api/v1/documents` carries no flag; MCP `save_memory` and the
  dbt docs load still carry none. The SDK's `ingest_evidence` takes the body as a
  dict, so it already passes the field through.

- **The sensitivity floor covers the REST write routes it missed (#194; part of
  #1029).** `POST /api/v1/documents` takes an optional `sensitivity`
  (403 above the key's clearance, 422 for an unknown label, a non-string one or
  a raw `data_classification` in `metadata`, nothing written), through the helper
  `POST /evidence` uses; a non-object `metadata` is now a 422 where it was a
  500. `POST /api/v1/vectors` refuses a row whose `item_id` is a document (or a
  chunk of one) above the key's clearance with a 409, judges every row before
  writing any so a refused batch stores nothing, refuses a raw
  `data_classification` in a row's `metadata` (422, for every caller: `admin` and
  auth `off` included, since a row's label is its document's and has no other
  door), and counts a non-string `item_id` as an error; the route is no longer a
  known gap in the roster rule. A row whose `item_id` names a stored document is
  written carrying that document's `data_classification`, `lifecycle`,
  `content_tags` and `auto_importance`, whatever the row's own `metadata` says,
  so a cleared key re-embedding a restricted or archived document cannot leave a
  row that serves it at a lower clearance. A row that is not an object (a 500
  before), or whose `metadata` is neither an object nor `null` (stored as sent,
  after which every semantic pack failed), is now a 422 with nothing written.
  `POST /links`, `/entities`, `/feedback`, `/traces`, `/observations` and
  `/measurements` build their executor at the key's clearance, not at
  `restricted`; the trace and memory extraction hooks that run after a write are
  not among them and stay at `restricted`, because graph drafts target no
  document. The `POST /evidence` overwrite refusal keeps naming the document
  id, and the new `/vectors` refusal does the same; both are documented as the
  accepted posture in the operations guide. A raw `data_classification` in
  `metadata` on `POST /documents` is now a 422 for every caller: a label has one
  door, `sensitivity`.
- **A document's `sensitivity` label is enforced on writes (#194, part 2; closes
  #1023).** A new governed `classification.set` operation relabels a document
  as a metadata-only write (`updated_at` preserved, vector row re-mirrored); the
  CLI gains `trellis curate classify-sensitivity <doc_id> --sensitivity
  <level>` and REST gains `POST /api/v1/documents/{doc_id}/sensitivity`. One
  rule: a key cannot write a label above its own clearance and cannot touch a
  document it may not read. A relabel of a document above the caller's
  clearance answers `target_not_found`, as a missing one does; one to a label
  above it is a `policy_violation`. `evidence.ingest` refuses a label above the
  caller's clearance (new id or existing), and, at an existing id, the
  `save_memory` overwrite rule, in its handler, so `POST /api/v1/commands/batch`,
  `POST /api/v1/documents` and MCP `execute_mutation` can no longer overwrite
  a document above the caller's clearance, lower its label or raise one past
  the key. `retention.restore`, `redaction.apply`, `precedent.demote` /
  `reinstate` and a learning-path `precedent.promote` aimed at such a document
  are denied at Stage 2 (`policy_violation`, `MUTATION_REJECTED`). MCP `save_memory(supersedes=)` and
  `save_knowledge(supersedes=)` no longer stamp a document above the caller's
  clearance: the target answers as missing. The clearance rides on the executor,
  not the command, and is a required keyword of `build_curate_executor`; an
  unlabelled store, and every trusted-local caller, behave exactly as before.
- **The sensitivity floor covers the rest of the read surface (#194, part 3;
  closes #1022).** A restricted document that an earlier gate rejected (noise,
  archived, superseded, demoted) is no longer named in a pack response to a key
  below `restricted`: the builder now judges every rejected candidate against the
  clearance, chunks by their parent's label, not only the rows rejected for
  `sensitivity`. `GET /documents` (the list and `?q=`) shows such a key no row,
  id or title of a document above it and does not count it in `total`. Below
  `restricted` the list scans the store in batches from the start, keeping only
  the requested page, and stops at the first readable row past it: `total` is
  then `offset + limit + 1` with `total_exact` `false` (there is a next page; the
  rest is not counted), or the exact readable count when the store runs out
  first, so the response depends only on rows the key can read and counts are
  approximate. Such a key may not ask for an `offset` above 10000 (400: narrow by
  `q` or use a `restricted` key); a `restricted` or admin key reads the store
  directly and has no ceiling. A `?q=` total is clipped to 2000, widening the
  capture (to at most 32 times) until it holds 2000 readable matches so one
  hidden match does not move it; past that bound a residual count leak is
  unavoidable. A `?q=` row carries `rank` only for a `restricted` or admin key:
  the full-text score is computed over every document, so a hidden one holding
  the term moves it. `POST /evidence` takes an
  optional `sensitivity` under the rules the MCP save tools use (403 above the
  key's clearance, 422 for an unknown label or a raw `data_classification`
  key), through one shared helper. `GET /traces/{id}` answers `evidence_links`
  for a document the key cannot read as it does for a missing one. A roster rule
  (`tests/unit/test_sensitivity_rest_roster_rule.py`) fails a REST route that is
  neither gated, nor free of document content, nor admin-only, nor a mutation
  that goes through the governed executor, nor a named known gap (`POST
  /vectors` and `GET /classify/candidates` are the two).
- **Retrieval honours a document's `sensitivity` label (#194, part 1).** MCP
  `save_memory` and `save_knowledge` take an optional `sensitivity`
  (`public` / `internal` / `confidential` / `restricted`); a key can label only
  up to its own clearance, which comes from two new scopes, `confidential` and
  `restricted` (`admin` implies both). Packs (flat and sectioned, MCP and REST),
  MCP `search`, `get_items`, `get_file_context`, REST `/search` and
  `GET /documents/{id}` withhold a document above the caller's clearance;
  by-id reads answer as not-found and the withholding note reports reason
  `sensitivity` as counts only. **An unlabelled store serves every caller
  identically**, so nothing changes until a document is labelled. A document
  labelled above `internal` skips memory extraction. `PackBuilder.build` and
  `build_sectioned` now require a keyword-only `clearance`; the CLI passes
  `"restricted"`. A REST pack response shows a caller below `restricted` the
  `sensitivity` count but neither the ids in `withheld_item_ids` nor the
  `sensitivity` rows of `rejected_items` (a per-query id and score for a
  document it may not read); the `PACK_ASSEMBLED` event keeps both for its
  admin readers. A caller-chosen `doc_id` that already names a document is
  refused (MCP `save_memory`: invalid params; REST `POST /documents` and
  `POST /evidence`: 409) when its label is above the key's clearance or above
  the label the write carries, so a re-put can neither destroy a document the
  caller cannot read nor silently lower its label; `data_classification` is now
  mirrored onto the vector row. Not yet covered: REST ingest labelling, the
  explore document list, graph-node labels, relabelling, the generic
  `/mutations` evidence-ingest door and the mutation-path deny.
- **CI: a cold-install job installs the built wheel and runs the first-run paths
  (#1041).** `.github/workflows/cold-install.yml` builds the wheel and calls
  `scripts/cold_install_check.sh <wheel>` on Python 3.11 and 3.13. The script
  installs the wheel with no extras into a fresh venv, works from an empty
  directory with an empty `HOME` and no `TRELLIS_*`, `PYTHONPATH` or
  `PYTHONHOME`, asserts every shipped package imports from the venv's
  site-packages and every console script's entry point loads, then runs `admin
  quickstart` (with and without `--with-skills user`), `admin health`, the README
  quick-start commands, a two-file `ingest corpus` followed by a non-empty
  `retrieve pack`, `admin serve` (`/healthz`, `/api/version` and the dashboard at
  `/` answer 200) and the `trellis-mcp` stdio handshake (`initialize`,
  `tools/list`, at least 10 tools). Each step prints one line and the first failure names its
  step. It also runs locally: `PYTHON=$(uv python find 3.11)
  scripts/cold_install_check.sh dist/*.whl`. Nothing gates `publish.yml` on it yet.

### Changed

- **A reconcile pointer the caller cannot read is dropped from every REST read
  surface, in every direction (#194, part of #1029).** The change before it
  (#1036) left `GET /api/v1/search` and the rows of `GET /api/v1/documents` (the list and
  `?q=`) returning a document's stored metadata; they now drop, from the served
  copy, a `lifecycle.superseded_by` that names a document the key cannot read,
  and so do packs and `GET /api/v1/documents/{id}` as before. The reverse pointer
  is covered too: a readable successor's `supersedes_doc_id` (written by the
  reconcile SUPERSEDE path and by session capture) is dropped when it names a
  loser the key cannot read, and so is an UPDATE addendum's `updates_doc_id`
  (the same two writers), which names the candidate it annotates; the
  `reconciliation` marker stays. Those are the only three metadata keys that
  store a reconcile pointer, each a single id string; they are one fixed tuple of
  key paths (`SUPERSESSION_POINTER_PATHS`), pinned by a test that enumerates what
  the writers emit, so a pointer key a writer adds fails it. The
  store judges the named id with the read floor's predicate (never whether it
  matched the query), a store error reads as unreadable, and a response makes one
  judgement over its distinct ids rather than one per row. `lifecycle.state`
  is untouched, the stored record is not rewritten, and a `restricted` or admin
  key, auth off and an unlabelled store see the record exactly as stored.

- **A pack no longer tells a reader about a successor or a served id it cannot
  read (#194, part of #1029).** Supersession withheld a loser whenever its
  declared successor was a candidate, even when the caller's clearance hid that
  successor; the loser was dropped, counted under `superseded`, and a caller
  could tell a hidden document existed and matched. A successor the caller
  cannot read, judged as the pack's own gate judges it (its own label, and a
  chunk's parent's), no longer counts as one: the loser is served. The served
  items are the same with and without an unreadable successor among the
  candidates. The pack's counters (`candidates_found`, `total`,
  `by_reason.sensitivity`) still count that successor as a sensitivity
  withholding, as for any hidden candidate. A served loser's own stored
  `lifecycle.superseded_by` is dropped from the served copy when it names a
  document the caller cannot read, in flat and sectioned packs and in
  `GET /api/v1/documents/{id}`; the successor is judged by the store, never by
  whether it matched the query, and the stored record is not rewritten. The
  loser's `lifecycle.state` stays `superseded`, so the caller can tell that
  some document it cannot read supersedes it, though not which. A
  trusted caller, and a store with no labels, see no change. Not changed:
  `GET /api/v1/search` and the rows of `GET /api/v1/documents` still return a
  document's stored metadata. MCP `record_feedback` with
  `TRELLIS_REQUIRE_PACK_ATTRIBUTION` or `TRELLIS_REQUIRE_BODIED_ATTRIBUTION` on
  returned the pack's served ids, and a count of them, to any caller that named
  the pack id; each id is now judged against the caller's clearance first, as
  `get_items` judges a by-id read. An id that fails is neither named nor
  counted, and a pack that served only such ids reads as an unknown pack, which
  the check lets through. An id whose label cannot be read is treated as
  unreadable.
- **The steering text an MCP client reads now teaches the feedback call the
  learning loop can join.** The server `instructions`, the pack footer and the
  per-client setup snippets said "call `record_feedback`" without item ids,
  and feedback that names no item joins to nothing. Now:
  - Every empty flat pack (`get_context`, index mode and `search`) carries its
    `pack_id` header and feedback footer at every holdout rate, including the
    default `0`; before, an empty pack at rate 0 was a bare one-line answer that
    could not be graded, and its advisories could not be cited. A withheld pack
    and a genuinely empty one still take the same path and read alike.
  - The `instructions` say where the pack id and item ids sit, that a
    step's `result` is an object, and that feedback names helpful and unhelpful
    item ids (and `followed_advisory_ids`).
  - The footer of the flat, index and sectioned packs leads with `rating=` and
    names `helpful_item_ids`, `unhelpful_item_ids` and `followed_advisory_ids`.
    Advisories render above the footer, so the footer is the last thing in the
    response, and each advisory line says to cite it in `followed_advisory_ids`.
    Advisories remain outside the item budget.
  - SDK `get_context_for_task` passes the pack's `pack_id` to the formatter,
    so its markdown carries the footer, and forwards `max_tokens` to
    `assemble_pack`. Its footer reads `rating=...` rather than `success=...`.
  - The Claude Desktop, Cursor, Claude Code and OpenClaw snippets name
    `pack_id`, `rating`, `helpful_item_ids` and `unhelpful_item_ids`;
    `tests/unit/test_feedback_snippet_rule.py` fails a setup page that mentions
    `record_feedback` without `helpful_item_ids`.
  - `quickstart-query-agent.md` leads with `get_context` / `get_items`, lists
    the sectioned tools as deprecated, and documents HTTP MCP correctly
    (`TRELLIS_MCP_TRANSPORT=http trellis-mcp`, path `/mcp`, bearer API key)
    rather than `trellis admin serve`, which mounts no MCP.
  - The shipped `retrieve-before-task`, `record-after-task` and `link-evidence`
    skills drop their "preview" status and banner and move to `1.2.0`.
- **The `[llm-anthropic]` extra now admits the Anthropic SDK 2.x** (`anthropic>=1,<3`).
  The adapter's request and response shapes were re-measured against 2.3.0:
  `messages.create` still takes no sampling parameter, and the usage object still
  carries both cache counters. The dev toolchain moves to `ruff==0.17.2`, mirrored
  in `.pre-commit-config.yaml`.

- **The holdout's `pre_treatment` rule now applies its commit half, and
  `post_hoc_share` is a figure.** The previous change recorded where the first
  retrieval sat against a stop hook's feedback and left two things unrecorded:
  the first commit and the last-tenth position. Each `retrieval_timing` now also
  carries `first_commit_ordinal` (the 1-based position, in the same tool-call
  numbering as `first_retrieval_ordinal`, of the first `Bash` call that
  `SessionOutcome.commits` counts, so an errored or unanswered call, a commit
  named inside `echo` or `grep`, and a `git log --grep` are not it) and
  `commit_before_first_retrieval`, an integer and a flag, never the command.
  `trellis analyze holdout` excludes a task whose first retrieval followed the
  first commit as well as hook feedback (`pre_treatment_excluded`, with
  `pre_treatment_excluded_after_commit` saying how many were commits). A join
  with neither comparison true and a missing one is still undecidable, kept and
  counted in `pre_treatment_unknown`, so every join written before this change
  reads unknown unless it shows hook feedback first. `post_hoc_share` is the
  share of tasks that reached the rule, in both arms, whose first retrieval came
  after hook feedback, after the first commit or in the last 10% of the
  session's tool calls; a join that lacks any of the positions is left out of
  both numerator and denominator and counted in the note, and with none
  measured the figure stays `None` with the reason. A session parsed again after
  this change gets one extra join for the new keys, which the holdout reads once
  as the latest; a session whose file never changes keeps its older join until a
  watermark reset parses it. `trellis analyze holdout` labels the funnel stage
  "first retrieval after a stop hook's feedback or a commit".
- **The pack holdout runs its covariate-adjusted secondary analysis, and
  capture records the two covariates it needs (#1040).** Each join gains a
  top-level `covariates` block: `brief_chars`, the summed length of the
  non-harness texts of the first user record the outcome tally counts as a
  person's turn (no text kept; `None` when there is none), and
  `agent_type_digest`, a pseudonymous handle, the first 12 hex characters of
  the SHA-256 of the sub-agent's `agentType` from its sibling
  `<transcript>.meta.json` (`None` for an absent, unreadable or malformed
  sidecar, never an error; the sidecar's `description` and `toolUseId` are not
  read; it is kept to the join payload, which an admin `GET /events` read
  can return, and no report carries it). The report (`trellis analyze
  holdout` and its REST payload) gains `covariate_adjusted`: the outcome is
  regressed, both arms pooled, on the stratum indicators and `log1p(brief_chars)`
  (`brief_length`, pre-registered), then also on the agent type's indicators
  (`brief_length_and_agent_type`, exploratory; types with fewer than 3 tasks
  pool into one level), and the primary's permutation test and bootstrap run on
  the residuals. The arm is never a column of the fit, so the residuals do not
  depend on the assignment; the bootstrap holds the fitted coefficients fixed,
  and the text output says its interval ignores their uncertainty. The result
  carries its own verdict, `secondary_not_decisive`, never the primary's, and an
  adjusted run's means are `mean_residual_served` and `mean_residual_withheld`,
  under no outcome-mean key. Each adjustment also carries
  `unadjusted_same_subset`, the primary's test on the same tasks' raw outcomes,
  because a task missing a covariate is dropped and counted
  (`n_used` of `funnel.analysed`, `n_missing_covariate`), never imputed, so the
  gap to the primary mixes the adjustment with the subset. `arm_balance_r2` is
  the share of the arm's within-stratum variance the covariates explain; above
  0.9 the adjustment reads `not_measurable` (the adjusted difference is not
  identified), as it does when no task has the covariates, fewer than 4 residual
  degrees of freedom remain, or no stratum holds both arms. The primary
  inference, the power simulation and the funnel are unchanged (the secondary
  analysis draws its own generators after the primary's), the text output prints
  a "Secondary (covariate-adjusted, not decisive)" block per adjustment, and the
  report never carries a digest or an id. The note that said the residualised
  permutation was "not applied" is replaced by one that counts what each
  adjustment used. A join written before this change has no `covariates` block:
  until its session is parsed again (a re-parse rewrites the join once) the
  secondary analysis reads `not_measurable`. A re-parse after a sub-agent's
  sidecar has gone writes `agent_type_digest: null` over the earlier handle.
- **`GET /classify/candidates` now requires an admin-scoped key (#1029).** The
  listing serves the keyword and alias text the miners extract from every
  document, hidden ones included, and the payloads carry no document ids, so a
  read key's clearance cannot filter them row by row. Before, any read key could
  read it; now it answers `403`, like the mine, dismiss, apply and revoke routes
  beside it. `GET /classify/rules` stays read-scoped. The explorer's Tag rules
  tab shows the dimmed "needs an admin-scoped key" note for a read key instead
  of a red "Failed to load". The `trellis classify` miners are unchanged: they
  read the local stores directly.

### Fixed

- **Precedent listings withhold a precedent the caller's clearance cannot read,
  and MCP `get_lessons` is gated (part of #1080).** Below `restricted`,
  `GET /precedents` and `get_lessons` served a promoted precedent whose own
  document row the caller could not read, and one whose source document it could
  not read (a source relabelled after the promotion, so the node still carried
  its text). A row is now withheld, not rewritten, when its own document row is
  unreadable or its source id (the payload's `source_item_id`, else the node's)
  is, unless the row holds nothing of that source: the node's
  `source_excerpt_status` is `source_labelled`, the node's `description` equals
  the event's (the listing serves a row per promotion, and a node vouches only
  for the event whose text it holds, so an older event of a precedent promoted
  again is judged on its own), and the source id is in neither the served title
  nor the served description. Both checks run before a row takes a `limit` slot,
  in one `readable_ids` call per fetch window, so a page stays full while
  readable precedents remain. A document store that raises withholds the rows it
  could not judge (a graph store read that raises still propagates, as before),
  and below `restricted` with no document store every row with a document row, or
  that names a source without meeting the exemption, is withheld. A non-string
  event `source_item_id` no longer hides the node's string id from the check.
  `get_lessons` now passes the caller's clearance (its roster claim in
  `test_sensitivity_surface_rule.py` flips from `FREE` to `GATED`), and the
  `restricted` default, served text, stored rows and pack building are unchanged.
  This change covers precedent listings only. A source relabelled after
  promotion still reaches a read key through `GET /entities/{id}`,
  `GET /documents/{id}`, `GET /search` and `POST /packs`, because the
  precedent's own row and node hold the excerpt and carry no label, and
  relabelling the source does not touch them. `GET /precedents/domains` still
  counts a withheld precedent's domain tag; it has no clearance to judge by.

- **`trellis analyze holdout --by-commit` names a build as `analyze health`
  names a serving build, and from the pack that sets the arm.** The table keyed
  a build on the first 12 characters of the stamped commit, ignoring `version`,
  and folded every null-commit row into `unidentified`, while the serving-builds
  view keys on `(version, commit)`, so the two could name one build differently
  or two builds alike. It also took a task's build from its earliest pack by
  time, though the arm, window and eligibility come from the first pack id its
  join lists, and the two differ when a join lists packs out of time order.
  A build is now the stamped `(version, commit)` pair of that first-listed pack,
  and `rows[].build` is the label `analyze health` gives it (`1.0.0 @ <commit>`,
  `1.0.0 @ commit unknown`, `no provenance`). Grouping uses the full pair, so
  one commit under two versions is two rows, and the commit is no longer
  shortened. `first_seen` and `last_seen` read that pack's time.
  `units_spanning_builds` still reads every pack of the task. The field names
  are unchanged; the `build` values are not (`unidentified` is gone).

- **`upsert_edges_bulk` on ArcadeDB leaves one current row per triplet (part of
  #1078).** #1086 gave `upsert_edge` a re-read after its write commits, but the
  bulk path takes no `EdgeClaim`, so a bulk batch racing another writer of the
  same edge could still commit beside that writer's row and leave two. On a
  backend that sets `VERIFY_EDGE_WRITE_UNIQUENESS` (ArcadeDB; Neo4j is
  unchanged), `upsert_edges_bulk` now reads, in one round trip, which triplets
  of the committed batch have more than one current row, and re-writes each of
  them through the same bounded re-run as `upsert_edge`, from that row's own
  properties and provenance. The id returned for a re-written row is the
  surviving row's. A batch with no duplicate costs that one read; a duplicate
  that outlasts the bound, or a repair that raises, is logged, not raised,
  because the write has committed (that triplet keeps its committed id and
  the next is repaired). The `edge_duplicate_current_rerun` warning gains `path` (`single`
  or `bulk`). The bulk-vs-bulk and bulk-vs-single race checks now also run in
  `test_arcadedb_graph.py`; the opposite-row-order one stays Neo4j-only, as it
  asserts zero driver retries and ArcadeDB resolves overlapping batches by
  commit-time conflict retry.

- **`POST /api/v1/commands/batch` and MCP `execute_mutation` refuse a withholding
  `lifecycle` and a new `evidence_ref` on `evidence.ingest` (part of #1057).** The
  pack builder withholds by id, and an `evidence.ingest` command's
  `evidence.metadata` reached the document store with any `lifecycle` or
  `evidence_ref` a caller sent, so a document at a graph node's id could hide the
  node and one carrying an `evidence_ref` could make itself the successor another
  item names. Both doors now refuse the command, naming the governed writer, with
  nothing written: the whole batch with a 422 before any command runs (the way an
  unknown operation is), `execute_mutation` as `INVALID_PARAMS`. A `lifecycle` is
  accepted only as `{"state": "current"}` with every other field null or at its
  default (a set field, such as a `deprecation_reason`, could forge a redaction
  tombstone), which keeps the
  documented operator restore of a superseded document working, and an
  `evidence_ref` only when it equals the value the document the command writes
  already holds (the id the command builder resolved, so a `doc_id` and a
  `target_id` that differ cannot borrow each other's value), read at the caller's
  clearance (a row above it reads as absent), so a metadata bag read back and
  re-sent still works. The rule and the `POST /documents` messages
  live in `trellis.mutate.evidence_pointer_keys`; `POST /documents` calls it in a
  strict mode that refuses any value, unchanged. `EvidenceIngestHandler` is
  unchanged: `save_memory(supersedes=)` stamps a lifecycle through it on purpose.
  Correction to the entry below: `POST /api/v1/evidence` never stored the body's
  `metadata`, so it was not a way to set either key and needs no check; the
  entry's statement that it "still accepts the keys" was wrong. The graph-node id
  collision and the dedup winner's identity stay open on #1057.

- **A learning promotion copies no text or id from a source labelled above
  `internal` (part of #1080).** A promoted precedent holds no sensitivity label of its own, but
  the promotion read its source's body, title and id without asking for the
  source's label: the `Source excerpt:` text, a name built from the source's
  title or first line (or its id), and the `Source item '<id>' showed ...`
  sentence. A `confidential` or `restricted` source (a chunk is judged by its
  parent too) therefore reached every caller at `internal` clearance. Now such a
  promotion writes no excerpt (`source_excerpt_status` reads `source_labelled`),
  a neutral name with `name_source` `neutral` unless a reviewer supplied the
  name, and a statistics sentence that reads `The source item showed ...` with no
  id. A store that cannot answer the label read counts as labelled. A source with
  no label, or none stored, promotes byte for byte as before, and
  `properties.source_item_id` is kept as the structured pointer. Precedents
  already promoted are not rewritten.

- **MCP `save_memory(supersedes=)` refuses a `trace-summary:` target (part of
  #1076).** The prefix belongs to the trace embed worker (#1075 refuses it as a
  write target on every door), but `supersedes=` names a row to be stamped, not
  written, and a `trace-summary:<id>` target passed the document checks. The
  stamp was then rejected by the evidence-ingest id guard *after* the memory was
  stored, so the caller got `Memory saved` plus a warning to "re-send to retry"
  that could never succeed. The check now refuses on the id alone, before the
  readability lookup, so the answer is the same whether or not the row exists and
  nothing is written: `value` / `supersedes`, naming the worker as the owner. The
  match is exact and case-sensitive, as the worker builds the id. The automated
  supersession seams (reconcile-on-write, the capture reconcile pass) and
  `classification.set` are unchanged.

- **`trellis admin reindex-vectors` leaves the first vector at a
  `trace-summary:` id to the trace-embed worker (refs #1076).** The worker
  treats a vector row at `trace-summary:<trace_id>` as "this trace is embedded"
  and skips it. A document filed under that prefix before it was reserved had no
  vector unless embed-on-ingest was on, so `reindex-vectors` would have given it
  the first one and blinded the worker to the real trace for good. A reserved id
  with no vector row is now skipped and counted in the new `skipped_reserved`
  summary key (text output and JSON, dry run included, exit code unchanged); with
  `--force`, a reserved id that already has a vector is re-embedded as before.
  No pack gains or loses an item.

- **`GET /api/v1/precedents` conceals a `source_item_id` the caller may not read
  (part of #1080).** A learning promotion's `payload.source_item_id` is the id of
  the served item the precedent came from, often a document, and the listing
  served each event's `payload` as stored, so a key below that document's label
  learned an id `GET /documents/{id}` answers 404 for. The route already required a
  read-scoped credential; it now reads the caller's clearance from it like the other
  gated reads, and `list_precedents` takes
  keyword-only `document_store` and `clearance`: once the rows are chosen it
  judges every string `source_item_id` in one `readable_ids` call and leaves the
  key out of the served `payload` of a row naming an unreadable document. Titles,
  descriptions, count and order do not depend on the key, and the stored event is
  not changed. An id with no document row (a graph node, a trace) is served. The
  defaults (`clearance="restricted"`, no store) serve every row as before; below
  `restricted` with no store the key is left out of every row. `GET
  /precedents/domains` (counts only) and MCP `get_lessons` (title, description
  and domain only) are unchanged, and so is the promoted text: the description
  still reads `Source item '<id>' showed ...`, and a promotion with no item title
  is still named `Learning: <family> :: <id>`.

- **Concurrent edge create on ArcadeDB leaves one current row (#1078).** Two
  writers of one new edge could both commit, `EdgeClaim` row included, with no
  error on either side, leaving the triplet two current rows. CI hit it once
  in about 2,500 reps of the live create race; a local loop against
  `arcadedata/arcadedb:26.9.1` hit it once in 20,000.
  `ArcadeDBGraphStore.upsert_edge` now re-reads the triplet after its write
  commits and, while more than one row is current, re-runs the write (at most
  three times, through the same bounded endpoint backoff as the first write),
  which closes every current row before it creates one and carries the
  earliest-`valid_from` row's `edge_id`, so the id that row's writer (usually
  the first committer) already returned still names the current edge. A re-run logs `edge_duplicate_current_rerun`
  at warning, with `resolved` from a recount after the last re-run; a
  duplicate that outlasts the bound is logged, not raised. Neo4j is unchanged
  (`VERIFY_EDGE_WRITE_UNIQUENESS` is off on the shared Bolt store).
  `upsert_edges_bulk` takes no claim and is not covered.

- **`POST /api/v1/documents` refuses `metadata.lifecycle` and
  `metadata.evidence_ref`, and `POST /api/v1/vectors` takes a stored document's
  flat `content_type` from the document (part of #1057).** The pack builder
  withholds by id. A document written with `metadata.lifecycle` set to
  `{"state": "superseded", "superseded_by": <id>}` withheld every candidate
  under its own id, so one written at a graph node's id hid that node, and one
  written with `metadata.evidence_ref` became the successor another item's
  `superseded_by` resolves to, which withheld that item; the route refused
  only `data_classification`. Either key is now a 422 whatever its value and
  whoever the caller, with nothing written; the message names the governed
  writers (MCP `save_memory(supersedes=...)`, the `retention.restore` command,
  and MCP `save_knowledge(evidence_ref=...)` for a graph node). The refusal is in the
  route, not in `EvidenceIngestHandler`, because `save_memory(supersedes=)` and
  the operator restore recipe both stamp a document's `lifecycle` through
  `evidence.ingest` on purpose. `POST /api/v1/evidence`, `POST /api/v1/commands/batch`
  and MCP `execute_mutation` still accept the keys; the graph-node id collision
  and the dedup winner's identity also stay open on #1057. `POST /vectors` (#1074)
  took a stored document's role and content but left the legacy flat
  `content_type`, which `document_form_of` reads as a document form when its value
  is outside the content-type vocabulary, so a row at a stored document could
  still carry a form the class-prior gate reads. A row at a stored document now
  carries the document's `content_type`, removed where the document has none; a
  row at an id with no stored document is stored as sent.

- **One bad document or node no longer fails the keyword or graph axis; one
  coercion rule for `auto_importance` (closes #1050).** The keyword axis scored
  a document, and the graph axis a node, with an `auto_importance` that raised
  (`"high"`, a list, an unstamped value above the decay threshold), and the
  whole axis failed for every pack until the row was fixed. Each axis now skips
  that one row, as the semantic axis does: a `keyword_row_skipped_malformed_metadata`
  or `graph_row_skipped_malformed_metadata` warning names the id, field and
  error type (never the value), and the row is recorded as `malformed_metadata`
  in the pack's withheld items and in `PACK_ASSEMBLED.malformed_row_skips`. A
  bad registry importance parameter and a non-numeric keyword `rank` still raise
  for the whole axis. The three axes also now agree on what is malformed. A
  `bool` importance (`True` was served as the maximum boost), a non-finite one
  (`nan`, `inf`, `"1e400"`, also served as the maximum; an integer past float
  range such as `10**400` failed the whole axis on every one) and an
  `importance_scored_at` that is not a timestamp (`"garbage"`, `""`, `0`; it was
  served undecayed, outranking an honestly stamped stale row) are each now
  malformed, like a missing stamp. A numeric string such as `"0.9"` is still
  coerced and served, and below the decay threshold no stamp is read, as before.
  A row holding one of these values leaves the packs it was in; it surfaces in
  `trellis analyze health` through the malformed-row count.

- **Observation reads and entity edges conceal pointers to unreadable
  documents (follow-up to #1063 and #1072).** `GET /api/v1/observations` and MCP
  `query_observations` served each observation's `evidence_ref` as stored. It is
  normally a document id, so a key below a document's label learned the id of a
  document that `GET /documents/{id}` answers 404 for. Both now take the caller's
  clearance and drop an `evidence_ref` that names a document the caller may not
  read; `GET /observations` takes `Depends(authenticate)` like the entity reads,
  and its roster claim is now `gated`. The edges in the `subgraph` of `GET
  /api/v1/entities/{id}` were served whole too: a string top-level `evidence_ref`
  and the pointer paths in an edge's `properties` (`evidence_ref`,
  `lifecycle.superseded_by`, `supersedes_doc_id`, `updates_doc_id`) are dropped on
  the same terms, in one pass with the entity's and the subgraph's nodes
  (`conceal_graph_pointers`; `conceal_edge_pointers` for edges alone). A value
  that is not a string stays as stored, and the stored rows are not changed. No
  shipped writer puts a document id in an edge today, so this closes a path the
  schema allows rather than one in use.

- **A concealed edge keeps a null `evidence_ref`, and a node's `source_item_id`
  is a concealed pointer (follow-up to #1079).** An edge row carries the
  `evidence_ref` provenance column whether or not it is set, so dropping the key
  when it named an unreadable document told a caller below that document's label
  that the edge cites one. `GET /api/v1/entities/{id}` now serves that column as
  `null` instead; a pointer inside an edge's `properties` is still removed (those
  keys are absent when unset, so removal says nothing), and a readable
  `evidence_ref` is served as stored. A learning-sourced precedent node carries
  `properties.source_item_id`, the id of the served item it was promoted from,
  which is often a document; graph reads served it as stored, and so did a
  pack, because the graph axis spreads a node's properties into its pack item's
  metadata. Both now drop it, on the same terms and in the same one-pass
  judgement as the node's other pointers (`SOURCE_ITEM_POINTER_PATHS`, in the
  shared pointer walk): `POST /api/v1/packs` and `/packs/sectioned` still serve
  the item, in the same position, without the key. The stored rows are not
  changed.
  The precedent's own description still names its source in prose, and
  `GET /precedents` serves each promotion payload as stored; both are tracked in
  #1080.

- **A document id under `trace-summary:` is refused on every write door
  (#1054).** The trace-embed worker decides a trace is already embedded by
  asking the vector store for a row at `trace-summary:<trace_id>`. #1053 closed
  `POST /api/v1/vectors`, but with embed-on-ingest on (`TRELLIS_ENABLE_EMBED_ON_INGEST`)
  a document written at that id gets a vector row there too, so
  `POST /api/v1/evidence`, `POST /api/v1/documents`, an `evidence.ingest`
  command (`POST /api/v1/commands/batch`, MCP `execute_mutation`), MCP
  `save_memory` and `trellis ingest evidence` each let a caller hide a real
  trace from the worker for good (`skipped_existing`). `EvidenceIngestHandler`
  now refuses a `doc_id` starting `trace-summary:` with the new code
  `reserved_trace_summary_id`, and `trellis ingest evidence` refuses it the same
  way. The worker's own handler is exempt through a class attribute, not through
  `requested_by`, which a caller can write into a command. The prefix constant
  moved to `trellis.core.reserved_doc_ids`; `trellis_workers.trace_embed` still
  exports it as `DOC_ID_PREFIX`.

- **`worker enrich` scans past its newest-rows window (#1068).** It selected from
  one fixed page of the newest `max(--limit * 5, --limit)` rows and reported zero
  candidates once that page held only enriched rows, promoted-precedent rows and
  redaction tombstones, however many older documents had never been enriched. It
  now pages newest-first until `--limit` candidates are found, the store ends, or
  `--scan-cap` rows (default 20,000) have been read. `--format json` gains
  `scanned` (rows read, in whole pages) and `scan_capped` (the scan stopped at
  the cap with fewer than `--limit` candidates, so older documents were not
  examined), and text mode prints one line when it is capped. A capped scan is a
  report, not a failure: the exit code is unchanged. There is no store, schema or
  API change. The consequence to expect: a scheduled run now enriches older
  un-enriched documents it used to pass over, so it can write `auto_importance`
  and `document_form` to rows older than the old window, which ranking and the
  class-prior gate read, `--limit` rows per run. A store with nothing left to
  enrich now reads up to `--scan-cap` rows on every run.

- **`POST /api/v1/vectors` takes a stored document's content and role, not the
  caller's (part of #1057).** A row at an id that names a stored document already
  took that document's label, lifecycle, tags, importance and `evidence_ref`, but
  every other key was the caller's. The semantic axis builds the pack item from
  the row: the excerpt from `metadata.content`, and the rest of the metadata
  spread into the item. A key with only `ingest` could therefore upsert a row at
  a document it can read with a forged `content` (the document was served with
  that excerpt) or with `node_role: structural` (the document was withheld from
  every pack), and because the upsert replaces the document's own row, the forged
  copy was its only semantic copy. The row now carries `content` as the document's
  content cut to the embed path's excerpt length, `doc_id` as the id, and
  `node_role`, `node_type`, `agent_id`, `document_form` and `excerpt` as the
  document's own, removed where the document has none. A chunk id takes its own
  stored chunk document's. A row `build_vector_row` built for the stored document
  is stored byte for byte as before; an id that names no document is stored as
  sent; every other key is unchanged.

- **`GET /api/v1/entities/{id}` and `GET /api/v1/graph/search` omit evidence
  pointers to documents the caller cannot read.** Follows #1063, which left these
  two routes. A node served by either could still name a document a
  below-`restricted` key may not read, in `document_ids`, in its `evidence_ref`
  property or as `lifecycle.superseded_by`. Both routes now apply the same
  `conceal_node_pointers` step: the entity and every node of its `subgraph` (one
  judgement over all of them), and every search hit's `properties`, are served
  without such an id; the pointer key is removed, `lifecycle.state` and every
  other property stay, and `restricted`, `admin` and auth off read nothing and see
  the node as stored. Nothing else changes: the same nodes, edges, page, `total`
  and order are served. `GET /api/v1/graph/search/facets` counts nodes per
  `node_type` and names no property, so it needed no change. An edge's own
  `evidence_ref` (served in the entity's `subgraph.edges`) is still served as
  stored.

- **A conversation-export prune keeps a parent row that is a redaction tombstone
  (#1067).** The conversation prune decides by document id alone, so a
  conversation that left the export had its redacted parent row deleted along
  with the rest of its tree. The chunk tombstones stayed behind as parentless
  rows, which are never served, but the parent's own tombstone was gone, so the
  conversation reappearing in a later export wrote the parent back live.
  `_prune_vanished` now keeps the whole tree when the parent row it listed is a
  redaction tombstone: the parent and its chunks stay, the report carries a
  `redaction_tombstone` warning and no `pruned` entry, and a dry run predicts
  the same. A parent that is not a tombstone is deleted as before, and corpus
  sync is unchanged: a redacted corpus parent has no `source_path`, so its
  prune already withholds it as unverifiable.
  **Known gap (#1066).** A redaction does not follow the file. Renaming or
  copying a redacted corpus file re-ingests it live under the new path, so
  remove or edit the source file when you redact.

- **`reclassify_item` leaves a redaction tombstone alone (#1064).** The batch
  pass (`trellis classify backfill`) already skipped blank rows, so no shipped
  command tagged a redacted row, but a direct call of the public
  `reclassify_item` read the blank row, ran the pipeline over it and wrote the
  result back: `put_document` lets an unflagged write through when the row it
  leaves is still a tombstone, so the facets and `auto_importance` landed beside
  the lifecycle stamp. `reclassify_item` now returns an unrefreshed outcome with
  the new `REASON_TOMBSTONE` before it builds a context or runs the pipeline,
  writing nothing and emitting no `TAGS_REFRESHED` event. In a batch, a row
  redacted between the listing and the read is counted under
  `skipped_missing_content`, as a blank row listed as blank already was, rather
  than under `errors`.

- **Graph reads omit evidence pointers to documents the caller cannot read.**
  Follows #1045: the same concealment, for the pointers a graph node carries. A
  node has no label, but the document ids it names can point at a document a
  below-`restricted` key may not read: `document_ids`, and in `properties` the
  `evidence_ref` (`save_knowledge` writes the same id to both) and the
  `lifecycle.superseded_by` that `supersede_entity` stamps on a superseded
  entity. `GET /api/v1/graph/history` (every version), MCP `get_graph` (root and
  neighbours), MCP `get_items` on an entity id and `build_file_context`'s entity
  entries now drop such an id (the pointer key is removed, `lifecycle.state` and
  every other property stay), judged by the document store in one pass per
  response; `restricted`, `admin` and auth off read nothing and see the node as
  stored. A graph-axis pack item spreads its node's properties into its
  metadata, so the pack's concealment pass drops `evidence_ref` there too
  (`POST /api/v1/packs` and `/packs/sectioned`); the items served and their order
  do not change, only that metadata for a caller below `restricted`.
  `GET /api/v1/entities/{id}` and `GET /api/v1/graph/search` are not covered yet.
  Two comments that described `TARGET_PROTECTED` as only a promoted precedent's
  row now also name a redaction tombstone.

- **Derived tags are no longer written onto a redaction tombstone (part of
  #1034).** `worker enrich` and `classify shadow` read a row, spend a slow model
  call on its text, then write derived metadata back through
  `apply_derived_metadata`. A redaction landing inside that window left a blank
  archived row, and `put_document`'s guard lets an unflagged write through when
  the row it leaves is still a tombstone, so the facets, `auto_importance` and
  `document_form` the model derived from the redacted text were written beside
  the lifecycle stamp, the pass counted the row as enriched and emitted a judged
  event for it. The helper now returns the new `redacted` outcome before it
  builds or writes anything, logging `derived_metadata.row_redacted` with the
  document id only, and the same outcome covers a redaction that lands after
  that re-read but before `put_document` reads the row (its refusal is caught
  by code, so any other refusal still propagates). `worker enrich` counts it
  under a new `skipped_redacted` key (always present in `--format json`; the
  "concurrent writes" text line prints when it is non-zero) and emits no judged
  event; `skipped_redacted` counts only rows redacted inside that window,
  because `worker enrich` now never selects a tombstone to begin with: a blank
  row with no tags would otherwise be a candidate on every pass, costing a
  model call each time and, newest first, taking the `--limit` seat of a
  document that can be enriched. `classify shadow` counts the outcome under a
  new `skipped_redacted` bucket, not under `errors`, so the exit status is
  unchanged. The same family: `worker embed-traces --dry-run`
  never read the summary row, so it counted a trace whose summary id was
  redacted as would-embed while the live pass counts it under
  `skipped_redacted`; the dry run now reads that one row and reports the same
  `embedded` and `skipped_redacted` the live pass will, still writing nothing.
  The text output prints `skipped_redacted` when it is non-zero.
- **A corpus move, a corpus prune and `ingest dbt-manifest` leave a redaction
  tombstone alone (part of #1034).** `corpus sync` deleted every chunk row of a
  document it moved or pruned, tombstones included, so the file coming back under
  its old path wrote the redacted text under the same chunk id with nothing to
  refuse it. Both now keep a redacted chunk's row, delete the rest as before, and
  report a `redaction_tombstone` warning naming the chunk and the file's path;
  `--dry-run --prune` predicts the warning. A redacted *parent* that `--prune`
  deletes is unchanged. `ingest dbt-manifest` exited `2` with the refusal after
  the nodes and edges were written when a manifest still described a redacted
  model; it now skips that description, logs `dbt_description_skipped_redacted`
  at warning level, indexes the others and exits `0`. The JSON payload gains an
  always-present `skipped_redacted` count, and the text output a `Skipped
  (redacted): N` line when `N` is non-zero. No other refusal is skipped. Known
  gap: a corpus parent brought back with `reingest_redacted` gets its row back
  but not its chunks, whose tombstones stay and are reported as a
  `redaction_tombstone` warning on every sync; corpus sync has no flag to
  re-ingest them.

- **A SQLite vector row of another width no longer fails every semantic query
  (#1058).** `SQLiteVectorStore.upsert` stores a vector of any width, so an
  embedder swap, or a `POST /api/v1/vectors` write at a different width, leaves
  rows of two widths in one store. `query` scored every row, and one row whose
  width differed from the query's raised `ValueError` out of the dot product:
  a semantic-only build failed with `PackAssemblyError`, and a multi-strategy
  build lost its semantic axis (recorded under `strategy_failures`). `query` now
  scores only rows of the query's own width, filtered in SQL so the others are
  not read. While the query returns rows the skip is silent: counting the
  skipped rows is a second full scan of `vectors`. The one case that is
  reported is a width that matches no stored row (what an embedder change that
  re-embedded nothing produces): the query returns `[]` and, only then, runs one
  `COUNT(*)` over the rows of other widths that pass the same SQL-pushed
  filters. If it finds any it logs one `vector_query.width_mismatch` warning
  with `query_width` and `other_width_rows`, counts only. Rows of a single
  width rank exactly as before. This supersedes the `POST /api/v1/vectors`
  entry's note that once two widths are stored every semantic query raises.

- **A malformed vector row no longer breaks the semantic axis (part of
  #1029).** `SemanticSearch` skips a row whose `auto_importance` is not a
  number (or is above the staleness threshold with no `importance_scored_at`),
  or whose `content` / `excerpt` is not a string, and serves the rest. Before,
  one such row, which any `ingest` key can write through `POST /api/v1/vectors`
  for an id that names no document, raised while the pack item was built: a
  single-strategy builder failed and a multi-strategy pack lost its whole
  semantic axis. Each skip logs `semantic_row_skipped_malformed_metadata` at
  `WARNING` with the item id, the field and the exception type, never the value.
  The skip is not listed in the pack's withheld items: a strategy returns items
  only and has no channel to them. `_apply_importance` still raises on a missing
  stamp (the writer contract the keyword axis relies on); only the semantic
  caller catches it, one row at a time. Rejecting such a row at write time is a
  separate change. A non-numeric store score, or a string importance parameter
  in the registry, is not a malformed row and still raises, as before.

- **A skipped malformed row is recorded in the pack and counted by
  `analyze health` (part of #1050).** The semantic axis skip from #1029 now
  leaves a durable record. A flat pack lists the row in `rejected_items` with
  `reason: malformed_metadata`, `strategy_source: semantic` and `item_type:
  vector`; both pack shapes count it in the Withheld note; and
  `PACK_ASSEMBLED.malformed_row_skips` (`{strategy: rows}`, `{}` on a clean
  build, kept on a held-out pack) is tallied by `trellis analyze health` under
  `serve.malformed_rows`, which turns `status` to `warn` while a pack in the
  window skipped one. This supersedes the sentence above that the skip is not
  listed in the pack's withheld items. A strategy hands the rows back through
  the new `SemanticSearch.search_result()`; `search()` still returns items only,
  so no strategy double or other caller sees a placeholder. A skipped row never
  takes part in supersession, so a loser whose successor was skipped is still
  served. A skipped row labelled above the caller's clearance has its id
  concealed like any other withheld candidate. Counts and strategy names
  only: neither the pack nor health carries a row value. Because the semantic
  axis now hands its skipped rows back, `analyze pack-telemetry`'s semantic
  `yield_rate` and `rejection_reason_counts`, and the pack observations'
  `selection_efficiency`, count them as returned and not selected; a drop in
  those after an upgrade is that accounting, not a retrieval regression.
- **`POST /api/v1/vectors` keeps a chunk's parent, refuses a row the semantic
  axis cannot serve, and refuses the `lifecycle` / `evidence_ref` pointer keys at
  ids naming no stored document (part of #1029).** The
  write side of the malformed-row fix above: a refused batch stores nothing, and
  the caller is told, where before the row was accepted with a 200 and then
  dropped from every pack. For a chunk id (`<parent>#chunk-<digits>`) the written
  row's `parent_doc_id` is the chunk document's own, else the parent the id
  names, whatever the row supplied (serving trusts that key before the id, so a
  supplied one could lower a chunk's effective label); a non-chunk id keeps what
  it supplied. A row is a 422 when `metadata.content` or `metadata.excerpt` is
  not a string (`excerpt` whether or not `content` is present, since serving
  reads `content`, else `excerpt`), `metadata.auto_importance` is not a finite
  number (a bool is not one) or is at or above the importance decay threshold
  with no `importance_scored_at`, or `item_id` is present and not a string (it is
  now judged in the first pass with the other shape errors, not counted in the
  second). A `vector` that is present must be a list of finite, non-bool numbers
  within float32 range whose squared length stays under 1e38 (the store keeps
  float32: a larger element becomes `inf`, and `[3e38] * 8`, though in range,
  overflows the norm and scores `NaN`), whose float32 norm is not zero
  (`[0.0] * 8`, `[1e-30] * 8` and `[1e-23] * 8` are skipped by the SQLite store
  and so never served), and whose length equals the store's `dimensions` where
  the store declares one (pgvector, ArcadeDB, Neo4j); `0`, `false`, `""` and `{}`
  are not lists and are a 422, while an absent, `null` or empty-list `vector`
  stays a counted error. SQLite declares no width, so there the first non-empty
  vector of the batch sets the width the rest must match, and a batch is not
  checked against rows already stored: a later batch of another width is accepted,
  and once two widths are stored every semantic query raises. A semantic-only
  build then fails with `PackAssemblyError`, and a multi-strategy build silently
  drops the semantic axis from every pack.
  An `item_id` starting `trace-summary:` is a 422 for every caller, since a row
  there made the trace-embed worker skip that trace permanently. A row whose
  `item_id` names no stored document may not carry `metadata.lifecycle` or
  `metadata.evidence_ref` (422, any caller): the pack builder withholds by id, so
  `{"state": "superseded", ...}` there withheld every item holding the id, and an
  `evidence_ref` made the row the resolution target of another item's
  `superseded_by`. These two keys are the only ones refused at such an id; every
  other key a row carries is stored as sent. At a stored document both keys are
  written from the document, as the other mirrored keys are, and they are dropped
  without an error if the document has been deleted between the first-pass read
  and the mirror's. The route docstring (and `docs/api/v1.yaml`)
  states what is and is not atomic: the first pass is all-or-nothing, the second
  counts a failed document read or upsert in `errors` while earlier rows have
  landed, and if a relabel's own vector sync runs between this route's document
  read and its upsert, the upsert overwrites the synced row and it stays stale
  until a later sync or `trellis admin resync-vector-metadata`. The decay
  threshold checked is the default; one lowered through the parameter registry is
  not reflected at write time.

- **Precedent promote, demote and reinstate say so when the precedent's document
  row is a redaction tombstone (part of #1034).** `precedent.promote` was
  already refused over the blank row a redaction leaves, but with the write
  seam's message, which names `--reingest-redacted` and
  `evidence.reingest_redacted`, neither of which promotion can set. It now
  refuses with `precedent_document_redacted` and says what the row is: if the
  graph node still exists the redaction did not finish, so re-run
  `redaction.apply` on it. Nothing is written and no `PRECEDENT_PROMOTED` event
  is emitted. `precedent.demote` and `precedent.reinstate` skipped such a row
  without a trace, so a reinstate could return "Precedent reinstated" having
  stamped nothing. They still write the node and still leave the row alone, but
  now log `precedent_document_stamp_skipped_redacted`, add a
  `precedent_document_stamp_skipped_redacted:` entry to the result's warnings
  and set `document_row: "skipped_redaction_tombstone"` on the event (absent
  when the precedent simply has no row). A reinstate whose whole job is the row
  stamp (re-issued after a failed stamp) is refused with
  `precedent_document_redacted` instead of reporting a repair it did not make.
  No pack gains or loses an item.

### Added

- **Trellis ships the loop as text for consumers that read no skill:
  `trellis admin show-prompt`, a fourth skill `trellis-loop`, and a docs page
  saying where to paste it.** The skills teach Claude Code the retrieve,
  record, grade loop, but a model called with an API key, a framework's system
  message and a dispatched subagent load no skill, and the repo held no
  system prompt for them. The text now ships in three variants under
  `trellis_cli/prompts/` (a sibling of `skills/`, so `install-skills` never
  copies it as a skill): `system` for a model's system message, `claude-md`
  for `CLAUDE.md` or a Cursor rule, and `agent-rule`, one paragraph for an
  agent definition. `trellis admin show-prompt [--variant ...] [--format
  json]` prints one byte for byte (JSON is `{"variant", "text"}`; an unknown
  variant exits 2 under both formats). `trellis-loop` carries the
  `agent-rule` paragraph, and `install-skills` and `quickstart --with-skills`
  end their text output with it plus a pointer to `show-prompt`; their
  `--format json` gains an additive `agent_rule` key.
  [`docs/getting-started/system-prompt.md`](docs/getting-started/system-prompt.md)
  gives the paste point for the Messages API, OpenAI, Cursor, Claude Desktop
  and a framework system message, and is linked from
  `integrate-your-agent.md` as a fourth path and from the Claude Desktop,
  Cursor and Claude Code setup pages. Every tool, keyword and field
  name the text uses is pinned to the server's signatures and
  `PackFeedbackRequest` in `tests/unit/mcp/test_shipped_prompt_claims.py`, and
  the page is pinned to the packaged files, so neither can drift from the
  code.

- **The holdout's `pre_treatment` exclusion is applicable: capture records
  where the first retrieval sat, and `trellis analyze holdout` drops a task
  whose first retrieval followed a stop hook's feedback.** The pre-registration
  counts a task as treated only if its first retrieval came before the work,
  but session capture recorded nothing that could decide it, so the rule was
  reported "not applied" while an operator's Stop/SubagentStop hook, which asks
  for a `get_context` at the end of a session that skipped one, produced
  afterthought retrievals that counted as treatment. Each
  `CAPTURE_SESSION_PACKS` join now carries `retrieval_timing`:
  `first_retrieval_ordinal` (the first tool call whose result served a pack),
  `tool_call_count`, `hook_feedback_messages` and
  `hook_feedback_before_first_retrieval`, counts and a flag only, never the
  message. Hook feedback is a user-record text block that opens like one,
  matched by `HOOK_FEEDBACK_PATTERN` in `transcripts.py` against the shape
  Claude Code writes (an `isMeta` user record whose string content opens
  `Stop hook feedback:`), and the funnel's
  `pre_treatment_hook_feedback_seen` makes a pattern that matches nothing
  visible instead of silent. The holdout excludes a task whose join says
  hook feedback came first (`pre_treatment_excluded`, a funnel stage before
  `eligible`), keeps one whose join predates the field (`pre_treatment_unknown`)
  so the analysis can be read both ways, and reports the exclusion as "not
  applied", "partially applied" or "applied". `no_retrieval` keeps its total
  and gains `never_called`, `errored` (the join's `retrieval_errors`, which
  nothing read before), `unparsed` and `empty_answer`, so a transport-failed
  `get_context` is no longer counted as never called. A session parsed again
  after this change gets one extra join (its payload now differs); the holdout
  reads each session's latest join only, so it counts once, and a session
  whose file never changes keeps its legacy join until a watermark reset parses
  it. The half of the rule about a first retrieval after a commit, and the
  post-hoc share, are still not recorded.
- **`MEMORY_EXTRACTION_STATE`: a dead memory extractor is a health event, and
  a failed LLM-client resolution is retried (#987).** With
  `TRELLIS_ENABLE_MEMORY_EXTRACTION` on, `_get_memory_extractor` cached `None`
  for the life of the process when no LLM client could be built on first use,
  so one transient outage at startup turned extraction off until a restart and
  left only an `info` log line, which the default CLI never prints. A
  "no client" outcome is now retried at most once per 60 s (one float
  comparison per save in between), and stops when the flag goes off. A
  construction failure (the client or the extractor raising, an `McpError`
  included) no longer raises at a save: it is logged with its traceback,
  reported as `unavailable` / `build_failed`, and retried on the same
  interval, so a save that has stored its document still embeds and never
  settles extraction off. The new event
  (`source="mcp:memory_extraction"`, payload `state` / `reason` /
  `error_type`) is written when the `(state, reason)` pair changes, never per
  save: `unavailable` (`no_llm_client` or `build_failed`, refreshed daily by
  the first save after the interval, with no background timer, so it
  outlives the 7-day window while saves keep arriving) and `available`
  (first successful build per process, and on recovery). `trellis analyze
  health` prints `Memory extraction: ...` with the onset and warns while the
  most recent event says `unavailable`; a window with no event reads
  `unobserved`, not healthy. The emit is wrapped whole, so it can never fail
  a save. The stale `capture_health.py` comment claiming
  `save_memory`'s only `MUTATION_EXECUTED` comes from extraction is corrected.
  The CLI bulk-ingest hook (`extract/memory_ingest_hook.py`) does not cache
  and is unchanged. It still logs the missing client at `info` and emits no
  event.
- **`RejectedItem.estimated_tokens`: a `max_items` rejection is priced, so
  the graph-selection replay can refill it (#970).** The builder records the
  budget walk's charge on the two budget cuts, `max_items` (which never
  reaches `budget_trace`) and `token_budget`; every other reason, and every
  event written before the field, stays `null` and reads as unpriced. A
  `max_items` row is priced at what the walk would have charged, the
  excerpt or the index line in index mode, not at a disclosure pointer,
  because disclosure runs after the cut. Before this every real
  `max_items`-bound pack reported `max_items_unpriced` and the refill figure
  covered only token-bound packs. `docs/api/v1.yaml` does not expose
  `RejectedItem`, so the spec is unchanged. Two replay fixes ride with it:
  the policy replay (`analyze replay --body-items` and its siblings, the
  older `_price` arm) budgets against `token_budget_effective` with the
  refill's fallback, so both arms agree under a safety margin; and a
  fractional, `nan` or `inf` budget or cost is refused rather than
  truncated (an integral float such as `8000.0` still reads), with the
  unmodelled-pack note no longer saying the token walk failed when it was
  the item cut.
- **`BudgetStep.walk_tokens`: the replay refill walks the prices the builder's
  walk charged, not the ones disclosure re-priced to (#970).** Graduated
  disclosure (on by default, `DEFAULT_BODY_ITEMS=12` against `max_items=50`)
  rewrites tail excerpts after the walk, and `_recharge_budget_trace` then
  re-prices the served `budget_trace` steps to pointers, while a
  `max_items`-cut row stays priced at the walk's full charge. The refill
  summed the two, so removing a withheld item freed more budget than it had
  and it admitted a row the builder's own counterfactual build turns away.
  Whenever disclosure demotes anything the builder now keeps the walk's
  charge on every included step as `walk_tokens` (additive; absent when
  nothing was demoted, where `item_tokens` is the walk's charge). Both replay
  arms walk `walk_tokens` when present, so the policy replay (`--body-items`
  and siblings) also prices a demoted row at its body, where it had read the
  pointer's price as the body. Its as-served baseline still reads
  `item_tokens`, what was paid. An event written before the field, whose
  `disclosure.pointer_item_ids` names an included step with no `walk_tokens`,
  cannot have its walk rebuilt: the graph-selection replay counts that pack
  unmodelled as `disclosure_repriced` rather than guessing. The policy replay
  keeps pricing such events as before, a known approximation. Two smaller
  gate fixes: a pack whose `token_budget_effective` is present but
  unreadable is excluded from the policy replay (counted under
  `packs_without_budget_trace`) when the policy refills, instead of walking a
  budget of 0; and a `budget_trace` step with a missing, fractional, `nan` or
  `inf` `item_tokens`/`walk_tokens` refuses its pack (`trace_unreadable`)
  instead of aborting the replay on `int()` or reading a missing charge as 0.
  `docs/api/v1.yaml` does not expose `BudgetStep`, so the spec is unchanged.
- **`analyze value` splits citations by `graph_selection`; `analyze replay
  --graph-selection` prices withholding one value (#961, part).** `value`
  gains a `by_graph_selection` block (JSON and a text table) counting
  per-`(pack_id, item_id)` servings in `recency_window`, `seeded` and
  `caller_seeded` buckets, plus `(graph, no stamp)` and `(not graph
  axis)` so the buckets sum to the new `attributed_servings`; counts
  print for every bucket and only the rates of a bucket under five
  attributed packs are refused. `replay --graph-selection VALUE`
  reports the matched servings with their recorded helpful, unhelpful
  and no-verdict counts, and, which `--class-prior` cannot, what the
  freed budget would have admitted, by re-running each pack's token
  walk only after it reproduces the recorded one (otherwise the pack is
  counted `unmodelled`). Holdout packs are dropped; both are read-only,
  and the replay records a meta-Activity unless `--no-meta-trace` is
  given, like its siblings. The decision the issue's third box asks for
  stays open.
- **Packs record `retrieval_phase` and `refresh`.** `get_context`,
  `search`, `get_objective_context`, `get_task_context`, and
  `get_sectioned_context` take an optional `retrieval_phase` —
  `"pre_work"`, `"mid_task"`, or `"post_hoc"` — refused with
  `INVALID_PARAMS` (library callers get `ValueError`) when the value
  is unrecognised, never silently stored. Both it (`null` when
  unstated) and `refresh` (always `true`/`false`) now land in the
  `PACK_ASSEMBLED` event payload, flat and sectioned alike, outside
  the telemetry the pack-effect holdout branch replaces — the same
  posture `index_mode` already had — so a `post_hoc` pack (most often
  a stop hook grading after the work is done) can be told apart from
  one that could have changed the outcome, and an unchanged re-serve
  (`refresh=false`) from a forced re-injection (`refresh=true`).
  `refresh` was already threaded through `PackBuilder.build()` /
  `build_sectioned()` for session-dedup bypass; this change is what
  makes it observable in the event.

- **Precedent auto-demotion, and a real `commit` mode for
  learning-candidate auto-promotion — both ship `enabled=False`.**
  `trellis.learning.precedent_auto_demote.PrecedentAutoDemotePolicy`
  evaluates current precedents against the same unhelpful-citation
  evidence gate `demotion_gate.py` uses for noise, and reports what it
  would demote; once an operator sets
  `learning.precedent_auto_demote.enabled` (and, to actually commit,
  its `mode` to `commit`), `run_precedent_auto_demotion` demotes each
  would-demote precedent through the same governed path a human
  `trellis curate demote-precedent` call uses, capped by
  `max_demotions_per_run` and rate-limited per run. New CLI `trellis
  curate evaluate-precedent-demotion`, catalog job
  `evaluate-precedent-demotion` (daily cadence, deterministic, no LLM
  spend), and `SETTINGS_REGISTRY` family `learning.precedent_auto_demote.*`
  (group `learning_loops`). Every run emits exactly one
  `LEARNING_AUTO_DEMOTE_EVALUATED` event, whatever it did, with the same
  `outcome`/`configured_mode`/`policy_snapshot` shape the sibling
  promotion event already used — a run that exits before evaluation
  still emits one event rather than reading as "never ran".
  - This is this project's safety rollback for auto-promotion's own
    `commit` mode: `LearningCandidateAutoPromotePolicy.__post_init__`
    now accepts `mode="commit"` (previously refused unconditionally
    with a `ConfigError`) once constructed with
    `demotion_enabled=True`, i.e. once
    `learning.precedent_auto_demote.enabled` is also on — running one
    loop's commit mode without the other's would leave a wrong
    unattended promotion with no automatic undo. `run_candidate_auto_promotion`'s
    commit-execution branch is now reachable: it promotes each
    qualifying candidate through the same governed path a human
    review-queue approval uses, capped by `max_promotions_per_run`.
    The Settings UI still never offers `commit` as a selectable value
    for `learning.candidate_auto_promote.mode` (only the environment
    variable can set it, and construction still refuses it unless
    auto-demotion is enabled too) — that permanent Settings-layer block
    was previously described as lasting only "until auto-demotion
    ships"; it ships in this change and the block stays.
  - `trellis.ops.loop_health` gains a ninth row,
    `learning_precedent_auto_demote`, placed directly after
    `learning_candidate_auto_promote` since it is that loop's rollback;
    both rows now derive `actuates` from the latest run's own recorded
    effective mode rather than a hardcoded `False`, since both can now
    genuinely commit. The `auto-promote-candidates` catalog job
    description and the Loops tab's labels and Precedents-tab empty
    state no longer claim auto-promotion can never write — they say
    what it does in each mode instead.
  - No default behavior changes: both policies ship `enabled=False`,
    so every existing deployment stays exactly as report-only as
    before until an operator opts in to one or both.
  - **A human `precedent.reinstate` resets the demotion evidence
    window.** `discover_current_precedents_with_coverage` now starts
    each precedent's window at the later of its last successful
    `precedent.promote` and its last successful `precedent.reinstate`,
    in both report-only and commit mode, so citations from before a
    reinstatement no longer count toward demoting it again on the
    next run. A reinstated precedent with no new citations reports
    `ineligible:no_evidence_supplied` (report-only:
    `refused:no_evidence_supplied`) instead of being silently
    re-demoted.
  - **Commit mode never demotes on a truncated evidence scan.** When
    the citation join is truncated, a precedent is demoted only if its
    evidence window start is at or after the scan's `covered_since`;
    every other precedent is reported under a new disposition,
    `skipped_incomplete_evidence`, and counted via the report's new
    `skipped_incomplete_evidence_count`, never silently dropped.
    Report-only shows the same classification.
  - **Human-promoted precedents are pre-filtered, not refused per
    run.** Both report-only and commit mode now drop a human-promoted
    precedent before judging it (reusing the existing
    `_was_auto_promoted` derivation), reporting it
    `ineligible:not_auto_promoted` (report-only:
    `refused:not_auto_promoted`) instead of listing it as
    `would_demote` or submitting a command the handler's own
    provenance check refuses every run. The handler's provenance check
    stays as defence in depth.
  - **A hand-edited `settings.json` can no longer set `mode: commit`.**
    Resolving `learning.precedent_auto_demote.mode` (and the
    promotion twin) now checks a stored settings value against the
    setting's `refused_values` the same way the environment-variable
    path already does, raising `ConfigError` and naming the setting
    when one is found; the CLI exits `5` and the rejection is
    recorded. Only the environment variable can still select `commit`.
    `GET /api/v1/settings` degrades only that setting's family to its
    defaults, flagged with a parse error, rather than failing the page.
    `--dry-run` writes nothing, so it still runs report-only over such a
    stored value.
  - **The demote command carries an `idempotency_key`** derived from
    the precedent id and its evidence window start, so two overlapping
    runs cannot both count a demotion or spend rate-limit cap on the
    same no-op; the loser reports a new disposition, `deduplicated`
    (`PrecedentAutoDemoteReport.deduplicated_count`), and is never
    counted as `demoted`.
  - Both the demotion and promotion report JSON gain a top-level
    `status` key, derived from the same flag that drives the exit
    code.
- **Operator UI: paged search results, a reachable event lookup, typed
  report parameters, and a help link on every tab.** `GET /precedents/domains`
  mirrors `GET /traces/domains` (same shape, same demoted/archived
  filtering as `GET /precedents`), so the Precedents domain filter lists
  every domain rather than only the ones on the current page; the Memories
  search results are paged the same way the unfiltered document list
  already is. `GET /events/{event_id}` gets one event by id regardless of
  the recency window a list caller has loaded, 404 when absent, under the
  same pack-holdout rule as `GET /events`; the Events detail view uses it
  so an older event opens instead of reading as not found. The Graph tab's
  first-visit sample load now renders a failed `/graph/search` call into a
  banner instead of discarding it, and the Reports tab no longer runs a
  report on open — the operator picks one. `GET /api/v1/analyze` gains a
  `params_schema` field per report (`params_model.model_json_schema()`),
  and the Reports tab renders a typed control per parameter from it —
  a bounded number input for an integer/float, a checkbox for a boolean, a
  select for an enum (the holdout report's `outcome` is now one) — with
  client-side bounds checking before submit and a legible rendering of any
  422 that still reaches the server. Every sidebar tab carries a small "?"
  link to the matching section of the operator docs on GitHub; a test
  reimplements GitHub's heading-to-anchor rule and checks every linked
  anchor against the real headings in that file on this branch.

- **Precedent demotion verb (manual-trigger only): `precedent.demote` through
  the governed mutation pipeline, with CLI `trellis curate
  demote-precedent`, REST `POST /precedents/{target_id}/demote`, and MCP
  `execute_mutation`.** A new `Lifecycle.state` value, `"demoted"`, is an
  SCD-2 rewrite of a precedent's graph node — not a purge like `redact` —
  so the pre-demotion version stays readable via `get_node_history`/`as_of`.
  The reversal verb, `precedent.reinstate`, and the other follow-up fixes
  below shipped in the next PR. Only a precedent promoted from a
  learning candidate has a graph node and can be demoted; a trace- or
  miner-sourced precedent id is refused with a message naming that gap
  rather than a generic "Node not found". `PrecedentDemoteHandler` refuses
  a non-precedent target and requires a non-empty, length-bounded reason
  written to the audit trail. Provenance is re-derived from the event log,
  never trusted from a caller-supplied flag: a caller demoting under the
  (not yet wired) automatic requester identity may demote only a precedent
  whose own `precedent.promote` event was itself automatic, while every
  other caller may demote any graph-backed precedent regardless of lifecycle
  state. Re-demoting an already-demoted precedent is an idempotent no-op
  (no new SCD-2 version, no new event, the stored reason unchanged) that
  says so; demoting a precedent whose lifecycle state is not `"current"`
  (superseded, archived, or anything else) is refused, naming the actual
  state. Once demoted, a precedent is excluded from `GET /precedents`,
  `trellis retrieve precedents` and `get_lessons`, and is withheld from
  packs at the collect seam alongside the existing archived/noise gates,
  recorded in `rejected_items` with its own reason so the pack's
  withholding statement names it. `"demoted"` is deliberately left out of
  `RetentionPruneHandler`'s `UNSELECTABLE_STATES`, so it stays reachable by
  `retention.prune --lifecycle-state demoted`.

- **Precedent demotion's reversal verb and four ways a demotion could come
  back or keep being served, closed: `precedent.reinstate`, through CLI
  `trellis curate reinstate-precedent`, REST
  `POST /precedents/{target_id}/reinstate`, and MCP `execute_mutation`.**
  Human-only, like `precedent.demote`'s manual-trigger posture: a caller
  under the automatic demotion policy's own requester identity is refused
  outright. Only a precedent whose current state is `"demoted"` may be
  reinstated — `"current"`, `"archived"`, not found, or not graph-backed is
  refused legibly, naming the actual state rather than no-opping or
  re-demoting. `PrecedentReinstateHandler` re-syncs the precedent's vector
  row in the same call `PrecedentDemoteHandler` now also does on demote, so
  a semantic hit stops carrying the pre-change snapshot and the pack
  collect seam's `partition_demoted` sees the update. After a reinstate,
  every reader serves the precedent again: `get_lessons`, `GET /precedents`,
  `GET /precedents/domains`, `trellis retrieve precedents`, and a flat pack.
  Four more gaps close alongside the new verb:
  - **Re-approval no longer silently un-demotes.** Re-approving a precedent's
    learning candidate (`submit_learning_promotion`, reachable from the
    Review tab and the CLI) is refused for **every non-current state** —
    demoted, archived, superseded, draft, and deprecated alike, each naming
    its own remedy (`reinstate-precedent` for demoted, `retention.restore`
    for archived, the successor entity for superseded) — instead of quietly
    rewriting the node to `"current"` with no reason recorded. A precedent
    that is already `"current"` (including one just reinstated) still
    re-approves normally, adding a version and a `PRECEDENT_PROMOTED` event
    exactly as a first-time promotion does: `entity.create`'s own existing-
    precedent guard refuses only a non-current precedent or a mismatched
    `entity_type`, not a current one, so legitimate re-approval and this
    refusal coexist.
  - **`entity.update` refuses the lifecycle bypass it used to be.** A write
    to `properties.lifecycle` where the node's current type is `"precedent"`
    is refused, naming `precedent.demote`/`precedent.reinstate` instead —
    the only way `entity.update` could previously undo (or redo) a
    demotion, unaudited and without the vector re-sync. Every other node
    type's `lifecycle` key is unaffected (the save-surfaces' supersession
    stamp still writes it this way). The guard reads the merged properties
    whether `properties` arrives as a dict or as an iterable of `(key,
    value)` pairs — both shapes are normalised before the check runs, so a
    pairs-form payload can no longer reinstate a demoted precedent through
    MCP `execute_mutation` or REST `/commands/batch` the way a dict-form
    payload was already refused from doing.
  - **An MCP `execute_mutation` demote (and now reinstate) carries its
    target as `entity_id` on the `MUTATION_EXECUTED` event**, on every
    surface — CLI, REST, and MCP alike — instead of `entity_id=None` on the
    MCP path.
  - **Prune-then-restore no longer launders a demotion.** `retention.restore`
    returns a precedent to the lifecycle state it held immediately *before*
    its archival — read from SCD-2 history — rather than unconditionally to
    `"current"`, so a precedent that was demoted and then pruned comes back
    demoted. A precedent whose pre-archival state cannot be read from
    history is refused individually rather than aborting the whole batch:
    the rest of a mixed batch still restores or skips, and the command is
    rejected only when every requested id was refused and none was
    restored.
  - **`save_knowledge(supersedes=<precedent>)` is refused before any write.**
    `plan_entity_supersession` previously let the evidence document get
    written and only then hit `entity.update`'s lifecycle guard, so the
    tool raised "no entity was created; re-send the same call to finish" —
    advice that could never succeed, after a write had already landed. It
    now refuses a precedent target immediately after the node lookup,
    naming `precedent.demote` as the way to withdraw a precedent instead,
    so nothing is written. (`save_memory`'s `supersedes` only ever accepts
    a document id, so a precedent — a graph entity — was never reachable
    through that tool.)
  - **A demote/reinstate vector-sync failure now surfaces as a warning**
    instead of a silent log line. `precedent.demote` and
    `precedent.reinstate` still return `SUCCESS` when the paired vector-row
    re-stamp fails, but the `CommandResult`/REST/MCP response now carries a
    `..._vector_lifecycle_sync_failed` warning naming the risk — the
    semantic path may keep serving a stale snapshot until the next resync —
    on every surface that passes `result.warnings` through.

- **Admin UI for the job schedule registry: `GET`/`PATCH /api/v1/admin/jobs`,
  `POST /api/v1/admin/jobs/{name}/run`, CLI parity, a Schedules tab (e175,
  plan p1 PR 6).** Completes the schedule registry below (#e166): an admin
  can now edit a catalog job's `enabled`/`cadence`/`timeout_seconds` and
  request an out-of-band run, without the write surface ever being able to
  name a command, argv, path or environment variable —
  `AdminJobPatchRequest` has no such field, and `extra="forbid"` refuses any
  other field name with 422 rather than silently ignoring it. `GET
  /api/v1/admin/jobs` joins every `JOB_CATALOG` entry with its
  `ScheduleStore` row and its last-run status, derived from the EventLog's
  own `JOB_RUN_STARTED`/`JOB_RUN_COMPLETED` pair — never a hardcoded
  literal. "Run now" writes only `run_requested_at`; the response's
  `dispatcher_hint` says a host dispatcher polling `due-jobs` picks it up,
  typically within ~5 minutes, and never claims the run itself completed.
  Both writes refuse with 409 and the schedule store's real error text while
  it is degraded or stale, and both emit an audit event (`SCHEDULE_UPDATED`
  / `JOB_RUN_REQUESTED`) carrying only the changed old/new fields plus the
  caller's identity. `trellis admin schedule set <name>` / `schedule run
  <name>` give the same two writes from a terminal, `--format json` and an
  exit code independent of format. The web UI's new **Schedules** tab
  renders cadence as both raw cron and hand-formatted text (labelled UTC —
  `trellis.core.cron` evaluates every production caller's `utc_now()`, not
  the dispatcher host's local clock), an enable toggle, inline edit with
  bounds validation, a two-step "Run now" confirm with an extra warning for
  `spends_llm`/`heavy` jobs, and a dispatcher-activity banner that compares
  against the longest enabled cadence's own tick interval rather than a
  fixed window.
  **Gate #860 fixes, same change:** a degraded schedule store is now
  surfaced on `GET /api/v1/admin/jobs` (`store_degradation`, each row's
  `stored: bool`) instead of showing catalog defaults as if they were the
  operator's own stored, enabled choice; "Run now" refuses a disabled or
  never-stored job (`job_disabled` / `not_scheduled`) instead of silently
  enrolling it into the catalog's default cadence; `run_requested_at` in
  the run response is exactly what the handler wrote, or `null`, never a
  timestamp fabricated by the route or the CLI; and the Edit form reads the
  current cadence from a data attribute rather than scraping rendered
  table text, so saving with no changes round-trips instead of clobbering
  the cadence with whatever the display text happened to contain.
  **Bug found and fixed in the same change:** `admin schedule set`'s
  tri-state option detection compared `ctx.get_parameter_source(name)`
  against `click.ParameterSource.COMMANDLINE` by identity — Typer invokes
  that callback through its own vendored click fork, whose `ParameterSource`
  is a distinct enum class with identically-named members, so the
  comparison was always `False` and every `--enabled`/`--cadence`/`--timeout`
  flag was silently a no-op regardless of what was passed. Fixed by
  comparing `source.name == "COMMANDLINE"` instead.
- **Schedule writes route through `MutationExecutor`, not a direct store
  call (e175 rework, PR #860).** The admin route and CLI above now submit
  `Operation.SCHEDULE_UPDATE` / `Operation.JOB_RUN_REQUEST` `Command`s to a
  new `trellis.mutate.build_schedule_executor`, whose `ScheduleUpdateHandler`
  / `JobRunRequestHandler` (`trellis/mutate/schedule_handlers.py`) are the
  only code left that calls `ScheduleStore.put`. Both handlers re-enforce
  the same boundary the wire layer already had — a catalog job name only;
  only `enabled`/`cadence`/`timeout_seconds` on update, no fields at all on
  a run request; every check runs before the store write, so a rejected
  command never reaches `ScheduleStore.put`. The two operations are
  deliberately **not** in `create_curate_handlers`: that dict backs `POST
  /api/v1/commands/batch` (`mutate` scope) and MCP `execute_mutation`, and
  a mutate-scoped credential must not be able to edit a job's schedule or
  request a run — those stay admin-only through a separate authorization
  axis. Submitting either operation to the curate-wired executor fails
  with "no handler registered for: \<operation\>", the same path an
  unknown operation gets anywhere else. `changed_by`/audit identity comes
  from the authenticated principal, never a client-supplied field, and a
  policy scoped to `entity_type=schedule` now refuses the route and the
  CLI the same way it refuses any other governed mutation.
- **Governed tag/domain candidate review — Apply and
  Revoke.** `trellis classify tag-candidates` / `domain-candidates` have
  always *mined* keyword and alias rules (`TAG_KEYWORD_CANDIDATE` /
  `DOMAIN_ALIAS_CANDIDATE` events) but never written anywhere — approving
  one meant hand-pasting YAML into `config.yaml`, with no audit trail.
  This adds the missing approve step:
  - `classify_overrides.json` (`<data_dir>/stores/`): a third
    `DegradableJsonStore` subclass (CLAUDE.md: "a third such file gets a
    subclass, never a copy") alongside `PolicyStore` / `AdvisoryStore` —
    reads degrade row-by-row, writes refuse whole. Holds applied
    `tag_keyword` / `domain_alias` rows, keyed by `(kind, key)`.
  - **Precedence**: built-in defaults < `config.yaml` < this overlay.
    `effective_domain_keywords()` / `effective_domain_aliases()`
    (`trellis.classify.factory`) are the only readers of the merged view;
    every call site that used to read `config.yaml` alone now reads
    through them.
  - New governed operations `Operation.CLASSIFY_RULE_APPLY` /
    `CLASSIFY_RULE_REVOKE`, routed through a dedicated admin-only
    executor (`build_classify_rules_executor`) rather than the general
    curate executor — applying a mined rule changes what the
    classifier does on every future document, not a piece of content.
    Apply carries the candidate's original `source_event_id` forward so
    the applied row traces back to the event that proposed it.
  - REST: `GET /classify/candidates`, `POST /classify/candidates/mine`,
    `POST /classify/candidates/{id}/dismiss`, `POST /classify/rules`,
    `DELETE /classify/rules/{kind}/{key}`, `GET /classify/rules` — admin
    scope on every write, read scope on the two `GET`s, mirroring
    `policies.py`'s mixed-scope mounting.
  - CLI: `trellis classify apply-rule`, `revoke-rule`, `effective-rules`
    — same executor, text/JSON output, exit code derived from the
    `--format`-independent refusal mapping (CLAUDE.md format/exit
    parity rule).
  - UI: a new "Tag rules" tab lists open candidates with Apply/Dismiss
    and the effective-rule table with Revoke gated to `source ==
    "overlay"` rows (a `default`/`config` row was never written by the
    overlay store and the `DELETE` route refuses it).
- **Analyze reports over HTTP + a Reports UI tab (#e182).** "Are our
  learning loops performing?" was answerable only from the CLI
  (`trellis analyze <report>`); it now has a read-scoped HTTP surface and a
  UI tab, both calling the exact library functions the CLI calls — never a
  copy of their logic.
  - `GET /api/v1/analyze` lists the allowlisted reports with an operator
    description and default params each.
  - `GET /api/v1/analyze/{report}` runs one: `holdout`, `judged-outcomes`,
    `advisory-effectiveness`, `value`, `dimension-predictiveness`,
    `learning-candidates`, `domains`, `extractor-fallbacks`,
    `pack-telemetry`, `token-usage`, `cost`. Each report has its own
    `extra="forbid"` param DTO; an unknown report 404s listing the allowed
    names, a bad or unknown param 422s. `pack-quality` (needs a scenarios
    file, no bounded default shape), `replay`, `generate-advisories` and
    `apply-noise-tags` (writes) are deliberately excluded.
  - Payloads are finite JSON always — Infinity/NaN are sanitised to `null`
    before the response leaves the process, never written inline. A report
    that scans the whole EventLog is cached per-process for 60s, surfaced
    via `computed_at` / `cached`.
  - `advisory-effectiveness` refuses to score a degraded advisory store
    (same check the CLI makes before its own dry-run), rather than silently
    scoring an incomplete set.
  - The UI's new "Reports" tab picks a report, fills params from its
    defaults, and renders the result as cards with a raw-JSON toggle,
    honest "insufficient data" / degraded states, and `computed_at`.
  - A small readiness pill in the header (fed by the `/readyz` probe the
    dashboard already fetches — no extra request) shows ready / degraded /
    unknown, with failing backend names on hover when the caller is
    authenticated.
  - G9 (`parameter_promotions` truthfulness, plus outcome/version signal)
    was re-measured rather than rebuilt: the metric and its annotated
    promote/reject/degrade/auto-rollback event strip already ship on the
    Metrics view (`src/trellis/retrieve/metrics_timeseries.py`) — no gap
    found, no new work needed there.
- **Schedule registry + job-run records (#e166).** The pieces a host-side
  dispatcher cron needs so job schedules can later be edited from a UI
  (plan p1 §(b)) without the container ever touching crontab — and the
  command boundary redesigned so the shared, read-write-mounted
  `schedule.json` can never choose *what* runs:
  - `trellis.schedule.catalog.JOB_CATALOG`: the **only** source of a job's
    command. A Trellis-native job (`tune`, `worker-enrich`, …) carries its
    argv fixed in source; a host-only job (`capture-nightly`,
    `curate-nightly`, `backup-nightly`, `roadmap-nightly` — they need the
    docker socket / `gh` auth the container doesn't have) names only an
    executable the operator places at `$TRELLIS_HOST_JOBS_DIR/<name>`,
    outside the shared data mount. No absolute personal path in the repo.
  - `schedule.json` (`<data_dir>/stores/schedule.json`) holds only
    operator-tunable state per `ScheduledJob` row: `name` (must be a
    catalog key — an unknown name degrades the row, never runs it),
    `cadence`, `enabled`, a bounded `timeout_seconds` override (1–86400),
    `run_requested_at`. `command`, `description` and `host_only` are gone
    from the persisted row — `extra="forbid"` means a legacy or tampered
    row still carrying `command` degrades instead of executing it. Backed
    by `ScheduleStore`, the third `DegradableJsonStore` subclass alongside
    `PolicyStore` and `AdvisoryStore` (reads degrade, writes refuse).
  - `trellis admin init-schedule` seeds the registry from the catalog's
    defaults — the nightly capture/curate/backup/roadmap sweeps, the tuner
    dry-run, and the manual-only commands from the UI gap inventory —
    without overwriting anything an operator already edited.
  - `trellis admin due-jobs --format json` joins each due row with its
    catalog entry and reports which jobs are due now, combining `enabled`,
    `cadence` (`trellis.core.cron`), the most recent `JOB_RUN_COMPLETED` in
    the EventLog, and `run_requested_at`. For a host-only job it reports
    `command: null` and `host_only: true` — a marker, not a path — so the
    host dispatcher resolves `$TRELLIS_HOST_JOBS_DIR/<name>` itself, after
    checking the name matches `^[a-z0-9-]+$` (no path traversal).
  - `trellis admin record-job-run` records one execution as a
    `JOB_RUN_STARTED` / `JOB_RUN_COMPLETED` event pair, modeled on
    `CAPTURE_SWEEP_COMPLETED`.
  - `docs/ops/job-dispatcher.sh.example`: a reference host-side dispatcher
    script (documentation only, not installed by this repo) showing the
    `due-jobs` → exec argv (or resolve + exec a host-only path) →
    `record-job-run` loop under `flock`.

  The REST route and UI that edit this registry shipped separately, above
  (plan p1 PR 6). **The actual
  boundary:** commands are fixed in source or confined to one host-only
  directory outside the shared mount; editing `schedule.json` — by hand, a
  compromised container, or the PR 6 API above — can change only
  *whether* and *when* a catalog job runs, never *what* runs. (An earlier
  draft of this entry claimed "no arbitrary command execution anywhere" on
  the strength of argv-not-shell alone; that claim did not hold once
  `schedule.json`'s own `command` field was the thing deciding what an
  argv-exec'd — this redesign is the fix.) **Deviation from the original
  PR:** `capture-nightly` and `curate-nightly` are now catalogued
  `host_only=True` (they were `False`) — both need the host's Claude Code
  project directories / `flock`-serialized worker invocation that a
  container does not have, matching `backup-nightly` and
  `roadmap-nightly`.
- **Report-only evaluation of learning candidates.** Owner's
  stated intent is "eventually we want automatic promotion"; this PR
  ships only the evaluation and reporting half of that — a candidate is
  never promoted or demoted by this code. Auto-demotion and a working
  commit mode are deferred to a follow-up PR.
  - `trellis.learning.candidate_auto_promote.LearningCandidateAutoPromotePolicy`:
    `enabled` (default `False`), `mode` (`report_only` default | `commit`),
    `min_helpful_count` (≥1, default 5), `min_distinct_sessions` (≥2,
    default 3 — an n=1 single-session candidate can never qualify),
    `require_zero_unhelpful` (default `True`), `max_promotions_per_run`
    (≥1, default 3). All six are `SETTINGS_REGISTRY` entries
    (`learning.candidate_auto_promote.*`, group `learning_loops`)
    resolved env > settings > default, each with a plain-English UI
    description. **`mode="commit"` raises `ConfigError` at construction**
    — "commit mode is not available until auto-demotion ships" — on
    every resolution path (CLI, settings, env); `report_only` is the
    only mode that can actually run. `--dry-run` forces this run's
    *effective* mode to `report_only` before the policy is constructed,
    so a stored or env-configured `commit` never reaches the refusal —
    the run still truthfully reports what was configured: the CLI
    output, the emitted event, and the Loop Health row all carry a
    separate `configured_mode` (the pre-`--dry-run` value) alongside the
    `mode`/`effective_mode` that actually ran, so "commit is configured"
    and "commit ran" stay distinguishable. The Settings UI does not
    offer `commit` as a selectable value for this setting at all, and the
    settings route reports it under `refused_values`/`refused_reason`
    rather than letting a client learn the refusal only by submitting it.
  - The pre-existing tuner-side `trellis.learning.tuners.auto_promote.AutoPromotePolicy`
    (`enabled`, `min_sample_size`, `min_effect_size`) is now also a
    `SETTINGS_REGISTRY` family (`learning.auto_promote.*`). `resolve_auto_promote_overrides`
    is new in this PR — it is the first thing to resolve env > settings >
    config.yaml > default for this family — and reads three new env vars:
    `TRELLIS_ENABLE_AUTO_PROMOTE`, `TRELLIS_AUTO_PROMOTE_MIN_SAMPLE_SIZE`,
    `TRELLIS_AUTO_PROMOTE_MIN_EFFECT_SIZE`. Registering the family adds a
    UI-tunable surface, not a second resolution path. Both families' effective values now appear in
    `GET /api/v1/settings` (#857), computed by calling each resolver
    directly rather than reimplementing env/settings/default precedence a
    third time.
  - `run_candidate_auto_promotion` evaluates every candidate and reports
    a disposition — never writes a precedent, since the commit-execution
    branch is unreachable while `mode="commit"` is refused at
    construction. Evaluation order: already-promoted (any existing
    `PRECEDENT_PROMOTED` for that candidate's entity id, human or
    automatic, reports `already_promoted` and is excluded from
    `would_promote` and from the `max_promotions_per_run` cap), then
    not-promotable recommendation type, then unhelpful citations (if
    `require_zero_unhelpful`), then the helpful-count and
    distinct-session floors.
  - Distinct-session counting now reads the real `PACK_ASSEMBLED.session_id`
    captured on each citation, never a pack or run id. A citation with
    no captured session id cannot count toward `min_distinct_sessions`
    and is reported separately as `sessionless_citations`.
  - Every invocation of this command emits exactly one
    `LEARNING_AUTO_PROMOTE_EVALUATED` event, whatever it did. A completed
    run carries a per-candidate disposition, the
    would_promote/already_promoted/promoted/ineligible counts, the
    policy snapshot, and an `outcome` of `"ok"` (or `"degraded"` if a
    candidate was skipped for having no usable id). A run that exits
    *before* reaching evaluation — a missing/malformed `--candidates`
    file or a top-level shape error (exit 2), a non-finite env override
    (exit 1), or a refused `mode=commit` without `--dry-run` (exit 5,
    `ConfigError`) — still emits one event, with `outcome: "refused"`
    (the `ConfigError` case) or `outcome: "failed"` (everything else)
    and an `error: {type, message}`, never zero events: a silent exit
    would otherwise be indistinguishable from "this job never ran" in
    `loop_health.py`, whose `last_status` now derives from this
    `outcome` field (falling back to the old skipped-based rule for an
    event recorded before the field existed) instead of always reading
    "ok" off the mere presence of an event. `report_to_dict` adds
    `already_promoted_count` alongside `would_promote_count`.
    `compute_agreement_metric` compares this policy's `would_promote`
    dispositions against later human Review-queue decisions
    (agree/disagree/undecided). Two data gaps reported honestly, not
    assumed away: there is no per-intent-family holdout marker anywhere
    in the pipeline — `_holdout_arm_status` always reports `"unknown"`
    and nothing gates on it — and no event records a human *rejecting*
    a candidate for this surface (only `action="promote"` exists), so
    `disagree` is structurally always `0` and `rate` can only be `None`
    or `1.0` today; `AgreementMetric.note` says so in the payload rather
    than leaving a reader to infer it from an un-explained constant.
    The `loop_health` panel gains an eighth row,
    `learning_candidate_auto_promote` (`actuates=False`: nothing it does
    writes without a human in the loop today), whose `last_status` also
    reads `"stale"` once the job's known daily cadence
    (`auto-promote-candidates` in the job catalog) has had a tick with
    no new run since.
  - `trellis curate auto-promote-candidates` (job catalog:
    `auto-promote-candidates`, nightly). A missing `--candidates` file,
    one that isn't valid JSON, or one whose top level isn't a JSON
    object (e.g. a bare list) all fail with a clean `BadParameter`
    message (exit 2) instead of a raw traceback.
  - The Precedents tab's empty state names the real promotion path
    (`trellis curate promote-learning`) and, conditionally on whether
    `auto-promote-candidates` is scheduled, that the job reports but
    never commits — true both before and after the job is scheduled.
  - **Removed `Operation.PRECEDENT_UPDATE` and `EventType.PRECEDENT_UPDATED`.**
    The verb had a registry schema but no handler since the initial
    commit, so every request for it was rejected at dispatch, and
    `PRECEDENT_UPDATED` was never emitted; both are removed.
  - The Settings UI never offers `commit` as a selectable value for
    `learning.candidate_auto_promote.mode`: `GET /api/v1/settings` adds
    `refused_values`/`refused_reason` to this setting's row (so a client
    learns the refusal from the schema, not by submitting it and reading
    a validation refusal — `400` over REST, exit `2` from the CLI), and
    `renderValueInput` disables the refused option in the dropdown
    instead of letting it be picked and then rejected. The save path's
    "must be one of" validation error also no longer lists `commit`
    among the values it suggests trying instead.
  - `AutoPromotePolicy.__post_init__`'s effect-size floor check rejects
    a non-finite `min_effect_size` (`NaN`/`inf`) regardless of whether it
    arrived via env, the settings store, or `config.yaml` (a YAML
    `.nan`/`.inf` literal parses straight to a non-finite `float`) — a
    non-finite value compares `False` against every bound the "looser
    than the manual floor" check uses, so without the dedicated
    `isfinite` check it would construct successfully and let every
    proposal clear the gate.
- **Loop health panel (e167): `GET /api/v1/loops`.** Answers "is each
  curation / learning loop actually doing anything?" for all seven loops
  (noise demotion, advisory generation, advisory fitness,
  learning-candidate scoring, precedent promotion, tuner, feedback
  intake) from the EventLog alone — no new probe. `trellis worker curate`
  and `trellis worker tune` now emit `CURATE_CYCLE_COMPLETED` /
  `TUNE_CYCLE_COMPLETED` at the end of every **live** run (never on
  `--dry-run`, which still writes nothing), carrying the same counters
  `--format json` already reports; the emit is wrapped whole, so a broken
  EventLog write cannot fail the cycle it is reporting on. Each row
  carries `actuates: bool` and a one-line `what_it_changes`, and — the
  one load-bearing distinction — a loop with no event yet reports
  `last_run_at`/`last_status`/`counters` all `null` ("never run"), never
  a bare `0` indistinguishable from "ran and found nothing to do". New
  module `trellis.ops.loop_health`; route is admin-scoped, alongside the
  other Review-queue surfaces in `trellis_api.routes.admin`. A new Loops
  tab in the operator UI (`src/trellis_api/static/index.html`) renders
  the report: timestamps labelled UTC with relative age, a loop whose
  last run is over 36h old is flagged `stale` independently of its own
  `last_status`, a never-run loop reads "Not measured" rather than a
  bare zero, and a fetch failure renders a visible error instead of a
  silent empty state.
- **Pack feedback from the Packs detail view.** `POST /packs/{pack_id}/feedback`
  was the only learning-loop input the dashboard could add and the UI never
  called it — the "Feedback" count on a pack's detail page only ever grew by
  an agent calling the route directly. The injected-items table now carries a
  Helpful/Unhelpful checkbox per row (checking one clears the other), plus an
  optional comment and two overall-verdict buttons ("Helpful overall" /
  "Not helpful") that set `success` and leave `rating` for the server to
  derive, matching the existing REST/MCP contract. A successful submit shows
  whether the event reached the EventLog yet (`event_log_in_sync`) and
  reloads the pack so the new row and count reflect it; a failed submit shows
  the error and re-enables the buttons instead of resetting the form. UI
  only — the route and `PackFeedbackRequest`/`PackFeedbackResponse` shapes
  are unchanged.
- **Advisories and Policies tabs in the web UI (#850).** Both surfaces
  existed only as CLI/REST before this: `GET /advisories` (+
  `POST /advisories/generate`, an admin action gated behind an inline
  two-step confirm, never `window.confirm`) and `/policies*` (list is
  read-scope, create/delete escalate to admin — a 403 now renders as "needs
  an admin-scoped key" rather than a blank panel). A degraded
  `AdvisoryStore`/`PolicyStore` (`DegradableJsonStore`) renders a dedicated
  banner from `store_degradation` so a damaged file never reads the same as
  an empty one, and `GET /advisories`' `stores_dir not configured` sentinel
  (a 200 with `{"status": "error"}`, not an HTTP failure) is checked
  explicitly rather than falling through to a silently empty table. Every
  interpolated value goes through `escHtml`; dates are rendered through a new
  UTC-labelled `fmtDateUtc` rather than the existing unlabelled `fmtDate`. The
  policy create form submits exactly one rule per policy, matching
  `trellis policy add`'s own shape; each field carries a one-line
  description, including the deny-wins resolution order.
- **Settings store and env > settings > default precedence for write-behaviour
  knobs.** `SettingsStore` (`<data_dir>/stores/settings.json`, built on the
  shared `DegradableJsonStore`) and a 13-entry catalog
  (`src/trellis/core/settings_registry.py`'s `SETTINGS_REGISTRY`: the 12
  `WriteBehaviourConfig` fields plus `graph_seeding`) let an operator override
  a write-behaviour knob without an env var — once a write surface exists; this
  change ships the store and the read path only, no CLI/REST write route and no
  `MutationExecutor` op yet (deferred to a follow-up). Every knob now resolves
  `env > settings > default`: `WriteBehaviourConfig.from_env_and_settings()`
  overlays a settings value only where the real environment is blank, and
  `resolve_overridden_by()` reports which of the three won, per field, as a new
  `overridden_by` column on `trellis admin write-config --format json`'s
  `knobs[]` and on `GET /api/version`'s `write_behaviour_settings[]`.
  `describe()` stays backward compatible: a caller that omits
  `overridden_by=` keeps the old `"env"`/`"default"` two-valued read. A damaged
  `settings.json` degrades per row (never raises) and falls back through the
  same precedence chain, logging `settings_load_degraded` at `error` so the
  reversion is visible; every write is refused while degraded or stale, same
  posture as `PolicyStore`/`AdvisoryStore`. Only `pack_holdout_rate`
  (`SettingSpec.settings_live`) has a settings-aware enforcement site today
  (`builder_factory.py`); the other twelve registry entries report truthfully
  but have no runtime effect from a settings override yet. See
  [`docs/agent-guide/operations.md` § Settings
  Store](docs/agent-guide/operations.md#settings-store).
- **Governed settings write path (#857), the write surface the entry above
  deferred.** `Operation.SETTINGS_UPDATE` (`SettingsUpdateHandler`) backs
  `trellis admin settings set|unset` and admin-scoped
  `PUT`/`POST /api/v1/settings/{name}` — unknown name, wrong type and
  out-of-range are refused, never clamped, through the real `MutationExecutor`
  Stage 2 policy gate on both surfaces.
  - The handler is registered only on a new, narrow
    `create_settings_handlers` / `build_settings_executor`, built by the admin
    route and the CLI alone — `create_curate_handlers` (and so the generic
    `POST /commands/batch` route and MCP's `execute_mutation`, both built on
    `build_curate_executor`) does not register it at all, so a
    `settings.update` submitted there answers `FAILED`, with a message
    naming where it *is* reachable, rather than being reachable itself. The
    handler also refuses any `Command` whose `target_type` isn't `"setting"`
    or whose `target_id` doesn't match the setting name, as defence in
    depth. An `entity_type=setting` deny policy refuses the write on every
    path that can reach it.
  - `changed_by` on the audit event comes from the authenticated principal,
    never the client-supplied `requested_by` (kept only as a separate
    `requested_by_claim`); `stored_value` is the normalized, parsed value,
    never the raw request body — surrounding whitespace included, so a
    string setting written as `" x "` stores `"x"`, matching the effective
    value `WriteBehaviourConfig.from_env_and_settings` resolves. A write
    behind a currently-set env var still stores the override and says so,
    identically on the CLI and REST and on a plain set and a reset alike (a
    reset leaves nothing stored, and the note says exactly that rather than
    claiming a stored value "takes effect" once the variable is unset). The
    response and event both carry `settings_live`/`restart_required` from
    the registry, with an explicit note that a `restart_required` change
    applies after a restart; `GET /settings` carries a `read_by:
    "trellis-api"` label so a multi-container deployment can tell a
    per-process read from a fleet-wide one. A degraded or stale
    `SettingsStore` answers REST `409` / CLI exit `5` (`EXIT_STORE`); the
    409 body carries `recovery` and the real `store_degradation` as their
    own fields (mirroring `routes/policies.py`), so the recovery command
    survives `sanitize_error_message`'s 512-character cap on `message`
    instead of being truncated away on a long `stores_dir` path.
  - `validate_value` refuses every value `WriteBehaviourConfig.from_env`
    would otherwise silently replace with the shipped default instead of
    applying — `reconcile_timeout_s <= 0` (including `-0.0`) and a
    blank/whitespace `reconcile_model` are rejected, not stored as a no-op
    override. Both sides of each affected knob share one parser
    (`parse_finite_float`), so an `int` too large for `float()` (e.g.
    `10**400`) raises `ValueError` — a governed `invalid_value` rejection —
    on both the env read and the settings write, never an uncaught
    `OverflowError` that would otherwise surface as the executor's generic
    `FAILED`.

  Each claim above is pinned by a regression test, not asserted on faith:
  `tests/unit/api/test_settings_routes.py`,
  `tests/unit/api/test_settings_update_not_reachable_via_batch.py`,
  `tests/unit/cli/test_admin_settings.py`,
  `tests/unit/core/test_settings_value_validation.py`,
  `tests/unit/mcp/test_execute_mutation.py` and
  `tests/unit/mutate/test_settings_update_handler.py` — rerun those (or
  `make test`) to reverify rather than trusting this entry.
- **Promotion-ready-candidate digest and readable fallback names (#845).**
  Prod had scored 796 learning candidates with 0 ever promoted, and 13 of the
  top 15 `promote_guidance` candidates carried an ugly bare-item-id
  `precedent_name` because `title` was missing at scoring time. Two fixes,
  both surfacing-only — nothing here promotes anything:
  - A title-less candidate now gets a readable fallback name — the first
    non-empty line of its document (frontmatter and a leading markdown
    heading marker stripped, truncated like the existing `precedent_name`
    convention) — resolved once a `DocumentStore` is reachable, at the point
    `write_learning_review_artifacts` writes the artifact. A candidate that
    already has a `title`, or whose item can't be resolved, is unchanged; the
    `promotion_name` override still wins over whichever `precedent_name`
    results.
  - `intent_learning_candidates.json` and `trellis worker curate --format
    json` now carry a `promotion_ready` / `learning_promotion_ready` digest:
    `count` of `promote_guidance` candidates with `helpful_count >=
    LEARNING_PROMOTION_READY_MIN_HELPFUL_COUNT` (`1`) and
    `unhelpful_count == 0`, plus `top` (up to 5, ranked by `helpful_count`
    desc, then `success_rate` desc, then `times_served` desc). Text output
    prints `"N candidate(s) promotion-ready — review with trellis curate
    promote-learning or the Review tab"` when `N > 0`, singular at `N == 1`.
- **Write provenance on emitted events.** Every event emitted through
  `EventLog.emit` now carries `metadata["write_provenance"]`: the build that
  wrote it (version, git sha, dirty flag, and which mechanism resolved it) plus
  the write-behaviour environment the process was launched with (`env_flags`)
  and a short `env_flags_digest` for cheap bucketing. Answers "was this row
  written before or after the fix?", which was previously unanswerable —
  nothing a write left behind recorded which build produced it, and the same
  database is written concurrently by an editable install off a working tree
  and by container images of varying age. The stamp rides the already-free-form
  `Event.metadata`, so it is additive: payload models keep their
  `extra="forbid"` contract, rows written before it existed still parse, and no
  emitter is required to supply one. Resolved once per process (~390 bytes per
  event). `env_flags` is named for what it is — one flag (`memory_extraction`)
  is additionally gated on a caller's `--extract`, so `true` there means the
  environment permitted the behaviour, not that a given write performed it. New
  module `trellis.core.write_provenance`; version resolution in
  `trellis.core.version`.
- **`make docker-build`** — builds the API image with the working tree's
  git-derived version passed in as the `TRELLIS_BUILD_VERSION` build arg. The
  Docker build context excludes `.git`, so `hatch-vcs` has nothing to read and
  every image otherwise bakes the same `fallback-version` — making one image
  indistinguishable from another, which is exactly the drift the stamp exists
  to detect. An image built without it reports
  `version_source: "fallback-version"` and `commit: null` rather than asserting
  a version it cannot vouch for. `docker compose` forwards
  `$TRELLIS_BUILD_VERSION` if it is exported.
- **`trellis.core.write_config`** — one home for the write-behaviour knobs
  (`TRELLIS_ENABLE_CLASSIFY_ON_INGEST`, `..._EMBED_ON_INGEST`,
  `..._MEMORY_EXTRACTION`, `..._RECONCILE_ON_WRITE`, `..._TRACE_EXTRACTION`,
  `TRELLIS_TRACE_EXTRACTION_MIN_CONFIDENCE`, `TRELLIS_RECONCILE_MODEL`,
  `TRELLIS_RECONCILE_TIMEOUT_S`). They were uncorrelated env vars read at five
  different call sites, so which semantics a write received depended on which
  wrapper on which host performed it. `WriteBehaviourConfig.from_env()` reads
  them as one structured value and `describe()` reports the effective
  configuration. Every variable name, default, and parsing quirk is unchanged
  and the existing per-module readers still work. One visible difference: a
  malformed `TRELLIS_TRACE_EXTRACTION_MIN_CONFIDENCE` now warns under the
  `trellis.core.write_config` logger rather than
  `trellis.extract.trace_ingest_hook`, and once per distinct value per process
  rather than once per read — every flag reader builds the whole config now, so
  an uncached warning would fire per ingested document.
- **`trellis admin write-config`** (`--format text|json`) — reports the build
  and the effective write-behaviour environment of the invoking process, and
  both MCP transports plus the API log the same stamp once at startup.
  `GET /api/version` gained it as an optional `write_provenance` field (API
  minor 1 → additive) so a *running container* can be asked directly. That
  field is ops detail — build sha plus enabled ingest behaviours — so it is
  gated exactly like the `/readyz` backend breakdown: authenticated callers
  always see it, anonymous callers see it unless `TRELLIS_AUTH_MODE=required`
  (and `TRELLIS_OPS_DETAIL=public` opts back in). The compatibility fields stay
  public and unchanged.

- **`trellis classify backfill`** — the missing front door for the tagging
  backfill. `trellis.classify.refresh.reclassify_stale` shipped tested but had
  no caller outside comments, so re-tagging documents ingested before
  `TRELLIS_ENABLE_CLASSIFY_ON_INGEST` was enabled (or whose tags have since
  drifted) required an ad-hoc script. Exposes `--max-age-days`, `--limit`
  (`0` = whole store), `--page-size`, `--dry-run`, and the deliberately
  dangerous `--include-domain` (off by default — `domain` is the only facet
  that hard-excludes a document from a domain-scoped query). `reclassify_stale`
  gained offset paging so one invocation covers a store larger than one page,
  per-document fail-soft (one bad row is counted in `errors` and skipped, not
  fatal to the run), and both refresh entry points gained `dry_run`.
  Documented in [`operations.md`](docs/agent-guide/operations.md).
- **`trellis-session-capture` console script** and **`trellis worker
  capture-sessions`** — the capture sweep advertised the console-script name in
  its own `--help` but never shipped it, and was the only worker with no
  `trellis worker` front door. Both delegate to the same `run_sweep`.
- **Claude Code session auto-capture** (`trellis_workers.session_capture`) —
  client-side nightly sweep that reads local Claude Code transcript JSONL,
  distils durable operator memories with a local model, and writes them
  through the existing `sync_records` seam (no transcript parser in core, per
  ADR #257). F8-safe parser (skips malformed lines; tolerates sidechains,
  tool-result content arrays, compaction summaries, and unknown record types),
  a per-file `(mtime, size)` watermark for incremental sweeps (pre-read stat
  snapshot, so a tail appended mid-sweep re-processes instead of being
  skipped), a deterministic secret-scan gate (key=value / bearer /
  secrets-manager-URI / PEM / connection-string DSN / AWS-access-key-id /
  high-entropy classes) that drops any candidate before write, a
  capture-instruction injection guard ("remember this…" shapes and
  worthiness-rubric stuffing rejected and counted), the lifecycle-plan §2
  worthiness gate (non-derivable / durable / actionable / attributed) with
  failure-bias triggers, fail-closed distillation (model down → capture
  nothing), flag-gated near-duplicate reconcile reusing #263, and a leak-safe
  `MEMORY_OP_JUDGED` (`distillation`) training-pair per written memory.
  Runbook: [`docs/agent-guide/session-auto-capture.md`](docs/agent-guide/session-auto-capture.md).
  ([#255](https://github.com/ronsse/trellis-ai/issues/255))
- **`matplotlib>=3.8`** — dev-only dependency added for the
  ``program_convergence`` master scenario's PNG chart renderer at
  ``eval/reports/program_convergence_chart.py`` (9-axis 3x3 subplot
  grid). Headless `Agg` backend; selected before any pyplot import so
  CI / containers without an X server render correctly. Imported only
  from the eval package; core library and CLI runtime have no
  matplotlib dependency.
- **The stdio MCP server stamps its session's project on every pack and
  every trace it ingests, through `save_experience` or
  `execute_mutation`'s `trace.ingest`.** `PACK_ASSEMBLED` payloads gain a
  `project` key (always present, `null` when unknown), and the trace's
  `metadata["project"]` is set before ingest. The value is
  `TRELLIS_PROJECT` when set, else the git repository containing the
  server's working directory, read from `.git` without a subprocess; a
  linked worktree reports its main repository. Over HTTP only the
  override counts. REST/CLI packs carry `null`, and REST/CLI traces are
  not stamped. An agent's disagreeing value is kept as
  `project_unverified`. New module `trellis.core.project`.
- **The session-capture sweep records which context packs each Claude Code
  session was served.** Nothing joined a pack to the session that used it:
  a pack's `session_id` is a label the agent chooses. Each parsed transcript
  with a turn or a tool call now gets one `capture.session_packs` event
  keyed on its session id, naming the pack ids its Trellis retrieval
  results printed (`get_context`, `search`, `get_objective_context`,
  `get_task_context`, `get_sectioned_context`, `get_items`), with
  `retrieval_results`, `retrieval_errors`, `pack_ids_unparsed` and, for a
  sub-agent transcript, `parent_session_id`. An empty list with
  `retrieval_results` 0 means the session never retrieved; no event means
  it has not been parsed. A re-parse writes only when the join changes.
  `CaptureReport` gains `pack_joins_recorded`, `pack_joins_unchanged` and
  `pack_ids_unparsed`. Only the id is read out of a result, and only once
  it matches the pack-id alphabet.
- **`GraphStore.update_node_if_current` writes a new node version only over
  the version its caller read.** The caller passes the `valid_from` that
  `get_node` returned. While that version is current the call replaces it
  and returns `True`; once another write has replaced it, or `delete_node`
  has purged the node, it writes nothing and returns `False`. It never
  creates a node, so unlike `upsert_node` it cannot bring back an id that a
  purge removed between a caller's read and its write. Of concurrent calls
  holding one token exactly one writes, on SQLite, Postgres, Neo4j and
  ArcadeDB; a concurrent `upsert_node` is not checked against the token, and
  on Neo4j the two can leave two current versions. A token that is not a
  timestamp string raises `TypeError` or `ValueError` before anything is
  read, on every backend. **Out-of-tree `GraphStore`
  backends must implement it**: the method is abstract, so a subclass
  without it no longer instantiates.
- **The `capture.session_packs` join now carries each session's outcome.**
  The payload gains `outcome`, read from the transcript and from no pack,
  so it can measure a pack the agent's own grade cannot: `tool_calls`,
  `tool_errors`, `assistant_turns` (one per API message),
  `assistant_turns_with_usage`, `user_turns` (a person's text, not the
  harness's notices), the four token totals (`null`, not 0, where no
  message recorded them), `wall_clock_seconds`, `commits`, `prs_created`,
  `prs_merged` (successful `git commit` / `gh pr create` / `gh pr merge`
  Bash calls), `pr_urls` (distinct PR URLs those calls printed),
  `ended_on_error` and `ended_interrupted`. Counts, one duration and two
  flags only. A record a resumed session writes into its file again counts
  once; one copied into the new session's file counts in both. A sub-agent
  transcript has its own outcome and a parent's holds none of it. The
  outcome is part of the "write only when the join changes" comparison.
  New module `trellis_workers.session_capture.outcome`.
- **A randomised pack holdout, off by default.** `TRELLIS_PACK_HOLDOUT_RATE`
  (a write-behaviour knob, default `0`) withholds a whole built pack, items
  and advisories, when a SHA-256 draw on its `pack_id` falls below the rate.
  The caller gets an ordinary empty pack with its `pack_id` and nothing that
  names a holdout. Every `PACK_ASSEMBLED` row now carries `holdout` and
  `holdout_rate`, flag off included; a withheld row keeps the would-be pack
  under `holdout_items` (sectioned: `holdout_sections`) and
  `holdout_advisory_ids`, with `injected_items` empty. The aggregate readers
  drop withheld packs and the feedback naming them. While the rate is above
  `0`, an empty flat MCP pack renders with its `pack_id` header. At `0`
  nothing an agent sees changes. New module `trellis.core.pack_holdout`.
- **`trellis analyze holdout` reads the pack holdout experiment.** A
  read-only command over `PACK_ASSEMBLED` and the capture joins and sweeps;
  it writes nothing. One unit per finished sub-agent task whose first pack
  is non-empty, a withheld row's would-be items included, and its arm is
  that first pack's `holdout` (ITT). Rows from builds without `holdout` are
  counted and left out, and several rates in the window are refused until
  `--rate` names one. Usage-limit cut-offs are excluded unless `--itt`; the
  pre-treatment exclusion and the covariate-residualised permutation are
  reported as not applied, because capture records neither where the first
  retrieval fell nor a brief length, and the non-ephemeral rule as applied
  upstream by capture. The statistic is the
  stratum-weighted difference, served minus withheld (weights `n1*n0/n`,
  strata parent session x ISO week), of `log1p(assistant_turns)` or another
  `--outcome`, with a within-stratum permutation p-value, a stratified
  bootstrap CI and achieved against planned power (`--planned-mde`,
  `--planned-n`). A descriptive block, the pre-registration's re-measure, is
  reported whatever the flag state, and without a withheld arm the
  inference reads "no withheld arm". Counts and statistics only. New module
  `trellis.analyze.holdout`.
- **`trellis analyze holdout` reports the guardrails by arm, and divides
  task rates by the span their rows can occupy.** A `guardrails` block gives
  each pre-registered guardrail per arm with its n and no p-value or
  verdict: PRs created and any commit (each left out when it is the
  primary), log1p commits, tool errors and the re-call rate after the first
  retrieval over the primary's analysed tasks, and the cut-off rate over
  every eligible task, cut-offs included, read as the exclusion reads it.
  Any other field the capture join lacks reads "not measurable", and with
  no withheld arm the block shows the served arm only. The task figures per
  30 days and the task MDE horizons divide by the task window
  (`task_window_since`, `task_window_days`), from the window's first row at
  the analysed rate unless that rate was already running as the window
  opened, so a window that opens before the holdout build was deployed does
  not read the rate low and the MDE high. The main-session figures keep the
  whole window and say so. Existing JSON keys and the inferential
  statistics are unchanged.
- **`TrellisClient`/`AsyncTrellisClient` take `api_key=`.** Against a
  server running `TRELLIS_AUTH_MODE=required`, SDK calls failed with a 401
  `TrellisClientError` unless the caller injected
  `http=httpx.Client(headers=...)`. Both clients now take a keyword-only
  `api_key=`, sent as `Authorization: Bearer` on every request including
  the version handshake (the server also accepts `X-API-Key`, on the same
  scopes; `httpx` masks only `Authorization` in a header repr). Nothing is
  read from the environment. An empty `api_key=`, or one beside an
  injected `http=`, raises `ValueError`.
  (follow-up from the [#804](https://github.com/ronsse/trellis-ai/pull/804) gate)

### Fixed

- **A falsy non-boolean `evidence.reingest_redacted` is refused on the command
  door like a truthy one (part of #1049).** `POST /api/v1/commands/batch` and MCP
  `execute_mutation` build the `evidence.ingest` command without the flag
  unless it was truthy, so `null`, `0` and `""` read as an absent flag and the
  write went ahead as an unflagged one, while `"yes"` was refused and both REST
  routes answered every non-boolean with a 422. The builder now carries any
  value that is not `False`, so the handler refuses it (`evidence_ingest_shape`,
  nothing written). Absent and `false` are the unflagged write and keep the
  derived idempotency key they had; a refused value is part of the digest, so
  it cannot be answered as a replay of the unflagged write it resembles. Also
  adds the missing direct test that `put_document` guards a tombstoned
  `#chunk-` id (corpus sync's own skip would mask a seam that stopped guarding
  them). The replayed-write case left open here is closed by the next entry.

- **A replayed write over a redaction tombstone is refused, not answered as a
  duplicate (closes #1049).** The idempotency stage answers a key it has seen,
  in the executor's cache or in the event log, before the handler's tombstone
  guard runs. An unflagged re-put whose derived key matched an earlier
  successful write to an id that was later redacted was therefore told its write
  was in place (200 on `POST /api/v1/evidence` and `POST /api/v1/documents`,
  `duplicate` on `POST /api/v1/commands/batch` and MCP `execute_mutation`),
  though nothing was written and the row was a tombstone. A handler can now
  implement an optional `replay_refusal(command)`, which the executor asks only
  on a hit, in both arms and never on a miss, as Stage 2 asks for
  `policy_scope_commands`. `evidence.ingest` implements it by running the
  tombstone guard's own predicate read-only, so the replay is refused as the
  first write is: the same `redaction_tombstone_overwrite` reason and message
  and the same `mutation.rejected` event (a 400 on the two REST routes,
  `rejected` on the command door). A hook that raises, or answers with anything
  but nothing or a validation error, fails the command closed
  (`idempotency_check_failed`), never as a duplicate; the executor looks the
  hook up on the handler's type, so a handler double that answers any attribute
  has none. Only a tombstone is asked: a replay over a live row, or over an id
  with no row, is the duplicate it was, as is every other handler's replay.
  A flagged replay (`reingest_redacted=true`) also stays a duplicate: the
  flagged key digests the flag, so it replays a write that already put content
  back and a replay writes nothing; if the id was redacted again since, the
  tombstone stays, and putting content back again takes a fresh
  `idempotency_key`.

- **Small sensitivity-floor follow-ups (#1029, part of).** A re-promotion of a
  precedent (`precedent.promote` over an existing row) no longer drops the row's
  stored `data_classification` label: the row's metadata is rebuilt from the
  node, which holds no label, so a labelled precedent read as `internal` again;
  the stored label is now carried over verbatim, onto the vector row too when
  embedding is on. `DocumentStore.list_documents` orders by `created_at DESC`
  then `doc_id DESC` on both backends (it had no tiebreaker), so an
  OFFSET-paged scan, such as `GET /documents` below `restricted`, no longer
  repeats or skips rows that share a timestamp. The Memories tab disables Next
  when the next page would sit past the offset ceiling that a key below
  `restricted` is refused (400), instead of offering a click that fails. The
  REST roster rule now follows a local bound to the registry or a plane of it
  (`k = registry.knowledge; helper(k)`), also `registry.operational`; no route
  was newly flagged. The `GET /documents` docstring no longer says the scan's
  memory grows only with `limit`: with `include_chunks=true` the parent-verdict
  cache holds one entry per distinct chunk parent scanned.

- **A write over a redaction tombstone must be explicit (#1034).** A redacted
  document keeps its id as a blank archived row, and nothing stopped a later
  write from filling it again: `trellis corpus sync` did it on every run over an
  unchanged vault, because the blanked row never matched its file's hash.
  `put_document` now refuses an unflagged write to a tombstone
  (`redaction_tombstone_overwrite`) unless the row it writes is still a
  tombstone (a second redaction, or a metadata write that keeps the blank
  content and the lifecycle stamp); a blank write that drops or replaces the
  stamp would unmark the row, so it is refused like a content write. Setting
  the keyword-only `reingest_redacted` is the way past it, and a flagged write
  stamps the row `reingested_after_redaction`. The guard reads the row, then
  writes: it is not atomic, so a redaction that lands between the two can still
  be overwritten, and a `get` that fails now fails the write closed
  (deliberate; before, the write went ahead unchecked). A caller-supplied stamp
  is refused (`reingest_stamp_reserved`). Promotion's re-ingest exemption
  (`refused_redacted`) now needs that stamp, so a row put back by a raw write
  is no longer read as the owner's re-ingest. The flag is `trellis ingest
  evidence --reingest-redacted` and `evidence.reingest_redacted` on
  `evidence.ingest`; MCP `save_memory`, `POST /api/v1/documents` and the dbt
  docs load carry none and are refused. Corpus sync skips a tombstoned row or chunk and reports a
  `redaction_tombstone` warning instead of writing, and a file that shrinks no
  longer deletes a redacted chunk as an orphan (the file growing back would have
  recreated it with the redacted text). The refusals degrade cleanly on the
  paths that stamp a row: MCP supersession answers `target_protected` for a
  tombstone, a precedent lifecycle stamp skips one, and a precedent whose
  document row is already a tombstone is not rewritten by a source redaction.
  The embed-traces worker counts a refused trace summary under
  `skipped_redacted` and advances past it, so one redacted summary no longer
  holds the watermark behind every newer trace. A command that does not set
  the flag keeps its bytes and idempotency key.

- **A redaction scrub of a precedent drops the name alias of its source-text
  name (#1030).** `entity.create` binds a `name` alias whose `raw_id` and
  `raw_name` are the name, and the scrub restored aliases verbatim, so
  `get_aliases` and `resolve_alias("name", ...)` kept answering with the first
  line of the redacted document after the node itself had been renamed. The
  scrub now drops a `name` alias bound for any version's source-derived name
  (the same `name_may_hold_source_text` test it applies to the name; a rename
  leaves the earlier alias in place, so every version counts). Aliases bound
  for a title or a reviewer's name, and aliases from other systems, are
  restored as before. The neutral name is not bound in its place, and a
  precedent scrubbed before this change keeps whatever alias it already has:
  once renamed it no longer matches, so a re-run finds nothing to key on.

- **`promote-learning`'s redaction check: five follow-ups (#1032).**
  (1) A redacted id that was **written again** (`put_document` does not check
  for a tombstone) no longer refuses a name derived from the new content, or a
  reviewer's title: while the source's own row is live, was redacted by a
  `REDACTION_APPLIED` event and no named parent is still blank, only the
  earlier-name test refuses, over the names the precedent carried at or before
  the latest such redaction. A re-run of the new promotion is
  `already_promoted`. A source that is still a tombstone, or an event with no
  row, refuses on both tests as before. (2) The earlier-name test now also
  refuses a name that *contains* an earlier source-derived name's distinctive
  part (the text after `Learning: <family> :: `, normalised with
  `normalize_entity_name`), so a stale name touched up with a suffix, a prefix
  or a change of case no longer gets through; a distinctive part under 8
  normalised characters counts only on exact equality. A trailing ellipsis
  (`…` or `...`) is dropped first, so a name cut at the 96-character cap whose
  sentence the reviewer then finished is still contained. (3) A redaction
  tombstone blanks the document row's title as well as its text
  (`_tombstone_document`), so a name copied from the item's title
  (`name_source` `item_title`) is the redacted document's text too: the
  precedent scrub now renames it (and drops its `name` alias, which supersedes
  the #1030 sentence that restored title aliases) and the promotion check
  treats it as source-derived. A reviewer's name and the bare id are kept as
  before. A precedent scrubbed before this change keeps its title name. A
  regenerated candidate yields the same title, so for a title-named candidate
  the remedy is a `promotion_name` of your own. (4) The refusal reads "its
  source was redacted", which is true whether or not a precedent already
  existed; it still names the id and never the name. (5) The precedent
  listing (`get_lessons`, `GET /precedents`, `trellis retrieve precedents`)
  serves one row per `PRECEDENT_PROMOTED` event but judged every row by the
  *current* node, so a source redacted, written again and promoted again, which
  (1) now allows, left the node `included` over the new content and served the
  older event's raw title and excerpt again. A node now vouches only for the
  event whose text it holds: an `included` node keeps an event's title only when
  `node.name` is that title and its description only when it is the node's own,
  and an older event falls back to what it says about itself, a neutral name for
  a `source_text` or `item_title` title, or for an unmarked one that is not the
  bare-id name, and the excerpt stripped from its description. So a precedent
  promoted more than once now lists its older rows under a neutral name, with or
  without a redaction; the newest row is unchanged. The same holds for an `item_title` precedent whose node was
  replaced by a reviewer's title before the redaction, and an `item_title`
  precedent with no node now lists a neutral name, as a `source_text` one
  already did. A node scrubbed before names were marked still lists a neutral
  name for every event.

- **`promote-learning` no longer restores a source-text name over its source's
  redaction (#1025).** Redacting a precedent's *source document* scrubs the
  precedent (neutral name, `source_excerpt_status` `source_redacted`) and leaves
  it in place, and the `REDACTION_APPLIED` event names the source's id, so the
  #1019 refusal, keyed on the precedent id, did not fire. A re-run with the
  candidate captured before the redaction, as the on-disk candidates file holds
  it, wrote a new node version whose name was rebuilt from the source text (up
  to 96 characters). A row is now refused as `refused_redacted` when its source
  was redacted and its name may hold that source's text. The source counts as
  redacted by the redaction's own trace, a tombstone row or a
  `REDACTION_APPLIED` event on the payload's `source_item_id` or on that id's
  chunk parent (one `limit=1` lookup by type and id each), or by the existing
  node's scrub markers. The markers alone were not enough: promoting a
  regenerated candidate overwrites them, and a candidate first promoted after
  the redaction has no node to carry them. The name counts when the payload
  says it came from the source (the test the scrub itself uses, so an unmarked
  pre-marker candidate is refused too) or when it equals a source-derived name
  the precedent carried earlier, read from its node versions and its
  `PRECEDENT_PROMOTED` events. The second case is a decisions file kept from
  before the redaction: its `promotion_name` is pre-filled with the derived
  name, so it reads as a reviewer's title. To promote again, regenerate the
  candidate **and** its decisions file, or clear the decision's
  `promotion_name`; a new title written by a reviewer still writes. One case no
  signal can catch: a decisions file pre-filled before the redaction, paired with
  a regenerated candidate for an id that was never promoted, because nothing then
  records the old name. The dry run and the submission share the check, and it
  runs ahead of the lifecycle refusals. The `--dry-run` JSON no longer echoes
  `entity_payload.name` on a row that would be refused. The message names the id
  and never the name.

- **`promote-learning` no longer writes a redacted precedent back (#1019).**
  `redaction.apply` purges a promoted precedent's node, so a re-run of
  `trellis curate promote-learning`, `review-ready --approve`,
  `POST /learning/promotions` or the auto-promote job found no node, read the
  candidate as new, and wrote the precedent, its document row and its edges
  again: the redacted text was served through keyword and semantic retrieval
  once more. A row is now refused as `refused_redacted`, ahead of every graph
  read, when the id's document row is a redaction tombstone or a
  `REDACTION_APPLIED` event names the id (one `limit=1` lookup by type and id).
  It is a refusal like `refused_demoted`: the run's verdict is `refused`, the
  CLI exits `2` in both formats, the dry run and the submission share the check
  and agree, and nothing is written (no node version, no row text, no
  `PRECEDENT_PROMOTED` event). The tombstone alone refuses with no event log, as
  the event alone refuses with no document store; an event log that raises
  fails the write rather than letting it through. The tombstone clause #1018
  added to the document-row check is gone, since the refusal now precedes it.
- **`promote-learning`: a re-run no longer skips a precedent whose edge
  properties or document row differ (#996).** The #983 skip counted a row
  complete when each named edge existed and the promote event was there, so an
  edge whose only change was a property, and a legacy precedent with its event
  but no document row, were reported `already_promoted` and left as they were.
  The completeness check now compares the edge's properties (the node's rule:
  a key the edge gained later is not compared, a missing key reads as `None`)
  and requires the precedent's document row, with the text its name and
  description give it, wherever `precedent.promote` writes one: an id in the
  `precedent://learning/` namespace. A missing or stale row, or a changed edge
  property, is written again, which restores the row. The check needs
  `document_store=`, a new optional argument of `submit_learning_promotion` and
  `preview_learning_promotion`, and without one a row the promotion would write
  cannot be checked, so nothing is skipped. `promote-learning` (and its
  `--dry-run` preview), `review-ready --approve`, `POST /learning/promotions`
  and `auto-promote-candidates` pass it, and the call-site rule that pins
  `event_log=` now pins `document_store=` too.
- **Redaction no longer skips the chunks of a document whose own id looks like
  a minted chunk id, and a caller can no longer name one (#1008).**
  `is_chunk_doc_id` reads `<x>#chunk-<digits>` as a chunk, and nothing in the
  id tells a caller-named `x#chunk-5` from one ingest minted. Redacting it
  blanked only that row: its own `x#chunk-5#chunk-N` rows kept serving the
  text, the precedent `source_item_id` scrub was skipped, and
  `documents_tombstoned` named none of it. Two changes.
  - The evidence funnel (`save_memory`, `POST /documents`,
    `POST /ingest/evidence`, `execute_mutation` `evidence.ingest`) and
    `trellis ingest evidence` refuse a caller-chosen document id in the minted
    chunk shape, with the existing `reserved_document_id` code. Only corpus
    ingestion writes such ids, through `put_document`, so nothing it does is
    affected; a name like `notes#chunk-intro`, which is not that shape, still
    files.
  - `redaction.apply` cascades from any target, whatever its own id looks like:
    it blanks the target's `<target>#chunk-N` rows and scrubs precedents
    sourced from them. A minted chunk has no such children, so redacting one
    still blanks only itself, at the cost of a few absent-row reads. This is
    what covers a row named that way before the refusal existed.
- **An SDK `get_context_for_task` pack that came back empty carries its
  `pack_id` and feedback footer.** The MCP side already renders every empty
  flat pack through the formatter; the SDK helper returned a bare "No relevant
  context found" line, so a caller could not grade the pack that said so. The
  empty reply now has the same header (`pack_id`, then any withholding note)
  and the same `record_feedback(pack_id=..., rating=...)` footer as a served
  pack. A reply with no `pack_id` in it is unchanged: there is nothing to cite.

- **Two README loose ends.** `skills/README.md` drops the "preview" banner the
  `SKILL.md` files already lost. `tests/unit/mcp/test_readme_tool_count.py` pins
  the tool count the README states (the architecture diagram and the MCP
  paragraph) to the tools the server registers, deprecated ones included; the
  count itself was already right.

- **Class-prior chunk scope and replay: a caller-named `#chunk-` id is no
  chunk, a chunk whose row is gone still resolves, and a pointer replays at
  its recorded charge (#1001).** `is_chunk_doc_id` was a substring test, so a
  document a caller named `notes#chunk-intro` read as a chunk of `notes` and
  the `parents_and_chunks` scope withheld it by `notes`'s form. It now matches
  the shape ingest mints (`chunk_doc_id`: `<parent>#chunk-<digits>`, split at
  the last separator), and a new `chunk_parent_id` gives the parent for the
  same shape, so `parent_id_of`'s id-prefix fallback agrees with the
  predicate. The store-level `LIKE '%#chunk-%'` exclusion is unchanged (SQL
  cannot test digits), so a caller-named `notes#chunk-intro` is still hidden
  by the SQL surfaces (API search and explore, `count(include_chunks=False)`,
  the MCP fuzzy-dedup seed) while file-context `docs_by_path` now lists it and
  `sync --prune` now considers it. The judged-outcomes join, which split on
  the first separator, now uses `chunk_parent_id`, so it and serving read
  `notes#chunk-intro` and `x#chunk-5#chunk-0` alike, and redacting a
  caller-named target cascades to its own minted chunks. `analyze replay --class-prior` resolved a chunk whose own row had
  been deleted as `unresolved` without trying its parent; serving never needed
  that row, only the parent's, so replay now falls back to the id prefix the
  same way and counts it resolved when the parent carries a form (a chunk
  whose parent is also gone stays unresolved). `analyze replay` also priced a
  row the pack served as a disclosure pointer from the character estimate,
  which runs about two tokens over the charge the pack paid, so a policy
  matching the served disclosure read as a small saving (`token_delta`
  0.007 to 0.035 on a disclosed pack); a row served as a pointer is now
  replayed at its recorded tokens, and only a row the policy newly demotes is
  estimated. A null `ReplayPolicy` still prices every row as a body at the
  walk charge, as before. #1001's scope-stamp box was already satisfied by
  #990: the resolved scope, whether from config or `TRELLIS_CLASS_PRIOR_SCOPE`,
  is appended to the replay's `applied_config` whenever it is not the default.

- **A promoted precedent's document row is no longer rewritten by
  `worker enrich`, and `retention.restore` will not un-archive a redaction's
  blank row (#957).** `worker enrich` selected a precedent's row like any
  other document, so its LLM pass could merge facets into it or overwrite the
  `decision` `content_type` the promotion stamped; the candidate selection now
  skips every id in `precedent://learning/` (the same id predicate the noise
  pass and classify refresh use), with or without `--reenrich`. Separately,
  `redaction.apply` blanks a document row and then purges its node, and
  `retention.restore` read the document store first, so it re-stamped that
  empty archived row `current`, either beside a deleted node (a redacted
  precedent) or beside a live one (a redaction whose purge failed, which is
  re-runnable). Two refusals now ride the existing `refused` path, so each is
  named in `refused_items`, the `RETENTION_RESTORED` event and
  `CommandResult.warnings`, and the rest of the batch still restores:
  `retention_restore_precedent_node_missing` (a namespace row archived with no
  node) and `retention_restore_redaction_tombstone` (an archived row whose
  `deprecation_reason` is `redacted` *and* whose content is empty, in or out of
  the namespace; the reason alone is caller-chosen text and does not qualify).
  A batch restoring nothing rejects with the one refusal code present, or
  `retention_restore_nothing_restored` when the codes differ; the summary line
  now names the codes in place of "refused (history unavailable)". The
  `classify.shadow`, `domain_normalization` and `tag_evolution` loops were
  audited and left alone: shadow overlays only `content_tags_shadow`, which is
  never served, and the other two write events, not documents.

- **A refused precedent supersede is `target_protected`, not a `stale_recheck`
  or a missing target (#994).** `mark_document_superseded` returns the reason
  it did not apply (`None` when it did) instead of a bool, and a protected
  `precedent://learning/...` target now reports `target_protected` where it
  used to read as a vanished one. The successor's `reconciliation` marker and
  the `RECONCILE_DEGRADED` event both say so, and the marker is not
  `stale_recheck` because a re-judge would be refused again. The session
  capture sweep maps it to `supersede_target_protected` rather than
  `supersede_target_missing`. The reason is not a judge failure
  (`judge_failure=false`), and a protected target still emits no
  `MEMORY_OP_JUDGED`: that stream pairs a verdict with its outcome, and a
  verdict that never took effect has none. `precedent_sync_health` also
  breaks a same-microsecond tie toward the failure, lists a failed reinstate
  older than a capped `precedent.demoted` read as `uncertain` rather than
  unresolved (the dropped demote may have superseded it), and its vector
  warning now says semantic retrieval withholds the demoted snapshot, which is
  what the collect seam does, not that it serves it. A test id now carries
  markup so the escaped-id CLI test discriminates.

- **`promote-learning`: re-running a file after a refused run no longer
  re-promotes the rows that landed (#983).** A mixed run exits `2` /
  `refused` and the next move is to fix the bad row and run the same file
  again, but `submit_learning_promotion` refused re-approval only for a
  precedent that was not current, so the second run wrote each landed row a
  second time: a new SCD-2 version at the same id and a second
  `PRECEDENT_PROMOTED` event. A row whose precedent is current, complete and
  unchanged is now reported `already_promoted` and writes nothing, in
  `promote-learning`, `POST /learning/promotions` and `auto-promote-candidates`.
  It counts as satisfied for the verdict, so a corrected file exits `0`, and
  is carried in a new `already_promoted_count` (CLI JSON, REST response,
  review-decision event detail; `docs/api/v1.yaml` regenerated) apart from
  `promoted_count`. A `promoted_incomplete` row and a row with changed
  content still write. A re-run skips a row whose payload keys still match,
  so a key since dropped from `precedent_properties` is not removed by a
  re-run, on purpose: a key a later writer added, a lifecycle stamp say, reads
  the same as a dropped one, and that is not content the promotion owns
  ([#996](https://github.com/ronsse/trellis-ai/issues/996)).
  `review-ready --approve` keeps refusing an existing
  precedent as `refused_already_promoted`. Two smaller fixes ride with it:
  `review-ready --approve ""` could raise `IndexError` when a malformed
  artifact held a ready row with a blank `candidate_id`, and is now refused as
  `refused_not_ready`; and the `--dry-run` note no longer says a row "was
  skipped" or that a skipped row "makes the run refused" about a run that
  did not happen, while the text header divides by `named_count` (the Review
  toast's denominator) and not `approved_count`.

- **`analyze replay`: the as-served baseline counts a disclosure pointer as a
  pointer (#978).** `replay_pack_value` marked every included row of the
  baseline arm a body, so a pack that graduated disclosure had demoted
  reported `pointer_items_served=0` with all of its rows under
  `body_items_served`, and a cited-helpful row served only as a pointer added
  its pointer tokens to `helpful_tokens`, against the arm's own rule that a
  pointer delivers an id, not substance. The baseline now reads
  `disclosure.pointer_item_ids`, which every flat build has written since
  #359, so the two arms agree on what a pointer is. On a window that cites
  pointers as helpful the baseline's `useful_token_fraction` is lower than it
  read, so `fraction_delta` reads higher against it. An absent, empty or
  non-list block reads as no pointers, as before. Not changed: a window
  spanning #976's deploy still mixes the two disclosed-pack pricings (see the
  `walk_tokens` entry).

- **`analyze replay`: "What the policy cost" is a delta against the baseline
  it prints above it, and index-mode packs read as pointers (#993).**
  `helpful_bodies_withheld` counted every cited-helpful serving the
  counterfactual carried as a pointer, so replaying a disclosed pack under the
  policy it was served with (`--body-items 12` on a 14-row pack whose last two
  rows were pointers, one cited helpful) printed `body withheld 1/2` beneath two
  arms that read the same. It now counts a helpful serving only when the
  as-served pack delivered it as a body and the policy turns it into a pointer,
  as its docstring always said, so that replay reads `0`. The new
  `helpful_bodies_served` (additive, in `--format json`) is the denominator the
  CLI line now prints, the helpful servings the baseline delivered as a body;
  `helpful_items_total` keeps counting every cited-helpful serving, body or
  pointer, because `helpful_items_dropped` is measured against it and a dropped
  pointer is an id that is no longer addressable. The `notes` text for a
  withheld body now says the same. An index-mode pack records `disclosure`
  `mode='off'` with no `pointer_item_ids`, so the baseline read every row as a
  body while `feedback.attribution` reads the pack as all pointers; the replay
  now takes attribution's rule (`index_mode` is `true` on the event), and the
  counterfactual leaves such a pack all pointers and exempt from graduation, as
  the builder does, so a null policy still changes nothing. On a window with
  index packs the baseline's `useful_token_fraction` drops by their helpful
  tokens, which were counted as bodies. The replay baseline therefore no longer
  matches `analyze value` on the same window: both judge the same servings, but
  `analyze value` still credits a cited pointer at its pointer cost.
  `--excerpt-max-chars` no longer re-prices an index pack's rows, because an
  index line carries no excerpt to cut; before, a cap below the line width
  reported a saving the builder would not make. Pointer exclusion from
  `unhelpful_tokens`, introduced with #978 and unchanged here, is now pinned by
  a test: a pointer cited unhelpful moves from `unhelpful_tokens` to
  `unjudged_tokens`, because the caller never saw its excerpt. A window
  fixture with a non-default `DisclosureConfig(body_items=...)` and one whose
  pointers are not the trailing ranks now pin that the baseline reads pointer
  ids from the event rather than assuming the default cut at rank 12.

- **`axes.graph` / `PACK_ASSEMBLED.graph_axis_state` read `absent` when the
  builder has no graph strategy (#985).** `resolve_graph_axis_state` returned
  `ran` for a builder that never had the axis, so a reader could not tell
  "ran and found nothing" from "never configured". The vocabulary is now
  `ran`, `failed`, `unseeded_fallback_off` and `absent`; an absent axis is in
  neither `axes.ran` nor `axes.failed`. No shipped surface is affected: every
  one builds through `builder_factory`, which always includes the graph
  strategy, so no stored row reads differently. `AxisReportResponse.graph`
  stays a free string (default `ran` for an older server's block), the
  REST and CLI JSON forward the value unchanged, and no reader switches on
  the old three-value set, so `docs/api/v1.yaml` is unchanged.

- **`POST /api/v1/learning/promotions` states the verdict `promote-learning`
  states.** `LearningPromotionResponse.status` was always the default `"ok"`,
  even when every ready row was refused or failed to land, and the response
  had no `named_count`, so the Review tab divided by `approved_count` and read
  an approved row with a blank `candidate_id` as a promotion that fell short.
  `status` is now `"ok"`, `"refused"` or `"failed"` from
  `trellis.learning.scoring.promotion_verdict`, the function the CLI now maps
  to its exit code (rules and exit codes unchanged), so the two surfaces
  cannot disagree about one run. `named_count` (additive, default `0`) is the
  approved rows that name a candidate, and is in the
  `REVIEW_DECISION_RECORDED` detail. The HTTP status stays 200 for every
  verdict. Behaviour change: `promoted_count` and each row's `status` now
  apply the CLI's landed check, so a promotion whose edges or precedent event
  did not land reads `promoted_incomplete` and is not counted, where the route
  used to count it as `promoted`. The Review tab divides by `named_count` and
  shows the toast as an error when `status` is not `"ok"`.

- **Stored metadata can no longer relabel the strategy that collected an item.**
  The keyword, semantic and graph strategies built item metadata as
  `{"source_strategy": <name>, **stored}`, so a stored `source_strategy` key
  overrode the collecting strategy, and with it the class-prior axis that
  judges the item and `strategy_source` in `PACK_ASSEMBLED.injected_items[]`
  (telemetry, RRF and feedback attribution). The stamp now follows the splat,
  as `recency_clock` does. No writer stores the key, so served packs are
  unchanged; the key now sits after the stored keys in the item's metadata
  rather than before them. The observation strategy does not splat stored
  properties and was not exposed. (#943)

- **A mined precedent candidate no longer reads as a promoted precedent
  ([#925](https://github.com/ronsse/trellis-ai/issues/925)).** `PrecedentMiner`
  wrote each candidate it mined as `PRECEDENT_PROMOTED`, so `get_lessons`,
  `GET /precedents` and `trellis retrieve precedents` would have served an
  ungoverned, unapproved row as a promoted lesson. It now emits a new
  `PRECEDENT_CANDIDATE_MINED` event (`precedent.candidate_mined`) on both its
  paths. The readers that mean "a promoted precedent" — `list_precedents`,
  `GET /precedents/domains`, the demote handler's "is this a real precedent"
  check and the loop-health promotion count — also skip the rows an earlier
  miner already wrote, through `is_miner_candidate_event` (`source ==
  "precedent_miner"` or `action == "precedent_candidate_generated"`). The
  governed `precedent.promote` event is unchanged. Candidates still bypass
  `MutationExecutor` and nothing routes them into the Review queue yet.

- **A pack records its graph seeds once, not once per graph item.** A seeded
  `GraphSearch` stamps the whole seed list on every item it returns, and the
  stamp stayed there: `POST /api/v1/packs`, `POST /api/v1/packs/sectioned` and
  the SDK repeated it on each graph item. `PackBuilder` now reads the seeds
  into `PACK_ASSEMBLED.seed_entity_ids` (same values and order as before, `[]`
  when unseeded, flat packs only) and then serves each graph item without
  `metadata["graph_seed_ids"]`, on the flat and the sectioned path alike. The
  items a strategy returned are copied, not edited. Seeds are still read
  before dedup and the budget cut, so a pack whose graph items were all cut
  there records them, as it did; a document's own metadata of the same name is
  left alone.

- **`--dry-run` on `admin migrate-graph` and `analyze advisory-effectiveness`
  no longer writes a meta-trace Activity.** `wrap_cli_meta_analysis` writes
  an Agent node, an Activity node and an edge to the CLI's default graph the
  moment it is entered, so a dry run that promised to write nothing still grew
  the live graph. The wrapper takes a keyword-only `dry_run` and yields the
  same no-op record as `disabled`, logging `cli_meta_trace.skipped_for_dry_run`;
  `migrate-graph`, `migrate-provenance` and `advisory-effectiveness` pass it.
  A real run records exactly what it did before. `worker curate --dry-run` is
  unchanged on purpose: each stage that runs still records its Activity, as
  its help text says (`--no-meta-trace` skips it). A new rule test fails any
  function with a `dry_run` parameter that calls the wrapper without stating
  the flag.

- **`trellis admin migrate-graph` carries an edge's five typed provenance
  columns.** `source_trace_id`, `agent_id`, `confidence`, `evidence_ref` and
  `extractor_tier` are columns, not `properties` keys, and the migrator
  copied only `properties`: a backend copy reported every edge written and
  left all five NULL on the destination, with no error. That loss is silent
  once `migrate-provenance` has lifted the values out of `properties`. The
  migrator now passes the columns the source row holds through the
  destination's own `upsert_edge`, which validates and normalises them. An
  edge with no provenance copies as before, and one whose provenance is
  still inside `properties` copies unchanged (lifting it stays
  `migrate-provenance`'s job). A destination backend whose `upsert_edge`
  cannot take the keywords now fails the step loudly for an edge that
  carries provenance instead of dropping it. Not carried, by design:
  `edge_id`, `alias_id`, `created_at` and `valid_from` are minted by the
  destination, and history is current-versions only. An edge already on
  the destination is skipped whole, so a re-run does not backfill
  provenance onto an edge an earlier copy wrote without it.

- **`migrate-graph` copies an alias's `match_confidence` of `0.0`, and
  `GraphStore.upsert_edge` declares its provenance keywords.** The alias
  copy read the stored confidence with `or 1.0`, so a stored `0.0` arrived
  as `1.0`; only a missing value now falls back to `1.0`. The abstract
  `GraphStore.upsert_edge` and the `upsert_edges_bulk` docstring omitted
  the five provenance keywords (`source_trace_id`, `agent_id`,
  `confidence`, `evidence_ref`, `extractor_tier`) that the SQLite, Postgres
  and Bolt-family backends all accept; the abstract signature now lists them as
  keyword-only, default `None`. No backend's behaviour changes. A
  third-party `GraphStore` plugin whose `upsert_edge` still lacks them now
  fails a type check against the ABC (the contract change `adr-plugin-contract`
  routes through plugin CI); the migrator still copies provenance-free edges
  through such a plugin, since it passes only the keywords an edge holds.

- **A destructive mutation now requires the `admin` scope at both generic
  mutation surfaces, not just `mutate`.** `POST /api/v1/commands/batch` and
  the MCP tool `execute_mutation` previously accepted any `Operation` —
  including entity merge, redaction, retention prune, alias rebind,
  link/label removal, and schedule/settings/classify-rule writes — from a
  caller holding only `mutate`, the scope an ordinary agent key carries.
  Both surfaces now refuse any operation outside
  `trellis.mutate.NON_DESTRUCTIVE_OPERATIONS` unless the caller holds
  `admin`: gating on membership in that explicit allow-list (rather than on
  the `DESTRUCTIVE_OPERATIONS` deny-list) means a future `Operation` member
  nobody has classified yet is refused by default instead of silently
  allowed. Over REST, a batch containing any such operation is refused
  whole with HTTP 403 before any command executes, naming every refused
  operation. Over MCP, the refusal reads the FastMCP access token's scopes
  when the server is running over HTTP, and is allowed unconditionally on
  stdio, the trusted local transport with no token to read; the refusal is
  the tool's ordinary error reply, never a fabricated success. A command's
  `requested_by`/`actor` field is unchanged by this fix — it stays a
  caller-chosen audit label, not a verified identity, whether the caller
  holds `mutate` or `admin`.
- **The pack-telemetry REST routes now require the `admin` scope, not
  `read`.** `GET /api/v1/events`, `GET /api/v1/events/{event_id}`,
  `GET /api/v1/packs`, `GET /api/v1/packs/{pack_id}`, `GET
  /api/v1/analyze` and `GET /api/v1/analyze/{report}` replay other
  callers' pack telemetry — intents, served item ids and titles,
  attribution — which a `read` key (what an agent or connector holds)
  should not be able to read back wholesale. `/documents`,
  `/documents/{doc_id}` and `/graph/history` are unaffected and stay
  `read`. The `explore` router's pack-telemetry routes carry their own
  route-level requirement (it is a mixed-scope router); the `analyze`
  router, which is pack-telemetry end to end, flips at the
  `include_router` call. With every reachable caller of these routes
  now already holding `admin`, the pack-holdout blinding they used to
  apply to non-admin callers is dead code and has been removed; no
  route that stays `read` had its holdout blinding touched. The static
  UI badges the affected tabs (Events, Packs, Reports) as needing an
  admin-scoped key, the same way it already does for Settings.

- **A non-loopback REST bind without required auth now refuses to start
  (#189).** `trellis serve` and `trellis admin serve` both bound any host
  with no check beyond a startup log line — `TRELLIS_AUTH_MODE=off` (or
  unset with no legacy `TRELLIS_API_KEY`), and `optional` with no
  credential presented, both grant every scope to anyone who can reach the
  port, and the shipped `Dockerfile` binds `0.0.0.0` by default. Both entry
  points now call `trellis_api.auth.check_bind_is_safe` — the same
  loopback-detection and fail-closed shape `trellis.mcp.auth.resolve_http_settings`
  already uses for the MCP HTTP transport — before `uvicorn.run`; a refused
  bind is a `ConfigError` (`EXIT_STORE`) naming both ways out: set
  `TRELLIS_AUTH_MODE=required` and mint a key with `trellis admin
  api-keys create`, or set `TRELLIS_API_ALLOW_INSECURE_BIND=1` when the
  listener is genuinely on a trusted interface. `admin serve` now delegates
  to the same `trellis_api.app.main` entry point `serve` uses, so there is
  exactly one call to `uvicorn.run` for the REST API
  (`tests/unit/test_rest_bind_rule.py`). The local `docker-compose.yml`
  rehearsal stack sets the override and now publishes both the API and
  Postgres ports on `127.0.0.1` only; before, its bare `"8420:8420"` and
  `"5432:5432"` mappings published an unauthenticated API and a
  fixed-password database on every host interface.

- **`retention.restore` re-syncs a restored graph node's vector row, and a
  REJECTED batch now names the whole batch.** A graph-node restore (used
  for, among others, a demoted-then-pruned precedent) rewrote the node
  but never re-stamped its vector row, unlike `precedent.demote` /
  `precedent.reinstate`, which always do — a restored precedent's row
  could keep reading `archived` and stay withheld on the semantic
  retrieval path even though the node itself was current again: wrong,
  though it failed closed rather than open. The graph branch now calls
  the same vector-resync helper demote/reinstate use, and a sync failure
  surfaces as a result warning the same way theirs does; a document
  restore already had this for free via `put_document`'s metadata
  mirror, so it is unchanged. `RETENTION_RESTORED` is now documented as
  unconditional, including over a batch that restored nothing at all —
  nothing in the codebase reads the event's `restored` count, so there
  is no consumer to protect by suppressing it, and this keeps the same
  audit-completeness posture as `RETENTION_PRUNED`. The REJECTED message
  for a batch that restored nothing now names every skipped id alongside
  every refused one, not only the refused half.

- **UI P2 sweep (e174): tables, values, time, naming, accessibility,
  build footer.** Nine findings from a UI-quality review's P2 section
  ("consistency, clarity, enterprise hygiene"), re-located against
  current `main` since several had already moved or been fixed by
  #849-#852/#855:
  - **Tables.** Traces, Events and Packs share one cursor-pager family
    (`makeCursorPager`/`renderCursorPagerFooter`) with real "N of total
    &middot; newer/older" footers; Memories' existing offset-based
    pagination already satisfied this and was left alone. A Trace,
    Document or Pack detail miss names the id instead of rendering blank;
    an Event miss (paged by cursor window, not id lookup) also names the
    loaded window. The Traces domain filter is now populated from a
    server-side `GET /traces/domains` count over the whole store, not
    just the currently-loaded page.
  - **Values.** Swept the remaining `|| '-'`/`|| 0` fallbacks that were
    conflating a legitimate zero with "missing"; the sole surviving
    `|| '-'` is a string-join fallback, not a numeric one. `/packs`
    summaries gain a `sectioned` field so a sectioned pack's attribution
    badge reads "unattributable (sectioned)" instead of implying a zero
    outcome, and `get_pack` gains `holdout_blinded` so the UI can say
    *why* a blinded holdout payload reads short.
  - **Time.** `fmtDate`/`fmtUtc`/`fmtDateUtc` collapsed into one `fmtTime`
    that always renders in UTC and labels it; `fmtTimeCell` pairs a
    relative "3h ago" with the raw ISO instant as its `title`.
  - **Build footer.** The sidebar now reads "API build" (not "Backend")
    and surfaces `stamp_stale` / `fallback-version` / `commit: null` from
    `GET /api/version` as an honest warning instead of a normal version.
  - **Toasts.** A dedicated `#toast-region[aria-live="polite"]` replaces
    the previous reuse of the static `#error` banner; a terminal-action
    toast pauses on hover/focus and carries an explicit dismiss button.
  - **Naming.** The "Evolution" tab is now "Effectiveness"; "self-learning"
    is never used.
  - **Help text.** Added one-line `.field-hint` descriptions for the
    Metrics `days`/`group_by` controls and the Graph Explorer's
    depth/sort controls. The Dashboard stat cards already had per-card
    descriptions via `renderCard`'s `sub` param, and the Review tab has
    no filter controls to describe — both sub-items were already
    satisfied or do not apply to current code, not re-implemented.
  - **Accessibility.** 18 previously-unlabeled `<select>`/`<input>`
    elements got `aria-label`s; the four clickable `<tr>` row templates
    (Traces/Memories/Events/Packs) are now `tabindex="0" role="button"`
    with a keyboard handler for Enter/Space; the "Why no approve?"
    explanations are now visible text, not only a hover `title`; every
    icon-only button (API-key toggle, value-copy, row-expand, the five
    graph-toolbar buttons) carries an `aria-label`; the graph canvas gets
    `role="img"` plus a `aria-describedby` text alternative; the
    search-results-panel's close control is a real `<button>`, not a
    `<span>` with an `onclick`; a `/stats` or `/health` fetch failure on
    the Dashboard now renders inside the card that failed instead of the
    shared `#error` line. The key-banner close control was already a
    `<button>` from a prior merged PR — no change needed there.
  - **Welcome banner.** Unchanged this sweep — already gated on a green
    `/readyz` and zero counts together, from a prior fix.
  New failing-before tests in `tests/unit/api/test_ui_p2_sweep.py` pin
  every item above that wasn't already covered.

### Changed

- **`save_experience`'s tool description says a step's `result` is an object.**
  `trellis analyze health` reported the same boundary rejection recurring
  (`type` at `steps[].result`, 14 times in 7 days): agents wrote a bare string
  where `TraceStep.result` takes a dict. The skill that teaches the trace shape
  already said so; the MCP tool description, the only guide an agent without
  that skill sees, did not. The schema is unchanged.

- **BREAKING: `trellis admin quickstart` no longer writes Claude Code settings
  files; it prints the `claude mcp add` command that registers `trellis-mcp`.**
  Claude Code never read the `mcpServers` entry it wrote there, so entries
  written by earlier versions are inert and can be deleted. `--format json`
  drops `settings_path` and adds `mcp_register_command`, the command as a
  list of arguments. `--scope project` now initializes `<cwd>/.trellis/`
  instead of the global config dir, and a `--scope` other than `root` or
  `project` exits `2` before writing anything, where it ran the global setup.
  ([#651](https://github.com/ronsse/trellis-ai/pull/651),
  [#669](https://github.com/ronsse/trellis-ai/pull/669))

- **BREAKING: a `config.yaml` value that is only a `${VAR}` placeholder now
  refuses to load.** Trellis never expands environment variables in
  `config.yaml`, so `password: ${TRELLIS_NEO4J_PASSWORD}` reached the driver
  as those characters and surfaced, at first use, as an authentication
  failure that named neither the key nor the cause.
  `StoreRegistry.from_config_dir` now raises `ConfigError` before any store is
  built, naming every such key (`knowledge.graph.password is the literal text
  ${TRELLIS_NEO4J_PASSWORD}`). The CLI, `trellis-api`, the MCP server and the
  session-capture sweep all build through it, so a config carrying a dormant
  placeholder, in a key today's command would never read, now refuses too;
  the CLI and the standalone `trellis-session-capture` exit `5`. The
  operator forms (`${VAR:-x}`, `${VAR:?x}`, `${VAR:+x}`, ...) count, and the
  message renders only the variable name, never the text after the operator.
  A placeholder inside a longer value (`${DATA}/kuzu`) is not refused and
  still reaches the store literally. To recover, write the value itself, or
  delete the key where Trellis reads an environment variable in its place
  (`TRELLIS_NEO4J_PASSWORD` for a neo4j password; for an `llm` or
  `embeddings` API key, name the variable with `api_key_env`).

- **A flat top-level `stores:` block in `config.yaml` now logs
  `registry_config_flat_stores_removed`.** The block was removed in 0.6.0 and
  nothing reads it, so a store configured only there ran on its default
  backend without a word. It is still ignored; the warning names the file
  and says to move the entries under `knowledge:` / `operational:`.

- **BREAKING: `ingest corpus --prune` and `ingest conversations --prune` now
  exit `5` with `status: "partial"` when they keep a document they could not
  check, instead of deleting it and exiting `0`** (#633). Corpus prune used to
  delete every document whose file the walk did not yield, and the walk
  silently skipped whatever it could not read, so a directory that lost its
  permissions, a path component that became a file, or a symlink loop deleted
  the documents it hid. Each candidate is now checked against the filesystem:
  only a source that is verifiably gone is pruned, and one that cannot be
  checked is listed under the new `prune_withheld` report key (and counted in
  `counts.prune_withheld` and the `CORPUS_SYNCED` payload). Dry runs exit the
  same way. Conversation prune runs only when the reader read the whole
  export. Unreadable directories, the root included, are now reported as
  `unreadable_directory` warnings instead of being skipped silently. **If a
  wrapper treats any non-zero exit as a failed sync, note that a `5` here means
  the rest of the run was written**; fix the path it names and re-run.

- **BREAKING: `sync_records(prune=)` is replaced by `prune_check=`**, a
  callable that says for each prune candidate whether its source is
  `"vanished"`, `"present"`, or `SourceUnverified(detail)` (#633). `None`
  still prunes nothing. A caller passing `prune=` now gets a `TypeError`.
  `sync_corpus` and `sync_conversations` keep their `prune: bool`.

- **BREAKING: a damaged `advisories.json` now exits `5`, not `2`.** Affects
  `trellis analyze generate-advisories`, `trellis analyze
  advisory-effectiveness` and `trellis worker curate`, on both `--format`
  arms, for both refusals the advisory store raises — the file loaded
  degraded, and another process wrote it between this command's load and its
  save. One unusable config file under `stores_dir` was producing two
  different exit codes depending on which file it was: these three exited `2`
  while `trellis policy list` exited `5` meeting the sibling `policies.json`
  damaged the same way (#489). `2` is the one value at which the two rules in
  play conflict — it means "the input failed a check, fix it and retry", and a
  wrapper that retries with corrected arguments against a file no argument can
  fix loops forever, which is the argument `docs/design/adr-cli-exit-codes.md`
  already made canonical when `ConfigError` was mapped to `EXIT_STORE` (#459).
  `EXIT_STORE` satisfies both rules: the advisory surfaces still agree with
  each other, and one root cause now has one code. Note that
  `StoreWriteRefusedError` is a `StoreError`, so `exit_code_for` answered `5`
  all along — these call sites were *overriding* the canonical map, and the
  fix removes the override rather than picking a new number. **If your wrapper
  branches on `2` for these commands, change it to `5`**; one that only tests
  for non-zero (`set -e`, `if ! trellis …`) needs no change. A genuine bad
  argument — `trellis analyze replay --body-items 0` — still exits `2`.

- **BREAKING: `StatsResponse.documents` changed meaning in place** — it was
  the physical document *row* count and is now the *whole-document* count,
  with the old number moved to a new `document_rows` field. Affects
  `GET /api/v1/stats` and `trellis admin stats --format json`. Nothing errors
  on the change, which is what makes it worth calling out: a reader that is
  not updated silently reports a different population. On the reference
  deployment the two numbers are 579 and 1,319 — the same 2.3x disagreement
  `GET /api/v1/documents`' `total` already had with the old stats field, which
  is why both are now named rather than one being picked (#412, #451). A
  consumer that wants the storage number reads `document_rows`; one that wants
  the number reconciling with the documents listing keeps reading `documents`.

- **BREAKING: `trellis policy show --format json` now emits an envelope**
  — `{"status", "policy"[, "store_degradation"]}` — where it emitted a bare
  `Policy` dump. Forced by `extra="forbid"`: a dump plus a `store_degradation`
  key is a payload `Policy.model_validate` *rejects*, so round-tripping callers
  would have broken precisely when the store is degraded. Read the policy from
  `.policy`. This matches the nesting `GET /api/v1/policies/{id}` already used.
  `policy list` and `policy show` also gain the house `status` key
  (`docs/design/adr-cli-exit-codes.md`), and every `trellis policy` command
  exits 5 (`EXIT_STORE`) rather than 0 when the policy file loaded degraded —
  including the read-only ones, because a partial view of an access-control
  file must not be scriptable as the whole ruleset (#413).

- **`get_version()` now returns a real version.** It read `trellis._version`,
  a module no configured build hook ever writes, so it always fell through to
  `0.0.0-dev`. It now resolves from the installed distribution metadata that
  `hatch-vcs` already populates; the `0.0.0-dev` sentinel is kept for the
  genuinely unresolvable case. `trellis admin version` and `GET /api/version`
  report a real version — and a git sha for an editable install, or for an
  image built via `make docker-build`.
- **A capture sweep that leaves sessions unjudged now exits non-zero.**
  Previously a mid-sweep judge outage was a `warnings[]` entry and a clean
  exit `0`. Adopters running the shipped systemd timer will see the unit fail
  on a single transient model timeout, even though the other sessions were
  captured and the unjudged one stays un-watermarked for automatic retry. Set
  `TRELLIS_CAPTURE_STRICT=0` to keep the reported
  `sessions_judge_unavailable` count with the old zero exit. The *total*
  no-op (no judge at all) fails regardless — nothing ran, so nothing is
  retried.
- **A capture session that raises no longer aborts the whole sweep.** An
  exception out of any one session — reading its transcript, building the
  judge prompt, parsing or hashing the judge's reply — used to propagate out
  of `run_capture` before the write seam, the watermark save and
  `CAPTURE_SWEEP_COMPLETED`, so no memory from that night's sweep was written
  and the watermark did not advance; a deterministic fault did the same every
  night. The session is now skipped, left un-watermarked for retry, and
  counted in a new `sessions_errored` field of the report and the sweep event
  (traceback logged as `capture_session_failed`). Under the default strict
  mode the run exits non-zero: `3` from `trellis-session-capture` (`1` stays
  the judge outage and wins when both apply) and `1` from `trellis worker
  capture-sessions`, which reports `"status": "partial"`. With
  `TRELLIS_CAPTURE_STRICT=0` it exits `0` where it used to crash.
  A document store the registry refuses on first use (an unknown backend,
  a missing DSN) now stops the sweep, dry runs included, before any session
  is judged. It used to surface only after the judge had run on every
  session, if at all; with the watermark unsaved, the next sweep paid for
  the same sessions again.
  ([#644](https://github.com/ronsse/trellis-ai/pull/644),
  [#674](https://github.com/ronsse/trellis-ai/pull/674))
- **MinHash shingle hashing switched from MD5 to truncated SHA-256**
  (`classify/dedup/minhash.py`). Non-cryptographic use (similarity
  estimation, not secret protection), but CodeQL's sensitive-data-hashing
  check flags MD5 regardless of `usedforsecurity=False`. Signatures are
  in-memory only (never persisted), so the swap has no compatibility impact;
  similarity behavior is statistically equivalent.
  ([#255](https://github.com/ronsse/trellis-ai/issues/255))
- **Bolt graph reads no longer fetch the node embedding.** On Neo4j and
  ArcadeDB the vector store keeps each node's embedding on its graph row,
  and every graph read that returned whole nodes shipped that vector over
  the wire and decoded it in the driver, although no `GraphStore` method
  returns it. `get_node`, `get_nodes_bulk`, `get_node_history`,
  `get_subgraph`, `query`, `search_nodes`, `execute_node_query` and the
  reads inside `upsert_nodes_bulk` and `bind_alias_if_absent` now leave it
  out. At 10,000 nodes with 1536-float embeddings, one `search_nodes` call
  took 0.8 s on ArcadeDB and 1.0 s on Neo4j instead of 10 s, and one
  `get_subgraph` call returning 1,001 nodes took 0.14 to 0.23 s instead of
  1.1 to 1.2 s. Returned values, stored rows and vector search are
  unchanged.
  ([#716](https://github.com/ronsse/trellis-ai/pull/716))

### Fixed

- **The Review tab and its empty states stop hiding why.** Five defects in
  `src/trellis_api/static/index.html` where the admin console read a failure
  or an absence as "nothing pending," per the UI-quality review's P1 section:
  - A tuner proposal card now shows `status`, `tool_name` and the
    reachability verdict `/proposals` already computes; an unreachable
    proposal's Approve control is disabled with the reason in its `title`
    instead of inviting a click `promote_proposal()` would refuse. Reject —
    terminal, unlike a recoverable bootstrap refusal — now routes through an
    in-page two-step confirm instead of calling it directly.
  - A fetch failure on any of the four Review-queue count badges
    (proposals, learning, schema, code) used to write a literal `0` via
    `setCount`, reading identically to an honest empty result. A new
    `setCountError` renders a distinct "!" marker with the failure in
    `title`, and `setCount` clears that state on a subsequent clean load.
  - `GET /learning/candidates` answering 200 with `status: "error"` (the
    artifact is missing or unreadable) never reached the page's `catch`
    block and rendered as "no candidates found." It now renders as an error
    with the server's own `hint`. The artifact's `generated_at_utc` is shown
    through a new `fmtUtc()`, labelled UTC, instead of `fmtDate()`'s silent
    `toLocaleString()` conversion to the browser's zone.
  - The precedents empty state said "Promote traces to create precedents,"
    implying any trace promotion sufficed. It now names the actual path (a
    learning candidate approved via Review → Learning, or `trellis curate
    promote-learning`) and says plainly that nothing schedules that
    promotion automatically today.
  - `/effectiveness` with zero feedback rendered a "0.0%" success rate,
    reading as "every pack failed" rather than "nothing was measured"; it
    now renders "not measured". `noise_candidates` is the usage-rule's
    *proposal* (see `EffectivenessReport`'s docstring), not a demotion, so
    the section is relabelled "Usage-Rule Proposals" and reports how many of
    those proposals `demotion_screen.admitted` — the evidence gate's
    verdict — actually cleared, without claiming any of them were tagged
    (this view never calls the write path).
- **`GET /api/v1/health` reports real store status; the Memories table
  reads the tags a tagging pipeline actually writes.** Two defects found
  in a UI quality review (P0):
  - `health()` returned a literal `{"api": True, "stores": True}`
    regardless of backend state — the dashboard's Store Health card read
    green even while `/readyz` (which really probes) read 503. The probe
    logic in `readyz` is now factored into `probe_backends` /
    `overall_backend_status` (`src/trellis_api/routes/health.py`), and
    `health()` calls the same functions, so the two surfaces can no
    longer disagree. `HealthResponse` gains an additive, optional
    `backends` field (per-backend status/latency/error) alongside the
    existing `checks` bool map, which keeps the response shape backward
    compatible for its two prior readers
    (`tests/unit/api/test_routes.py`,
    `tests/integration/api/test_live_smoke.py`). The dashboard's store
    health rows now render each backend's latency or error string.
  - The Memories table's `tagChips(metadata)` read `metadata.tags`, a key
    no writer sets; the tagging pipeline writes the 4 retrieval-shaping
    facets to `metadata["content_tags"]` (`ContentTags` in
    `trellis.schemas.classification`), so the column was empty on every
    row regardless of whether tagging ran. `tagChips` now reads
    `content_tags` and renders only the facets a row actually has;
    `content_tags_shadow` (LLM shadow-mode proposals never applied — see
    `trellis.retrieve.servable`) is never rendered as if it were an
    applied tag. The column header is renamed "Content tags" per
    [`adr-terminology.md`](docs/design/adr-terminology.md).

- **`trellis analyze learning-candidates` text output no longer crashes on
  an unmeasured retry rate.** The "Candidates by Recommendation" table
  formatted `metrics["retry_rate"]` with `:.1%` unconditionally;
  `scoring.py` legitimately returns `retry_rate=None` whenever no feedback
  event in the window reported `had_retry` at all (a sparse-signal fact,
  not a measured zero — see the `metrics_coverage` comments in
  `src/trellis/learning/scoring.py`), so any non-empty, text-mode run
  without `had_retry` coverage raised `TypeError: unsupported format
  string passed to NoneType.__format__`. The cell now renders `"n/a"`
  instead. A swept check of every other `{x:.Nf}`-style format call in
  `analyze.py` found no other unguarded nullable metric; `injection_rate`
  and `avg_selection_efficiency` (also nullable in `scoring.py`) are not
  currently rendered by any text surface, so there was nothing else to fix
  there.

- **The flat `get_context` / `search` paths render advisories.**
  `_flat_context` built `pack.advisories` via `PackBuilder._select_advisories`
  on every call but never rendered them — only `_sectioned_context` called
  `format_advisories_as_markdown`. Flat is the path agents actually use (37
  flat packs served in production vs. 0 sectioned, per the decision-ledger
  measurement), so advisories were mined nightly and attached to packs an
  agent could never see, while the advisory-fitness loop
  (`analyze_advisory_effectiveness`) still read `PACK_ASSEMBLED.advisory_ids`
  off those same flat packs as "presented". `_flat_context` now calls
  `format_advisories_as_markdown` in the same position `_sectioned_context`
  does — after the items and the cite footer — on both the
  non-empty and empty-pack branches (an empty-item pack can still carry
  advisories; only the pack-effect holdout zeroes both together), and in
  both full and `index=True` rendering. An empty advisory list renders
  nothing, so output is unchanged for every pack that has none. Decided and
  approved as decision-ledger D-4, 2026-10-10. While the pack holdout is on,
  an item-less pack now carries no advisories on either shape too
  (`PackBuilder._blind_advisories_for_empty_pack`), so a naturally empty
  pack and a withheld one still look alike instead of the advisory block
  becoming the one tell that gave a holdout draw away.
  ([#392](https://github.com/ronsse/trellis-ai/issues/392),
  [#844](https://github.com/ronsse/trellis-ai/pull/844))

- **Stop serving advisories minted before the #394 generator repair.**
  #844 rendered advisories on the flat path but shipped decision-ledger D-4's
  option A (render everything matching), not the option B the owner
  approved: the code made no attempt to distinguish pre-/post-#394 rows, so
  the 51 known-degenerate legacy rows measured live on 2026-10-10 (vs. 361
  post-repair, zero mismatches against the alternative id-prefix
  discriminator) were eligible to ride every pack. `_select_advisories` now
  drops any advisory whose `evidence.evidence_confidence is None` — the
  field only the repaired generator populates — before ranking and the
  delivery cap run, on both pack shapes, so a legacy row can never occupy a
  rank or cap slot a post-repair row would have won. Reversible via
  `TRELLIS_FILTER_LEGACY_ADVISORIES` (default on, same accepted-value
  vocabulary as `TRELLIS_GRAPH_SEEDING`). `PACK_ASSEMBLED` carries the
  withheld count as `advisories_filtered_legacy` (`0` when the knob is
  off), counted before `advisories_matched`, so the advisory-fitness loop
  never counts a withheld row as a presentation. Clearing the 51 legacy
  rows from the live store is a separate, operator-only live-store
  mutation, unchanged by this fix.
  ([decision-ledger D-4](docs/design/decision-ledger.md#d-4--should-the-flat-pack-path-render-advisories-at-all--panel-split))

- **Noise demotion counts what was written, not what the evidence gate
  admitted.** `apply_noise_tags` writes `signal_quality="noise"` only to
  ids that resolve in the document store; the demotion gate admits
  candidates on citation evidence alone, with no notion of which store an
  id belongs to, so an admitted trace id (or other non-document id)
  reached the writer and nothing was written for it, silently (one
  `logger.debug` per id). Curate's nightly `noise_tagged`, REST
  `POST /effectiveness/apply-noise-tags`'s `noise_candidates_tagged`, and
  CLI `trellis analyze apply-noise-tags`'s text output each independently
  reported the admission count as the demotion count, overstating it by
  the non-document remainder. `apply_noise_tags` now returns a
  `NoiseTagResult` (`updated`, `refused_not_document`) instead of a bare
  `int`; `EffectivenessReport` carries `noise_tags_written` /
  `noise_refused_not_document`. REST and the CLI report the real write
  count beside the refused ids by name (`noise_refused_not_document` /
  `noise_candidates_refused_not_document`); curate reports the write
  count beside only a refused *count* (`noise_refused_non_document`), not
  names. A curate dry run, which writes nothing either way, previews the
  same split with a read-only `document_store.get` check per admitted
  id, and curate's `NoiseTagsApplied` finding now fires on the write
  count rather than the admission count.
  ([#833](https://github.com/ronsse/trellis-ai/pull/833))
- **Every remaining `json.dumps` write path in the graph, document,
  vector, outcome, tuner-state, parameter and blob stores now refuses
  NaN/Infinity too, closing the gap #831 (above) left open.** The
  advisory and policy JSON files (`DegradableJsonStore`) are unchanged
  and still write a bare `NaN`/`Infinity` token. That PR fixed
  the event logs and the SQLite/Postgres graph stores; the ArcadeDB/Neo4j
  graph store (`bolt_opencypher/graph.py`, 11 call sites across
  `upsert_node`, `update_node_if_current`, `upsert_nodes_bulk`,
  `upsert_edge` and `upsert_edges_bulk`), the SQLite and Postgres document
  stores, every vector store's metadata write (SQLite, pgvector, Neo4j —
  `upsert` and the separately-implemented `upsert_bulk` are two distinct
  call sites there — and ArcadeDB), the outcome/tuner-state/parameter
  stores, and the local blob store's metadata sidecar all still wrote a
  non-finite float as a silent `NaN`/`Infinity` JSON token. The fix is the
  same `allow_nan=False` on each `json.dumps` call, and the same
  `ValueError` raised before the write lands. Two gaps this also closes:
  (1) MCP `save_memory` previously committed a document row with NaN
  metadata durably *before* the later `MEMORY_STORED` event emit failed,
  leaving an orphan a caller's error made look recoverable — fixing
  `sqlite/document.py`'s `put()` means the write itself refuses first, so
  nothing durable lands; (2) the SQLite graph store's
  `upsert_nodes_bulk`/`upsert_edges_bulk` already rolled back a
  non-finite row atomically before this PR (both build every `json.dumps`
  call before any write statement runs), but had no test pinning a
  two-row batch where an earlier row has a prior version and a later row
  is non-finite — added, and confirmed non-vacuous by mutating the store
  to commit each row as it's built (which the test catches: the prior
  row's value leaks through).
  ([#835](https://github.com/ronsse/trellis-ai/pull/835))
- **A failed idempotency read, and a store failure a Postgres or Bolt
  backend wraps as `StoreError ... from exc`, audited only the
  exception's type name; both now audit the actual error, one level of
  wrapping included.** Before this change, most failure paths already
  stored the real error: the untyped panic catch stored a driver's raw
  `str(exc)` (sometimes multi-line, with query text and row values on
  later lines), and a Trellis-composed message (`StoreError("backend
  down")`, an orphan-edge refusal) stored that text as-is. Only two
  paths stored the type alone, which is what the owner's "not just the
  error type" asked to fix: the failed idempotency read
  (`"Idempotency check failed: OperationalError"`, naming neither
  "database is locked" nor a Postgres wrapper's own type), and a
  `StoreError`/`TrellisError` wrapping a driver error via `from exc`
  (`"Purge of node n1 failed: DeadlockDetected"` plus a constant
  `error_code="STORE_ERROR"`, discarding the driver's SQLSTATE,
  message and constraint that sat on `__cause__`).
  `error_sanitize.py` gains `summarize_exception(exc) -> dict`:
  `error_type` (`type(exc).__name__`), `error_code`
  (`_driver_error_code` — a psycopg `sqlstate`, then a sqlite3
  `sqlite_errorname`, then a `.code` attribute, then `errno`, first one
  present), `message` (a `TrellisError`'s own `.message`, run through
  `sanitize_error_message`; a generic exception's `str()` first line,
  masked with `_mask_quoted` and then also run through
  `sanitize_error_message`), and `constraint`
  (`exc.diag.constraint_name` when present). When `exc.__cause__` is
  set, the summary also nests one level of the same four fields for
  the cause, under `cause` — read from `__cause__` only, never the
  implicit `__context__` a bare `raise` inside an `except` block also
  sets. All four in-scope catches in `MutationExecutor.execute` — the
  idempotency-read failure, the `ValidationError` rejection, the typed
  `(StoreError, TrellisError)` failure, and the untyped panic — now
  build the stored `message` and the `error_type` / `error_code` /
  `constraint` / `cause` keys from this summary, added only when not
  `None`. The panic path's stored `message` itself changes: it was the
  driver's raw (possibly multi-line) text and is now the masked,
  sanitized first line only — a behavior change for any reader of
  existing `mutation.rejected` events, not an additive one.
  `CommandResult.message` — what callers see — is unchanged on every
  path; it stays type-only on the idempotency and panic paths.
  Mutation testing against `error_sanitize.py` and `executor.py`
  (36 hand-written mutants) now kills 31 of 36; the 5 remaining
  survivors were assessed as near-equivalent or, in one case
  (`CommandResult` built from the summary message), unpinnable without
  leaking raw credential text into the caller-facing message, and are
  left as a follow-up rather than pinned with a vacuous assertion.
  ([#837](https://github.com/ronsse/trellis-ai/pull/837))
- **The SQLite event log and both the SQLite and Postgres graph stores
  refuse a NaN/Infinity float at write time, instead of silently storing
  JSON text a stricter reader can't parse.** Python's `json.dumps` writes
  the non-standard `NaN` / `Infinity` / `-Infinity` tokens by default, and
  Python's own `json.loads` parses them back into the same float when a
  row is read back out, so a non-finite float in an event payload, event
  metadata, or a graph node/edge `properties` (or a curated node's
  `generation_spec`) round-tripped silently through SQLite's own read
  path — though not through SQLite's `json_extract`/`json_each`, used for
  filtering, which read a stored `NaN` back as `NULL` and `Infinity` as
  `9e999` — while Postgres's `jsonb` column already rejected it outright
  at write time: an inconsistency between backends, and invalid JSON by
  spec either way (the REST API's `json.dumps` on the way out, or any
  non-Python consumer, breaks on it). Every `json.dumps` call on a write
  path in `sqlite/event_log.py`, `postgres/event_log.py`,
  `sqlite/graph.py` and `postgres/graph.py` now passes `allow_nan=False`,
  matching the idiom already used in
  `tests/unit/learning/tuners/test_promotion_effect_size.py` to pin the
  Postgres behavior without a live server. The error is a `ValueError`
  raised before the INSERT executes; a version close already run in the
  same transaction — SQLite's and Postgres's `update_node_if_current`,
  and SQLite's `upsert_edges_bulk` — is rolled back along with it, so
  nothing is written either way. For Postgres this surfaces unwrapped
  (not a `StoreError`) via the same contract already pinned by
  `test_an_error_that_is_not_the_driver_s_keeps_its_type`, because a
  non-serializable value is the caller's bug, not the store's. One live
  producer did reach this path: `PrecedentMiner`
  (`trellis_workers/learning/miner.py`) read an LLM reply's `confidence`
  with a bare `float()`, which accepts both a JSON `NaN` token and the
  string `"nan"`, and the clamp that followed preserved it rather than
  rejecting it — unlike `compute_importance`'s clamp, which does. It now
  reads with `coerce_finite_float` and falls back to `0.5`, the same
  pattern `session_capture/distill.py` already uses for the same kind of
  field. Feedback `rating` (#741/#751), the tuner's `effect_size` (#620)
  and `Measurement.metric_value` (#827, below) were already closed at
  their producers before this PR; the miner was the one still open, and
  is now closed here too.
  ([#831](https://github.com/ronsse/trellis-ai/pull/831))

- **`Measurement.metric_value` refuses `Infinity` and `-Infinity`, not only
  `NaN`.** The field accepted any float that passed `math.isnan`, so a
  caller could record `Infinity`. `metric_value` now refuses `NaN`,
  `Infinity` and `-Infinity` alike with "metric_value must be a finite
  number" (422 at the REST boundary, `REJECTED` through
  `MutationExecutor`, before any node is written), because a non-finite
  value poisons downstream arithmetic — `inf - inf` or `0 * inf` is NaN,
  and `max()` over a series containing one always picks it — and cannot
  be stored by the Postgres event log, whose JSONB has no token for
  `Infinity`; the field docstring no longer calls Infinity an open
  question.
  ([#827](https://github.com/ronsse/trellis-ai/pull/827))
- **`trellis admin smoke-test` sends its resolved API key to `/readyz` and
  `/metrics`, not just `/api/v1/advisories`.** On an auth-required
  deployment, the readyz check previously went out with no credential, so
  `trellis_api.routes.health.readyz` withheld its per-backend breakdown
  (`backends` came back `None` even though the deployment was healthy), and
  a gated `/metrics` (`TRELLIS_METRICS_PUBLIC=false`) 401'd and read as a
  smoke-test bug rather than the deploy choice it was. Both checks now take
  the key resolved for `_check_auth_accepts_valid` and send `X-API-Key` when
  one resolves. If either `/readyz` or `/metrics` rejects that key (401) — a
  verdict `_check_auth_accepts_valid` already owns — the check re-probes
  once without the header so it's still answered (readiness, or a public
  `/metrics` under the default `TRELLIS_METRICS_PUBLIC` posture), and notes
  that the key was rejected rather than failing on a deploy choice that
  isn't actually broken. Whenever `/readyz`'s response body still carries no
  `backends` (no key sent, or the key was rejected), both the text and JSON
  output note "per-backend breakdown withheld (no API key)"; if a valid key
  was sent and `backends` is still absent, the note reads "per-backend
  breakdown absent" instead, since no API key isn't the cause.
  ([#826](https://github.com/ronsse/trellis-ai/pull/826))
- **A proposal with no comparable baseline is refused by default, and the
  refusal is recoverable.** `PromotionPolicy.allow_no_baseline` now
  defaults to `False`, so a bare `trellis metrics promote --commit` no
  longer promotes a scope's first, unbaselined proposal — the gap #823
  left open on the CLI after closing it on the Review queue. Pass the new
  `--allow-no-baseline` flag to opt in per call; `--force` keeps its
  existing, broader meaning and still skips the whole policy gate,
  baseline rule included. A no-baseline refusal no longer marks the
  proposal terminally `"rejected"`, so a later `--allow-no-baseline` call
  on the same proposal can still promote it, and `TUNER_PROPOSAL_REJECTED`
  now carries a `terminal` key reflecting that. The Review queue's
  "Confirm approve" button is disabled when the preview predicts a
  rejection and names the CLI bootstrap command.
  ([#823](https://github.com/ronsse/trellis-ai/pull/823) follow-up)
- **`TrellisError` raise sites describe the caught exception instead of
  quoting it.** Nine sites built their message as `f"...: {exc}"` inside an
  `except ... as exc:` handler — a pydantic `ValidationError`'s own text
  embeds `input_value=<the caller's field value>` (Measurement and
  Observation recording; a policy file's own entry), and an `OSError` /
  `json.JSONDecodeError` / `ImportError`'s text can carry more of a path,
  document or module than the raiser intended (`policy_source.py`,
  `registry.py`). The sharpest case: a rejected Measurement's message
  becomes the immutable `mutation.rejected` audit event verbatim, so the
  leak was permanent once written. `trellis.core.error_sanitize` gains four
  helpers — `describe_os_error`, `describe_json_error`,
  `describe_validation_error` (pydantic's `errors(include_input=False)`,
  never `str(exc)`), `describe_import_error` (a `ModuleNotFoundError` names
  the module that was not found; any other `ImportError` says the import
  from that module failed, since the module itself exists) — each naming
  only the exception's own structured fields, and the nine sites now build
  their message from one of these instead of the caught exception's
  `str()`. The eight REST routes that construct an `HTTPException` detail
  or response field directly from a `CommandResult.message` or a caught
  exception's `.message` — bypassing the `trellis_error_handler` middleware
  that already sanitizes an uncaught `TrellisError` — now wrap that value in
  `sanitize_error_message` too, which masks secret-shaped, SQL-shaped and
  long-token text; it is a deny-list, not a guarantee, so a handler that
  has not yet adopted a describe helper can still leak text that matches
  none of those shapes. The secret-pattern deny-list in
  `sanitize_error_message` now also matches a credential key wrapped in
  quotes (`"api_key": "..."`), the shape a JSON body or a repr'd mapping
  takes, which the unquoted `key\s*[=:]` pattern missed entirely. A new AST
  rule (`tests/unit/test_error_describe_not_quote_rule.py`, built on
  `tests/ast_rules.py`) flags any `TrellisError`-family raise inside an
  `except ... as name:` handler that interpolates `name` — or a local
  variable transitively bound from it — into its message by f-string,
  `str()`/`repr()`, `.format()` or `%`-formatting, and resolves the
  `TrellisError` family dynamically across modules rather than from a
  hardcoded list — `LLMRoutingError` subclasses `ConfigError` from
  `trellis.llm.routing`, outside `trellis/errors.py`, and a fixed list
  would have missed it silently.
  ([#829](https://github.com/ronsse/trellis-ai/pull/829))
- **A pack build's latency is now recorded, not hard-coded to zero.**
  `PackBuilder.build()` and `build_sectioned()` both constructed their
  `RetrievalReport` with `duration_ms=0` — one path as a literal, the other
  by never passing the field at all — so `PACK_ASSEMBLED` carried no timing
  key and health reporting had no latency signal: every row read zero,
  whatever the build actually cost. Both now time with
  `time.perf_counter()` from entry through strategy collection and
  budgeting (per-section budgets included on the sectioned path), snapshotted
  once just before section assembly — the cross-section dedup, annotation
  and per-`PackSection` report construction that follows — so every section
  reports the same window rather than its own loop iteration. Neither
  window covers advisory selection, the optional quality evaluator, or the
  event write, on either path; nothing in `src` reads the new key yet, so a
  p50/p95 health-report reader stays a follow-up, not shipped here.
  `_withhold_sectioned`, the pack-effect holdout's (#701) sectioned
  reconstruction path, had the same asymmetry `_withhold_flat` already
  avoided — a withheld sectioned pack's timing silently read back as `0`
  even though a real build happened — and now carries the real value
  through too. `duration_ms` is an additive key on both `PACK_ASSEMBLED`
  payloads; no schema or contract pins the payload key set other than
  `test_pack_holdout_seam.py`'s hand-read base snapshot, which is updated
  to expect it alongside the two holdout keys. Three CLI, API and retrieve
  tests that compared two separately-built packs' full payloads for
  equality (`test_pack_holdout_cli.py`, `test_pack_holdout_routes.py`,
  `test_pack_holdout_seam.py` itself) masked `duration_ms` before
  comparing, since it is now real elapsed time and two builds are not
  expected to cost the same.
  ([#832](https://github.com/ronsse/trellis-ai/pull/832))
- **`trellis admin migrate-provenance` exits `5` when any edge fails to
  migrate, and sanitizes the errors it reports on stdout.** A per-edge
  upsert failure was recorded in `report.errors`, but the command still
  exited `0`, and the raw exception text — including anything
  secret-shaped a store driver's exception carries — reached stdout and
  `--format json` unsanitized. The exit is now decided once, below the
  `--format` branch, from the same `report.errors` flag: `0` when empty,
  `5` otherwise. `--format json` gains a `status` field derived from that
  flag (`"ok"`, `"partial"` when at least one edge still migrated,
  `"error"` when none did); a dry run never writes, so it reports `"ok"`
  and exits `0`. The exception text in the per-edge failure line and in
  both store-error outputs now runs through `sanitize_error_message`,
  which passes an ordinary message through and replaces a leak-shaped one
  with a marker; the edge id and exception type stay, and the full
  exception still goes to the stderr log. This is
  a deliberate departure from `trellis_cli.exit_codes.batch_outcome`
  (#687, #730), which treats a batch as successful unless every command
  in it failed: here, one failed edge in an otherwise-clean
  10,000-edge scan still exits non-zero, because a corpus with even one
  row this command could not write is a state an operator needs to see,
  not one that nets out as a quiet partial success.
  ([#824](https://github.com/ronsse/trellis-ai/pull/824))
- **A broken embedder config is now loud once per cause, not once per
  document.** `run_embed_on_ingest` caught a failed `registry.embedding_fn`
  resolve (a bad `TRELLIS_EMBEDDING_FN`/`embeddings.provider` path, a
  missing provider extra, a missing API key — all config errors that fail
  every subsequent ingest identically) with `logger.exception`, so a
  misconfiguration logged a full traceback per ingested document. It now
  logs `embed_on_ingest_embedder_resolve_failed` at WARNING once per
  distinct `(error_type, setting)` per process, and the hook's returned
  `reason` carries only the exception's type name and, when the exception
  names one, the broken setting (e.g. `"ConfigError: embeddings.provider"`)
  — never the exception's message text, which can echo a credential (this
  resolve path never sees document content). The MCP http prewarm's
  `mcp_prewarm_optional_unavailable` warning now names `error_type` too,
  and its comment states each prewarmed component's own runtime posture
  instead of one blanket claim: an unresolvable `embedding_fn` raises at
  every retrieval call site until the setting is fixed; a broken
  `vector_store` degrades retrieval to keyword and graph (`semantic:
  misconfigured`); embed-on-ingest is fail-soft for an embedder resolve
  failure. Added a recovery runbook,
  [Playbook 15](docs/agent-guide/playbooks.md#playbook-15-recovering-from-a-broken-embedder-config):
  fix the setting, restart (the `embeddings:` block is read once, at
  `StoreRegistry` construction, so a running process can't see an edited
  config or environment), then run `trellis admin reindex-vectors` for
  documents that arrived while it was broken.
  ([#830](https://github.com/ronsse/trellis-ai/pull/830))
- **A broken `vector_store` resolve is now fail-soft too, like the embedder
  resolve #830 fixed above.** `run_embed_on_ingest` resolved
  `registry.knowledge.vector_store` with a bare
  `getattr(registry.knowledge, "vector_store", None)`: the default only
  absorbs `AttributeError`, so a vector backend that raises while
  instantiating (`ConfigError`, `BackendNotInstalledError`, a connection
  error) propagated straight out of the hook — called, unwrapped, by every
  caller (MCP `save_memory`, the mutate "soft" handler, corpus-sync ingest,
  CLI dbt-manifest ingest) *after* the document was already durably stored,
  so the write's own response failed for content that had, in fact, been
  saved, inviting a client retry of an already-stored write. The resolve is
  now wrapped the same way #830 wrapped the embedder's, returning
  `{"embedded": False, "reason": ...}` instead of raising. The dedup helper
  generalized to cover both: the WARNING event is renamed
  `embed_on_ingest_resolve_failed` (from
  `embed_on_ingest_embedder_resolve_failed`) and now carries a `component`
  field (`embedding_fn` or `vector_store`); the once-per-cause cache key is
  `(component, error_type, setting)`, not just `(error_type, setting)`, so
  an embedder and a vector store failing with the same shape (e.g. both a
  bare `RuntimeError` with no `setting`) log independently instead of one
  suppressing the other. Playbook 15 and the MCP prewarm comment updated to
  match.
  ([#834](https://github.com/ronsse/trellis-ai/pull/834))
- **#829 follow-up: the REST pre-validation 422s, `admin.py`'s learning-candidates
  read failure, and `CommandResult.message` on two more routes still quoted
  raw exception/message text.** Five sites built a 422 `detail` as
  `f"...: {exc}"` directly from a `model_validate`/`SectionRequest` failure,
  before the governed-mutation pipeline and its sanitized rejection path ever
  ran: `ingest.py`'s `ingest_trace` / `ingest_evidence`, `observations.py`'s
  `record_observation` / `record_measurement`, and `retrieve.py`'s
  `assemble_sectioned_pack`. All five now build the detail with
  `describe_validation_error`, same as the nine sites above.
  `admin.py`'s `_load_learning_candidates` built
  `_LearningCandidatesUnavailableError`'s message as `f"...: {exc}"` for an
  unreadable or malformed candidates file; it now uses `describe_os_error` /
  `describe_json_error`, falling back to the exception's type name.
  Separately, `CommandResult.message` reached a REST caller unsanitized
  through two paths #829 did not cover: `/commands/batch` (every result,
  including `FAILED`/`REJECTED`, via `_results.py`'s `command_response` —
  the one projection the `curate`, `extract` and `mutations` routers share)
  and `/ingest/bulk`'s three per-item `BulkItemResult` constructions (entity,
  edge, alias), neither of which went through `command_response`. Both now
  sanitize `message` through `sanitize_error_message`, but only when
  `status` is `FAILED` or `REJECTED`: a `SUCCESS`/`DUPLICATE` message only
  restates the caller's own request (a name, id, title or idempotency key),
  and wrapping it unconditionally would replace an ordinary long name, an
  email-named entity, or a digest idempotency key with the suppression
  marker, for no protective value. Fixing the shared
  `command_response` projection closes `/commands/batch` and, incidentally,
  `extract.py`'s identical unfiltered construction, in one change. The two
  `trellis_sdk` sites with the same `f"...: {exc}"` shape
  (`client.py`/`async_client.py`'s `record_feedback`) are left as-is:
  `trellis_sdk` has no dependency edge to `trellis` core to reach
  `error_sanitize` from (by the dual-mode local/remote design), and the
  exception there describes the SDK's own parse failure on a response its
  own trusted server just returned, not caller-supplied or server-internal
  text.
  ([#829](https://github.com/ronsse/trellis-ai/pull/829) follow-up)
- **Retrieval degrades, instead of failing, when the embedder fails to
  resolve.** `build_strategies` used to read `registry.embedding_fn` outside
  its own `try`, so the same raise #830 made quiet on ingest (a bad
  `TRELLIS_EMBEDDING_FN` / `embeddings.provider` path, a missing provider
  extra, a missing API key) still propagated uncaught out of every
  retrieval surface — REST `POST /packs` (and sectioned), MCP
  `get_context` / `get_sectioned_context`, and `trellis retrieve pack` all
  re-read that property directly and turned a healthy keyword+graph pack
  into a 409 / `INTERNAL_ERROR` / exit `5`. The embedder now resolves
  inside `build_strategies`'s own `try`, and the outcome
  (`BuildStrategiesResult.embedder_resolve_failure`) flows into
  `describe_axes` once, so none of the five surfaces re-read
  `registry.embedding_fn` to render it. **`build_strategies` now returns
  `BuildStrategiesResult`, a `NamedTuple`, instead of a bare
  `list[SearchStrategy]`** — existing callers take `.strategies` for the
  list they used to get back directly. A new axes state,
  `semantic: "embedder_failed"`, carries `embedder_error_type` and
  `embedder_setting` (the exception's type name and, when it names one,
  the broken setting — never its message) and a note pointing at
  `trellis admin reindex-vectors`, the same recovery step
  [Playbook 15](docs/agent-guide/playbooks.md#playbook-15-recovering-from-a-broken-embedder-config)
  documents. The failure is recorded as one semantic `StrategyFailure` in
  `PACK_ASSEMBLED` (tallied by `FailedStrategyReport`) but deliberately
  excluded from both the required-strategy and all-axes-failed checks
  below it, so a pack still raises `PackAssemblyError` when every
  remaining axis has also failed, and still degrades — not raises — when
  keyword or graph are healthy.
  ([#838](https://github.com/ronsse/trellis-ai/pull/838))

- **The packaged agent skills no longer teach calls the server rejects or
  ignores.** `record-after-task` showed `"source": "claude-code"` in both
  example traces; `source` is an enum (`agent | human | workflow | system`)
  and trace validation is all-or-nothing, so an agent that copied the example
  lost the whole trace. The skill now documents the trace schema as the server
  enforces it — the keys a step accepts, `result` as an object, artifacts in
  top-level `artifacts_produced`, `metadata` and `outcome.metrics` as the home
  for anything else — and adds grading packs by item id and saving environment
  facts with `save_knowledge`. `link-evidence` told the reader to pass a
  `save_memory` document id as `relates_to`, which creates no edge (documents
  are not graph nodes), and claimed `save_knowledge` updates an existing
  entity, which it does not: every call creates a node. It now stores the fact
  and its anchor in one `save_knowledge(content=..., relates_to=...)` call,
  uses `evidence_ref` for a document that already exists, and says to read the
  reply for `Edge created` or the `edge not created` warning.
  `retrieve-before-task` now covers retrieval after a pivot, after compaction
  (`refresh=True`), in dispatched subagents, and survey-then-fetch with
  `index=True` and `get_items`, and explains the `Withheld` line. All three
  skills move to version 1.1.0; an existing install picks them up with
  `trellis admin install-skills <scope> --force`.

- **A policy refusal exits `3` on every single-command `trellis curate`
  write, and `curate link` refuses like the rest.** A refused write exited
  `2`, whatever refused it. A policy refusal, by `deny` or `require_approval`,
  now exits `3` ("get approval, don't retry"), and any other refusal, such
  as the unattended-writer roster or a blank `--reason`, still exits `2`.
  `curate link` exited `1`, the code for a bug, on every refusal and
  failure, with `"status": "error"` and no `command_id`. It now exits `3`,
  `2` or `5` and reports `"rejected"` or `"failed"` with a `command_id`, as
  the other writes do, so a missing source or target is a `2`. `prune` with
  no criteria and `restore` with no ids answer `--format json` with
  `{"status": "error", "message": ...}`, a `restore --from-file` path the OS
  cannot read prints a message and exits `2` instead of a traceback, and invalid
  `entity --properties` JSON exits `2`, not `1`. A REJECTED `CommandResult`
  names its audit reason in `metadata["rejection_reason"]`. No REST or MCP
  response carries `metadata`, so neither changes. `curate promote-learning`
  is unchanged: it reports each candidate's outcome and exits `0` even when
  policy refuses every one.
  ([#681](https://github.com/ronsse/trellis-ai/pull/681))

- **Registry errors and warnings stop repeating config.yaml keys and URIs.**
  A key the backend does not accept, a DSN inside YAML flow braces included,
  was quoted by Python's `TypeError` (exit 1); it is now a `ConfigError`
  (exit 5). That refusal, the `registry_config_unknown_store_type` warning
  and the `${VAR}` refusal name a key only when it is shaped like one (a
  lowercase letter, then lowercase letters, digits, `_` or `-`, at most 30
  characters in all), and otherwise give its length, or its type when it is
  not a string. A malformed `dsn` or `uri` is named by its setting, without
  the URI or its scheme. At API startup, a `backend` written as a mapping or
  list is a `ConfigError` instead of a `TypeError` crash. The CLI turns off
  Typer's traceback locals, which Typer before 0.23 printed.
  ([#670](https://github.com/ronsse/trellis-ai/pull/670))

- **The CLI finds the stores `trellis admin init --data-dir PATH` made, and
  `admin init` repairs a missing stores directory.** Every CLI store command
  checked `$TRELLIS_DATA_DIR`, else the config dir's `data/`, for the stores
  directory, while the store registry reads `config.yaml`'s `data_dir`
  first. So after `init --data-dir PATH` each store command exited `1` with
  `Stores not initialized`, and the `trellis admin init` it advised found
  `config.yaml` and did nothing. The stores guard now checks the registry's
  directory and names it. `policy add` and the advisory commands write where
  the MCP server and REST API read, and `demo reset` wipes the directory the
  stores are in. For each, the directory differs from before only when
  `config.yaml`'s `data_dir` differs from `$TRELLIS_DATA_DIR` (else the
  config dir's `data/`). With `config.yaml` present, `admin init` recreates
  a missing `stores/` directory without touching the file, and its JSON
  adds `data_dir` and `stores_created`. A `config.yaml` the registry
  refuses now makes `admin init` without `--force`, `policy`, `demo reset`
  and `admin quickstart` exit `5` (was `0`).
  ([#666](https://github.com/ronsse/trellis-ai/pull/666))

- **`trellis curate entity`, `prune`, `restore`, `redact` and `link` show
  their warnings, as `label` already did.** Their output carried neither
  kind of warning a result holds: an `Enforcement.WARN` policy's verdict,
  or the note that the command's audit event was not recorded
  (`audit_event_not_recorded`). Without `-v`, nothing else on the CLI
  showed the policy's verdict. Each now prints a `Warning:` line per
  warning in text, and its JSON carries a `warnings` array on success,
  refusal and failure, `[]` when nothing warned. No exit code and no
  existing key changes. `link` now escapes the message it prints on a
  refusal or failure, as the other four already did, so an id or a policy
  condition containing `[/x]` prints instead of raising `MarkupError`
  before the warning.
  ([#665](https://github.com/ronsse/trellis-ai/pull/665))

- **`trellis worker curate --dry-run` records no finding and refuses
  `--reconcile-first`.** A dry run recorded `NoiseTagsApplied` and
  `LearningCandidatesReport` meta-trace findings for noise tags and review
  files it never wrote, and `--reconcile-first` emitted a
  `FEEDBACK_RECORDED` event per file-only feedback row under it. A dry run
  now records the meta-Activity of each stage it runs but no finding,
  `--dry-run --reconcile-first` exits 2 (preview the backfill with
  `trellis admin reconcile-feedback --log-dir DIR --dry-run`), and
  `--dry-run --no-meta-trace` writes nothing beyond the `write.rejected`
  event a degraded advisory file still emits. Live runs are unchanged.
  ([#663](https://github.com/ronsse/trellis-ai/pull/663))

- **`trellis extract refresh` prints one error when the stores are not
  initialized.** After the refusal on stderr, it printed a second, empty
  error on stdout: `Refresh failed: ` in text, and
  `{"status": "error", "error_type": "Exit", "message": ""}` under
  `--format json`. Stdout now stays empty, as it does for every command
  that needs the stores. The exit code is still `1`.
  ([#676](https://github.com/ronsse/trellis-ai/pull/676))

- **`admin health` and config parse errors stop printing config.yaml
  values.** `trellis admin health` printed a backend value that names no
  registered backend, a DSN written as a name included; it now reports
  `null` / `unknown backend (not checked)`. The registry's refusal of such
  a backend and its schema fingerprint no longer repeat it either. The
  config parse errors of the registry, `admin migrate-graph` and
  `worker tune` no longer quote the file: they give the parser's reason,
  with the line and column when it has them. A `TrellisConfig` validation
  error or a `worker tune` setting check no longer repeats the value. In
  the registry a top-level list or scalar, invalid UTF-8 or a tag that
  cannot construct is now a `ConfigError` (exit 5), not a traceback, and
  `admin migrate-graph` refuses a top-level list or scalar, invalid UTF-8,
  a directory, a path it lacks permission to reach or a file name too long
  with exit `2`, where it printed a traceback. For a symlink loop or a path
  through a regular file it gives the operating system's reason, where it
  said the file was not found.
  ([#662](https://github.com/ronsse/trellis-ai/pull/662),
  [#673](https://github.com/ronsse/trellis-ai/pull/673),
  [#677](https://github.com/ronsse/trellis-ai/pull/677))

- **The example curation workflow parses.** Two lines of stray markup
  followed the last step of
  `examples/integrations/github-actions/curation.yml`, so the copy that
  `docs/deployment/scheduled-curation.md` tells you to put in
  `.github/workflows/` was an invalid workflow. A test now parses every
  YAML file under `examples/`.
  ([#661](https://github.com/ronsse/trellis-ai/pull/661))

- **`trellis curate entity`, `promote`, `label` and `feedback` exit non-zero
  when a write is refused or fails, in both formats.** They exited `0`,
  and `curate entity` also printed "Entity created: None" with
  `"status": "ok"`, so the Neo4j guides' smoke check passed on a failed write.
  ([#660](https://github.com/ronsse/trellis-ai/pull/660))

- **`trellis worker tune --dry-run` writes nothing.** It persisted every
  proposal as `pending` and advanced the tuner cursor, although its help
  said "without mutating or emitting"; it never emitted events. The tuner
  now runs with `RuleTuner.run(persist=False)` on a dry run. To queue
  proposals for `trellis metrics promote`, run `worker tune` without
  `--dry-run` while auto-promote is off: that pass promotes nothing, and
  its JSON now reports `"dry_run": false` where it reported `true`.
  ([#659](https://github.com/ronsse/trellis-ai/pull/659),
  [#671](https://github.com/ronsse/trellis-ai/pull/671))

- **A store whose optional extra is missing is refused with its install
  command.** Opening a `postgres`, `pgvector`, `s3` or `neo4j` store without
  its dependencies raised `ModuleNotFoundError`, `ImportError`, or a
  `NameError` for the Neo4j driver, so a command that does not catch the
  error printed a traceback and exited `1`. `StoreRegistry` now raises
  `BackendNotInstalledError`, which names the extra to install, and such a
  command exits `5`. A command that catches it keeps its exit code, and the
  API server (`trellis serve`, `trellis-api`), the only opener of an `s3`
  store, still exits `3` at startup.
  ([#679](https://github.com/ronsse/trellis-ai/pull/679))

- **Error lines that print a caught exception keep the brackets in its
  text.** They passed that text through Rich markup, which deleted any
  `[word…]` and raised `MarkupError` on a stray `[/x]`.
  `trellis ingest trace` on an invalid trace now shows pydantic's
  `[type=missing, …]` detail, an install hint in such a line keeps its extra
  (`uv pip install -e ".[cloud]"`, not `-e "."`), and an input that quotes
  `[/x]`, such as a trace intent or a line of `learning_params.yaml`, prints
  its error where it printed a traceback. Thirty error lines across `admin`,
  `analyze`, `classify`, `curate`, `extract`, `ingest` and `worker` escape the
  text, and `tests/unit/test_rich_exception_markup_rule.py` fails the build on
  a new one. A message carried on a result object, such as `ingest trace`'s
  report of a failed write, still prints through markup.
  ([#680](https://github.com/ronsse/trellis-ai/pull/680))

- **An ArcadeDB graph store without the `neo4j` driver is refused before
  the registry calls the server.** Registry preparation created the database
  and migrated its schema over HTTP, and only then found the driver missing;
  with the server down it reported a connection error instead of the extra
  to install. It now checks for the driver first, as the constructor does.
  ([#682](https://github.com/ronsse/trellis-ai/pull/682))

- **A label on a node that does not exist is refused, not reported as
  done.** `label.add` and `label.remove` on a missing `target_id` returned
  success with the message `Node not found: <target_id>`, audited as a
  `mutation.executed` for a label never written. Both now raise a
  `ValidationError` with code `target_not_found`, as `link.create` does
  with `orphan_edge`: `trellis curate label`, MCP `execute_mutation` and
  REST `POST /api/v1/commands/batch` report `rejected`, audited as a
  `mutation.rejected` with that reason; the CLI exits `2`, not `0`, and a
  `stop_on_error` batch stops there. `feedback.record` and
  `precedent.promote` still accept an id that names nothing: a feedback
  target may be a trace or precedent id, so no one store can check it,
  and a promoted precedent lives in its own event.
  ([#683](https://github.com/ronsse/trellis-ai/pull/683))

- **Every `trellis ingest` command exits by the exit-code map.** A path that
  does not exist, a file `ingest trace`, `evidence`, `dbt-manifest` or
  `openlineage` cannot read or parse as JSON, and a trace or evidence file
  that fails its schema exited `1`; they now exit `2`, and `ingest trace`
  on a directory or an unreadable file prints an error, JSON under
  `--format json`, instead of a traceback. An `ingest trace` refusal
  exits `3` for a policy, `2` for any other reason and `5` for a failed
  write, as `trellis curate` does since #681; its payload is unchanged. A
  typed store or configuration error that stops `dbt-manifest` or
  `openlineage` exits by `exit_code_for` (`5` for a damaged `policies.json`),
  not `1`. The trace's intent and a refusal's message print verbatim: an
  intent quoting `[/x]` crashed the text output after the write, and
  bracketed text such as `[x]` was deleted from a refusal. The
  `--file` examples, an option `ingest trace` does not have, now pass the
  path positionally.
  ([#684](https://github.com/ronsse/trellis-ai/pull/684))

- **`trellis ingest dbt-manifest` and `openlineage` exit by the map when
  every write is refused, and an ingest path `stat` cannot read exits `2`.**
  Both batch commands printed "ingested" and exited `0` with no node or
  edge written. When every write is refused or fails they now exit the first
  one's code (`3` for a policy, `2` for another refusal, `5` for a failure)
  with `"status": "error"` and its message beside the counts; a batch that
  wrote anything still exits `0`. A path whose `stat` fails with `EACCES`
  or `ENAMETOOLONG` raised a traceback (exit `1`) in every `trellis ingest`
  command; it now exits `2` with the operating system's reason, and
  `ELOOP` or `ENOTDIR` no longer reads as "not found".
  ([#687](https://github.com/ronsse/trellis-ai/pull/687))

- **MCP `execute_mutation`'s `trace.ingest` targets its trace.** The
  `Command` it built carried no `target_id` or `target_type`, so a policy
  scoped `entity_type: trace` never matched it, and its
  `MUTATION_EXECUTED` / `MUTATION_REJECTED` event named no entity. A trace
  that validates now gets `target_type: "trace"` and its own id, as in
  `save_experience`, `trellis ingest trace` and `POST /api/v1/traces`. A
  trace that does not validate goes on untargeted, and the handler refuses
  it as before. Other operations are unchanged.
  ([#688](https://github.com/ronsse/trellis-ai/pull/688))

- **`POST /api/v1/traces` answers a refused trace with `400`.** A policy
  refusal (`REJECTED`) fell through to the success path: the route ran
  trace extraction (when enabled) on the trace it had not stored and
  answered `200` `{"status": "ok"}` with the unstored `trace_id`. It now
  answers `400` with the refusal's message before extraction, as
  `POST /api/v1/evidence` and the curate routes do. A failed write keeps
  its `409`.
  ([#690](https://github.com/ronsse/trellis-ai/pull/690))

- **A missing redaction or update target is refused, not failed.**
  `redaction.apply` and `entity.update` on an id that names no node raised
  `NotFoundError`, which the executor reports as a store failure: `trellis
  curate redact` exited `5`, and the audit event carried
  `status: "failed"` and no reason. Both now raise a `ValidationError`
  with code `target_not_found`, as `label.add` and `label.remove` do
  (#683): `trellis curate redact`, MCP `execute_mutation` and REST
  `POST /api/v1/commands/batch` report `rejected` with the message
  `Node not found: <id>`, audited with that reason, and the CLI exits `2`.
  Re-redacting an already-redacted id is refused the same way. A redaction
  that loses a concurrent purge between its read and its delete still
  fails.
  ([#691](https://github.com/ronsse/trellis-ai/pull/691))
- **Learning candidates written by the nightly curate reach the Review queue.**
  `trellis worker curate` and `trellis analyze learning-candidates`
  required `--output-dir`, and nothing tied it to the directory the API's
  Review queue reads, so a cron could write every night's candidates where
  the queue never looked: the queue answered `status: "ok"` with an empty
  list, and Submit a `409` that named no path. Both writers now default
  `--output-dir` to the directory the API reads
  (`TRELLIS_LEARNING_ARTIFACTS_DIR` when set, else `<data_dir>/learning`),
  through one resolver, `trellis.learning.resolve_learning_artifacts_dir`;
  an explicit flag still wins. `GET /api/v1/learning/candidates` names
  that directory in a new `artifacts_dir` field and, when there is nothing
  to serve, answers `status: "error"` with a `code` and a `hint` naming
  the missing path. `POST /api/v1/learning/promotions` answers `409` with
  `detail: {code, message, path}`, including for a malformed artifact,
  which it answered with a `500`. A cron that passes `--output-dir` must
  drop the flag, or name the same directory, to feed the queue.
  ([#693](https://github.com/ronsse/trellis-ai/pull/693))

- **On Postgres, graph reads through `get_subgraph` return node names and
  properties.** Since v0.4.0, `PostgresGraphStore.get_subgraph` left
  `document_ids` out of its node `SELECT`, so every later column landed one
  slot off: each node came back with empty `properties` and
  `document_ids`, shifted timestamps, and its traversal depth as
  `valid_to`. Every reader on Postgres lost node names: the UI graph view
  and `GET /api/v1/entities/{id}`, MCP `get_graph`, and graph-axis
  seeding, which rejected every alias-derived seed (it checks the node's
  current name) and served seeded graph items with empty excerpts. Those
  reads now return the whole node, **so packs served on Postgres
  deployments change**: alias seeds confirm, and seeded graph items carry
  their names and properties, which also changes their scores.
  `execute_node_query` read `SELECT *`, which on a `nodes` table created
  before v0.4.0 returns `document_ids` last and shifted the same way. Every
  node read now names its columns from one list, and a row whose width
  disagrees with that list raises instead of shifting. SQLite, Neo4j and
  ArcadeDB were not affected.
  ([#692](https://github.com/ronsse/trellis-ai/pull/692))

- **The UI graph page's type chips count every type, and its legend,
  colours and labels follow the data.** The chips counted only the first
  500 matches in type order, so when the type that sorts first had 500 or
  more nodes, it was the only chip offered. They now read a new
  `GET /api/v1/graph/search/facets`, which counts current nodes per stored
  `node_type` under the list's `q` through a new
  `GraphStore.count_nodes_by_type` on every backend, and the active chip
  follows the filter. The legend lists the types on the canvas
  with counts, and every entry hides its type; it listed ten fixed
  lowercase names, and an entry acted only when the canvas held a type
  matching one of them. A type's colour comes from its stored name: the
  sixteen canonical types have fixed colours and every other type a stable
  hashed one, where any type not spelled as one of those ten names was the
  accent indigo. Search group headers keep the stored case, so `concept`
  and `Concept` read apart, Activity labels are shortened with the full
  text on hover, and edge labels reach 5.25:1 contrast (from 2.41:1). A
  node's detail lists its `document_ids` as links that open each document
  in the Memories view. A node id reaches the search list's and the
  detail panel's click handlers as data, not inline JavaScript, so an id
  containing a quote no longer runs as script. `GET /api/v1/graph/search`
  also failed with a `500` on every SQLite store: a `sqlite3.Connection` is
  callable, so the route took it for the Postgres store. **Out-of-tree
  `GraphStore` backends must implement `count_nodes_by_type`**: the method
  is abstract, so a subclass without it no longer instantiates.
  ([#695](https://github.com/ronsse/trellis-ai/pull/695))

- **A label, entity update or retention write that loses to a redaction
  no longer brings the node back.** A `redaction.apply` that committed
  between `label.add`, `label.remove`, `entity.update`, `retention.prune`
  or `retention.restore` reading a node and writing its next version was
  undone: the node came back with its pre-redaction properties, and an
  `entity.update` that set a name bound its alias again. All five now
  write through `GraphStore.update_node_if_current` against the version
  they read. A node purged in between is refused as a missing one is
  (`rejected`, reason `target_not_found`, no `LABEL_*` or `ENTITY_UPDATED`
  event and no alias); the retention verbs count it as skipped (`skipped`,
  and restore's `skipped_ids`). A version that another write replaced in
  between is re-read and the change applied again, so none of the five
  overwrites a write that landed after its read (writers that still call
  `upsert_node` are not checked). After five such attempts the command
  fails, and a retention run that fails part-way still emits
  `RETENTION_PRUNED` or `RETENTION_RESTORED` for what it wrote first.
  `label.add` and `label.remove` also carry the node's `document_ids`
  forward, where they wrote every new version with none.
  ([#698](https://github.com/ronsse/trellis-ai/pull/698))
- **`delete_node` also removes a version written by a write it waited on,
  on Postgres and Neo4j.** A purge whose delete waited on a concurrent
  write's lock missed the version that write added, so the node, one of its
  edges or one of its aliases kept a current version while `delete_node`
  returned `True`. Each delete now repeats inside the same transaction
  until it removes nothing. ArcadeDB was not affected: the purge's commit
  conflicts with the write, and the driver re-runs the purge. A new edge or
  alias row whose writer touched nothing the purge holds can still commit
  after the purge's last delete, and a writer that still calls
  `upsert_node` after the purge re-creates the node (the handlers that
  write through `update_node_if_current` refuse a purged node).
  ([#699](https://github.com/ronsse/trellis-ai/pull/699))

- **A quote in an id no longer runs as script on the UI page.** Thirteen
  handlers took their id through inline JavaScript: Review's Approve,
  Reject, Confirm approve, Draft ADR, Copy and Download, the Traces,
  Memories, Events and Packs rows, the trace detail's evidence links, the
  Precedents entity link and Inspect pack. `escHtml` escaped `&`, `<` and
  `>` but not quotes, and the browser decodes an attribute before it runs
  an inline handler, so an agent-written trace, document or entity id
  containing `'` ran as script on a click, and one containing `"` added
  its own handler to the element. A template now names the function in
  `data-action` and carries the id in `data-id`, and one listener makes
  the call. `escHtml` now encodes quotes as well (next entry), so a `"`
  cannot end any other attribute that interpolates an id, such as the
  Memories and Events rows' `title`.
  ([#700](https://github.com/ronsse/trellis-ai/pull/700))
- **A `"` in an agent-written value no longer adds attributes on the UI
  page.** `escHtml` encoded `&`, `<` and `>` but not quotes, and 27
  attributes, among them the table cells' `title`, the Review page's
  element ids and the filter options' `value`, took its output between
  double quotes. A `"` in an id, intent, domain, tag or document text
  ended the attribute and the rest of the value became attributes of its
  own, such as an `onmouseover` handler that ran as script on hover.
  `escHtml` now encodes `"` and `'`, and every attribute value read from
  the API goes through it. The graph search results now cut an id before
  escaping it, so the cut no longer splits an entity.
  ([#703](https://github.com/ronsse/trellis-ai/pull/703))

- **A Postgres purge that cannot finish fails the redaction instead of
  escaping as a database error.** When PostgreSQL aborted a `delete_node`
  as a deadlock victim, which happens when it and another purge or a writer
  lock the same rows in opposite orders, psycopg's `DeadlockDetected` was
  not a `TrellisError` and escaped `MutationExecutor`:
  `trellis curate redact` exited `1` with a traceback and no JSON,
  `POST /api/v1/commands/batch` answered `500`, and no `MUTATION_REJECTED`
  event was written. The abort rolls the purge back whole, so a purge
  aborted as a deadlock victim or on a serialization failure now runs
  again, up to three attempts in all; one that then finds the node already
  purged returns `False`, so the redaction fails as the loser of a race
  without a deadlock does. A purge aborted on every attempt, or stopped by
  any other database error, raises `StoreError` naming the node, so the
  redaction is `failed` (exit `5` in both formats) and audited. The other
  Postgres graph writes still raise psycopg's own errors.
  ([#702](https://github.com/ronsse/trellis-ai/pull/702))
- **A withheld pack's would-be pack reaches `admin` callers only.**
  On `GET /api/v1/events` and `GET /api/v1/packs/{pack_id}`, a caller
  without `admin` reads a withheld pack's `PACK_ASSEMBLED` row without
  `holdout_items`, `holdout_sections` and `holdout_advisory_ids`;
  `holdout` and `holdout_rate` stay. Admin keys and the shared secret
  read it whole, as does every caller in auth mode `off` and an
  anonymous one in `optional`. Serve attribution also drops feedback
  naming a withheld pack whose row falls before its window or past its
  scan cap. `TRELLIS_PACK_HOLDOUT_RATE="-0"` records `0.0`, not `-0.0`.
  ([#705](https://github.com/ronsse/trellis-ai/pull/705))

- **The trace detail's evidence entries link to what can show them.** Each
  entry linked to `/entities/` followed by the evidence ref as JSON,
  because an `EvidenceRef` holds only `evidence_id` and `role`, and every
  click answered 404. `GET /api/v1/traces/{trace_id}` now returns
  `evidence_links`, naming for each ref the document that holds its
  evidence record or, failing that, the `evidence:<id>` graph node that
  trace extraction writes. The entry opens that document in Memories or
  that node in Graph. A ref with neither, as when nothing ingested its
  evidence and trace extraction is off (the default), shows its evidence id
  as text. A knowledge store that cannot be read costs the links, not the
  trace: `evidence_links` is then `null`.
  ([#706](https://github.com/ronsse/trellis-ai/pull/706))
- **On Neo4j, the loser of two concurrent purges of one node fails.**
  `GraphStore.delete_node` returned `True` to both purges, because a
  `DETACH DELETE` that waited on the other purge's lock still counted the
  rows it had matched before the wait. Both redactions reported `success`
  and each wrote a `REDACTION_APPLIED` event. The Bolt purge now locks the
  node's rows before it counts, so the purge that waited finds nothing and
  returns `False`, and its redaction is `failed` with no second
  `REDACTION_APPLIED`, as on Postgres and ArcadeDB. A version a writer
  creates after one of the purges has taken its locks can still be counted
  by both.
  ([#709](https://github.com/ronsse/trellis-ai/pull/709))

- **`trellis analyze holdout` prints every figure the pre-registration
  re-measures, and its PR base rate is the served arm's.** The descriptive
  block gives the largest parent session's share of eligible tasks
  (`top_parent_share`), the MDE at 30, 60 and 90 days (`mde_by_horizon`, t
  at `N - 2` degrees of freedom), the N a 10% effect needs
  (`n_for_10pct_effect`) and main sessions with their sub-agent tasks rolled
  up (`sessions`). A figure the rows cannot give reads "not measurable:
  <reason>" in text and is `null` with its reason in JSON. `pr_base_rate`
  becomes `pr_base_rate_served`, over the served arm only.
  `between_parent_share` is bias-adjusted (epsilon-squared, floored at 0),
  so it never reads above raw eta-squared. The unfinished-tasks note names
  the sweep it checks for, and the funnel counts eligible tasks with an
  unparsed pack id. The inferential statistics are unchanged.
  ([#707](https://github.com/ronsse/trellis-ai/pull/707))

- **`GET /api/v1/graph/search` answers on Neo4j and ArcadeDB.** The route
  picked its SQL by probing the store's private `_conn`, so on either Bolt
  store every request answered `500`. It now calls a new
  `GraphStore.search_nodes`, which returns one page of matching current
  nodes and how many match, natively on SQLite, PostgreSQL and the shared
  Bolt store. Its count equals `count_nodes_by_type` for the same `q`, so
  the graph page's type chips sum to the list's total on every backend. On
  Neo4j and ArcadeDB `q` is a plain substring in any case, so `%` and `_`
  are literal there; SQLite and PostgreSQL answer as before. **Out-of-tree
  `GraphStore` backends must implement `search_nodes`**: the method is
  abstract, so a subclass without it no longer instantiates.
  ([#708](https://github.com/ronsse/trellis-ai/pull/708))

- **Trace extraction mints no graph node for an evidence ref with an empty
  `evidence_id`.** Every such ref of every trace became the one node
  `evidence:`, with a `used` edge from each trace, so unrelated traces were
  graph neighbours through it. The ref is now skipped, writing neither node
  nor edge, and the extractor logs `trace_extraction_evidence_id_empty` at
  info. The schema strips whitespace, so a whitespace-only id is skipped
  too. The schema still accepts the ref, so stored traces load unchanged,
  and an `evidence:` node already in a graph stays until it is removed.
  ([#712](https://github.com/ronsse/trellis-ai/pull/712))
- **A Bolt purge that cannot finish fails the redaction instead of
  escaping as a driver error.** On Neo4j and ArcadeDB, an error the neo4j
  driver raised during `delete_node`, such as a lost connection or a
  server `ClientError`, was not a `TrellisError` and escaped
  `MutationExecutor`: `trellis curate redact` exited `1` with a traceback
  and no JSON, and no `MUTATION_REJECTED` event was written. The driver
  still runs the purge again on an error it can retry. When it gives up,
  or the error is one it does not retry, the purge raises `StoreError`
  naming the node and the error's type, without the server's message, so
  the redaction is `failed` (exit `5` in both formats) and audited. A
  connection lost while the commit was outstanding (`IncompleteCommit`)
  is reported as an unknown outcome, because the purge may have
  committed. The other Bolt graph writes still raise the driver's own
  errors, as do the Bolt calls a redaction makes before its purge, such
  as its reads.
  ([#713](https://github.com/ronsse/trellis-ai/pull/713))
- **Trace extraction mints no graph node for an empty `artifact_id`.** Such a
  ref, including a whitespace-only one, gets no node or edge and is logged at
  info as `trace_extraction_artifact_id_empty`, so unrelated traces are no
  longer neighbours through the node `artifact:`. An existing one stays.
  ([#715](https://github.com/ronsse/trellis-ai/pull/715))
- **`GET /api/v1/graph/search` pages no longer skip or repeat rows that
  tie.** The route pages with `LIMIT`/`OFFSET`, and on PostgreSQL rows that
  tie on the sort key had no stable order between queries, so walking every
  page never showed some nodes and showed others twice. `search_nodes` now
  breaks ties by `node_id`, in the direction of the sort, on every backend,
  so while the graph does not change each match appears once and a
  descending walk is the ascending one reversed. A page holding ties can
  differ from the same request before this change, on every backend except
  for a `created_at` sort on Neo4j and ArcadeDB, which already broke ties
  this way.
  ([#714](https://github.com/ronsse/trellis-ai/pull/714))
- **A trace with a blank `trace_id` is refused.** An empty or whitespace-only
  id is rejected as `trace_id_empty` and nothing is stored:
  `POST /api/v1/traces` answers 400, `trellis ingest trace` exits `2`, and
  MCP `save_experience` raises the refusal. Omit the id to have one
  generated. A trace already stored under `""` stays.
  ([#717](https://github.com/ronsse/trellis-ai/pull/717))
- **A typed handler failure is logged without its chained traceback.**
  `handler_typed_error` is logged without a traceback, so the stderr log
  of the CLI, the MCP server and the API no longer prints the driver error
  that a Postgres or Bolt purge chains to its `StoreError`, whose server
  text can include query text and values. The line gains the exception's
  message as `error`, beside its type, the command id and the operation.
  `handler_failed_unexpected` keeps its traceback; the `failed` result and
  the `MUTATION_REJECTED` event are unchanged.
  ([#718](https://github.com/ronsse/trellis-ai/pull/718))
- **On Neo4j and ArcadeDB, a node with two current rows reads as one
  version.** Concurrent writers can leave a node two current rows, and
  `get_node`, `search_nodes` and `count_nodes_by_type` did not agree on
  which one is the node: an ascending and a descending search could show
  different versions, a `node_type` filter could list the node under both
  types, and the graph page's type chips could sum past the list's total.
  All three now show the row with the later `valid_from`, or the greater
  `version_id` between equal stamps, and a search matches only the name of
  the version shown. The race itself is unchanged, as are
  `get_nodes_bulk`, `query` and `get_subgraph`.
  ([#719](https://github.com/ronsse/trellis-ai/pull/719))
- **A refused or failed command no longer uses up its idempotency key.**
  Only a command whose handler succeeded makes its key answer `duplicate`,
  from the executor's in-process cache or from the event log. A command
  that is `rejected` or `failed` leaves its key free, so a corrected retry
  under the same key runs, including one later in the same
  `POST /api/v1/commands/batch` or `POST /api/v1/ingest/bulk` request,
  each of which runs on one executor.
  ([#721](https://github.com/ronsse/trellis-ai/pull/721))
- **A trace submitted under a stored `trace_id` is no longer extracted onto
  the stored trace.** Such a submission stores nothing, since traces are
  immutable, but with `TRELLIS_ENABLE_TRACE_EXTRACTION` on the three ingest
  surfaces still extracted it, attaching its agent and artifacts to the
  stored trace's `trace:<id>` node. They now skip extraction for an id the
  trace store already holds and say so, still succeeding:
  `POST /api/v1/traces` and `trellis ingest trace --format json` answer
  `"already_ingested": true`, and the CLI text and MCP `save_experience`
  reply `Trace already ingested: <id>`. Re-extract a stored trace with
  `trellis extract traces`. Nodes and edges already attached stay.
  ([#720](https://github.com/ronsse/trellis-ai/pull/720))
- **The agent guide names every path behind the `rejected` and `failed`
  command statuses.** `schemas.md` credited `rejected` to the policy gate
  alone. `operations.md` now says the trace-extraction `failed` count
  covers both statuses. The `API_MINOR` comment and `surfaces.md` state the
  rule the repo follows: the minor moves with `SDK_API_MINOR` when the SDK
  comes to rely on an addition, not on every new optional field.
  ([#722](https://github.com/ronsse/trellis-ai/pull/722))
- **On Neo4j and ArcadeDB, a write heals a node with two current rows.**
  `upsert_node` and `upsert_nodes_bulk` over such a node failed the
  `version_id` unique constraint and left both rows current, so every
  later upsert of the node failed too. `update_node_if_current` closed only
  the row its token named, so the node kept two current rows, and it
  raised when both rows had the same `valid_from`. All three now close
  every current row and create one version, which carries `created_at`
  over from the row `get_node` shows, and `update_node_if_current`
  compares its token with that row, so a token from the hidden row is
  refused. The race that leaves the two rows is unchanged.
  ([#723](https://github.com/ronsse/trellis-ai/pull/723))
- **A Neo4j or ArcadeDB store that is down fails a redaction without the
  server's text.** Opening a Neo4j or ArcadeDB graph store, or a Neo4j
  vector store, runs schema statements, and a driver error there, such as
  an unreachable server or refused credentials, escaped
  `MutationExecutor`: `trellis curate redact` exited `1` with a traceback
  and no JSON, and no `MUTATION_REJECTED` event was written. ArcadeDB's
  HTTP calls (database creation, the edge-schema migration and every
  ArcadeDB vector statement) raised urllib's error, or a `RuntimeError`
  holding the server's reply and the command or URL, and that text reached
  the failed redaction's result and its `MUTATION_REJECTED` event; a reply
  that was not HTTP escaped. Each now raises `StoreError` naming the
  operation and the HTTP status or the error's type, chained to the error
  where there is one, so the redaction is `failed` (exit `5` in both
  formats) and audited without the text. Other commands that open such a
  store, such as `trellis admin graph-health`, exit `5` with the error
  envelope instead of a traceback, and `StoreRegistry.validate` and API
  startup report the failure the same way; the
  `TRELLIS_VALIDATE_CONNECTIVITY` check still prints the driver's text.
  ([#724](https://github.com/ronsse/trellis-ai/pull/724))
- **A SQLite error inside a governed write fails the command instead of
  escaping it.** A `sqlite3.Error` from a SQLite store, such as for a locked
  or read-only database file, answers `failed` with one `mutation.rejected`
  event: `trellis curate entity --format json` prints its JSON payload and
  exits `5` instead of a traceback and `1`, and `POST /api/v1/entities`
  answers `400` instead of `500`. A SQLite event log that cannot write the
  audit event leaves the `audit_event_not_recorded` warning on the result,
  as a `StoreError` from it already did, instead of raising.
  ([#725](https://github.com/ronsse/trellis-ai/pull/725))
- **A Bolt purge that loses its connection during the commit reads back
  whether it committed.** On Neo4j and ArcadeDB, `delete_node` reported a
  connection lost while its commit was outstanding (`IncompleteCommit`) as
  an unknown outcome, so a purge that had committed still failed the
  redaction: the audit held `MUTATION_REJECTED` and no
  `REDACTION_APPLIED`, and running the redaction again answered
  `target_not_found`. The purge now reads the node's `Node` rows back in a
  new session. With none left it returns as it would have without the
  error, so the redaction is applied and audited; with a row left the
  redaction fails as any other failed purge does. When that read fails
  too, the outcome is still reported as unknown.
  ([#727](https://github.com/ronsse/trellis-ai/pull/727))
- **On Neo4j and ArcadeDB, the graph store's bulk, subgraph and listing
  reads show one version of a node with two current rows.**
  `get_nodes_bulk`, and so `get_subgraph`, `query` and
  `execute_node_query` returned both rows of such a node, so a listing's
  `limit` counted the node twice and a type, doc-link or property filter
  could match the row `get_node` hides. They now return the row
  `get_node` shows, once, now or `as_of` an instant both rows are valid;
  a `limit` counts nodes and a filter judges the row shown. A listing
  filtered on a node field now reads every current row of each node
  passing it: on Neo4j at 5,000 nodes that costs 2.5x to 3x for a filter
  most nodes pass. The race that leaves the two rows is unchanged, as are
  edges written to such a node.
  ([#726](https://github.com/ronsse/trellis-ai/pull/726))
- **A SQLite graph or vector filter key is bound as a parameter instead of
  running as SQL, and names one flat key, as written.** The SQLite graph
  store's `query(properties=...)` and `properties.<key>` query filters, on
  nodes and edges, and the SQLite vector store's `query(filters=...)` spliced
  the key into SQL text as a JSON path, so a `'` in it closed the literal: one
  such key matched every row and another raised `sqlite3.OperationalError`.
  They now bind the key's JSON path, `$."<key>"`, as a statement parameter, so
  no part of a key is SQL text. A key the other backends filter on now filters
  on SQLite too, as one flat object key: `a.b` names the key `a.b`, which
  SQLite alone read as `b` inside `a`, and a space, `'`, `"`, `\`, `[` or
  non-ASCII letter is part of the key. A key holding a NUL character raises
  `ValueError`, since no SQLite JSON path names it, and before SQLite 3.45 a
  key holding `"` matches no row. `GraphStore.query` and `VectorStore.query`
  state the rule, and both contract suites pin it on every backend but the
  Neo4j vector store, whose query the CI image cannot parse. No REST, MCP,
  SDK or CLI route passes a caller-chosen key to these filters.
  ([#729](https://github.com/ronsse/trellis-ai/pull/729),
  [#735](https://github.com/ronsse/trellis-ai/pull/735))
- **A keyed command whose idempotency check cannot read the event log
  fails instead of escaping.** A `TrellisError` or `sqlite3.Error` from
  the executor's read of the event log for a command's idempotency key,
  such as for a malformed event row, answers `failed` with the message
  `Idempotency check failed: <exception type>` and one `mutation.rejected`
  event with `reason: idempotency_check_failed`, and the handler does not
  run. `trellis admin backfill-name-aliases --format json` prints its JSON
  payload and exits `5` instead of a traceback and `1`, and
  `POST /api/v1/commands/batch` answers `200` with the command `failed`
  instead of `500`. The key is not recorded, so a retry runs once the log
  can be read.
  ([#728](https://github.com/ronsse/trellis-ai/pull/728))
- **`trellis extract traces` and `extract refresh` report what their batch
  answered.** Both discarded the results of the governed batch they ran: a
  backfill whose every write was refused printed `"status": "backfilled"`
  and "Extracted N entities" and exited `0`, and a refused refresh read as
  unchanged and exited `0`. Both now count the results by status
  (`succeeded`, `failed`, `rejected`, `duplicates`) in JSON and text, the
  text names the failure count and the first failure's message, and
  `extract traces` labels its totals as drafts. A run whose every command
  is refused or fails exits by the first one (`3` for a policy, `2` for
  another refusal, `5` for a failure) with `"status": "error"` and that
  failure's `message`, as `trellis ingest dbt-manifest` does; a run that
  wrote anything still exits `0`. A dry run's JSON and exit are unchanged.
  The text output prints a trace's domain and a refresh diff's entity type,
  keys and values verbatim, instead of deleting bracketed text or exiting
  `1` on a closing tag such as `[/x]`.
  ([#730](https://github.com/ronsse/trellis-ai/pull/730))
- **A Postgres graph filter on a property key holding `%` filters on that
  key.** The Postgres graph store's `contains` and range (`lt`, `lte`,
  `gt`, `gte`) `properties.<key>` query filters, on nodes and edges,
  spliced the key into the statement as a quoted literal, and psycopg read
  a `%` in it as placeholder syntax: a key such as `a%b` raised
  `psycopg.ProgrammingError`, and a key such as `a%%b` read the property
  `a%b` and returned the wrong rows. Both filters now bind the key
  as a parameter, as the store's other property filters already did. Plain
  keys and keys holding `'` return the same rows as before.
  ([#731](https://github.com/ronsse/trellis-ai/pull/731))
- **On Neo4j and ArcadeDB, an edge written from or to a node with two
  current rows gets one version.** `upsert_edge` and `upsert_edges_bulk`
  created the edge once per current row of each endpoint, so such a node
  left two current versions of the edge, `get_edges` returned it twice, and
  `upsert_edge` raised the driver's "found multiple" warning. Both now
  attach the new version to the row `get_node` shows for each endpoint. An
  edge version already current on the hidden row, such as one written
  before this fix, stays current, and the race that leaves the two rows is
  unchanged. Writes between nodes with one current row are unchanged.
  ([#732](https://github.com/ronsse/trellis-ai/pull/732))
- **A Postgres event log's driver errors are raised as `StoreError`, and a
  failed SQLite event-log append no longer holds the write lock.**
  `PostgresEventLog.append`, `has_idempotency_key`, `get_events` and
  `count` let a psycopg error escape, such as a `PoolTimeout` taking a
  connection or an `OperationalError` from a statement, so a keyed command
  raised out of `MutationExecutor.execute` instead of failing closed and an
  unkeyed one raised after its handler had written. They now raise
  `StoreError` with the message `Event log <method> failed: <exception
  type>`, leaving out the server's text: a keyed command answers `failed`
  with `Idempotency check failed: StoreError`, and an unkeyed one reports
  its write with a warning that its audit event is missing. A handler's
  own event write fails the same way, so a trace ingest whose event
  cannot be written answers `failed` with `Execution failed: Event log
  append failed: <exception type>`, and `POST /api/v1/traces` answers `409`
  instead of `500`, with the trace written either way.
  `GET /api/v1/events` answers `500` with `code: store_error` instead of
  `internal_error`, and `trellis analyze health --format json` prints a
  JSON error payload and exits `5` instead of a traceback and `1`.
  `SQLiteEventLog.append` now rolls back an INSERT that fails, such as on a
  duplicate `event_id`. The transaction had stayed open, so every other
  connection's write to that database waited out its 10-second busy
  timeout and failed with `database is locked` until the connection's next
  commit.
  ([#733](https://github.com/ronsse/trellis-ai/pull/733))
- **Two error log lines no longer print a driver's text.**
  `api_trellis_error`, the REST API's line for a typed Trellis failure, and
  `audit_emit_failed`, the executor's line for an audit event it could not
  write, carry the exception's type and, when Trellis wrote it, its message
  under `error`, instead of a traceback. A traceback prints the exception's
  chain: the driver exception a type-only `StoreError` is chained from, whose
  text can carry query text and values (#702, #713), and for an emit inside
  an `except` block, the failure it was auditing. An untyped failure that
  reaches the API's catch-all still logs its traceback; response bodies and
  command results are unchanged.
  ([#734](https://github.com/ronsse/trellis-ai/pull/734))
- **A graph search for text holding `%`, `_` or `\` matches that text
  literally on SQLite and Postgres.** `GET /graph/search`'s `q`, and the
  facet counts under it, reach the graph store's `search_nodes` and
  `count_nodes_by_type`, which the SQLite and Postgres stores matched as a
  `LIKE` / `ILIKE` pattern: `%` and `_` were wildcards, so `q=a_b` also
  listed a node named `axb` and `q=%` listed every node, and on Postgres a
  backslash escaped the next character, so `back\slash` found `backslash`
  and not itself. Both stores now escape the three characters and name `\`
  as the `ESCAPE` character, so they match as the Neo4j and ArcadeDB stores
  already did. ([#737](https://github.com/ronsse/trellis-ai/pull/737))
- **A partial `trellis extract traces` or `extract refresh` run names its
  first failure in JSON, as its text does.** The JSON of a run with some
  writes refused or failed carries the first one's sanitized `message` beside
  `"status": "backfilled"` or `"refreshed"`; it named a failure only when
  every write was refused or failed. Exit codes are unchanged. The batch rule
  these two share with `trellis ingest dbt-manifest` and `openlineage` is now
  one function, `trellis_cli.exit_codes.batch_outcome`, rather than a copy in
  each module, and those commands' output is otherwise unchanged.
  ([#736](https://github.com/ronsse/trellis-ai/pull/736))
- **`upsert_nodes_bulk` refuses a `node_id` given twice in one call.** On
  Neo4j and ArcadeDB every occurrence that did not match the node's stored
  version wrote a version of its own, so two such occurrences left the node
  with two current rows. On SQLite and Postgres it failed the
  one-current-row unique index with `sqlite3.IntegrityError` or psycopg's
  `UniqueViolation`, and SQLite kept the batch's writes before the failing
  row pending on its connection, so the store's next commit saved them.
  Every backend now raises `ValueError` naming the second occurrence's
  index before it writes anything, as `upsert_edges_bulk` does for a
  repeated edge. A call that names each `node_id` once is unchanged.
  ([#738](https://github.com/ronsse/trellis-ai/pull/738))
- **A failed SQLite trace, API key, parameter or outcome write no longer
  holds the write lock, and a failed outcome batch writes none of its
  rows.** `SQLiteTraceStore.append`, `SQLiteApiKeyStore.create`,
  `SQLiteParameterStore.put`, `SQLiteOutcomeStore.append` and
  `SQLiteOutcomeStore.append_many` now roll back an INSERT that fails, such
  as on a duplicate id, as `SQLiteEventLog.append` does. The transaction
  had stayed open, so every other connection's write to that database
  waited out its 10-second busy timeout and failed with `database is
  locked` until the connection's next commit, and that commit wrote the
  rows a failed `append_many` had inserted before the duplicate. The
  errors raised are unchanged.
  ([#739](https://github.com/ronsse/trellis-ai/pull/739))
- **The warning for a missing audit event names a driver's exception by its
  type alone.** When a command's audit event cannot be written, its result
  carries an `audit_event_not_recorded` warning, which REST, MCP and the CLI
  return to the caller. A raw driver error, such as the `sqlite3.Error` the
  SQLite event log raises, is named by its type, `(IntegrityError)` instead
  of `(IntegrityError: <driver text>)`, as the `audit_emit_failed` log line
  names it, because a driver's text can carry query text and values. A
  Trellis error, such as the type-only `StoreError` the Postgres event log
  raises, keeps its message, and the warning's prefix, the rest of its text
  and every status are unchanged.
  ([#740](https://github.com/ronsse/trellis-ai/pull/740))
- **A failure inside `trellis extract traces`' per-trace loop is reported,
  not left as a traceback.** An untyped exception from extracting a trace,
  reconciling its node roles or executing its batch, such as a database
  driver error the executor does not turn into a result, left the CLI as a
  Python traceback with nothing on stdout, so a `--format json` caller had
  no JSON to parse. The loop now reports it as `extract refresh` reports
  its run: the sanitized error payload in JSON or `Trace backfill failed:`
  and the message in text, then exit `1`, as before. A `TrellisError`
  still reaches the root boundary and exits by its type, and batches
  already written for earlier traces stay written.
  ([#742](https://github.com/ronsse/trellis-ai/pull/742))
- **A validation error that echoes `NaN` or `Infinity` from the request
  body answers 422, not 500; `POST /api/v1/feedback` and `trellis curate
  feedback` hold `rating` to 0.0–1.0, and `Measurement` refuses NaN.**
  Python's `json` module parses both bare tokens, and FastAPI's default 422
  echoes the rejected value back, which Starlette cannot render, so a
  validation error echoing one answered `500 internal_error` and logged a
  traceback. The API's 422 handler now writes a non-finite number as its
  token and is otherwise FastAPI's own, byte for byte. `POST
  /api/v1/feedback` holds `rating` to 0.0–1.0 inclusive, as `POST
  /api/v1/packs/{pack_id}/feedback` and the MCP tool already did, and
  `trellis curate feedback` refuses anything else, NaN included, with exit
  2. `Measurement.metric_value` refuses NaN, so `measurement.record`
  refuses it from every surface; `Infinity` is still accepted.
  ([#741](https://github.com/ronsse/trellis-ai/pull/741))
- **A command missing a required arg is refused, not failed.**
  `MutationExecutor`'s Stage 1 arg check audited its refusal as
  `mutation.rejected` with reason `validate` but returned `FAILED` with no
  `rejection_reason`, so `POST /api/v1/commands/batch` counted a caller's
  malformed command under `failed` (HTTP 200 either way), MCP
  `execute_mutation` answered `"status": "failed"`, and `refusal_exit_code`
  mapped the result to `5`. It now returns `REJECTED` with
  `metadata["rejection_reason"] = "validate"`, as Stage 1's `immutable_core`
  refusal already does, so the batch counts it under `rejected`, MCP answers
  `"rejected"` and the exit code is `2`. Its message, audit event and
  warnings are unchanged. No CLI command builds such a command today.
  ([#744](https://github.com/ronsse/trellis-ai/pull/744))
- **A failed SQLite graph, document, vector, tuner-state or API-key revoke
  write no longer holds the write lock or saves part of itself.**
  `SQLiteGraphStore.upsert_node`, `upsert_nodes_bulk`, `upsert_alias`,
  `upsert_edge`, `upsert_edges_bulk`, `delete_node` and `delete_edge`,
  `SQLiteDocumentStore.put` and `delete`, `SQLiteVectorStore.upsert` and
  `delete`, `SQLiteTunerStateStore.put_proposal`, `update_status` and
  `set_cursor`, and `SQLiteApiKeyStore.revoke` now roll back a write that
  fails, as the writes fixed in #739 do. Until the store's next commit,
  other connections' writes failed with `database is locked`, and that
  commit saved the failed call's earlier statements, such as a version's
  close without its replacement or a document without its full-text row.
  `commit=False` writes and the errors raised are unchanged.
  ([#745](https://github.com/ronsse/trellis-ai/pull/745))
- **The error sanitizer suppresses PostgreSQL row values.** psycopg's text
  for a constraint violation ends in a `DETAIL` line that quotes the row:
  `Key (name)=(value) already exists.` for a unique, foreign key or
  exclusion violation, and `Failing row contains (...).` for a NOT NULL or
  CHECK violation. No leak heuristic matched either shape, so a psycopg
  error that reached `sanitize_error_message`, such as through a CLI
  command's `--format json` error payload, carried the values verbatim.
  Such text is now replaced with the sanitizer's static marker. The
  marker, the truncation, the payload shape and every caller are
  unchanged.
  ([#747](https://github.com/ronsse/trellis-ai/pull/747))
- **Neo4j and ArcadeDB `upsert_edges_bulk` refuses a row whose endpoint
  stops being current during the call.** The method checks that every
  source and target is current, then writes the batch in a second round
  trip. A row whose endpoint stopped being current between the two, as
  when another writer deletes it, wrote nothing and came back as `""` in
  the returned ids, while the batch's other rows were written. The write
  now checks that it wrote every row it was sent and raises `ValueError`
  naming the first missing row's index and endpoint, as the endpoint check
  does, and the raise rolls the write's transaction back, so no row of the
  batch is written. A call whose endpoints stay current is unchanged.
  ([#746](https://github.com/ronsse/trellis-ai/pull/746))
- **`trellis.testing.in_memory_client` answers a `TrellisError` and a
  `NaN`-echoing validation error the way `create_app()` does.** The
  testing shim behind it and `in_memory_async_client` registered none of
  `create_app`'s exception handlers, so a `TrellisError` raised in a route
  reached the test as that exception, and a validation error echoing `NaN`
  raised `ValueError`. Both now answer production's status and body (the
  shim's `request_id` is null), so the SDK raises `TrellisClientError` for
  a `ConfigError`'s 409 and `TrellisServerError` for any other
  `TrellisError`'s 500. An untyped exception still raises into the test.
  Both apps register the handlers from
  `trellis_api.app.register_exception_handlers`.
  ([#749](https://github.com/ronsse/trellis-ai/pull/749))
- **A `feedback.record` command refuses a rating outside `[0.0, 1.0]`.**
  `OperationRegistry.validate` checked only that `rating` was present, so
  `POST /api/v1/commands/batch` and MCP `execute_mutation` — the two
  surfaces that build a `Command` straight from caller args — could pass
  NaN, +/-Infinity, a negative value, a value above `1.0`, a bool, `null`
  or a string straight through to `FeedbackRecordHandler`, which recorded it
  verbatim. `POST /api/v1/feedback` and `trellis curate feedback` already
  bound `rating` before building the `Command` and are unaffected. A bad
  rating on `feedback.record` now fails Stage 1 the same way a missing arg
  does: `REJECTED` with `metadata["rejection_reason"] = "validate"`, one
  `mutation.rejected` event, nothing recorded. No other operation changes.
  ([#751](https://github.com/ronsse/trellis-ai/pull/751))
- **SQLite and Postgres `upsert_edges_bulk` closes only the prior versions
  of the triplets a batch names.** It closed every current edge from a
  batch entry's source, so upserting one `(source, target, edge_type)` edge
  left that source's other current edges with no open version. Neo4j and
  ArcadeDB already closed by exact triplet and are unchanged.
  ([#752](https://github.com/ronsse/trellis-ai/pull/752))
- **A CLI failure line is no longer hard-wrapped at the console width.**
  Sixteen `except Exception` arms in `trellis extract refresh`,
  `extract traces`, `ingest` (trace, evidence, dbt-manifest, openlineage,
  conversations, corpus), `admin migrate-provenance` and the admin proposal
  commands print `<what failed>: <message>` in text mode. Rich hard-wrapped
  that line at the console width, 80 columns when no standard stream is a
  terminal, so a caller reading one line got part of the message. They now
  print it unwrapped, as the root error boundary does, and the terminal
  still wraps it on screen. Text, colour, JSON output and exit codes are
  unchanged, and a message with its own newlines keeps them.
  ([#750](https://github.com/ronsse/trellis-ai/pull/750))
- **The error sanitizer suppresses Neo4j and ArcadeDB duplicate-constraint
  values over Bolt.** Neo4j's uniqueness-violation text quotes the value:
  `` Node(<n>) already exists with label `<Label>` and property
  `<prop>` = '<value>' `` (gql_status `22N79`). So does ArcadeDB's, raised
  inside a managed transaction even with the value passed as a bound
  parameter: `` Duplicated key [<value>] found on index '<Label>[<prop>]'
  already assigned to record #<rid> `` (gql_status `50N42`). Both passed
  through `sanitize_error_message` verbatim and now get its static marker.
  The marker and every other pattern, caller and payload shape are
  unchanged.
  ([#753](https://github.com/ronsse/trellis-ai/pull/753))
- **ArcadeDB `upsert_edges_bulk` raises its documented `ValueError`, not a
  raw driver error, when a dropped row's endpoint is re-created mid-call.**
  #746 re-read a dropped row's endpoints inside the write's still-open
  transaction. On ArcadeDB, when another writer re-created one of them
  after the write, beside a row the write had written, that re-read raised
  `neo4j.exceptions.DatabaseError: Record #... not found`. The endpoints
  are now re-read after the transaction rolls back: the error names the
  endpoint that is still missing, or both when both are current again, and
  no edge of the batch is written. Neo4j already raised the `ValueError`;
  SQLite and Postgres are unchanged.
  ([#754](https://github.com/ronsse/trellis-ai/pull/754))
- **`SQLiteDocumentStore.search` refuses a scalar metadata filter on a
  NUL-holding key with the `ValueError` the SQLite graph and vector stores
  raise**, before any SQL runs, where it raised a raw
  `sqlite3.OperationalError`. A key that also holds `"` or `\`, and a
  `None`, list or dict value, are still compared in Python and do not raise.
  ([#743](https://github.com/ronsse/trellis-ai/issues/743) follow-up 3)
- **Concurrent `upsert_node` writes of one node on Postgres no longer
  raise a raw `UniqueViolation`.** The `FOR UPDATE` read serialises
  neither two creates of a new `node_id`, which have no row to lock, nor
  two updates of an existing one, where the writer that waited finds no
  current row. The later `INSERT` hit the partial unique index
  `idx_nodes_current` and its write was lost. `upsert_node` now retries
  once in a fresh transaction, which writes a new version over the
  winner's row, and matches the index by `exc.diag.constraint_name`
  because the message text follows the server's locale. A second
  conflict, or any conflict in `upsert_nodes_bulk`, which does not retry,
  raises a `StoreError` naming only the exception type. Other unique
  violations are unchanged.
  ([#755](https://github.com/ronsse/trellis-ai/pull/755))
- **A failed command names a non-Trellis exception by its type alone.** The
  FAILED message that REST, MCP and the CLI return reads, for example,
  `Execution failed: IntegrityError` instead of the exception's text, which a
  driver can fill with query text and values. MCP `execute_mutation` names an
  exception that escapes the executor the same way. A Trellis error keeps its
  text, and the operator log, the audit event and every status are unchanged.
  A `ValueError` or pydantic error raised on a caller's input loses its detail
  too: an invalid or changed `node_role`, or duplicate `document_ids`, on
  `entity.create` reads `Execution failed: ValueError`, and an invalid trace
  sent to `trace.ingest` reads `Execution failed: ValidationError`.
  ([#748](https://github.com/ronsse/trellis-ai/pull/748))
- **`trellis admin migrate-graph` sanitizes a destination store's failure
  text before printing it.** The `Migration aborted:` line,
  `--continue-on-error`'s `Errors:` list, and the `--format json`
  `errors[].message` and `step_failures[].message` printed the store's
  exception text verbatim, which can quote the row value behind a
  duplicate-key or constraint violation. All four now go through
  `sanitize_error_message`, and the payload drops
  `step_failures[].traceback`, which repeats every chained exception's
  text. `MigrationReport` keeps the raw text, as does the
  `--continue-on-error` error log on stderr.
  ([#757](https://github.com/ronsse/trellis-ai/pull/757))
- **Four more CLI failure lines are no longer hard-wrapped at the console
  width.** The same exposure #750 fixed for 16 sites also applied to
  `admin migrate-graph`'s "Invalid YAML in ..." line and to the
  "File not found" / "Path not found" lines of `ingest trace`, `evidence`,
  `dbt-manifest`, `openlineage`, `conversations` and `corpus`. They now
  print unwrapped the same way. Text, colour, JSON output and exit codes
  are unchanged. ([#758](https://github.com/ronsse/trellis-ai/pull/758))
- **The error sanitizer also suppresses Neo4j's constraint-*creation* text,
  not just the write-time violation #753 covers.** When the stores' startup
  schema DDL, `CREATE CONSTRAINT ... IS UNIQUE`, runs over nodes that
  already duplicate a value, Neo4j's error quotes it: `` Both Node(<n>) and
  Node(<n>) have the label `<Label>` and property `<prop>` = '<value>' ``
  (gql_status `50N11`). `sanitize_error_message` kept that value and now
  returns the static marker. The stores already report this failure by its
  error type alone, so the entry covers a caller handed the driver's error.
  ArcadeDB's client-visible text for the same failure quotes no value.
  ([#753](https://github.com/ronsse/trellis-ai/pull/753) follow-up 1)
- **`SQLiteDocumentStore.search`'s `content_tags` facet filter quotes the
  facet name before building its JSON path.** A `.` or `[` in a facet name
  changed which path `$.content_tags.{facet}` read instead of naming the
  literal facet; a NUL silently truncated it; a facet starting with `"`,
  or an empty one, raised an uncaught `sqlite3.OperationalError: bad JSON
  path`. Reachable from `POST /api/v1/packs` `tag_filters`, which answers
  200 for every shape while another axis serves the pack: `PackBuilder`
  drops a failing keyword axis and records it in the `PACK_ASSEMBLED`
  event's `strategy_failures`, not in the response. The facet is now
  quoted by `json_key_path`, as the SQLite graph and vector stores quote a
  filter key, so it names the literal facet; a NUL now raises `ValueError`
  before any SQL runs.
  ([#756](https://github.com/ronsse/trellis-ai/pull/756) follow-up 1)
- **An MCP tool that catches a store or driver exception sanitizes its text
  before replying.** 14 sites in `src/trellis/mcp/server.py`, among them
  `save_memory`'s governed write and `record_observation`, quoted the
  exception verbatim, so a Postgres `DETAIL` line could return a row value
  to the agent. They now render it through `_exception_detail`: a
  `TrellisError` keeps its text, and anything else goes through
  `sanitize_error_message`. The sites left quote caller-input errors or the
  executor's own message, and `tests/unit/mcp/test_exception_text_roster.py`
  fails the build on a new one. An exception a tool does not catch, such as
  one from `save_knowledge`'s write, still reaches the caller through
  FastMCP's generic error. (trellis-ai#748)
- **49 more red CLI lines are no longer hard-wrapped at the console width.**
  Each now passes `soft_wrap=True`, and `extract refresh`'s
  undeclared-source line also escapes the source name. A new rule,
  `tests/unit/test_cli_failure_soft_wrap_rule.py`, fails on an unwrapped red
  `console.print` with an interpolation that a non-zero exit follows in its
  own or an enclosing block; an exit under a later `if`, an `Exit` a helper
  returns and a conditional-expression message are not policed yet.
  ([#766](https://github.com/ronsse/trellis-ai/pull/766))
- **`sanitize_error_message` scans a bounded window, not the whole
  exception text.** The email and inline-credential-URL patterns backtrack
  quadratically over a long run of word characters, so a 100k-character
  input took about 26 s. The leak heuristics now scan at most
  `max_len + 500` characters, a few milliseconds at worst. A secret that
  starts in the visible prefix still trips its pattern if it completes
  within 500 characters past the cut; a leak lying wholly past the window
  now yields the truncated prefix instead of the marker.
  ([#763](https://github.com/ronsse/trellis-ai/pull/763) follow-up 2)
- **`PostgresGraphStore.upsert_edge` and `upsert_edges_bulk` leave one
  current row per logical edge under concurrency.** `idx_edges_current` is
  unique on the random `edge_id`, not on `(source_id, target_id,
  edge_type)`, and `FOR UPDATE` cannot serialize writers that find no
  current row, so two concurrent writers of one edge could each commit a
  current row. Both paths now take a `pg_advisory_xact_lock` on that key
  before reading, as `upsert_alias` does; the bulk path takes its keys in
  sorted order so overlapping batches cannot deadlock, and each version is
  stamped after its lock is granted. Duplicate rows already stored stay.
  (trellis-ai#768)
- **An exception a tool does not catch is sanitized too.** `save_knowledge`
  and `save_experience` call `executor.execute` with no `try/except`, so a
  driver exception escaping either reached the caller raw inside FastMCP's
  generic `Error calling tool '<name>': {e}`. A `_SanitizeUncaughtToolErrors`
  middleware now rebuilds that message for every tool through
  `_exception_detail`, as #765's sites do. Their replies, a tool's own
  `ToolError` and FastMCP's rate-limit and timeout messages pass unchanged.
  A pydantic `ValidationError` raised inside a tool body is not wrapped that
  way, so it still reaches the caller raw.
  ([#765](https://github.com/ronsse/trellis-ai/pull/765) follow-up 1)
- **10 more red CLI lines, and one yellow one, no longer hard-wrap at the
  console width**, which could split an id or path mid-token. The soft-wrap
  rule now also sees an exit raised inside a later `if` (`admin.py` x2,
  `analyze.py`, `curate.py`, `extract_refresh.py`) and the red arm of a
  conditional-expression message (`extract_refresh.py`, `ingest.py` x2). A
  line whose exit is raised in a different function from the print is still
  outside the rule; two such lines are wrapped here by hand.
  ([#766](https://github.com/ronsse/trellis-ai/pull/766) follow-ups 1-2)
- **`sanitize_error_message` rejects a negative `max_len`.** A negative
  value made `text[:max_len]` keep everything but the last few
  characters instead of a short prefix, so the returned text could run
  past the `max_len + 500`-character window the leak heuristics scan —
  a secret starting beyond that window printed unscanned. No caller
  passes `max_len` today, so this was unreachable; it now raises
  `ValueError` for any `max_len < 0`, and `max_len=0` is unchanged.
  ([#767](https://github.com/ronsse/trellis-ai/pull/767) follow-up 2)
- **`POST /api/v1/packs` says which retrieval axes ran.** When one strategy
  raises, `PackBuilder` serves the surviving axes and records the failure in
  `PACK_ASSEMBLED.strategy_failures` and the log, so a REST caller got a 200
  and a degraded pack it could not tell from a full one. `PackResponse` now
  carries the optional `axes` block (`available`, `ran`, `failed`,
  `semantic`) that `trellis retrieve pack --format json` already prints,
  from the same `describe_axes` call: axis names and states, never exception
  text. The sectioned route and MCP `get_context` are unchanged.
  ([#761](https://github.com/ronsse/trellis-ai/pull/761) follow-up A)
- **`SQLiteGraphStore.upsert_edge` and `upsert_edges_bulk` leave one current
  row per logical edge under concurrency.** `idx_edges_upsert` on
  `(source_id, target_id, edge_type)` is not unique, and both methods read
  the current row before taking the write lock, so two connections (two
  processes, or two threads of one store) creating the same edge could each
  insert a current row. Both now run `BEGIN IMMEDIATE` before that read, so
  a second writer waits (up to the busy timeout) and then reads the first
  one's row; a write on a connection already in a transaction joins it.
  Duplicate rows already stored stay.
  ([#762](https://github.com/ronsse/trellis-ai/pull/762) follow-up 2)
- **6 more red CLI failure lines no longer hard-wrap.** Each prints an id,
  path or error text from a helper whose caller then exits non-zero, so the
  soft-wrap rule cannot see it: `admin install-skills`, `admin
  check-extractors`, `admin smoke-test` (x2), `worker embed-traces` and
  `ingest corpus --prune`. A hand-listed roster test pins these and two
  earlier hand-wrapped lines of the same shape.
  ([#771](https://github.com/ronsse/trellis-ai/pull/771) follow-ups 1 and 3)
- **A Postgres or Bolt driver error no longer escapes `MutationExecutor`.**
  A Postgres graph store's `psycopg.Error`, or a Neo4j or ArcadeDB store's
  `DriverError`/`Neo4jError`, raised unmapped from a handler now yields a
  FAILED `CommandResult` and a `MUTATION_REJECTED` audit event, as
  `sqlite3.Error` already did, so a `CONTINUE_ON_ERROR` batch carries on
  past it. The result names the error's type alone; the audit event keeps
  the error's text, which can quote the values being written.
  ([#773](https://github.com/ronsse/trellis-ai/pull/773))
- **A failed embedder resolution is retried, not cached as "not
  configured".** One raising resolution of `TRELLIS_EMBEDDING_FN` or
  `embeddings.provider` (an unimportable dotted path, the `llm-openai`
  extra missing) left `StoreRegistry.embedding_fn` returning `None` for
  the life of the process: `POST /api/v1/packs` answered `409` once and
  then `200` with `axes.semantic: "not_configured"`, and an MCP http
  server, whose boot prewarm absorbed the raise, served every pack
  without the semantic axis and recorded no failure. Each call now
  resolves again until one succeeds, so `/packs` keeps answering `409`
  and MCP `get_context` keeps erroring while the configuration is broken.
  ([#779](https://github.com/ronsse/trellis-ai/pull/779))
- **`trellis analyze health` surfaces a failed retrieval strategy.** When one
  `PackBuilder` strategy raised, the surviving axes kept serving and the
  failure reached only the `PACK_ASSEMBLED` event's `strategy_failures` and
  an ERROR log line. `trellis analyze health` now counts the window's packs
  with a failed strategy, per strategy name with the latest occurrence, in
  text and `--format json`, and any such pack adds a `warn` reason. Counts
  and strategy names only, never exception text.
  ([#781](https://github.com/ronsse/trellis-ai/pull/781))
- **`admin smoke-test` and `admin install-skills`/`quickstart` keep a
  bracketed backend or OS error intact.** A check's or readyz backend's
  `error`, and a failed skill copy's, went into Rich markup raw, so a
  `[...]` in it (a bracketed host or path) was read as a style tag and
  deleted: the operator saw a different error from the one raised. Each
  is now escaped; `--format json` is unchanged.
  ([#777](https://github.com/ronsse/trellis-ai/pull/777) follow-up 2)
- **`POST /api/v1/packs/sectioned`, MCP `get_context` and `search` report a
  failed retrieval axis.** The sectioned response gains the optional `axes`
  block `POST /api/v1/packs` has (`null` for `sections=[]`). `get_context`
  without `sections` and `search` add one line,
  `**Retrieval axis failed:** <names>.`, naming only the axes that raised,
  so a degraded empty pack no longer reads like an empty corpus; a clean
  reply is unchanged. `get_context(sections=...)`, `get_objective_context`,
  `get_task_context` and `get_sectioned_context` do not report it yet.
  ([#783](https://github.com/ronsse/trellis-ai/pull/783))
- **`BoltOpenCypherGraphStore.upsert_edge` (Neo4j and ArcadeDB) leaves one
  current row per logical edge under concurrency.** Two concurrent writers
  on the same `(source_id, target_id, edge_type)` could both read "no
  current edge" and both create one. `upsert_edge` now write-locks the
  source endpoint's current row before that read, so the second writer
  reads the first one's row. `upsert_edges_bulk` takes no such lock, so a
  bulk write racing another writer of the same edge can still duplicate it.
  ([#762](https://github.com/ronsse/trellis-ai/pull/762) follow-up 2, also
  the Bolt item from the [#774](https://github.com/ronsse/trellis-ai/pull/774) gate)
- **A missing OpenAI API key answers like a config error, not a 500.**
  `embeddings: provider: openai` with the `llm-openai` extra installed and
  no key anywhere let the SDK client constructor's untyped
  `openai.OpenAIError` escape, so every `POST /api/v1/packs` answered
  `500` and the CLI exited `1` uncaught. It is now a `ConfigError` naming
  `embeddings.api_key_env`, `embeddings.api_key` and `OPENAI_API_KEY`,
  never the SDK's wording or a key value: REST answers `409`
  `config_error`, the CLI exits `5`, and MCP `get_context` keeps
  `INTERNAL_ERROR` with that message. A failed embeddings call still
  raises `openai.OpenAIError`.
  (follow-up F-a from [#779](https://github.com/ronsse/trellis-ai/pull/779))
- **`admin smoke-test`'s header and readyz backend rows keep a bracketed URL
  or backend name intact.** The header's URL and a readyz backend's name and
  status/latency detail went into Rich markup raw, so an IPv6 host led by a
  lowercase letter (`http://[fd00::1]:8420`) or a backend key or status
  carrying `[...]` was read as a style tag and deleted. All three are now
  escaped; `--format json` is unchanged.
  ([#784](https://github.com/ronsse/trellis-ai/pull/784) follow-up 1)
- **`admin smoke-test`'s text mode no longer crashes on a non-dict readyz
  `backends`.** A `/readyz` body whose `backends` is a list or a string (a
  server or proxy that is not Trellis) raised `AttributeError` in text mode
  while `--format json` printed it. Text mode now skips the backend rows for
  such a value, as it already did for a non-dict backend entry; json still
  shows it raw, and both formats exit with the same code.
  (follow-up F1 from [#788](https://github.com/ronsse/trellis-ai/pull/788))
- **`trellis admin migrate-provenance` prints each per-edge error
  verbatim.** An error line carries the store's exception text, which went
  into Rich markup raw, so a `[...]` in it was read as a style tag and
  deleted, and a line wider than the console was hard-wrapped, folding a
  long token mid-way. The text is now escaped and printed with
  `soft_wrap=True`; `--format json` is unchanged.
  (follow-up F2 from [#777](https://github.com/ronsse/trellis-ai/pull/777))
- **A broken driver install no longer replaces a handler's own failure in
  `MutationExecutor`.** The handler-panic catch imported `psycopg` and
  `neo4j.exceptions` to find their base errors, so a driver whose import
  raised anything but `ImportError` (a native library that fails to load)
  escaped `execute()` in place of the handler's FAILED result, on every
  call. The classes are now read from `sys.modules` and nothing is
  imported: a driver's exception can only exist once its module is.
  ([#773](https://github.com/ronsse/trellis-ai/pull/773) follow-up 2)
- **`get_context(sections=...)`, `get_objective_context`, `get_task_context`
  and `get_sectioned_context` report a failed retrieval axis too.** These
  four share `_sectioned_context`, the one helper #783 left silent: a
  failed axis reached neither the markdown reply nor any JSON block, so the
  gap #783 closed for the flat path and the sectioned REST route stayed
  open on these MCP tools. Same one-line note, same `describe_axes` /
  `format_failed_axes_note` helpers, same header placement (after
  `pack_id`, before the withholding note, outside the token budget) as the
  flat path; a clean reply is unchanged.
  ([#783](https://github.com/ronsse/trellis-ai/pull/783) follow-up)
- **`BoltOpenCypherGraphStore.upsert_edge` and `upsert_edges_bulk` (Neo4j and
  ArcadeDB) find an edge left on a re-versioned endpoint.** `upsert_node`
  re-versions a node without moving its relationships, and the existing-edge
  lookup matched only between the two current endpoint rows, so the next
  upsert of a triplet with a re-versioned endpoint minted a second current
  edge. The lookup now matches each endpoint's `node_id` on any row and
  closes every current match, carrying the `edge_id` forward, so a triplet
  already doubled heals on its next upsert. SQLite and Postgres were not
  affected.
  ([#782](https://github.com/ronsse/trellis-ai/pull/782) follow-up 1)
- **`admin smoke-test`'s text mode no longer crashes on a non-string readyz
  backend `error`.** A dict backend entry whose own `error` was a truthy
  non-string (an int, an object, a list, `true`) raised `TypeError` at
  `rich.markup.escape`, which requires `str`, while `--format json` printed
  the value fine. The backend-error line now renders `str(error)`; a string
  `error` is unchanged.
  (follow-up F1 from [#791](https://github.com/ronsse/trellis-ai/pull/791))
- **A `supersedes=` stamp failure no longer leaks driver text to an MCP
  caller.** `supersede_document` and `supersede_entity` returned the caught
  exception's raw text, which `save_knowledge` and `save_memory` put into an
  `McpError` message or into a saved memory's warning. They now render it
  through `trellis.core.error_sanitize.render_exception_detail`, the rule
  `trellis.mcp.server`'s other caught-exception sites already used: a
  `TrellisError`'s text and a clean message (a timeout) read through
  unchanged, and a leak-shaped one comes back as the sanitizer's marker
  after the exception's type name.
  (follow-up 5 from the [#793](https://github.com/ronsse/trellis-ai/pull/793) gate)
- **`trellis ingest corpus --prune` and `ingest conversations --prune` keep
  a long withheld path or title on one line.** The yellow `withheld` line
  each prints before its exit-`5` carries a relpath, title or doc id plus
  error text; Rich hard-wrapped a long one at the console width, splitting
  it mid-token so it could not be copied whole. Both lines now pass
  `soft_wrap=True`.
  ([#777](https://github.com/ronsse/trellis-ai/pull/777) follow-up 1)
- **A missing OpenAI API key on the provider classes is a config error, not
  a raw SDK exception.** Constructing `OpenAIClient` or `OpenAIEmbedder`
  (`trellis.llm.providers.openai`) with no key anywhere raised the SDK's
  untyped `openai.OpenAIError`; it now raises `ConfigError` naming
  `llm.api_key_env` or `llm.embedding.api_key_env`, with the SDK error
  chained as `__cause__`. No in-repo caller reaches it today:
  `StoreRegistry`'s builders and `mcp.server`'s env fallback treat a missing
  key as "not configured" before constructing a client.
  (follow-up 2 from [#786](https://github.com/ronsse/trellis-ai/pull/786))
- **A bad `TRELLIS_EMBEDDING_FN` path's `ConfigError` names the env var, not
  `embeddings.provider`.** `_import_callable` hardcoded `setting=` to the
  config key, so an operator chasing a typo'd env var was pointed at the
  wrong YAML key; the env-var call site now passes
  `setting="TRELLIS_EMBEDDING_FN"`. The docstrings now state which failures
  are a `ConfigError` (a malformed path, an `ImportError`, a missing or
  non-callable attribute) and that any other import-time exception
  propagates unchanged.
  ([#794](https://github.com/ronsse/trellis-ai/pull/794) follow-ups F1-F3)
- **The yellow `warning` line of `trellis ingest corpus` and `ingest
  conversations`, and the "not found" line of `retrieve trace` and
  `retrieve entity`, keep a long path or id on one line.** The warning
  line carries a directory path plus error text on an exit-`5` `--prune`
  run; each not-found line carries the id the caller passed, before exit
  `1`. Rich hard-wrapped a long one at the console width, splitting it
  mid-token. All four now pass `soft_wrap=True`.
  (follow-up 1 from the [#799](https://github.com/ronsse/trellis-ai/pull/799) gate)
- **A leading-dot embedding-callable path, or a non-string
  `embeddings.provider`, answered 500 instead of `ConfigError`.** `.pkg.fn`
  reached `importlib.import_module` as a relative import (`TypeError`) and an
  int, list or mapping had no `.rpartition` (`AttributeError`). The path is
  now checked whole before any import (a `str`, every dot-separated part
  non-empty) and raises the `ConfigError` (REST 409) a no-dot path does; a
  non-string is named by its type, never echoed, since a mapping can hold a
  credential.
  (follow-ups B and C from the [#800](https://github.com/ronsse/trellis-ai/pull/800) gate)
- **`trellis curate`'s `Warning:` and `Message:` lines, and `extract
  refresh`'s `first:` failure line, keep a long value on one line.** Each
  can carry a policy condition, audit error or command message before a
  refused write exits non-zero, and none is a red line in the function that
  exits, so the red-only soft-wrap scan could not see them. All three now
  pass `soft_wrap=True` and are listed by hand beside that scan. `extract
  refresh`'s `~ key: before -> after` diff line passes it too.
  (follow-ups 1 and 2 from the [#807](https://github.com/ronsse/trellis-ai/pull/807) gate)
- **`upsert_edge` on Neo4j locks both endpoints before resolving them.** It
  resolved the source and target rows unlocked and then locked only the
  source row, so an `upsert_node` re-versioning either endpoint at the same
  moment could make it raise `ValueError: ... has no current version` for a
  node that had one, or attach the edge to the source row that re-version
  had just closed. It now locks the current rows of both endpoints, in
  sorted `node_id` order so writers of `x->y` and `y->x` cannot deadlock,
  and resolves them after. ArcadeDB, which takes no locks, and
  `upsert_edges_bulk` behave as before. (follow-up 1 from
  [#790](https://github.com/ronsse/trellis-ai/pull/790))
- **`get_context`, `search`, `get_context(sections=...)`, `get_objective_context`,
  `get_task_context` and `get_sectioned_context` now report a misconfigured
  semantic axis.** These MCP tools already added a `**Retrieval axis failed:**`
  line for an axis named in `axes.failed`, but a `misconfigured` semantic axis
  (an embedder resolved and the vector backend never initialised) never lands
  in that list — it's absent from `axes.available` entirely — so an agent on
  MCP heard nothing of it while REST's `axes.semantic`
  and the CLI's text sentence both reported the gap. The same tools now add a
  second, independent `**Semantic retrieval misconfigured:**` line for that
  state, reusing the one `describe_axes` report both lines are built from; a
  clean pack, or one with only a failed axis, is unchanged.
  (follow-up F2 from the [#783](https://github.com/ronsse/trellis-ai/pull/783) gate)
- **`POST /api/v1/packs/sectioned` refuses `sections=[]` instead of answering
  `200` with `axes` null.** MCP's `get_context`/`get_sectioned_context` already
  reject an empty `sections` list with `"sections must not be empty"` before
  any build runs; REST let it through, ran `build_sectioned()`'s pool-level
  strategy pass anyway (so `PACK_ASSEMBLED.strategy_failures` genuinely
  recorded a raised axis), then answered `200` with `axes: null` because an
  empty `sections` list produces zero `PackSection`s for the route to read
  `strategies_used` off. The route now raises the same `422` REST already
  uses for a malformed section dict, with MCP's own wording, so the two
  surfaces give the same reason for the same input and a `200` sectioned
  response always has at least one section to read `axes` from.
  (follow-up F4 from the [#783](https://github.com/ronsse/trellis-ai/pull/783) gate)
- **`upsert_edges_bulk` on Neo4j locks every distinct endpoint in the batch in
  one constant-text query before resolving any row.** Two bulk writers of the
  same `(source_id, target_id, edge_type)` triplet, or a bulk writer racing a
  single-row `upsert_edge`, could each see "no current edge" and both create
  one. A single `UNWIND $lock_ids AS lock_nid` clause over the sorted endpoint
  list replaces one clause per endpoint, so the query text and cached plan stay
  constant at any batch size, and the sort order keeps two such writers from
  deadlocking on shared endpoints. ArcadeDB takes no lock from this touch; a
  same-triplet duplicate there is still caught only by the existing OCC retry.
  (follow-up 2 from the [#782](https://github.com/ronsse/trellis-ai/pull/782)
  gate, repeated as follow-up 2 by the
  [#803](https://github.com/ronsse/trellis-ai/pull/803) gate)
- **The Python SDK's `get_objective_context` and `get_task_context` now name
  a failed or misconfigured retrieval axis, sync and async.** They read the
  response's `sections` and `withholding` but not its `axes` block, so an SDK
  caller whose keyword or semantic axis failed saw what looked like a clean
  pack. They now render MCP's two axis lines from that block, with MCP's
  formatters, which moved to the new `trellis_wire.axes` (still re-exported
  from `trellis.retrieve.builder_factory`); a response without `axes` renders
  no note.
  (follow-up F3 from the [#783](https://github.com/ronsse/trellis-ai/pull/783) gate)
- **`trellis extract traces`'s per-trace backfill row keeps a long domain on
  one line.** `_print_backfill` prints `- {trace_id} ({domain}): N
  entities, M edges` for every trace with drafts, and those counts come
  from extraction, before the governed batch runs — so the row still
  prints on a refused (deny-all) backfill. It is uncoloured and printed in
  a different function than the one that exits non-zero after it, past the
  red-only soft-wrap scan. It now passes `soft_wrap=True` and is listed by
  hand beside that scan (`CROSS_FUNCTION_FAILURE_LINES`, 18 -> 19).
  (follow-up from the [#811](https://github.com/ronsse/trellis-ai/pull/811) gate)
- **Single-row `upsert_edge` carries `created_at` forward on SQLite and
  Postgres.** Re-upserting the same `(source_id, target_id, edge_type)`
  triplet through the single-row path stamped a fresh `created_at` on the
  new version instead of keeping the logical edge's original mint time —
  `upsert_edges_bulk` and the Bolt store (Neo4j, ArcadeDB) already carried it
  forward, so the single-row path disagreed with every other path to the
  same table. Both stores now read `created_at` alongside `edge_id` under
  the same lock that reads the current row and write it back on the new
  version; `valid_from` still advances on every write.
- **Three follow-ups to #834's embed-on-ingest fix apply its "describe,
  don't quote; log once" discipline to the paths it didn't cover.**
  `trellis admin reindex-vectors` read the vector store with an unwrapped
  `getattr(..., None)`, which only ever absorbed an `AttributeError` the
  real property never raises, so an untyped backend-construction error
  escaped as a bare traceback with exit 1; a `ConfigError` already exited
  5 through the root CLI boundary (`_BoundaryGroup`) on its own, before
  this change. A new `_resolve_vector_store` helper re-raises a
  `TrellisError` (a `ConfigError` included) unchanged, keeping its own
  `error_code` and `setting`, and wraps only an untyped cause in a
  `StoreError` naming its type alone; both now reach the boundary and
  exit `EXIT_STORE` (5), regardless of `--format`, with the standard
  sanitized JSON envelope. `resolve_vector_store` (`trellis.core.vector_metadata`)
  already logged at `WARNING` with `exc_info=True` on every call while a
  vector-store backend stayed broken — a full traceback carrying the
  exception's message on every tag write, demotion and session capture;
  it now describes the cause (type name, plus the setting for a
  `ConfigError`) and logs once per distinct cause per process instead.
  The embed-on-ingest hook had a single `except` block shared by its
  embed and upsert calls, logged the `embed_on_ingest_failed` event at
  `ERROR` (`logger.exception`) on every document, and returned the
  exception's message as the hook's own `reason`; it now splits into two
  `except` blocks keyed by step (`embed`, `upsert`), describes rather
  than quotes, and logs the renamed `embed_on_ingest_upsert_failed` event
  at `WARNING` once per distinct `(step, cause)` per process — so an
  embedder failure and a vector-store failure of the same error type can
  no longer hide each other — dropping `doc_id`/`source` from the log
  line. In both helpers, a `setting` that is not a string degrades to
  `None` instead of breaking the dedup cache, so every path still
  degrades rather than raising.
- **The last two NaN/Infinity gaps #831 and #835 left open are closed.**
  `DegradableJsonStore._save` — the shared base of `PolicyStore` and
  `AdvisoryStore`, called out by #835 as unchanged — dumped with a lenient
  `json.dumps` and still wrote a bare `NaN`/`Infinity` token; it now
  refuses with the same `allow_nan=False`, before the file is touched, so
  an existing file survives byte-identical on a refused write. A legacy
  file some already-shipped build wrote with the non-standard token still
  reads back clean (the read path, `json.loads`, stays lenient on
  purpose). In practice only `AdvisoryStore` can drive this refusal
  through a real write today: `Policy`'s float-capable fields, `metadata`
  and `PolicyRule.params`, are both `dict[str, Any]`, and Pydantic's own
  `model_dump(mode="json")` nulls a non-finite float nested under an
  `Any`-typed value before
  `_save` ever runs, so a live NaN cannot reach the guard through
  `Policy`'s public schema — the guard is still wired on the shared base
  regardless, and a new test pins that directly. Separately,
  `trellis admin backfill-outcomes --apply` replaying a legacy
  feedback event with a non-finite relevance score (predating the
  EventLog's own #831 write guard, so a raw row written before that
  fix can still hold one) wrote through `OutcomeStore.append_many`,
  which raises exactly that bare `ValueError` — not a `TrellisError`,
  so the CLI's global boundary did not catch it, and it surfaced as an
  untyped traceback. The command now catches it at its own boundary and
  reports a described failure — a sanitized JSON envelope or an escaped
  one-line message — exiting `EXIT_INTERNAL` in both `--format text` and
  `json`. The replay appends in 500-row transactions, so chunks before
  the refused one may already be committed.
- **A non-string `embeddings.provider` silently meant "not configured."**
  `registry.embedding_fn` tested the config value with a bare
  `if provider:`, so any falsy non-string — notably YAML `provider: off`,
  which parses to the bool `False` — fell through to the "no embedder"
  branch with no error, turning semantic search off with nothing to read
  (`axes.semantic` just read `not_configured`, indistinguishable from an
  operator who never set the key). `None` and `""` still mean "not
  configured"; every other non-string (bool, int, list, mapping) now
  raises `ConfigError(setting="embeddings.provider")`, naming only the
  value's type, never the value itself — a misplaced mapping can hold a
  credential. A bool gets an extra hint ("delete the key or set it to
  null") since `off`/`on`/`yes`/`no` are the likely source. Retrieval
  still degrades rather than crashing, as for every other
  embedder-resolve failure (#838): the pack falls back to keyword + graph
  and reports `axes.semantic == "embedder_failed"` with
  `embedder_setting == "embeddings.provider"`, so a `provider: off`
  deployment now reads `embedder_failed` where it used to read
  `not_configured`. Embed-on-ingest stays fail-soft, and
  `trellis admin reindex-vectors` now refuses with the `ConfigError`
  (exit 5) instead of its generic missing-embedder message (exit 1).
- **Three more "describe, don't quote" (#206) surfaces follow up #829/#836/#837 — MCP, admin-proposals CLI and the SDK.**
  MCP `server.py`'s three pydantic-validation sites (`save_experience`,
  `record_observation`, `execute_mutation`) quoted `str(exc)` — including a
  rejected field's own value — back to the calling agent; they now render
  through `describe_validation_error`, which never serializes the rejected
  value at all. A mutation's `CommandResult.message` is now sanitized when,
  and only when, its status is `FAILED` or `REJECTED` — the same gate #836
  applied on the REST boundary (`_results.py`), not one already applied
  elsewhere in this file. The gate covers `save_experience`, `save_knowledge`'s
  entity create, `save_memory`, `record_observation` and `execute_mutation`
  in `server.py`, `supersession.py`'s `_execute`, and both link writers in
  the new `knowledge_links.py` module this PR adds — the code it replaces
  interpolated `result.message` directly at the two link call sites, not
  through any helper; `_describe_unsuccessful` did not exist before this PR.
  `save_knowledge`'s evidence path wrapped a non-SUCCESS `evidence.ingest`
  result's message in a `MutationError` and quoted it raw in both the McpError
  message and its `data["message"]` echo; it now sanitizes that message too,
  and its exemption leaves the MCP exception-text roster, which falls from
  three hand-read sites to one. SUCCESS and DUPLICATE messages only restate
  the caller's own request, so they pass through unchanged — this gate is a
  status-gated deny-list, not a type/location renderer, so clean FAILED/REJECTED
  text still passes through verbatim too. CLI `admin_proposals.py`'s three
  broad `except Exception` handlers (`generate-proposals`, `list-proposals`,
  `show-proposal`) built their JSON `message` as `f"{type(exc).__name__}: {exc}"`,
  interpolating a raw store/driver exception; they now render through
  `render_exception_detail`, which passes a `TrellisError`'s own text, or other
  clean foreign text, through verbatim — only an operator sees this surface's
  output, on their own terminal. SDK `TrellisClient.record_feedback` /
  `AsyncTrellisClient.record_feedback` built a `TrellisProtocolError` as
  `f"...: {exc}"` on a malformed response body; a pydantic `ValidationError`'s
  own `str()` composes `input_value=<the body's own field value>` into every
  line by design, so whatever a misbehaving proxy or wire-schema-skewed server
  sent back was quoted back whole. `trellis_sdk` must not import `trellis.*`
  (`tests/unit/sdk/test_isolation.py` AST-walks the package), so its fix is a
  new, dependency-free `trellis_sdk._http.describe_body_parse_error` rather
  than a call to `trellis.core.error_sanitize.describe_validation_error` — a
  local port that keeps a JSON decode error's message/line/column and a
  validation error's `loc`/`type`, dropping pydantic's `msg` outright, since
  this copy carries no sanitizer to defend a future custom validator's own
  message. These pydantic and SDK sites are the only ones that now name the
  exception's type and field location instead of its rendered text; the
  `CommandResult` sites above are a sanitizer, not a renderer. REST `admin.py`'s
  `_LearningCandidatesUnavailableError` path was checked and found already
  routing every exception through
  `describe_os_error`/`describe_json_error`/`sanitize_error_message`.
- **`build_strategies()`'s vector-backend init failure is now loud once per
  cause, not once per pack build.** Degrading to keyword + graph search when
  `SemanticSearch(registry.knowledge.vector_store, ...)` raised logged
  `semantic_search_init_failed` with `exc_info=True` on every single build —
  `StoreRegistry._get` caches only success (#830), so a persistent
  misconfiguration (a bad `vector_store.provider`, a missing extra, a down
  backend) re-raised identically on every retrieval call, turning one broken
  setting into a full traceback per pack. A new
  `_warn_semantic_search_init_failed_once` (`functools.cache`-backed,
  mirroring the embedder-resolve helper #838 added to this same module)
  now logs at WARNING once per distinct `(error_type, setting)` per
  process, describing the cause — the exception's type name and, for a
  `ConfigError`, its `setting` — never the exception's message or a
  traceback, which can echo a DSN or credential. A non-string `setting`
  (only reachable from a plugin or future caller today) is narrowed to
  `None` before it reaches the cache key, the same guard #839 added for
  `embed_ingest_hook.py` and `vector_metadata.py`, so an unhashable
  `ConfigError.setting` still degrades retrieval instead of raising; the
  sibling embedder-resolve call site (#838) gets the same guard.
  ([#843](https://github.com/ronsse/trellis-ai/pull/843))
- **The stored `PACK_ASSEMBLED.strategy_failures[].message` is now a
  sanitized summary, not a raw `str(exc)`.** A strategy's own exception text
  (a DSN fragment, a credential, a row value) reached this durable audit
  event verbatim. `StrategyFailure` keeps a raw `.message` — `PackAssemblyError`'s
  own interpolated text and `trellis_cli.main`'s plain-text render arm both
  depend on seeing it unsanitized, by design (#493,
  `test_the_machine_arm_suppresses_a_leaky_axis_message`) — alongside a new
  `.audit_message`, computed by a module-level helper that calls
  `summarize_exception(exc)["message"]` and falls back to the suppression
  marker if summarizing itself raises, so an exotic exception from the open
  `SearchStrategy` protocol can't turn a degraded build into a crash. When a
  constructor passes no `audit_message`, the default is now
  `sanitize_error_message(message)` rather than the raw message, so the
  stored form is sanitized by construction rather than by caller discipline
  alone. `build()` and `build_sectioned()` write the event's
  `strategy_failures[]` through a new `to_audit_event_payload()` serializer
  that reads `.audit_message`, instead of the raw-message `to_event_payload()`
  CLI rendering already uses. The axes block an agent-facing pack response
  carries (`format_failed_axes_note`) never reads either field.
  `PACK_ASSEMBLED` rows written before this fix keep their raw text — events
  are immutable — and remain servable verbatim by
  `GET /api/v1/packs/{pack_id}`.
  ([#843](https://github.com/ronsse/trellis-ai/pull/843))

## [0.9.0] - 2026-05-13

The second wave of the **self-improvement program** scoped in [`docs/design/plan-self-improvement-program.md`](docs/design/plan-self-improvement-program.md). 27 PRs landed across Items 1, 2, 6, 7 Cohort 1, all 8 phases of the C2 silent-fallback cleanup, and 7 follow-ups. Item 7 Cohort 2 (sandboxed Claude Code spawn) remains deferred per the plan.

### Added — Self-improvement program

**Item 1 — Observation / Measurement entity vocabulary**

- **Phase 0:** Pydantic schemas `Observation` and `Measurement` + well-known registration (`HAS_OBSERVATION` edge kind, schema.org alignment URIs); well-known schema version `1.1.0` constant introduced. ([#121](https://github.com/ronsse/trellis-ai/pull/121))
- **Phase 1:** Mutation handlers (`ObservationRecordHandler`, `MeasurementRecordHandler`), sync + async SDK methods, REST endpoints (`POST/GET /v1/observations`, same for measurements), MCP tools (Observation only — Measurement deferred from MCP). New event types `OBSERVATION_RECORDED` / `MEASUREMENT_RECORDED`. ([#124](https://github.com/ronsse/trellis-ai/pull/124))
- **Phase 2:** `ObservationSearch` retrieval strategy (opt-in, confidence threshold + freshness decay per [`adr-importance-score-freshness.md`](docs/design/adr-importance-score-freshness.md)), `QueryPatternObserver` deterministic-tier extractor producing paired `Observation` + `Measurement` drafts from query logs, cross-backend eval scenario `eval/scenarios/observation_retrieval.py`. ([#125](https://github.com/ronsse/trellis-ai/pull/125))

**Item 2 — Provenance columns**

- **Schema half:** five provenance columns (`source_trace_id`, `agent_id`, `confidence`, `evidence_ref`, `extractor_tier`) added to the `edges` table on all four backends (SQLite, Postgres, Neo4j, ArcadeDB) via the shared `bolt_opencypher` base. Shared validator in `src/trellis/stores/base/edge_provenance.py`. ArcadeDB hardening: typed `STRING`/`FLOAT` properties with `MIN 0.0, MAX 1.0` constraint on `confidence`, idempotent `CREATE PROPERTY IF NOT EXISTS` over HTTP. ([#126](https://github.com/ronsse/trellis-ai/pull/126))
- **DSL + CLI:** edge query DSL extended with `lt` / `lte` / `gt` / `gte` operators on the five provenance columns; new `EdgeQuery` dataclass mirrors `NodeQuery`. `trellis admin migrate-provenance` lifts legacy `properties`-JSON provenance into the typed columns (idempotent, batched, fail-loud above 1% malformed). 47 new tests (8 in the cross-backend contract suite × 4 backends). ([#127](https://github.com/ronsse/trellis-ai/pull/127))

**Item 6 — Dogfooding meta-traces**

- **Phase 0 primitive:** `record_meta_analysis()` context manager records `Activity` nodes with PROV-O edges (`wasAssociatedWith` / `wasInformedBy` / `wasGeneratedBy`). Uses Item 2's provenance columns on every edge. 5-minute merge window, deterministic reservoir sampling (first 10 + last 10 + reservoir 30), synthetic `Agent` factory under the reserved `trellis_meta_` prefix. `TRELLIS_META_TRACES=on|off` env var (default `on`; invalid raises). New package: `src/trellis/meta/`. ([#132](https://github.com/ronsse/trellis-ai/pull/132))
- **Phases 1+2:** 12 `trellis analyze` subcommands + 3 analytical `admin` subcommands wrap their handlers in `record_meta_analysis()`. New `--no-meta-trace` flag disables per-invocation. `PackBuilder.assemble(..., include_meta=False)` is the new default — meta-Activities are filtered out; `meta_filtered_count` added to the `PACK_ASSEMBLED` event payload. Cross-backend eval scenario `eval/scenarios/meta_trace_round_trip.py`. ([#133](https://github.com/ronsse/trellis-ai/pull/133))

**Item 7 Cohort 1 — Coding-agent self-improvement loop (proposal generation only)**

- **Phase 0 generator:** `ProposalGenerator` clusters `EXTRACTION_FAILED` events by `(source_file, failure_class, time_window)` and folds `WELL_KNOWN_CANDIDATE` events in as single-event clusters; emits `PROPOSAL_DRAFTED` / `PROPOSAL_UPDATED` events. Stable `proposal_id` (SHA-256 of cluster signature) makes re-runs over the same window idempotent — no duplicate drafts. Each run wraps in `record_meta_analysis()`. New package: `src/trellis_workers/code_authoring/`. 37 new tests. ([#134](https://github.com/ronsse/trellis-ai/pull/134))
- **Phase 1 CLI + eval:** `trellis admin generate-proposals` / `list-proposals` / `show-proposal` with `--format text|json` per the Trellis machine-output rule. First CLI surface to actually adopt the `EXIT_*` constants from #123. End-to-end eval scenario `eval/scenarios/proposal_generation.py`. ([#135](https://github.com/ronsse/trellis-ai/pull/135))

**Cohort 2 deferred.** Sandboxed Claude Code spawn + GitHub PR proposer + budget ledger + file allowlist + secret scrubbing remain deferred per the plan — needs operator review of real Cohort 1 proposals first, then a separate ADR amendment authorizing autonomous spawn.

### Added — Tooling

- **`trellis.meta` package** (`src/trellis/meta/`) — public API: `record_meta_analysis`, `MetaAnalysisRecord`, `ensure_meta_agent`, `reservoir_sample`. ([#132](https://github.com/ronsse/trellis-ai/pull/132))
- **`trellis_workers.code_authoring` package** — public API: `ProposalGenerator`, `Cluster`, `Proposal`, `cluster_failures`. ([#134](https://github.com/ronsse/trellis-ai/pull/134))
- **`trellis.stores.base.edge_provenance`** — shared validator + `EDGE_PROVENANCE_FIELDS` tuple consumed by all four graph backends. ([#126](https://github.com/ronsse/trellis-ai/pull/126))

### Changed (breaking — POC stage)

- **`Observation.confidence` is now `float | None`** (was required `float`) per [`adr-observation-entity-type.md`](docs/design/adr-observation-entity-type.md). ([#136](https://github.com/ronsse/trellis-ai/pull/136))
- **`Measurement` edges now use `hasMeasurement`** — a new canonical edge kind. Previously reused `hasObservation`. Well-known schema version bumped `1.1.0` → `1.2.0`. ([#136](https://github.com/ronsse/trellis-ai/pull/136))
- **`PackBuilder.assemble()` / `build_sectioned()` default to `include_meta=False`** — meta-Activities are filtered out of agent-facing packs unless callers explicitly opt in. ([#133](https://github.com/ronsse/trellis-ai/pull/133))
- **CLI exit codes follow [`adr-cli-exit-codes.md`](docs/design/adr-cli-exit-codes.md).** `2` now means *validation error*, never *critical operational finding* — those moved to `1` (`EXIT_INTERNAL`). Migration step errors are `5` (`EXIT_STORE`). Operators with CI gates around specific codes should re-read the ADR. ([#123](https://github.com/ronsse/trellis-ai/pull/123), [#139](https://github.com/ronsse/trellis-ai/pull/139))

### Cleanup — C2 silent-fallback program (complete)

The cleanup track defined in [`docs/design/plan-cleanup-silent-fallbacks.md`](docs/design/plan-cleanup-silent-fallbacks.md) finished all eight scheduled phases.

- **Phase 1.5** — retention malformed-date surfacing with `RetentionDriftError` + 1% threshold ([#116](https://github.com/ronsse/trellis-ai/pull/116))
- **Phase 2** — `StoreRegistry` `BackendNotInstalledError` with `trellis[<extra>]` install hints ([#118](https://github.com/ronsse/trellis-ai/pull/118))
- **Phase 3** — MCP structured error protocol via the `_raise_*` helper family (19 of 31 flagged sites converted; 12 annotated as legitimate GRACEFUL / GUARD) ([#119](https://github.com/ronsse/trellis-ai/pull/119))
- **Phase 4** — `MigrationStepError` + `PackAssemblyError` + `strategy_failures` field on `PACK_ASSEMBLED` event ([#120](https://github.com/ronsse/trellis-ai/pull/120))
- **Phase 5** — telemetry per-site review across `trellis_api/observability.py`, `feedback/recording.py`, `classify/refresh.py`, `extract/dispatcher.py` (12 GRACEFUL annotated, 1 DEFECT fixed) ([#122](https://github.com/ronsse/trellis-ai/pull/122))
- **Phase 6** — CLI `typer.Exit` exit codes + ADR + `MutationExecutor` narrowed typed catches + SDK HTTP exception hierarchy (`TrellisHttpError`, `TrellisClientError`, `TrellisServerError`, `TrellisRateLimitError`, `TrellisTransportError`) ([#123](https://github.com/ronsse/trellis-ai/pull/123))
- **Audit script helper-awareness** — `_raise_*` / `NoReturn` / `sys.exit` / `typer.Exit` / `click.Abort` now recognized as "raises"; `--literal-only` retained for back-compat with the historical baseline ([#128](https://github.com/ronsse/trellis-ai/pull/128))
- **Phase 7** — verification PR captures the post-cleanup audit state ([#129](https://github.com/ronsse/trellis-ai/pull/129))
- **Phase 8** — final closeout: every DEFECT site in `src/` now carries a canonical inline justification or has been fixed. **34 unjustified survivors → 0** (target was ≤ 10). 1 FIX (`budget_config.from_dict`), 41 GRACEFUL annotations (28 new + 13 promotions from informal to canonical form), 6 GUARD, 7 AGGREGATE. ([#140](https://github.com/ronsse/trellis-ai/pull/140))

Net DEFECT delta in `src/`: 113 literal-only → 85 literal-only / 67 helper-aware, of which **0 are unjustified**.

### Fixed

- **Section routing was an unreported eleventh gate, so a sectioned pack could
  serve zero items and state that nothing was withheld.**
  `PackBuilder.build_sectioned` filtered the shared candidate pool through
  `TierMapper.matches_section` and discarded the losing side without a
  `RejectedItem`, so `withholding` reported `total: 0` on a pack whose every
  candidate had been routed away — an affirmative wrong signal, and a stronger
  one than the silence #404 replaced. It is recorded now, as
  `withholding.section_filtered` on the `PACK_ASSEMBLED` payload of every
  sectioned build. It is deliberately **not** a `by_reason` group and does not
  enter `total`: replaying the two shipped section presets over the reference
  deployment's 47 flat packs, the routing removes at least one served item on
  46 and 47 of them (median 10 and 16), so an unconditional line would print on
  essentially every sectioned pack and become the noise `format_withholding_note`
  exists to avoid. The caller-facing sentence therefore renders **only when the
  pack served nothing** — the case the ambiguity actually bites, and the case
  where the count is small and load-bearing (one of the four sectioned packs
  this deployment has ever assembled served zero items). The replay is a
  *sound* basis for the first of those numbers and not for the second: it
  reads `injected_items[]`, which sees only what a flat budget already kept
  (under-counts routing) and carries neither `retrieval_affinity` nor `scope`
  though `matches_section` reads the first before any heuristic (over-counts
  it). The per-pack medians rise to 28 and 53 once the real tags and the
  budget-cut candidates are restored, so the `by_reason` conclusion holds a
  fortiori; the simulated *empty-pack* rate does not survive the same
  correction (10 of 47 → 7 → 0) and is an upper bound only, which is why
  `section_filtered` is emitted on every build rather than left to
  simulation. Cross-section survivors are subtracted by
  the existing `{rejected} − {served}` definition; the routed set is computed as
  "matched no section at all" rather than per-section, so an item a section
  matched and then cut on `max_items` keeps that attribution instead of losing
  it to whichever row landed first. (#440)
- **`build_sectioned`'s rejection telemetry was unpinned: every `_reject` call
  in it could be deleted with the full suite green.** The *filtering* half of
  each gate was covered; the *emission* half was not, on the sectioned path
  only — four of five calls survived deletion against 972 retrieval tests, and
  a missing one silently under-reports what a sectioned pack withheld. Missing
  tests added for the structural, meta-Activity, session-dedup and
  per-section token-budget gates, each verified to fail against the un-emitted
  source. Two fixtures that hid it are fixed: the sectioned meta-Activity count
  test used one dropped and one kept item, so `len(dropped) == len(deduped)`
  and the assertion could not separate the two quantities, and no test asserted
  a rejection row's `item_type` or `relevance_score` against a pool carrying
  more than one of either — both mutants (a hard-coded `item_type`, a
  hard-coded score) survived. That second fix is scoped to the shared
  `_reject` helper; the six sites that build a `RejectedItem` by hand still
  take a hard-coded `item_type` or score against the green 992-test retrieval
  suite (11 of 12 such mutants survive it; the full suite was not run against
  them). Latent in the narrow sense that nothing *branches* on either field —
  `summarize_withheld` reads only `item_id` and `reason`, and both are pinned.
  **The wider reading of that sentence — that nothing reads the two fields at
  all — is wrong, and #456 below corrects it**: both are returned by
  `POST /packs` as `retrieval_report.rejected_items[]` and rendered by the
  Memory Explorer. (#447)
- **The same uniformity flaw at the six sites `_reject` did not reach.**
  `max_items` and `token_budget` on the flat path, both `dedup` branches,
  `semantic_dedup`, and the content floor in `excerpts.py` each hand-wrote the
  identical four-field copy off a `PackItem`, and **eleven of the twelve `item_type` / `relevance_score` mutants across them survived the full default selection (6,468 passing on `a40b027`)** — the identical count #456 measured over the 992-test retrieval subset, so widening the selection caught nothing extra; the one that dies is `dedup`'s `existing.relevance_score`, held by a single pre-existing assertion in `test_pack_builder.py::TestRejectionTracking::test_dedup_rejection_tracked`. So all six
  could have been constant-folded, mistyped, or copied off the wrong object
  and stayed green — the #447 flaw again, six times over. **#456 called it
  purely latent on the grounds that nothing reads either field, and that is
  not quite right**: `summarize_withheld` does key only on `item_id` and
  `reason`, but both fields are serialised into
  `PACK_ASSEMBLED.payload["rejected_items"]`, returned to every REST/SDK caller
  by `POST /packs` (`trellis_api/routes/retrieve.py` hands back
  `pack.retrieval_report.model_dump()` whole), and rendered by the Memory
  Explorer's pack view as the *Type* and *Relevance* columns of its "Rejected
  items" table. The REST surface is the load-bearing half of that — it is a
  programmatic contract, not a screen someone has to open. Nothing *branches* on
  them — which is why every mutant stayed green — but a wrong value was being
  handed to a caller and shown to an operator as fact, not left unread. The six
  are now one constructor, `RejectedItem.from_pack_item`. It sits on the
  **schema** rather than on `PackBuilder` because the content floor is a gate
  too and `trellis.retrieve.excerpts` is imported *by* `pack_builder` — a
  builder-side helper is unreachable from there without an import cycle;
  `PackBuilder._reject` stays as its plural form, for the gates that reject a
  whole slice at once. Consolidation alone would not have made the fields
  observable, only reduced the number of places they can go wrong, so the
  tests are written **per gate** and assert through a real `build` against
  pools carrying two distinct `item_type`s and two distinct scores: reapplied
  to the pre-consolidation source, all twelve mutants now die — each to the
  test for its own gate — as do all four mutants on the single constructor
  (both copied fields, plus dropping the `strategy_source` override and
  dropping its fall-back). Behaviour is unchanged, and the equivalence proof is
  the new tests **reapplied to the old six-copy source**: every test that can
  run there passes (6,474; the only three failures are the direct unit tests of
  `from_pack_item` itself, which cannot exist against a source that does not
  define it), *and* all twelve mutants die against that same old source with
  those same tests. The second half is what makes the first half mean anything
  — a suite green on both sources proves equivalence only if it can tell the
  two apart, and this one demonstrably can. (#456)

- **Tag refresh rewrote every stale document, even when nothing changed.** The
  tags-unchanged early-out in `classify/refresh.py` dropped only
  `importance_scored_at` from its before/after comparison, but
  `to_content_tags()` mints a fresh `classified_at` on every call — so the two
  dicts always differed and the branch could never fire on the batch path.
  Consequences: `trellis classify backfill --dry-run` reported what was
  *stale* rather than what would *change*, and a live run rewrote every stale
  row and emitted an empty-diff `TAGS_REFRESHED` for each, defeating the audit
  trail. Both stamps are now excluded, and unchanged items are counted under
  the new `skipped_unchanged`.
- **A scalar `content_tags.domain` was shredded into one domain per
  character.** On the safe `include_domain=False` path the prior domain was
  carried forward with `list(...)`, so a legacy `"payments"` became
  `['p','a','y',...]` — which `ContentTags` validates happily and no domain
  filter ever matches, silently hiding the document from every domain-scoped
  query. The flat scalar shape is legal elsewhere in the repo
  (`analyze.domains`, `retrieve.evaluate` both handle it). Now normalised;
  a `content_tags` value that is not a mapping at all is treated as untagged
  (warned, re-classified) instead of raising.
- **Session capture no longer no-ops silently on a misconfigured judge.**
  `_build_llm_client` swallowed every failure and returned `None`, and
  `distill_session` fail-closes on `None` — so a broken `llm:` block produced a
  sweep that judged nothing, wrote nothing, advanced no watermark, and exited
  `0`. It now raises `CaptureJudgeUnavailableError`; every front door exits
  non-zero with the remediation, and a judge that disappears *mid*-sweep is
  reported as `sessions_judge_unavailable` (also a non-zero exit) rather than a
  warning in the log. The entry point also pins structlog to stderr so the JSON
  report on stdout stays parseable.
- **SQLite concurrent ingest race.** Partial fix in [#117](https://github.com/ronsse/trellis-ai/pull/117) (`busy_timeout=10s`) closed the named "database is locked" symptom; the deeper Python-level `sqlite3.ProgrammingError: cannot commit - no transaction is active` race remained. Full fix in [#131](https://github.com/ronsse/trellis-ai/pull/131): WAL mode + thread-local `Connection` pool via the existing `_conn` property forwarder; `_ensure_wal_mode` retry helper covers the Windows WAL-transition race that `busy_timeout` alone misses. `test_concurrent_ingests` goes from ~12% flaky to **100/100 deterministic** under tight repeat-loops.
- **ArcadeDB registry-path schema-migration bypass.** The new typed-property + `FLOAT (MIN 0.0, MAX 1.0)` constraint installed only on the direct-construct test path; in production deployments using `StoreRegistry.from_config()` the server-side constraint never landed. Fixed in two passes: [#126](https://github.com/ronsse/trellis-ai/pull/126)'s reviewer caught the new-driver bypass (registry now runs the migration itself before injecting the driver); [#137](https://github.com/ronsse/trellis-ai/pull/137) closed the cached-driver short-circuit AND stopped stripping `http_url` from forwarded params (kept the `password` strip — preserves the constructor's driver-XOR-password mutex).
- **Phase 5 test-ordering flake.** Seven tests in `test_dispatcher_phase5.py` / `test_recording_phase5.py` passed in isolation but failed in full-suite ordering. Root cause: `structlog.cache_logger_on_first_use=True` interacting with the CLI conftest's `TRELLIS_LOG_LEVEL=CRITICAL` monkeypatch — module-level loggers cached a CRITICAL-only bind on `BoundLoggerLazyProxy` that `structlog.configure()` and `reset_defaults()` do not evict. Fix: package-scoped autouse finalizer in `tests/unit/cli/conftest.py` walks `gc.get_objects()` for live proxies and evicts cached attrs at package teardown. 3/3 consecutive full-suite runs green. ([#138](https://github.com/ronsse/trellis-ai/pull/138))

### Refactored

- **`src/trellis/learning/observations.py` → `src/trellis/learning/pack_observations.py`.** Disambiguates the EventLog-bridge module (plural, dict-keyed on `pack_id`) from the new singular `Observation` entity type. One source import + three doc references updated; `git mv` preserves history. No back-compat shim per POC directive. ([#130](https://github.com/ronsse/trellis-ai/pull/130))
- **`EXIT_*` constants adopted across 9 CLI modules** (47 sites converted). `admin.py`'s `code=2 "critical"` semantic conflict with the ADR's `2 = validation error` resolved per site: `graph-health` / `check-extractors` → `EXIT_INTERNAL`; migration step errors → `EXIT_STORE`; capacity-exceeded → `EXIT_INTERNAL`; config-file / YAML / graph-block input errors → `EXIT_VALIDATION`. Module-local `_EXIT_*` literals in `admin_migrate_provenance.py` replaced with imports. ([#139](https://github.com/ronsse/trellis-ai/pull/139))
- **`PackBuilder._raise_if_blocking_strategy_failures` helper** extracted to dedup the required-strategy / all-strategies-failed raise logic between `build()` and `build_sectioned()` so the two surfaces stay in lockstep. ([#136](https://github.com/ronsse/trellis-ai/pull/136))

### Documentation

- **`docs/design/plan-cleanup-silent-fallbacks.md`** §5 updated with all phase PR cross-references and helper-aware DEFECT counts.
- **`docs/design/adr-cli-exit-codes.md`** — new ADR (status: accepted), introduced in [#123](https://github.com/ronsse/trellis-ai/pull/123).
- **`audit/silent_fallbacks_2026-05-12-baseline.md`** + **`audit/silent_fallbacks_2026-05-12-final.md`** + **`audit/silent_fallbacks_2026-05-13-phase8-final.md`** capture the rolling audit history (baseline → post-cleanup → post-Phase-8).
- **`TODO.md`** — Self-improvement Cohort 1 items marked complete; new "Deferred / gated to next cycle" subsection captures Item 7 Cohort 2 + conditional Phase 8.1. ([#141](https://github.com/ronsse/trellis-ai/pull/141))

### Notes for adopters

- The `EXIT_*` constants are now the canonical exit-code surface for the CLI. Operators wiring CI gates around exit codes should read [`docs/design/adr-cli-exit-codes.md`](docs/design/adr-cli-exit-codes.md).
- `Observation.confidence` is now optional; if you were relying on the field being present, set a default at the consumer.
- `Measurement` edges now use `hasMeasurement`; downstream graph queries that filtered on `hasObservation` for measurement nodes must update.
- Meta-Activities filtered from packs by default. To surface them (e.g., when debugging the meta-analysis loop), pass `include_meta=True` to `PackBuilder.assemble()`.
- Item 7 Cohort 2 (autonomous Claude Code spawn) is deferred. Proposal generation in this release is markdown-only; nothing in this release writes code on the user's behalf.

## [0.8.0] - 2026-05-12

First wave of the **self-improvement program** scoped in [`docs/design/plan-self-improvement-program.md`](docs/design/plan-self-improvement-program.md). Five PRs landed in one batch.

### Added

- **`EXTRACTION_FAILED` event type + `emit_extraction_failure()` helper** ([`src/trellis/extract/telemetry.py`](src/trellis/extract/telemetry.py)) — sampling cap (10 per `(extractor_id, prompt_hash, failure_kind)` cluster per 10-minute window, env-tunable), PII redaction (email / UUID / SSN-shape) bounded at 200 chars. Replaces silent JSON-parse swallows in `LLMExtractor.extract()` and `trellis_workers.learning.miner._parse_candidates` with emit-then-raise. `ExtractionDispatcher` is the *one* legitimate degrader — catches the new raises, emits a `tier_fallback` event with the original failure_kind on `error_class`, continues. ADR: [`docs/design/adr-extraction-failure-telemetry.md`](docs/design/adr-extraction-failure-telemetry.md). Item 4 of the self-improvement program. ([#110](https://github.com/ronsse/trellis-ai/pull/110))
- **Well-known promotion loop** ([`src/trellis/learning/schema_evolution.py`](src/trellis/learning/schema_evolution.py)) — `WELL_KNOWN_CANDIDATE` event type + `analyze_well_known_candidates()` analyzer. Surfaces open-string `node_type` / `edge_kind` values that meet promotion thresholds (count, distinct extractors, distinct domains, signal quality, time window). **Surface-only**: never auto-mutates `well_known.py`. Promotion is human-gated via ADR amendment. Includes `trellis analyze schema-evolution` + `trellis admin draft-promotion-adr <candidate_id>` CLI subcommands. Cooldown + recurrence handling deduplicates re-emission on growth / threshold-cross. Filters out `extractor_id startswith "trellis_meta_"` so future dogfooding writes won't feed back into promotion counts. ADR: [`docs/design/adr-well-known-promotion-loop.md`](docs/design/adr-well-known-promotion-loop.md). Item 5. ([#111](https://github.com/ronsse/trellis-ai/pull/111))
- **Self-improvement program docs** — umbrella plan + 5 ADR/plan pairs (Items 1, 4, 5, 6, 7) + plan-only entries for Items 2 + 3 + 2 cleanup tracks + 9-axis program-level eval spec + follow-on `adr-graph-shape-constraints.md` (lightweight SHACL-inspired declarative validation, scoped after this program). All in [`docs/design/`](docs/design/). ([#108](https://github.com/ronsse/trellis-ai/pull/108))
- **Silent-fallback audit script + 2026-05 baseline report** ([`scripts/audit_silent_fallbacks.py`](scripts/audit_silent_fallbacks.py), [`audit/silent_fallbacks_2026-05.md`](audit/silent_fallbacks_2026-05.md)) — AST-based deterministic scanner, classifies each `except` clause into DEFECT / GRACEFUL-DEGRADATION / GUARD / TEST-ONLY. 153 sites flagged, 112 DEFECT (73%). Surfaced an invisible retention-drift bug at `retention.py:169` (silently masks `datetime.fromisoformat` errors) tracked as a standalone P0 fix. Pre-audit speculation about embedder / policy-gate concentration turned out wrong; actual top files are `mcp/server.py` (31 DEFECT), `stores/registry.py` (16 DEFECT), `migrate/graph_migrator.py` (9), `retrieve/pack_builder.py` (9). C2 Phase 0. ([#112](https://github.com/ronsse/trellis-ai/pull/112))
- **`trellis admin init-learning-params` subcommand** ([`src/trellis_cli/admin.py`](src/trellis_cli/admin.py)) — seeds `~/.config/trellis/learning_params.yaml` with the recommended noise / promote thresholds so `trellis analyze learning-candidates` stops WARNing about defaulted values.

### Changed (breaking — POC stage)

- **`analyze_learning_observations()` now requires a `registry: ParameterRegistry` kwarg.** Calling without it raises `TypeError`. A registry that lacks the four required keys (`noise_success_threshold`, `noise_retry_threshold`, `promote_success_threshold`, `promote_retry_threshold`) raises `KeyError` naming the missing key + remediation command. Removes the silent-fallback path to hard-coded module constants. Item 3. ([#109](https://github.com/ronsse/trellis-ai/pull/109))
- **`LLMExtractor.extract()` and `PrecedentMiner._parse_candidates()` now raise `ExtractionFailureError`** on parse / validation failure instead of returning empty results. The dispatcher catches and degrades explicitly via a `tier_fallback` event; direct callers must do the same if they want graceful degradation. ([#110](https://github.com/ronsse/trellis-ai/pull/110))
- **`LEARNING_*_KEY` + `LEARNING_SCORING_COMPONENT` + `REQUIRED_LEARNING_PARAMETER_KEYS` exported from `trellis.learning`** as the single source of truth for the registry-key strings (previously duplicated across `scoring.py`, `analyze.py`, and test fixtures). ([#109](https://github.com/ronsse/trellis-ai/pull/109))

### Removed

- **`_NOISE_SUCCESS_THRESHOLD`, `_NOISE_RETRY_THRESHOLD`, `_PROMOTE_SUCCESS_THRESHOLD`, `_PROMOTE_RETRY_THRESHOLD`** hard-coded module constants from [`src/trellis/learning/scoring.py`](src/trellis/learning/scoring.py). Values now live in the operator-facing `LEARNING_PARAMETER_SEED_DEFAULTS` in `trellis_cli/analyze.py` (CLI seed) and in the ParameterRegistry the library requires. ([#109](https://github.com/ronsse/trellis-ai/pull/109))

### Cleanup

- Per-file simplify pass over each of the four code PRs in this wave: −104/+46 (#109), −42/+19 (#110), −18 net (#111), −125 (#112). Dead-code removals plus a POC-directive violation caught **inside the audit script itself** (a bogus `except Exception` around `ast.unparse`).

### Notes for adopters

POC directives now apply across this surface: no silent fallbacks, no backwards-compat shims, loud on misuse, no half-finished implementations. See [`docs/design/plan-self-improvement-program.md`](docs/design/plan-self-improvement-program.md) §2 for the full spec; the four cleanup tracks ([`plan-cleanup-dead-code.md`](docs/design/plan-cleanup-dead-code.md), [`plan-cleanup-silent-fallbacks.md`](docs/design/plan-cleanup-silent-fallbacks.md)) sequence the broader sweep.

## [0.7.0] - 2026-05-11

**ArcadeDB becomes the blessed graph + vector substrate** for self-hosted AWS deployments (Apache 2.0, Bolt + openCypher 25 at 97.8% TCK, native HNSW via jVector).

### Added

- **ArcadeDB graph backend** ([`src/trellis/stores/arcadedb/`](src/trellis/stores/arcadedb/)) — thin adapter over a shared [`BoltOpenCypherGraphStore`](src/trellis/stores/bolt_opencypher/graph.py) base class. Neo4j now subclasses the same base; ~1000 LOC of Cypher payload + SCD-2 logic shared between the two backends. (commits `ae410aa`, `5d85a27`)
- **ArcadeDB vector backend** — SQL-over-HTTP path with `LSM_VECTOR` index + `vectorNeighbors` function. Graph and vector see the same `(:Node)` rows but use different protocols. (commit `08714f3`)
- **ADR: [`adr-arcadedb-blessed-substrate.md`](docs/design/adr-arcadedb-blessed-substrate.md)** documenting the substrate decision (replaces LanceDB; preserves Neo4j as a supported alternative).
- **[`docs/deployment/recommended-config.yaml`](docs/deployment/recommended-config.yaml)** — three blessed shapes: local Neo4j + SQLite, cloud AuraDB + Postgres, ArcadeDB + Postgres. Smoke test pins the per-block backend contract.

### Removed

- **LanceDB substrate** ([commit `29175d3`](https://github.com/ronsse/trellis-ai/commit/29175d3)) — removed in favor of ArcadeDB for the blessed self-hosted graph + vector path. LanceDB worked but pinned a non-standard wire format; ArcadeDB's Bolt + openCypher matches the rest of the stack.

## [0.6.0] - 2026-05-11

Two themes ship together: the v0.5.x deprecation window finally closes (Phase 6 PR 2 removals), and the cold-start / Reading-B story lands as the spec + supporting code surface a green-field user needs to feed Trellis from scratch.

### Added — cold-start specification + supporting code

- **Cross-database routing properties** on dataset-shaped entities ([`src/trellis/schemas/well_known.py`](src/trellis/schemas/well_known.py)). New canonical convention: `source_system`, `connection_ref`, `database_name`, `schema_name`, `physical_uri`. Populated automatically by `DbtManifestExtractor` (from manifest `metadata.adapter_type`) and `OpenLineageExtractor` (from namespace URI scheme). Query-engine agents now read routing from the entity properties rather than getting it from their prompt or out-of-band config.
- **`"dataset"` → `Dataset` canonical alias** in [`src/trellis/schemas/well_known.py`](src/trellis/schemas/well_known.py). OpenLineage's lowercase output now buckets correctly with the canonical Dataset type at retrieval.
- **`sources.yaml` schema + loader** ([`src/trellis/extract/sources.py`](src/trellis/extract/sources.py)). Declarative source registry: one entry per upstream system, path-or-endpoint XOR, env-var-only credential refs (never inline secrets), unique-name validation, optional `enabled` and `tier_override` fields. Consumed by the new refresh CLI; ad-hoc per-source invocations still work without it.
- **`trellis extract refresh` CLI** ([`src/trellis_cli/extract_refresh.py`](src/trellis_cli/extract_refresh.py)). Two invocation forms: `--source <name>` (looks up `sources.yaml`) or `--type <type> --path <path>` (one-shot). For each entity touched, computes a property-level diff against the prior state and emits a `TAGS_REFRESHED` event with the structured before/after payload. Wires cleanly into cron / GitHub Actions / Airflow / K8s CronJob — Trellis remains the substrate, your scheduler runs the loop.
- **Demo migration** ([`src/trellis_cli/demo.py`](src/trellis_cli/demo.py) + [`examples/cold-start-fixture/`](examples/cold-start-fixture/)). `trellis demo load` now also runs a dbt + OpenLineage fixture through the *real* extractor + governed mutation pipeline alongside the legacy hand-coded narrative content. Same code path a production deployment uses — kills drift between "demo" and "real ingestion." Fixture is hand-editable for drift-detection demos.
- **Sample query-engine agent + Makefile** ([`examples/docker-demo/`](examples/docker-demo/)). `make -C examples/docker-demo demo` runs an annotated end-to-end script in under 60 seconds: seeds the cold-start fixture in-process, prints the routing properties on dataset entities, sketches the closing of the feedback loop. No Docker required for v1; the in-memory ASGI shim does the job.

### Added — cold-start documentation (four cornerstone guides)

- **[`docs/agent-guide/modeling-guide.md`](docs/agent-guide/modeling-guide.md)** — extended with five new sections: the four-store mental model (graph / document / blob / vector), reference-vs-summary decision matrix, cross-database routing properties contract, a third worked example covering curated knowledge derivation from SQL query logs (`JoinPattern` / `AccessPattern` / `HotDataset`), and the freshness-signals model (`valid_from` / `importance_scored_at` / `TAGS_REFRESHED` / `Lifecycle.state`).
- **[`docs/agent-guide/source-modeling-cookbook.md`](docs/agent-guide/source-modeling-cookbook.md)** — new doc. Per-source recipes for Markdown docs, Jira, Confluence, SQL query logs, Unity Catalog, and git repos. Entity types, edges, reference-vs-summary tradeoffs, recommended curated derivations, refresh cadence.
- **[`docs/agent-guide/extractor-authoring.md`](docs/agent-guide/extractor-authoring.md)** — new doc. The `Extractor` Protocol contract, tier semantics (`DETERMINISTIC` / `HYBRID` / `LLM`), purity rule, idempotency keys, entry-point plugin registration, telemetry contract, annotated walks of the dbt + OpenLineage reference implementations, a MVP skeleton.
- **[`docs/agent-guide/freshness-and-curation.md`](docs/agent-guide/freshness-and-curation.md)** — new doc. The two refresh modes (periodic pull vs pushed events), `trellis extract refresh` CLI walkthrough, scheduler patterns (cron / GHA / Airflow / K8s CronJob), curator workflows, lifecycle transitions, the variation → selection loop.
- **[`docs/agent-guide/quickstart-query-agent.md`](docs/agent-guide/quickstart-query-agent.md)** — new doc. Install → seed → CLI verify → run sample agent → MCP integration → drift test. The "5-minute from `git clone` to working query-engine agent" walkthrough.

### Removed

- **Flat `StoreRegistry` properties** — `trace_store`, `document_store`, `graph_store`, `vector_store`, `event_log`, `blob_store`. Use `registry.knowledge.<store>` (graph, vector, document, blob) or `registry.operational.<store>` (trace, event_log). Deprecated since v0.4.0.
- **Flat `stores:` config block** in `~/.trellis/config.yaml`. Use `knowledge:` / `operational:` plane blocks. Deprecated since v0.4.0.
- **`TRELLIS_PG_DSN` env-var fallback.** Set `TRELLIS_KNOWLEDGE_PG_DSN` and `TRELLIS_OPERATIONAL_PG_DSN` instead (both can point at the same DSN). Deprecated since v0.4.0.
- **`trellis admin migrate-config` CLI.** The flat → plane-split migrator was a one-shot helper for the deprecation window; with the flat block gone there is nothing to migrate.
- **`trellis_api/models.py` re-export shim** and **`trellis_api/deprecation.py`** infrastructure (the `DeprecationNotice` DTO and `ROUTE_DEPRECATIONS` registry that drove `Sunset` / `Deprecation` response headers on legacy routes). All API DTOs now live in `trellis_wire.dtos`; legacy route paths are gone.
- **`PACK_PUBLISH` / `PACK_INVALIDATE` mutation operations.** Both were declared in the operation enum but had no handlers and no callers — dead surface.

## [0.5.1] - 2026-04-29

### Added

- **`PgVectorStore` dim-mismatch fail-fast** ([#64](https://github.com/ronsse/trellis-ai/pull/64)). On `_init_schema`, after `CREATE TABLE IF NOT EXISTS vectors` no-ops against an existing table, the store reads the actual column dim from `pg_attribute` and raises `ValueError` if it doesn't match `self._dimensions`. Pre-fix the store silently inherited the old dim and crashed on the first upsert with `DataException: expected N dimensions, not M`. Error message offers two resolutions — pass the matching dim, or DROP TABLE.
- **AuraDB vector-index cohabitation documentation** ([#64](https://github.com/ronsse/trellis-ai/pull/64)). New section in [`docs/deployment/neo4j-auradb.md`](docs/deployment/neo4j-auradb.md) covering the "one vector index per `(label, property)` pair" constraint, what each consumer (unit tests, eval scenarios, loader) does, and the recommendation to use separate AuraDB Free instances. Two new troubleshooting rows.
- **Scenario 5.4 — agent-loop convergence** ([`eval/scenarios/agent_loop_convergence/`](eval/scenarios/agent_loop_convergence/scenario.py)). Synthetic agent runs N rounds of build-pack → grade-coverage → record-feedback. Periodic effectiveness + advisory fitness loops tag noise items and score advisories. Convergence delta = mean useful-fraction on last quarter minus first quarter. Default 30 rounds × 3 domains × 4 traces / domain on SQLite completes in ~1.4s. Plan §5.4.
- **Scenario 5.5 — multi-backend feedback loop** ([`eval/scenarios/multi_backend_feedback/`](eval/scenarios/multi_backend_feedback/scenario.py)). Runs the convergence loop scenario 5.4 measures against three handles (sqlite / postgres / neo4j_op_postgres) and diffs loop counters + convergence deltas. `vector_store` + `document_store` pinned to SQLite across all handles so cross-backend drift is attributable to the feedback path under test (event_log + trace + graph). Live 3-handle run on Neon + AuraDB Free showed identical loop counters across all three. Plan §5.5.2 row 3.
- **EventLog → learning.scoring promote bridge** ([`src/trellis/learning/pack_observations.py`](src/trellis/learning/pack_observations.py)). `build_learning_observations_from_event_log` joins `PACK_ASSEMBLED` + `FEEDBACK_RECORDED` events on `pack_id` and produces the observation shape `analyze_learning_observations` consumes. Closes the §5.5.2 row 2 gap where the dual-loop's *promote* half was implementation-only with zero callers in the source tree. The file-only JSONL variant is logged in TODO.md as a deferred ADR-shaped item — `PackFeedback` carries no per-item shape so a JSONL bridge would need either a schema extension or a sibling `pack_assembly.jsonl`.
- **Live-backend wipe orchestrator** ([`eval/_live_wipe.py`](eval/_live_wipe.py)). Single `wipe_live_state(registry)` call that dispatches by store type so scenarios 5.1, 5.3, and 5.5 all share one hygiene path. SQLite is a no-op via type-name short-circuit. Replaces three handle-name-coupled helpers in 5.5 and adds wipe to 5.1 + 5.3 (which previously had none and were silently contaminated by stale rows on the shared Neon + AuraDB test DBs).
- **Regime-shift demo mode for scenario 5.4** — `regime_shift_round` + `advisory_min_sample_size` kwargs make the advisory suppression branch fire end-to-end on a controlled corpus (3 anti-pattern advisories suppressed at the pre-row-3 corpus baseline). Restoration is unit-test-only by architectural fence — see TODO.md "Advisory restoration unreachable in scenario context".
- **`helpful_item_ids`-driven `usage_rate` in `analyze_effectiveness`** ([`src/trellis/retrieve/effectiveness.py`](src/trellis/retrieve/effectiveness.py)). Switches noise tagging from pack-level success rate to per-item agent reference signal when the corpus carries it; back-compat fallback to the old success-rate heuristic when `helpful_item_ids` is absent. Flipped scenario 5.4's `convergence.useful_delta` from -0.131 to +0.652 on the baseline run.

### Changed

- **Bulk fast paths for `upsert_nodes_bulk` + `upsert_edges_bulk` across all three graph backends** ([#60](https://github.com/ronsse/trellis-ai/pull/60), [#62](https://github.com/ronsse/trellis-ai/pull/62), [#63](https://github.com/ronsse/trellis-ai/pull/63)). Pre-fix: the bulk paths looped per-row `upsert_node` / `upsert_edge` with per-row commits; on managed Postgres + AuraDB the round trips dominated wall time. Post-fix: pre-validate, bulk-fetch existing rows once, close priors in a single statement, INSERT all new versions via bulk syntax, single commit at end. Same atomicity story (one transaction wraps the batch, strictly stronger than the prior per-row commit loop). Measured: SQLite **32 → 33,464 nodes/sec** on fresh-bulk (~1000×); Postgres **1–5 → 1794 nodes/sec** on Neon (~300–1000×); Neo4j **45 → 3643 nodes/sec** on AuraDB Free (~80×) via a CREATE-only branch when the role-immutability pre-fetch returns empty.
- **Eval scenarios 5.1 + 5.3 use `vector_store.upsert_bulk`** ([#61](https://github.com/ronsse/trellis-ai/pull/61)). Both `populated_graph_performance` and `multi_backend_equivalence` were doing per-row `vector_store.upsert()` in Python loops — 200 round trips at ~70ms each on AuraDB Free dominated each scenario's ingest metric. Switched to the bulk method: `ingest_nodes_per_sec.neo4j` in scenario 5.3 climbed from 40 to 219.86 and the scenario reports `pass` for the first time.
- **`eval/generators/graph_generator.py` default `embedding_dim` 16 → 3** to align with the pgvector contract suite's `DIMS=3` constant. The shared Neon test DB has a single `vectors` table; PR #64 added the construction-time fail-fast on dim mismatch but didn't align defaults — eval scenarios at default settings would always trip the new check. Cosine similarity at dim=3 still surfaces cross-backend equivalence drift; vector quality is not what 5.1 measures.
- **Scenario 5.4 corpus generator anchors required entities** in trace sampling, and `DOMAIN_TEMPLATES.query_intent` strings rewritten to mention every required entity by name. Levels per-domain `success_rate` from skewed (`software_engineering=0.0`, `data_pipeline=1.0`, `customer_support=0.0`) to uniform `1.0`. Pivots scenario 5.4's primary convergence gate from `weighted_delta` to `useful_delta` (the post-fix corpus is uniform enough that the breadth-weighted score under-credits successful noise tagging).
- **Scenario 5.4 advisory wiring** — `PackBuilder` now receives `advisory_store` so attached advisories show up in `PACK_ASSEMBLED.advisory_ids`, and advisories generate only on the first periodic pass so IDs stay stable for presentation accumulation. Production gates (`_ADVISORY_MIN_PRESENTATIONS = 3`, `_MIN_SAMPLE_SIZE = 5`) **were not changed** — the original symptom was scenario-driven, not threshold-driven.

### Fixed

- **`eval/runner.py` UTF-8 encoding** — `Path.write_text` defaulted to cp1252 on Windows and crashed on Unicode characters in finding / decision text. Reports are machine artifacts; UTF-8 is the only sane wire format.

### Removed

- **`EvalQuery.expected_categories` field** in [`eval/generators/trace_generator.py`](eval/generators/trace_generator.py). Defined but never set or read — scenarios pass `expected_categories=["entity_summary"]` directly to `EvaluationScenario` at score time. Surfaced by the live-data revisit's dead-code audit.

## [0.4.0] - 2026-04-20

### Added

- **`trellis serve` CLI subcommand** — runs the REST API + UI with configurable `--host`, `--port`, `--config-dir`. Replaces the hardcoded `0.0.0.0:8420` in `trellis_api.app.main` and configures structured logging before uvicorn starts. Suitable for container ENTRYPOINTs.
- **`/healthz` and `/readyz` probe endpoints** — liveness (never touches stores) and readiness (calls `registry.operational.event_log.count()`, returns 503 until initialized). Wired for ECS, Kubernetes, and ALB target-group health checks. Unversioned, outside `/api/v1`.
- **Structured JSON logging** (`trellis_api.logging.configure_logging()`) controlled by `TRELLIS_LOG_FORMAT=json|console` and `TRELLIS_LOG_LEVEL`. JSON is the container default for CloudWatch / container log-driver ingestion.
- **Multi-stage Dockerfile** — `python:3.12-slim` base, `uv` builder, non-root runtime user, `[cloud,llm-openai]` extras, container-level `HEALTHCHECK` on `/healthz`. Plus `.dockerignore`.
- **Local `docker-compose.yml`** — offline rehearsal of the AWS ECS + RDS path. Boots the API container against `pgvector/pgvector:pg16` with the same code paths the cloud deployment uses. Exercises `trellis_knowledge` + `trellis_operational` schemas via the committed [`deploy/init-db.sql`](deploy/init-db.sql) init script and a mounted [`deploy/config.compose.yaml`](deploy/config.compose.yaml).
- **Cloud deployment documentation** — [`docs/deployment/aws-ecs.md`](docs/deployment/aws-ecs.md) runbook (ECR push, RDS + pgvector, S3 + VPC gateway endpoint, Secrets Manager, full task-definition JSON, bastion + MCP-stays-local note, backups), [`docs/deployment/local-compose.md`](docs/deployment/local-compose.md) smoke-test runbook, and [`docs/deployment/config.yaml.aws.example`](docs/deployment/config.yaml.aws.example) as a reference production config.
- **Client-repo starter scaffold** ([`examples/client_starter/`](examples/client_starter/)) — complete extract → ingest → retrieve loop showing the recommended layout for a consumer integrating Trellis from a separate Python repo. Demonstrates namespaced entity/edge types, a wrapped `TrellisClient` factory (remote or in-memory), a pure-function `DraftExtractor`, evidence ingestion, and pack retrieval. Verified end-to-end locally.

### Changed

- `trellis_api.app.main()` now accepts `host` and `port` parameters and configures logging before starting uvicorn (preserves the `DEFAULT_HOST = "0.0.0.0"`, `DEFAULT_PORT = 8420` behavior for existing callers).

### Resolved

- **SurrealDB BSL-1.1 license question** (previously tracked as an open item in [TODO.md](TODO.md)). SurrealDB 3.0 is BSL 1.1 with Change Date 2030-01-01 → auto-converts to Apache 2.0. The Additional Use Grant forbids only offerings "that enable third parties to create, manage, or control schemas or tables" — i.e. competing DBaaS products. Trellis consumers embedding SurrealDB as a hidden backend are allowed. If SurrealDB is picked, it must ship behind a `[surrealdb]` optional extra with the DBaaS carve-out documented in the backend-selection ADR.

## [0.3.2] - 2026-04-17

### Fixed

- Publish workflow's `publish` job failed at `actions/checkout` with "repository not found" because the explicit `permissions: id-token: write` block implicitly set `contents: none`. Added `contents: read` alongside the OIDC token permission.

## [0.3.1] - 2026-04-17

### Fixed

- `mypy` error in [`src/trellis_sdk/async_client.py`](src/trellis_sdk/async_client.py) that blocked the `test` job in the publish workflow. The `type: ignore[arg-type]` was on the wrong line inside a multi-line `httpx.AsyncClient(...)` call. The initial `v0.3.0` tag never produced a PyPI artifact — this is the first actual release.

## [0.3.0] - 2026-04-17

### Breaking changes

- **Removed `trellis-mcp-legacy` entry point** and deleted `src/trellis/mcp_server.py`. The current MCP server lives at `src/trellis/mcp/server.py` and is exposed as `trellis-mcp`. Anyone invoking `trellis-mcp-legacy` should switch to `trellis-mcp`.
- **Removed `[langgraph]` optional extra.** The LangGraph integration is no longer shipped in the wheel — it lives in [`examples/integrations/langgraph/`](examples/integrations/langgraph/) as a copy-paste reference template. Install `langgraph` and `langchain-core` directly in your project and copy `tools.py` in.
- **Moved `integrations/` to `examples/integrations/`.** None of the integrations (LangGraph, Obsidian, OpenClaw) ship in the wheel. They are reference templates you copy into your project. Test imports updated from `integrations.obsidian.*` to `examples.integrations.obsidian.*`.

### Added

- **PyPI publishing pipeline**: trusted-publisher (OIDC) workflow, `make build`/`verify-wheel`/`publish-check` targets, `workflow_dispatch` re-run path, `twine check` step, [RELEASING.md](RELEASING.md) runbook.
- **Examples directory** ([`examples/`](examples/)): SDK local + remote demos, retrieve→act→record loop, custom extractor, custom classifier, LangGraph agent, batch ingest script, and an MCP-from-Claude-Code walkthrough.
- **Skill templates** ([`skills/`](skills/)): drop-in Claude Code skills for `retrieve-before-task`, `record-after-task`, `link-evidence`.
- **MCP setup guides** for Claude Code, Cursor, and Claude Desktop in [`docs/getting-started/`](docs/getting-started/).
- **GitHub repo hygiene**: issue templates (bug, feature, config), PR template.
- **Python 3.13 support** added to CI matrix and PyPI classifiers.
- **`py.typed` markers** for `trellis_cli`, `trellis_sdk`, `trellis_api`, `trellis_workers` so type checkers see them as typed (`trellis` already had one).

### Changed

- **MCP server documentation now lists 11 tools, not 8.** The three sectioned-context tools (`get_objective_context`, `get_task_context`, `get_sectioned_context`) were already in the server but missing from every doc surface. Updated [docs/agent-guide/operations.md](docs/agent-guide/operations.md), [examples/integrations/openclaw/SKILL.md](examples/integrations/openclaw/SKILL.md), [README.md](README.md), and the IDE setup guides.
- **README links rewritten to absolute URLs** so they render correctly on PyPI.

## [0.2.0] - 2026-04-01

### Added

- **Classification Layer**: Hybrid deterministic + LLM tagging pipeline for all ingested content
  - Four orthogonal tag facets: `domain`, `content_type`, `scope`, `signal_quality`
  - Four deterministic classifiers: `StructuralClassifier`, `KeywordDomainClassifier`, `SourceSystemClassifier`, `GraphNeighborClassifier`
  - `LLMFacetClassifier` for async enrichment of ambiguous items (fires only when confidence < threshold)
  - `ClassifierPipeline` with two modes: ingestion (deterministic-only, microseconds) and enrichment (+ LLM fallback)
  - `compute_importance()` combining tags with LLM base scores for relevance ranking
  - `apply_noise_tags()` feedback loop: effectiveness analysis flags low-value items as noise, excluding them from future packs
  - Tag-based pre-filtering in `PackBuilder` (noise items excluded by default)

- **Web UI Foundation**: Dashboard served at `/ui` when running `trellis admin serve`
  - Live store stats (traces, documents, nodes, edges, events)
  - Store health status
  - Placeholder views for Graph Explorer, Evolution, Traces, and Precedents
  - Static files bundled in the PyPI wheel — no separate install needed

- **UI Design Documents**: Comprehensive design for full interactive UI
  - Graph Explorer with force-directed layout and time-travel slider
  - Evolution View: learning curve chart, pack composition drift, item lifecycle, domain generations
  - Trace Timeline, Improvement Dashboard, Precedent Library
  - ASCII wireframes, data flow diagrams, backend schema proposals
  - Demo scenario specification (8-week improvement arc from 40% to 85% success rate)

- **Package extras**: `all` convenience extra (`pip install trellis-ai[all]`)

### Changed

- FastAPI app version bumped to 0.2.0
- Fallback version updated to 0.2.0

### Fixed

- 22 code review issues across correctness, efficiency, and quality
  - `json_each` JOIN for multi-label domain filtering in SQLite stores
  - `get_node_history` ordering (DESC by `valid_from` for newest-first)
  - `StoreRegistry.close()` safety for partially initialized registries
  - `_emit_telemetry` exception handling in PackBuilder
  - Bounded idempotency cache (10K max) in MutationExecutor
  - `Content-Type` validation in API ingest routes
  - Defensive keyword extraction in `KeywordDomainClassifier`
  - `classification_version` default set to `"1"` in ContentTags

## [0.1.0] - 2025-12-15

### Added

- Initial release
- Core library (`trellis`): schemas, stores, mutation executor, retrieval, MCP server
- CLI (`trellis`): admin, ingest, retrieve, curate, analyze commands
- REST API (`trellis-api`): FastAPI server on port 8420
- Python SDK (`trellis_sdk`): dual-mode client (local or remote via httpx)
- Background workers (`trellis_workers`): ingestion (dbt, OpenLineage), maintenance
- Six store ABCs: TraceStore, DocumentStore, GraphStore, VectorStore, EventLog, BlobStore
- SQLite default backends with PostgreSQL cloud backends
- SCD Type 2 temporal versioning on graph nodes (time-travel via `as_of`)
- 13 edge types for entity relationships
- Governed mutation pipeline: validate, policy check, idempotency, execute, emit
- Context pack builder with keyword, semantic, graph, and recency search strategies
- Token-budgeted retrieval with two-stage limits (max_items, max_tokens)
- MCP server with 8 macro tools for Claude and other MCP clients
- OpenClaw skill for Claude Code integration
- LangGraph integration
- Obsidian vault indexer
- Effectiveness analysis and feedback loop
- Token usage tracking and telemetry
