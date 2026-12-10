# Adding a model-eval stage

`trellis_workers.model_eval` is the offline harness for comparing model
configurations ("arms") on one pipeline stage. The session-capture judge
(`trellis-session-capture eval-judge`, see
[operations.md](operations.md#trellis-session-capture-eval-judge)) is the
first stage built on it, and the embeddings recall stage
(`trellis-session-capture eval-embeddings`, see
[operations.md](operations.md#trellis-session-capture-eval-embeddings)) is the
second, the tag-agreement stage (`trellis-session-capture eval-tags`, see
[operations.md](operations.md#trellis-session-capture-eval-tags)) is the
third, the extraction stage (`trellis-session-capture eval-extraction`,
see [operations.md](operations.md#trellis-session-capture-eval-extraction))
is the fourth, and the reconcile stage (`trellis-session-capture
eval-reconcile`, see
[operations.md](operations.md#trellis-session-capture-eval-reconcile)) is the
fifth. The pack-judge stage (`trellis-session-capture eval-pack-judge`, see
[operations.md](operations.md#trellis-session-capture-eval-pack-judge)) scores
the shadow pack judge, and the precedent stage (`trellis-session-capture
eval-precedent`, see
[operations.md](operations.md#trellis-session-capture-eval-precedent)) scores
local precedent distillation. This page is what a stage supplies.

The package lives in `trellis_workers`, not in `trellis` core, because a
stage's adapter imports the worker code it evaluates (the capture judge
imports `trellis_workers.session_capture`), and core must not depend on
workers. A stage that evaluates core code imports core from here.

## The contract (`model_eval/contract.py`)

| Part | Protocol | Job |
|---|---|---|
| Arm | `EvalArm` subclass | A named model configuration. The base carries only `name` (a file name), `concurrency` (default 1) and optional `input_usd_per_mtok` / `output_usd_per_mtok`. Add your stage's fields on a subclass: a chat stage adds a prompt, a completion cap and a reasoning effort; an embeddings arm adds a model and dimensions and nothing chat-shaped. |
| Sample builder | `SampleBuilder.cases()` | Returns `EvalCase(case_id, source)` objects in a stable order. `case_id` is the resume key and must not change between runs. |
| Runner | `StageRunner` | `prepare(case)` once per case; `needs_client(prepared)`; `build_client(arm)`; `run(arm, case, prepared, client, attempt_id=...)` returns a `CallResult`. |
| Scorer | `Scorer.score(out_dir, arms, labels)` | Reads the files on disk (and an optional labels object your stage defines) and returns per-arm metrics. `CoreScorer` writes the shared summary only. |
| Corpus step (optional) | `CorpusStep(builder=..., runner=...)` on `EvalStage.corpus` | A per-arm step that runs before any case: `CorpusBuilder.batches(arm)` returns the arm's batches as `EvalCase`s (so a batch size can be an arm field), and a `StageRunner` runs each one. |

A `CallResult` is a named `outcome`, a `CallUsage` (prompt, completion and
reasoning tokens, latency, a provider-reported cost; `None` means not
reported, never zero), the stage's own call-row `columns`, and optional
detail `rows`. A failed, empty or withheld reply is an outcome, not an
exception. Use the shared names (`ok`, `empty`, `failed`, `withheld`,
`skipped`) where they fit. Raise `EvalConfigError` only for a configuration
the whole run cannot continue with, such as a missing API key.

The runner never writes to a store and never opens one it does not need.

## What the shared loop gives you (`run_stage`)

- Every arm on every case, with each case prepared once.
- **Resume:** the calls file is the record of done `(case, arm)` pairs. A
  re-run skips them, failures included; delete a row to retry it. Detail rows
  are written before the call row, so an interrupted call is re-run. Each
  call row carries an `attempt_id`, so a scorer can drop detail rows from an
  interrupted attempt.
- **Refusals:** an arm whose fingerprint changed (every field except name,
  concurrency and prices, unless you override `fingerprint_fields`), or a run
  setting passed in `settings=` that changed, is refused on resume. An output
  directory inside a git work tree is refused. Outputs are owner-only.
- **Core call columns** on every row: the case key, `arm`, `attempt_id`,
  `arm_fingerprint`, `outcome`, `latency_s`, `prompt_tokens`,
  `completion_tokens`, `reasoning_tokens`, plus `cost_usd` when reported. A
  stage column that reuses one of these names is refused.
- **Concurrency:** with every arm at 1 the loop runs serially in case order.
  Otherwise each arm gets a thread pool of its own limit, calls are handed
  over without waiting, so a full arm never holds up another, and rows land
  in completion order, written between submissions as calls complete (a slow
  `prepare` delays those writes; nothing finished is lost on a crash). Only
  the calling thread writes rows. Each arm's first client is
  built on the calling thread, so a missing key fails the run before any of
  that arm's calls; another arm's calls may already have been made, and their
  rows are kept, so a re-run resumes after them. Later per-call clients are
  built on the arm's worker thread. Anything a runner shares across arms,
  such as an open store, must be safe across threads or held under a lock.
- **Crash durability (concurrent runs):** when a call raises or the run is
  interrupted (Ctrl-C included), queued calls are cancelled, calls in flight
  are let finish, and every call that completed is written before the error
  re-raises: those calls were paid for. A call whose runner raised writes
  no row, so a re-run retries it. A serial run writes each row as its call
  returns, so it has nothing finished left to write; Ctrl-C there stops the
  call in progress, which writes no row and is re-run.
- **Client scope:** `per_call` (the default) builds a client for every call.
  Keep it when each call runs its own `asyncio.run`: a pooled connection kept
  from the previous call is bound to a closed event loop. `per_arm` reuses
  one client per arm; choose it only when the runner drives every call of
  an arm on one event loop, or the client holds no loop-bound state.
  `per_call` is not a measurable cost: against a localhost stub endpoint
  (no paid call, 2026-12), building the judge client took ~0.6 ms and a
  fresh client on a fresh loop added ~2-3 ms a call over a reused one,
  against judge calls that take seconds. So no stage needs `per_arm` for
  speed.
- **Corpus step:** with `EvalStage.corpus` set, each arm's batches run first,
  through the same loop, into their own calls file (`corpus_calls.jsonl`,
  keyed by `batch_id`), with the same resume, refusals, core columns and
  concurrency. An interrupted corpus resumes at the first batch with no row.
  An arm runs its cases only when every one of its batches has a row whose
  outcome is in `ready_outcomes` (default `ok`, `withheld`, `skipped`); an arm
  with a `failed` or `empty` batch runs no case and the others go on. Delete
  that batch's row to retry it. `check_ready`, when set, is called with each
  such arm and its batch rows and may return a problem (a batch's stored
  output lost or unreadable): that arm runs no case either, the warning
  `model_eval_corpus_unusable` names it, and the others go on. `settings`
  names the run settings batch rows record and are refused on (default every
  one), so a setting only the cases depend on can change without refusing or
  re-running the corpus. Both calls files are checked for a changed arm or
  setting before any call is made. What a batch produces (vectors, an
  index) is the stage's own business: the runner writes it under the output
  directory and a case's runner reads it back.
- **Summary:** `core_summary` gives cases, outcomes by name, token totals,
  mean latency over completed outcomes, reported cost and estimated cost.

## Steps

1. Subclass `EvalArm` with your stage's fields, and load arms from a file
   your CLI accepts.
2. Write a `SampleBuilder` with stable case ids.
3. Write a `StageRunner`. Route every model call through the same code path
   production uses, so the eval measures what ships.
4. Start with `CoreScorer`, then add your metrics on top of `core_summary`.
5. Build an `EvalStage(name=..., builder=..., runner=..., scorer=...,
   rows_file=..., client_scope=..., private_data=...)` and call `run_stage`.
6. Test with fakes only. `tests/unit/workers/model_eval/test_stage_contract.py`
   is a complete stage with an embedder-shaped arm and no network.

A model call that leaves the process is subject to the LLM egress rule
(`tests/unit/test_llm_egress_rule.py`); roster a new sender there with the
reason it is permitted. An embedder call is subject to the embed egress rule
(`tests/unit/test_embed_egress_rule.py`), whose `_EVAL_EMBEDS` roster lists
the eval's senders with their reasons. Decide locality the way production
does (`EgressGate.for_embedder` or the LLM route's own declaration, then
`may_reach_route`), never with a rule of the stage's own.

`trellis_workers.model_eval.embeddings` is the worked example of a corpus
step: batched calls, per-arm vector files checked against their rows before
any query (`check_ready`), an in-memory index, and a recall, MRR and nDCG
scorer over a queries file that also scores every arm on the common set of
queries all arms scored, as the judge's `intersection` does. Its egress is
deliberately stricter than production in one place: an unlabelled row is
judged `restricted`, where production reads an unlabelled document as
`internal`. Two things it measures differ from production: `dimensions` is
an arm field production's embed path cannot send, and the 8000-character cut
matches the document write hook only (corpus ingest chunks a long file, and a
reference served by its summary is embedded from the summary).

`trellis_workers.model_eval.tags` (`eval-tags`) is the worked example of a
stage with two arm kinds and of a stage whose model call is production's own
code: a discriminated arm union (`kind: deterministic | llm`), a sample file
that carries its own labels (`expected`), and a runner that, for an `llm`
arm, builds `LLMFacetClassifier` over `EnrichmentService` around the arm's
client rather than re-implementing the prompt or the parser. The eval's only
code on that path is a client wrapper (timeout, clock, an exception reduced
to its class name, since `EnrichmentService` logs what it catches) and an
`EnrichmentService` subclass that keeps the last result, because the
classifier drops the token usage and `failure_kind` the summary needs.
Nothing in `trellis.classify` changed for it. Its sender is rostered in the
LLM egress rule (`_EVAL_TAGS`): the entry asks `may_send`, which reads an
unlabelled row as `restricted`, before the classifier is built. Two things
it measures differ from what a write keeps: facets are scored as the
classifier returns them, before `to_content_tags` defaults
`signal_quality` to `standard` and before classify-on-write drops `domain`.
An `llm` arm covers `domain` only, because `LLMFacetClassifier` maps nothing
else to the four facets; the enrichment-mode `ClassifierPipeline` (LLM
fallback below a confidence threshold) is not an arm kind, since no shipped
path builds one. A `deterministic` arm's keyword map is the built-in defaults
plus the arm file's `domain_keywords` only: it reads neither the host's
`config.yaml` nor the operator overlay stored in `classify_overrides.json`
(`trellis classify apply-rule`), so to measure a deployment's keyword set,
copy it into the arm.

`trellis_workers.model_eval.extraction` (`eval-extraction`) follows the tag
stage's pattern with one arm kind, `llm`. Its runner builds production's
memory extractor (`build_save_memory_extractor`, the hybrid of the
alias-match stage and `LLMExtractor` with `MEMORY_EXTRACTION_V1`) around the
arm's client for each row and calls it as `run_memory_extraction` does,
importing that hook's call and token budget rather than copying them. The
alias resolver answers no match, because the eval opens no graph, so every
draft comes from the LLM stage. There is no `deterministic` arm: no shipped
deterministic extractor reads prose. Nothing in `trellis.extract` changed for
it. The scorer reads the extractor's result twice: as returned (`raw`), and
as the memory draft policy would keep it (`policy_kept`), computed from the
policy's own participant predicate (`_is_participant_draft`) because the
policy itself logs the names it drops; a test checks the two agree. Its
sender is rostered in the LLM egress rule (`_EVAL_EXTRACTION`, via
`may_send`). Before the registry builds a client, the stage refuses an unset
`api_key_env` variable itself, because the registry's debug log names the
variable; the tag stage shares that check (`refuse_unset_api_key_env` in
`contract.py`), and the embeddings stage builds its client without the
registry and checks the variable before it.

Edge figures are not a model-quality score, and every report says so
(`edge_caveat` in the JSON report, a `note:` line in the text one).
`MEMORY_EXTRACTION_V1` tells the model not to produce edges, and production's
parser (`_edge_draft_from_raw` in `trellis.extract.llm`) keeps only an edge
whose `source_id`, `target_id` and `edge_kind` are non-blank strings, dropping
one keyed any other way. The eval compares those `source_id` and `target_id`
values as entity names, against the expected entities' names and aliases. When
several expected edges join the same pair in the same direction, a predicted
edge takes one of its own kind first, so `kind_accuracy` does not depend on
the order the extractor listed its edges in.

Neither a load error nor a build error prints a value from the arm file. A
load error is reported with `describe_unusable_file(exc, model=...)`, which
names the field and the rule, printing a position segment only when it is a
list index or a word the model's schema declares and `<key>` otherwise (a dict
key or an unknown field's name is typed text), or a YAML or JSON error's position and a fixed phrase (never the
parser's own problem text, which can quote a token). A build error names the
arm and the field (`the environment variable named by api_key_env of arm …`),
never the variable's name: a key typed into an arm file must not reach stdout,
stderr or a JSON error.

`trellis_workers.model_eval.reconcile` (`eval-reconcile`) reuses the
extraction stage's arm, arm loader, route, client build and client wrapper on
the reconcile consumer (`LLMConsumer.RECONCILE`). Its runner calls
production's `judge_reconcile` as `save_memory` does, with the arm's client,
the row's `new` text, a `ReconcileCandidate` built from the row's `candidate`
text and `similarity`, the run's timeout and the arm's model id; the prompt
and the parser are production's, unchanged. `judge_reconcile` reads no store
and emits no event (the reconcile events belong to its callers), so nothing
else is stubbed. The client wrapper is built with no timeout of its own
(`GuardedClient(client, timeout=None)`), so `judge_reconcile`'s own timeout
still reports a `timeout` fallback apart from a `model_error` one, and an
exception reaches the judge's log as its class name only. A fallback is
counted by reason and not scored; `accuracy_as_served` reads it as the ADD
production stores. Its sender is rostered in the LLM egress rule
(`_EVAL_RECONCILE`): the entry asks `may_reach_route` itself, with an
unlabelled pair read as `restricted`, before the judge is called, and the
extraction wrapper's roster entry names it as a second caller. A row carries
one `sensitivity` for the pair, where production asks the predicate of both
texts' labels.

`trellis_workers.model_eval.pack_judge` (`eval-pack-judge`) reuses the same
arm, loader, route and client build on the pack-judge consumer
(`LLMConsumer.PACK_JUDGE`). Its runner calls production's `_ask_judge` as
`judge_window` does, with the row's `intent` and `item_text`, so the prompt,
the elision limits, the temperature, the answer cap and `parse_label` are
production's, imported rather than copied; nothing in
`trellis.learning.pack_judge` changed for it. `_ask_judge` sets no timeout, so
the client wrapper carries the run's (`GuardedClient(client, timeout=...)`),
and a failed call is `failed` with `failure_kind` `timeout` or `error`. A reply
`parse_label` reads as `unparsed` is `failed` with `failure_kind: unparsed`,
counted as a parse failure and not scored; `agreement_as_served` counts it as
a miss. `prompt_fingerprint()` and `PROMPT_VERSION` are run settings, so a
resume under a changed prompt is refused. The scorer reports agreement, the
3x3 `confusion[expected][predicted]` table, per-label precision and recall,
and production's `cohens_kappa` over the helpful/unhelpful cells. Its sender
is rostered in the LLM egress rule (`_EVAL_PACK_JUDGE`) under both
`_ask_judge` and the extraction wrapper: the entry asks `may_reach_route`
itself, with an unlabelled row read as `restricted`. A row carries one
`sensitivity` for the (intent, item) pair, where production withholds a whole
pack from a non-local route when any item in it is not permitted.

`trellis_workers.model_eval.precedent` (`eval-precedent`) evaluates the one
precedent call production makes to a model per trace, `distill_trace_local`
(the `precedent_distill` consumer behind `trellis worker
distill-precedents-local`). The other precedent model call, the miner's
`PrecedentMiner._ask_llm`, was not chosen: it reads a group of up to 20
failure traces at once and returns loose legacy `Precedent` objects, and it is
a manual-only job, where `distill_trace_local` is the accepted tier of
[adr-precedent-record.md](../design/adr-precedent-record.md) and reads one
trace into one verdict. The stage reuses the extraction stage's arm, arm
loader, route, client build and client wrapper on that consumer, and builds a
`LocalModelRunner` from the arm's own `llm:` block with no document store and
no event log, so the call is production's (prompt, strict parser,
restated-intent drop, confidence cap) and nothing is written; the judged event
production emits per call is not. The scorer measures what the call is for:
whether a run teaches a reusable lesson (its prompt says most do not), and in
which direction. Its primary figure is verdict agreement as production
records it (a lesson only when a record survives the drops), with
`false_lesson`, a noise candidate, and `missed_lesson` as the costly errors;
where a row lists expected lessons it also matches records to them by kind and
terms, as a maximum one-to-one matching, so the count does not depend on
order. Its sender is rostered in the LLM egress rule (`_EVAL_PRECEDENT`): the
entry asks `may_reach_route` itself, an unlabelled trace read as
`restricted`, and is named under both `_ask_local` and the extraction
wrapper. Production refuses any route not declared local for this consumer,
and its worker stops on that refusal; the stage refuses an arm without
`local: true` the same way, before any row runs, since it would withhold
every row and leave none common to every arm.

## Not in the contract yet

A stage-level labels file is still each stage's own (the judge's `--gold`,
the embeddings stage's queries file, the tag and extraction stages'
`expected` blocks, the reconcile stage's `expected` verdict, the pack-judge
stage's `expected` label, the precedent stage's `expected` verdict and
lessons); the harness passes `labels` through to the scorer and reads nothing
in it. A corpus step's outputs are not
fingerprinted by the harness: a stage that writes them must keep them
consistent with its calls file, as the embeddings stage does by writing a
batch's vectors before its row.
