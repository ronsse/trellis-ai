# Adding a model-eval stage

`trellis_workers.model_eval` is the offline harness for comparing model
configurations ("arms") on one pipeline stage. The session-capture judge
(`trellis-session-capture eval-judge`, see
[operations.md](operations.md#trellis-session-capture-eval-judge)) is the
first stage built on it. This page is what a second stage supplies.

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
  in completion order. Only the calling thread writes rows. Each arm's first
  client is built on the calling thread (a missing key fails the run before
  any call); later per-call clients are built on the arm's worker thread.
  Anything a runner shares across arms, such as an open store, must be safe
  across threads or held under a lock.
- **Client scope:** `per_call` (the default) builds a client for every call.
  Keep it when each call runs its own `asyncio.run`: a pooled connection kept
  from the previous call is bound to a closed event loop. `per_arm` reuses
  one client per arm.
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
reason it is permitted.

## Not in the contract yet

One case per call, and no corpus-level step shared across cases. An
embeddings-recall stage will need batched calls, a step that builds an index
once per arm before any query, vector outputs and a recall-at-k scorer over a
labels file. Add them when that stage exists rather than in advance.
