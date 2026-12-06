# Decision ledger

> **Purpose.** Autonomous work hits decisions that would otherwise stop and wait for the
> operator. Stopping makes the operator the bottleneck; guessing makes the work
> unreliable. This ledger is the third path: **the swarm never blocks on a decision.** It
> resolves what it may, records what it can't with a *recommendation*, and keeps going.
> The operator reviews this file in batch rather than being interrupted per-fork.
>
> Every entry is written to be actionable months later by someone who was not there.

## Protocol

When an agent hits a fork:

1. **Do I have a defensible answer?** If yes, take it and record it under *Taken* only if
   it is architecturally consequential. Routine calls do not belong here — a ledger that
   records everything gets read by nobody.
2. **Is it reversible?** (`git revert` undoes it.) If yes → `decision-panel` skill.
   - **Unanimous** → act, record under *Taken*, note the panel's `what_would_change_my_mind`
     as the reopen condition. **Verify every file/API/measurement claim the panel made
     before acting on it.**
   - **Split** → do *not* tie-break. Record under *Pending* with both positions, ship the
     safe default (usually: the feature exists but is off), and continue.
3. **Is it irreversible?** — publishing, deleting or redacting production data, credential
   operations, spend, history rewrite, repo settings. **Never panel-eligible.** Record
   under *Pending* with a recommendation, ship nothing that presumes an answer, continue
   with the rest of the item.

**The bar for *Pending*: an entry must carry a recommendation.** "This needs your input"
is not a ledger entry; it is a shrug. Name the options, say which one you would pick and
why, and state what it would cost to be wrong.

### Categories

| Category | Meaning |
|---|---|
| **Taken** | Resolved autonomously. Includes the reopen condition. No action needed unless that condition fires. |
| **Pending — decision** | A genuine fork. Needs a choice. Has a recommendation and a default already shipped. |
| **Pending — access** | Blocked on something only the operator can reach (a console, a credential, a paid account). Not a judgement call. |
| **Deferred** | Noticed, not urgent, not blocking. Revisit when the named trigger fires. |

---

## Pending — decision

### D-1 · `TRELLIS_REQUIRE_PACK_ATTRIBUTION`: refuse, warn, or degrade?

**Context.** When a pack *was* served and the caller supplies no item citations, should
`record_feedback` reject the call?

**Panel: SPLIT** (2026-08-26) — `openai/gpt-5.5` → refuse (0.78): only route callers to a
joinable call, and don't emit a second event for the same pack. `moonshotai/kimi-k3` →
degrade (0.62): the ceiling is ~1 event, and refusing risks losing the
highest-information event in the corpus. Both agreed a "warn + follow-up call" pattern
double-counts unless superseding is built.

**Shipped default:** the flag exists, **off**. Production behaviour unchanged. Turning it
on rejects an uncited pack-targeted call and returns the pack's *real* served ids in the
error. Fails open for unknown packs, sectioned packs, and event-log outages; never touches
trace-level feedback.

**Recommendation: leave it off.** Measured after the fact: `pack_attribution_rate` is
**0.933** (14 of 15). Callers holding item ids already supply them. This flag was built for
a problem worth **one event over 30 days**. The real constraint is retrieve-adoption —
24 of 39 feedback events describe work where no pack was ever served — and no setting of
this flag can reach that.

**Cost of being wrong:** one env var either way. Reversible in a deploy.

### D-2 · Is DoD-3b a launch blocker for deployer #2, or a maturity gate?

**Context.** [#304](https://github.com/ronsse/trellis-ai/pull/304) split the definition of
done: **3a** (loop fed & wired — coverage ≥0.9, attribution ≥0.2, ≥5 graded observations,
curate non-zero) **passes today**. **3b** (standing-memory output — ≥1 promoted precedent)
is `blocked:signal`: at single-user volume no memory item recurs across two graded packs,
so the promote path has never executed in production.

**Why this is not panel-eligible.** It decides whether the product ships to another person.
Reputation is not `git revert`-able.

**Recommendation: maturity gate, not a launch blocker.** 3b measures *throughput*, and a
second deployer is the thing that produces throughput — blocking on it is circular. The
honest posture is to ship with 3a met and 3b declared openly as unproven, rather than to
lower `min_support` until a number moves (explicitly rejected — see T-1).

**Cost of being wrong:** deployer #2 finds the promote half inert. Mitigated by
[#342](https://github.com/ronsse/trellis-ai/issues/342), which exercises that chain in
evals so it is at least known-working rather than merely unexercised.

### D-3 · Require status checks on `main`?

**Context.** `main` has **no required status checks** and `required_approving_review_count:
0`; `allow_auto_merge` is false. Every CI workflow exists and runs on PRs — **nothing
enforces the result.** The gate that held all through 2026-08-26, including a multi-hour
GitHub Actions outage, was orchestration discipline, not a control.

**Why this is not panel-eligible.** Repo settings.

**Recommendation: require the PR checks, strict, and leave auto-merge off** (revised
2026-10-30). The required set is every non-flaky PR check: `lint`, `typecheck`, the four
`tests.yml` matrix legs, `openapi-check`, `CodeQL`, `Analyze (python)` and the two
`cold-install` legs. `live-infra` stays unrequired until its intermittent ArcadeDB edge
failure ([#1078](https://github.com/ronsse/trellis-ai/issues/1078)) is settled. With
`enforce_admins: false` the owner can still merge past a GitHub Actions outage. The
original recommendation also enabled auto-merge; that is dropped, because merges here are
serial and each one re-merges the rest of the queue by hand.

**Cost of being wrong:** during an Actions outage nothing can merge at all. Given the
alternative is *unverified merges* during an outage, that is the better failure.

**Measured state** (2026-08-27): branch protection *does* exist on `main` — force-pushes
and deletions are already blocked — but it carries **no `required_status_checks` key at
all**, and `allow_auto_merge` is `false`.

**Runnable, if the answer is yes.** `strict: true` is the mechanised form of the
"green against *current* `main`" rule in [`swarm-handoff.md`](./swarm-handoff.md) §4 —
it makes GitHub enforce the thing an orchestrator has so far been enforcing by hand.

```bash
gh api --method PUT /repos/ronsse/trellis-ai/branches/main/protection --input - <<'JSON'
{
  "required_status_checks": {
    "strict": true,
    "contexts": ["lint", "typecheck",
                 "test (3.11, dev)", "test (3.12, dev)", "test (3.13, dev)",
                 "test (3.13, dev,all)",
                 "openapi-check", "CodeQL", "Analyze (python)",
                 "cold-install (3.11)", "cold-install (3.13)"]
  },
  "enforce_admins": false,
  "required_pull_request_reviews": {
    "dismiss_stale_reviews": false,
    "require_code_owner_reviews": false,
    "required_approving_review_count": 0
  },
  "restrictions": null
}
JSON
```

The context names are the check-run names GitHub reports, which carry the matrix values:
`test (3.11, dev)`, not `test (3.11)`. The earlier draft of this payload used the short
form, which matches no check and would have blocked every merge. Read the names off a
recent PR with `gh pr checks <n>` before running it.

**Two honest caveats**, neither fatal:
- The matrix legs are pinned **by name**, and the name follows the matrix values. Dropping
  3.11, adding 3.14 or renaming an extras set in `.github/workflows/tests.yml` or
  `cold-install.yml` blocks every merge until this payload is updated too.
  That coupling is a real maintenance cost, not a hypothetical one.
- `strict: true` means every PR must be rebased onto `main` before merging, so a busy
  queue serialises. At current volume (7 PRs in a day, one merger) that is free; it
  would not be with ten concurrent agents.

### D-5 · On read, should a domain mismatch demote a document instead of excluding it?

**Context (2026-12-06).** `_passes_domain_scope` (`retrieve/strategies.py`) passes a
memory with no domain or a matching one and drops one whose domain differs. With
`domain` defined as the project the work belongs to (T-9), a finding recorded while
working in project A about a system owned by project B is invisible to an agent scoped
to B. For one person in a few repositories that rarely bites; for an organisation of
fixed-job agents it is the main barrier to one agent's learnings reaching another.

**Options.** (a) Keep exclusion. (b) Demote on mismatch for documents only; keep the
exact-match readers (precedents, advisories, tuned parameters, budgets), which are
genuinely per-project. (c) Drop domain from document retrieval and rely on similarity
and subject-entity links.

**Recommendation: (b)**, measured with two arms after the 2026-12-23 holdout readout:
the filter changes which candidates exist, so `trellis analyze replay` alone cannot
evaluate it. Cost of being wrong: off-project items enter packs, bounded by the content
floor and the relevance cutoff; one revert. **Shipped default:** unchanged.

### D-6 · Where a fixed-job agent's scope is declared

**Context.** Most agents in an organisation do one job in one project. Their domain is a
property of the deployment, not a per-call choice, and every per-call choice is a chance
to mint a new spelling.

**Taken now (implementation pending):** the repository instruction-file text generated
by `trellis_wire.loop_text.claude_md_section()` is to carry a declaration line naming the
repository's domain, in the follow-up PR that applies T-9's definition. No server change.
**Reopen if:** T-9's new-names rate does not fall for agents whose instruction file
carries the line; a declaration the client ignores is the case per-key defaults exist for.

**Taken 2026-12-06 (owner): a per-key default domain, write side only.** The `defaults`
block of #1192 (parked draft), reduced to `domain`, moves the declaration onto the
credential, so a scheduled agent cannot omit it. A trace written with the key over MCP
(`save_experience`, `execute_mutation` `trace.ingest`), `POST /traces` or a `trace.ingest`
command in `POST /commands/batch` whose
`context.domain` is empty gets the key's value and `metadata["domain_source"] =
"api_key_default"`; a domain the caller sent wins. **Reads do not consume it**, because of
D-5: fed into a pack, search or MCP context read, the default would narrow it through
`_passes_domain_scope`, and the serving holdout runs until 2026-12-23. The rest of #1192
(`agent_id`, `team`, `session_id_prefix`, rotate, `expires_at`, the MCP read tier) stays
parked. **Serving:** no retrieval code changes. Setting a default on a key makes that
key's later traces domain-tagged (the embedded trace document carries the domain, and
precedent distillation keys on it), so reads scoped to a different domain stop returning
them. With no default set, serving is unchanged. **Operator note:** do not set a default
on a production key before the holdout readout (2026-12-23), for the same reason as D-5.
The additive key-table column reaches a shared SQLite file at the next open after
a pull, so that pull is a migration. **Shipped default:** keys carry no defaults until an
operator sets one.
**Reopen if** (in addition to the above): D-5 is resolved toward demote-not-drop, then
reconsider read-side use.
**Rejected for now:** a new `project` or `role` field on `TraceContext`, a schema change
on an immutable record when `domain`, `agent_id` and `workflow_id` already cover it once
their meanings are fixed.

## Pending — access

### A-1 · Delete Aura API credentials `985676d4` / `d664924e`

[#250](https://github.com/ronsse/trellis-ai/issues/250), last task standing. Needs a
browser session at <https://console.neo4j.io> → Account → API credentials. No CLI or API
path exists. The other three tasks were verified done 2026-08-26. Instance re-confirmed
`NXDOMAIN`, so there is no live exposure — this is credential-surface hygiene.

### A-2 · Dispose of [#208](https://github.com/ronsse/trellis-ai/issues/208) — **resolved 2026-10-29**

**Resolved 2026-10-29: closed, not re-homed.** The blockers in the title cleared
2026-06-01 and the separate direct-write failure it surfaced was fixed in core under
[#211](https://github.com/ronsse/trellis-ai/issues/211); the remaining managed-cluster
access work belongs to the consumer's deployment and nothing in this repo waits on it,
so no gate was left to hide. The entry below is the original recommendation, kept as written.

Pilot-infra blockage (ArcadeDB secret + expired AWS SSO), not a trellis-ai code defect.
**Recommendation: re-home to the consumer-kg repo** rather than close. Closing an issue
that still carries an unresolved gate is how [#312](https://github.com/ronsse/trellis-ai/issues/312)
hid an owner decision for three days — gate labels are only read on *open* issues.

### A-3 · Rebuild the production containers (they run a build `main` has moved well past)

> **Do not quote the gap from this entry — re-derive it.** Every number below is a
> *snapshot*, and this entry has already gone stale once. The method, which does not:
>
> ```bash
> # 1. what the containers actually run  →  write_provenance.commit
> curl -s localhost:8420/api/version                 # API (gated on the /readyz ops-detail posture)
> trellis-skynet admin write-config --format json    # host CLI
> # 2. the gap, and how much of it is code the container runs
> git -C ~/projects/trellis-ai fetch origin
> git rev-list --count <container_commit>..origin/main
> for c in $(git rev-list <container_commit>..origin/main); do
>   git show --stat --format='' "$c" | grep -q 'src/' && echo "$c"
> done | wc -l
> ```
>
> Read the **`src/` count**, not the raw commit count: a docs-only merge changes nothing a
> container runs, and quoting the raw number overstates the deployment gap.

**Snapshot 2026-08-31** — supersedes the 2026-08-27 reading ("16 commits behind;
`write_provenance.commit = 5f5a1d779`; `main` is `738cb74`"). Containers now stamp
`281224b51` against `main` = `9ea5d72`: **15 commits behind, of which 12 touch `src/`.**
Undeployed code is `d635fcc` (#404 visible withholding), `841afcf` (#375 option 2),
`c6db795` (supersessions applied after the write seam), `fb2e168` / `0d9f2a6` (the
degraded-load write refusals for the policy and advisory files), `75b892e` (#377 stderr),
`c5fdc89` (node telemetry), `fe843fc` / `31eff6c` (`updated_at` preservation), `0e5ed75`
(chunk rows excluded from whole-document surfaces), `8c4dac5`, `b843f5d`. **The host CLI is
a separate and closer target:** an editable install running its working tree at `fe843fc`,
**9 commits** behind `main`.

**Check ancestry, not dates.** `git merge-base --is-ancestor <commit> <container_commit>`
answers "is this deployed?"; comparing merge dates does not, and reading a stale copy of
this entry's own cost list would have said C1 was undeployed when it has in fact shipped.

**The magnitude moved; the decision did not.** The gap narrowed slightly between the two
readings — note that this is *not* evidence of self-correction. It narrowed because the
merge rate slowed, not because anything was deployed.

Container rebuild + restart is a **production mutation**, so it is not panel-eligible and
not the swarm's call at any confidence.

**Recommendation: rebuild** (unchanged since 2026-08-27).

**The three costs this entry originally listed have all since deployed** — #343's noise
fix, #353's `TOKEN_TRACKED.pack_id`, and #359's graduated disclosure are all ancestors of
`281224b51`. They are struck rather than deleted because *the pattern* is the point: a cost
list written against a moving container tag decays into a false one, and this one was
already being quoted after it stopped being true. The current costs, as of 2026-08-31:

1. **#404's visible withholding is not live** (`d635fcc`). Production still silently drops
   withheld items on every MCP pack surface — the exact defect #404 was filed to end.
2. **Two degraded-load write refusals are not live** (`fb2e168`, `0d9f2a6`). A policy or
   advisory file that loads degraded can still be written over in production, which is the
   fail-open #413 and #393 closed.
3. **`updated_at` is still clobbered by metadata-only writes** (`fe843fc`, `31eff6c`), so
   any production reasoning that reads document recency is reading a corrupted field.

Re-derive this list the same way as the gap — it will be wrong again by construction.

Cost of being wrong: low and reversible — the previous image can be re-pinned. The real
risk is the opposite one, that the gap keeps widening while docs describe the fixed state.

**Do not use `make docker-build`.** Production runs the skynet-hub compose stack; the
Makefile target builds a different image than the deploy expects. That mistake has already
been made once (recorded 2026-08-24).

**A third thing to fix in the same pass — write-behaviour flags, not just code.** Neither
container sets `TRELLIS_ENABLE_MEMORY_EXTRACTION`. Measured consequence: production holds
**zero `entity_aliases` rows and zero `mentions` edges** against ~966 nodes / ~1,240
documents. The extractor short-circuits to `None` on every deployed surface, so the only
place the path runs is `trellis-skynet` with an explicit `--extract`. This is a *dark path,
not a defect* — and it is worth stating plainly because the zero has previously been read
as a code failure. A rebuild that does not also set the flag changes nothing here.

Related and separable — **and note these are two different numbers, which is what makes
#348 confusing.** The host CLI is an editable install, so the code it *runs* is whatever is
in the working tree: `fe843fc` as of 2026-08-31, **9 commits** behind `main`. Its version
*stamp* is something else — it comes from installed distribution metadata frozen at install
time, so it reports a confidently **wrong** commit and `dirty: false` regardless (measured
at 43 commits stale when [#348](https://github.com/ronsse/trellis-ai/issues/348) was
written). Re-running `pip install -e` repairs the stamp without changing which code runs.
Operator-only, low risk, worth doing in the same pass. **Do not build a liveness signal on
the host stamp** — `ops/capture_coverage.py` deliberately does not, for this reason.

### A-4 · Restore 22 memories demoted by the unsound noise gate

Measured 2026-08-28 while fixing [#336](https://github.com/ronsse/trellis-ai/issues/336)
(landed as [#380](https://github.com/ronsse/trellis-ai/pull/380)). Production data
mutation, so operator-only at any confidence.

Production holds **58 noise-tagged documents**. 24 were the correct manual demotion of
2026-08-24. The other **34 came from the automated effectiveness pass**, and under the
evidence gate #380 ships, only **12 are evidence-backed**. The remaining **22 were demoted
for absence of praise, not evidence of unhelpfulness.**

| lifecycle | n | what restoring costs |
|---|---|---|
| `current` | 10 | clear the tag — cheap, reversible |
| none | 4 | clear the tag — cheap, reversible |
| `archived` | 8 | needs `retention.prune`'s inverse, `retention.restore` |

**Recommendation: restore the 14 tag-only cases; treat the 8 archived ones as optional.**
The 14 include every memory #336 named by title — the Hermes local-patch gotcha, the
uvicorn SIGTERM behaviour, the FastAPI-lifespan test constraint, Nate's LLM cost posture,
the fincore PII constraint, the roadmap-driver record. These are exactly the durable
gotchas the system exists to preserve, and clearing a tag is trivially reversible.

The 8 archived are mostly claude.ai conversation chunks (Google Calendar imports, hunt
calendar sync). Restoring them is *principled* — they were demoted by a rule now known to
be miscalibrated — but low-benefit, and `retention.restore` is a heavier operation. Either
choice is defensible; leaving them archived is not a correctness problem.

**Note that the harm recurred once already.** #336 documented these being demoted, they
were restored, and **the nightly cron re-demoted all 8 on 2026-08-27** because the
producing rule was untouched. #380 fixes the rule, so a restore now should hold — but
verify after the next `curate-nightly` run rather than assuming it.

Full list: `RESTORE-LIST.txt` from the A3 session scratchpad, reproducible from
`trellis-skynet` plus the gate in `src/trellis/classify/demotion_gate.py`.

### D-4 · Should the flat pack path render advisories at all? — **panel split**

Reversible, panel-eligible, **consulted 2026-08-29 and the panel split.** Per protocol this
does not get tie-broken; both positions are recorded and the safe default ships.

**The chicken-and-egg.** Advisories are mined nightly from the event log and are meant to be
prepended to packs; a fitness loop then scores each by whether packs containing it succeeded.
Measured: **0 of 46 all-time packs carry a single advisory id**, so `presentations == 0` and
**the scoring body has never executed.** The cause is structural — `format_advisories_as_markdown`
is called only from the *sectioned* renderer, and production has served **37 flat packs and 0
sectioned**, with **zero** of 33 tracked agent calls requesting one. The loop cannot validate an
advisory that is never served, and serving is the only source of the evidence that would justify
serving.

| Option | |
|---|---|
| **A** | render on the flat path now, including the 51 existing rows |
| **B** | render, but only rows generated after the #394 repair |
| **C** | do not render; leave the subsystem dormant and call that the honest state |

**The panel (5 models, 3 responded per run, two runs — 4 votes B, 1 vote C):**

- **B** — `openai/gpt-5.5` (0.74), `moonshotai/kimi-k3` (0.70), `nemotron-3-ultra` (0.72).
  The loop is the only validation path and cannot start without presentations; blast radius is
  bounded (single user, ~37 packs/month, and advisories **overrun** the token ceiling rather
  than displacing retrieved memories); but the 51 legacy rows are known-degenerate output from
  the pre-#394 generator and would contaminate the first evidence.
- **C** — `nvidia/nemotron-3-super-120b-a12b` (0.70), on a ground no other panelist raised:
  *"Rendering advisories adds extra tokens beyond the budget, further lowering the already low
  `useful_token_fraction`, with no evidence they improve outcomes."* Its stated
  would-change-mind is **a controlled A/B test** showing packs with advisories beat packs
  without.

**Why the dissent is the finding.** C's condition is exactly backlog item **F3** — the
counterfactual withhold arm, already classified `human` because it means deliberately degrading
live retrieval to learn something. So the split is not noise: one panelist says *start the loop
to get evidence*, the other says *the evidence you need is a different experiment, and shipping
this is not it*. Both are coherent, which is precisely the case where operator input is worth
most.

**Recommendation: B, but not yet — and the sequencing is the actual recommendation.** Wait for
**three post-repair nightly runs** and inspect them, which is the trigger *both* B voters named
unprompted (`kimi-k3`: *"if `success_rate_without` is still 0.0 or the new comparison arms remain
degenerate, switch to C"*). The #394 repair has never executed end-to-end. If the first
post-repair rows still show `success_rate_without = 0.0` or an `effect_size` equal to the base
rate, the fix failed and B ships polished garbage — so the cheap check comes first and costs
three days.

Cost of being wrong: bounded and reversible either way. B ships extra tokens and possible
misdirection on one user's tasks, revertable by a flag. C leaves a built subsystem inert, which
is the status quo and costs only opportunity.

**Shipped default: C** — nothing rendered, no code change. The capability exists and is off.

Also unresolved and *not* panel-eligible: **whether to clear the 51 legacy rows.** That is a
live-store mutation and stays with the operator regardless of which option is chosen.

**Resolved 2026-10-10 — owner approved rendering; it shipped without B's legacy-row filter,
so the shipped scope is A's.** The flat path now calls `format_advisories_as_markdown` the
same way `_sectioned_context` does (#392, #844). The code makes no attempt to distinguish
pre-/post-#394 rows: whatever `_select_advisories` selects renders, on both pack shapes,
legacy rows included while any stay active. Clearing them (noted above) is still a
live-store mutation and still the operator's, untouched by this change.
Consequence for prior fitness reads: `advisory-effectiveness` counts an advisory as
"presented" from `PACK_ASSEMBLED.advisory_ids` alone. For a pack served by MCP
`get_context`/`search` before a build containing #844 was deployed, the agent never saw the
text, so those rows are exposure counts, not presentation counts. The payload cannot isolate
them: REST and CLI packs share `entity_type="pack"` and did return advisories (as JSON), the
event has no surface field, and the build is identified by `metadata.write_provenance`, not
by the merge date. The SDK markdown helpers and the CLI text arm still render none.

**2026-10-10 — the missing half of B ships.** `_select_advisories` now drops any
advisory where `evidence.evidence_confidence is None` — the field #394 introduced, so its
absence identifies a pre-repair row — before ranking and the cap runs, on both pack shapes,
gated by `TRELLIS_FILTER_LEGACY_ADVISORIES` (default on). Filtering before rank/cap means a
legacy row can never occupy a slot a post-repair row would have won; `PACK_ASSEMBLED` carries
the count as `advisories_filtered_legacy`, so fitness scoring never counts a withheld row as a
presentation. Measured against the live store on 2026-10-10: 51 legacy rows, 361 post-repair,
zero mismatches against the alternative id-prefix discriminator. Clearing the 51 legacy rows
from the live store is unchanged by this PR — still the operator's live-store mutation, not
automated here.

---

## Taken

### T-10 · A write-side domain resolver that records and does not rewrite (2026-12-06)

**Decision (implementation pending).** At trace ingest, `resolve_domain` normalises case and separators, applies
approved aliases from the existing `classify.domain_aliases` table (config plus override
rows; never a second alias store), and otherwise marks the name new with up to three
nearby existing names as suggestions. `context.domain` is stored as sent; the resolution
is recorded beside it in trace metadata; `save_experience` adds one advisory line when a
name is new. Nothing merges automatically and similarity only suggests. Readers switch to
the resolved value only by a later decision after the 2026-12-23 holdout readout.

**Alternatives rejected.** Rewriting `context.domain` now (a serving change during the
holdout); embedding auto-merge (see T-9); a vocabulary-lookup tool (an extra model turn
per write, roughly two hundred times the hint's token cost).

**Reopen if:** fewer than a third of agents shown the hint use an existing name on their
next trace; then move the hint into the `get_context` response, which agents read first.

### T-9 · `domain` means the project or system the work belongs to (2026-12-06)

Measured on one deployment: 109 distinct domain names for roughly 50 projects. 60 names
are a project name or a project plus a suffix (66% of traces, 86% of pack requests), 29
are kinds of work, 17 are subject areas from general-assistant sessions, and 3 fit none
of the three. 17% of traces
use one of the example words the tool docstrings showed (`"platform"`, `"data"`,
`"bugfix"`). One field was carrying three meanings.

**Decision.** Every instruction text defines `domain` as the project, repository, service
or dataset the work belongs to. A fixed-job agent declares it once (D-6) and a
general-purpose agent passes the area the task belongs to. The agent's job goes in
`workflow_id`/`agent_id`, not in `domain`.

**Alternatives rejected.** Showing the governed list in every prompt (about 500 tokens a
call on that deployment, growing with the organisation). Free minting plus automatic
merging: no embedding threshold separated true synonyms (0.83–0.84) from distinct
projects (0.86–0.87), and a wrong merge is global and silent where a wrong assignment is
local. A kind-of-work taxonomy, which describes the writer rather than the subject and
so cannot carry sharing.

**Reopen if:** four weeks after the text ships, new distinct names per 100 traces are not
below 10 (17 at decision time); or a multi-team pilot finds "project" too coarse or too
fine. Next path to try: the governed list shown to general-purpose agents only.

### T-8 · [#194](https://github.com/ronsse/trellis-ai/issues/194): the mutation side of the sensitivity floor, two consequences stated

- **Any cleared non-admin key may declassify, by design.** `classification.set` needs the
  `mutate` scope and a document the key can already read; it does not need `admin`. A key
  whose clearance covers a document may lower its label to anything within that clearance.
  The floor stops a key reaching *past* its clearance (a label above it, a document above
  it); it does not rank keys within one.
- **The downgrade arm now applies to every trusted `evidence.ingest` caller.** The rule
  ("a re-put may not lower the stored label") lives in the handler rather than at each
  door, so the CLI, workers and extractors meet it too, not only the credentialed
  surfaces. With no labels in the store it is transparent
  (`tests/unit/mutate/test_sensitivity_floor.py::TestDefaultPostureIsTransparent`); with
  labels, a trusted caller that re-puts a labelled document without its label is refused
  where it used to overwrite it.

**Reopen if:** an operator needs `classification.set` limited to `admin` (add the scope
to the command's policy, not a second code path), or a trusted caller is found that has
to lower a label as part of normal work.

### T-1 · No production `min_support=1` flag; exercise the promote path in evals

**Panel: unanimous** (2026-08-26, $0.0144) — `openai/gpt-5.5` 0.78, `moonshotai/kimi-k3`
0.70. Lowering the production threshold manufactures promotions: the promote path would
*look* validated while testing nothing. Filed as
[#342](https://github.com/ronsse/trellis-ai/issues/342).

**Verified before acting** — both panelists warned eval fixtures might stub promotion and
become their own always-passing constant. Checked:
`eval/scenarios/parameter_registry_passthrough.py:160` in the `trellis-evals` repo calls the
*real* `analyze_learning_observations`, already with `min_support=1`. Not a stub, so the decision
holds; but that scenario asserts the analyzer's return shape, not the
promote→review→serve chain. **The test refined the scope rather than flipping the answer.**

**Reopen if:** an integration audit shows eval fixtures cannot execute the same promote
pipeline code production uses.

### T-6 · [#463](https://github.com/ronsse/trellis-ai/issues/463): chunk rows keep **no** source clock — measured and declined

**No panel — reversible, and the question was answerable by measurement rather than by
judgement.** Taken 2026-09-12 while executing the overnight corpus item R2.

**The fork.** `resolve_recency_stamp` (#417) prefers the metadata bag's clock over the row
column on both document-backed axes, and a chunk inherits only `CLASSIFY_METADATA_KEYS`
(`content_tags`, `auto_importance`) — no clock among them. So a slice of a 2024
conversation decays off its 2026-08-07 import instant while the conversation itself decays
off 2024: **one document, two ages**, which is the exact incoherence #417 removed *between
strategies* and left *within* a document. #417 named it and deferred it here. The fix is
one key in one dict.

**Declined, and this is what it cost to find out.** A two-arm replay over all 59 attributed
packs, against production's own stores with the live embedder:

- The stamp moves a chunk's recency multiplier **0.605 → 0.336** — *exactly* where its
  stamped parent already sits (735 chunks under 74 stamped parents, median 128-day
  column-minus-source gap; `RECENCY_FLOOR` 0.3, 30-day half-life). Both then floor-bound,
  so the tiebreak falls to raw relevance, where a median-7994-char parent beats a
  median-3011-char chunk on surface area alone.
- **27 of 59 packs change: -49 chunk servings, +41 stamped-parent servings, +14 other.**
- The mechanism is **not** a hand-off. Only **2** of those 41 added parents are the parent
  of a chunk dropped from the same pack; the other 39 are unrelated parents floating up
  together, because the fix collapses the chunk half of the conversation corpus onto the
  multiplier the parent half already occupies.
- That is the wrong direction. Over 55 attributed packs a stamped parent earns
  `P(cited helpful | served)` = **0.005** (1 of 219) against a chunk's **0.082** (7 of 85)
  and the rest of the corpus's **0.131**; both halves sit near 0.55 unhelpful. Priced at
  those rates the swap is **-2.0 cited-helpful servings and +0.2 cited-unhelpful**, per 59
  packs.

#417 wrote "propagating the stamp would demote the better half" and was right — **though
for a reason it had not established.** It compared the two halves' citation rates; what
actually happens is a corpus-wide re-float of the parent population.

**What the method could not do, stated rather than buried.** The replay measures the A→B
differential cleanly but cannot *price* it in citation terms: arm A reproduces only **22%**
of the graded ids (122/553), because the corpus grew and today's retrieval for a year-old
intent returns largely different items. So the -2.0 is an **expected value at measured
per-class rates, not an observed loss**.

**Reopen if:** the per-class citation rates converge. A stamped parent at 1 helpful
citation in 219 servings is the single fact carrying this decision, and it is the one most
likely to move. A backfill of `created_at` onto the 735 existing chunk rows is **not**
wanted while this stands.

**The sweep is the deliverable, not the one decision.** The plan required a roster of
*every* derived-row producer rather than a patch to chunking, because three successive
`updated_at` reader lists in this repo were each wrong and #443 declared 3 control keys
against 6 sites. Two AST scans over `src/` found **37 sites / 34 keys**, and the three
derived-row producers resolve three different ways:

| Producer | Verdict |
|---|---|
| `retrieve/embed_ingest_hook.py::build_vector_row` | Already correct — and correct in the *callee*, so all three call sites inherit it. |
| `trellis_workers/trace_embed/render.py::build_trace_metadata` | **Was wrong; fixed.** Zero production rows, so latent — but the worker is a *backfill by design* ("it covers the backlog as well as new writes"), so its first run over an existing trace store would have stamped a whole history with one import instant. #417's measured shape, guaranteed rather than merely possible. |
| `ingest_corpus/sync.py::_write_chunks` | **Declined**, per the above. |

`tests/unit/retrieve/test_derived_row_source_clock.py` pins the
declined decision *by execution*: a real `sync_corpus` run over a vault note with
frontmatter `created_at:` asserts the parent row carries the clock and the chunk rows carry
none. A later agent who adds the one key fails that test, and the failure names the comment
carrying the measurement.

**The roster half of that sweep did not survive to merge, and was deleted rather than
re-floored.** Between this decision and its merge, #569 routed every document write through
`src/trellis/core/document_write.py::put_document`, collapsing 14 of the 37 rostered seams
into one and leaving the scan finding 13. `MIN_WRITE_SEAMS = 27` and the `primary_write`
floor of 5 both became structurally unreachable, so the only way to make the test pass was
to lower the floors it divides by — the #457 shape the test itself was written to warn
about. The three-producer finding above is unaffected (it is a fact about the tree, not
about the scan), and `tests/unit/core/test_document_write_rule.py` now enforces the routing
half. **What was left unguarded was the clock disposition of a `put_document` caller**, and
the seam now forces it: `preserve_updated_at` is keyword-only with no default, so every
caller declares one (`tests/unit/core/test_put_document_signature.py`). Whether each
declaration is *correct* is not statically checked; that is left to each caller's own
behavioural test, where one exists.

### T-7 · `trellis retrieve pack --quiet` keeps its post-#410 population; the gap was the doc, not the flag

**No panel — reversible, and the fork was underdetermined only until it was measured.**
Taken 2026-09-12 while closing
[#494](https://github.com/ronsse/trellis-ai/issues/494), which asked whether `--quiet`
should keep emitting `<parent>#chunk-N` fragments and entity ids, roll chunks up to their
parent, or prefix each line with a type. **The decision is option 1: change nothing in the
command, and state the population in `docs/agent-guide/operations.md`.** The doc gap was
real under all three options, so it was written first and is the whole shipped change.

**What #410 actually changed** (#494's body calls it #488 — the same change, issue number
against PR number). Routing `pack` through `PackBuilder` changed the *shape* of
`--format json` (documented) and the *population* of `--quiet` (not documented). Pre-#410
the command called `DocumentStore.search(..., include_chunks=False)` and `--quiet` printed
whole-document ids; post-#410 it prints one `item_id` per `pack_result.items` entry. One
line of three, no contract note, and the section's closing blockquote said `--quiet`
"still prints one id per line" — true about the shape, and read by a pipeline author as
continuity.

**Measured before deciding.** The shipped `build_pack_builder(registry,
surface="cli.retrieve")` wiring was run over all 85 distinct intents this deployment has
ever assembled a pack for, with the command's own parameters, against production's own
Postgres knowledge and operational planes, with `PackBuilder._event_log` swapped for
`NullEventLog()` so the probe wrote nothing. 4,250 lines over 85 packs; every pack
saturated `max_items=50` and ran all three axes.

- `item_type`: `vector` 42.7% / `document` 37.9% / `entity` 19.5%. **`vector` is not a
  namespace** — all 1,813 of those ids resolve in the document store; it is the semantic
  axis's label for its own rows.
- **Chunk fragments: 787 lines, 18.5%, present in 75 of 85 packs** (median 20% of a pack,
  max 46%). Every one of the 787 parents resolves, so option 2 *would* produce valid
  handles.
- Resolution: 80.5% document, 19.5% graph, and **1 line of 4,250 resolves nowhere** —
  `01M0M2NYZC8DHVMFBC3YFJ5SRQ`, a `vector` row at rank 50 whose document is gone. That is a
  stale-vector-row signal in the #338 family, not a `--quiet` defect.
- Namespaces are disjoint (1,074 document ids, 14 graph ids, zero in both) and **no prefix
  rule separates them**: document ids run `capture:` 522 / `conversation:` 424 / bare 113 /
  `corpus:` 14 / `kb:` 1, graph ids run bare 7 / `trace:` 7. #494's second objection is
  correct and this is its measured form.

**Why option 2 (roll chunks up, dedup) is refused — three reasons, in order of weight.**
First, it makes `--quiet` disagree with `--format json`, with
`PACK_ASSEMBLED.injected_item_ids`, and with the pack the agent was actually served, about
what one pack contained. That is the two-readers-of-one-seam failure this repo keeps
producing (#325/#326, and #417's three successive wrong enumerations of who reads a name) —
and it would be worse here than usual, because the disagreeing reader is the one a script
consumes silently. Second, the cost does not buy what the issue describes: rolling up
removes **344 lines (8.1%)** across 64 of 85 packs, but **304 of those are sibling-chunk
collapses** — two chunks of one parent, whose excerpts are cut from different slices and
are not duplicated text (B2 measured the overlap at ~6.7%) — against only **40**
chunk-meets-its-own-parent collapses. Only 47 of 787 served chunks have their parent served
in the same pack at all. Third, the redundancy the issue *is* describing is already handled
one layer down and at the right layer: the probe log caught
`semantic_dedup_match matched_id=conversation:…fe2ba2ab
rejected_id=conversation:…fe2ba2ab#chunk-0 similarity=1.0` — semantic dedup collapsing a
chunk against a near-identical parent *inside the builder*, where every consumer sees the
same answer.

**Why option 3 (type-prefix each line) is refused.** `--quiet` exists to be a bare-id
stream for `xargs` and `$(…)`. A prefix makes every consumer strip it, which is the same
parsing burden as `--format json` with none of its structure.

**What option 1 costs, stated rather than implied.** #494's objections do not evaporate;
they move into prose. A chunk id is a worse pipeline handle than a document id — but the
issue's framing compares the two **as inputs to a command that does not exist**: an AST
sweep of every `typer` command parameter in `src/trellis_cli/` finds no command that
consumes a document id (`trace_id`, `entity_id`/`source_id`/`target_id`, archived `item_id`
from `RETENTION_PRUNED`, `key_id`, `policy_id`, `proposal_id`, `candidate_id`,
`component_id` — and nothing else), so the only CLI command that can eat a `--quiet` line
is `trellis retrieve entity`, taking exactly the 19.5% entity minority. Where the objection
*does* bite is REST, which is type-split while MCP `get_items` is type-agnostic, and where a
chunk id carries a live hazard the issue did not name: **`#` is a URL fragment delimiter, so
an unencoded id truncates client-side and `GET /api/v1/documents/<chunk id>` returns HTTP
200 with the parent document** — a different document, reported as success. Verified live
against this deployment; only `%23` returns the chunk. That is now in the operations doc as
its own paragraph, because it is the one way a consumer of this stream gets a wrong answer
rather than an error.

**Prior art, quoted because it decided this already.** #396 classified `retrieve pack` a
whole-row surface *because* it bypassed `PackBuilder`, and said that routing it through the
builder would make the `<parent>#chunk-N` row the retrievable unit whose excerpt the token
budget prices. #410 did exactly that. Reversing the population on one output flag would
re-open a classification that was made deliberately, on the surface where it was made.

**Method limits.** The 85 intents were drawn from `PACK_ASSEMBLED` events over 365 days, an
event log that also holds 118 events written by a *separate* replay experiment; those reused
real intents, so the distinct-intent set is unaffected, but the event count is not a pack
count. And the probe measures what today's code emits for today's stores — it is not a
counterfactual replay and carries none of #359's caveats, but it also cannot say what a
future corpus does: the chunk fraction is a property of how much of the corpus is long
enough to chunk (1,926 document rows = 740 chunk + 1,186 whole), and it will move.

**This agrees with the filer's own lean** — #494 says "the first is defensible and probably
right; it just should not be arrived at silently." What this entry adds is the measurement
that makes it more than a lean, the decomposition showing option 2 would not buy what it
appears to, and the URL-truncation hazard the issue did not name.

**Recommended tracker action (owner's call):** close #494 as documented-not-changed.

**Reopen if:** a CLI command that consumes a document id is added — that is the single fact
that makes the "worse handle" objection bite on this surface, and it flips the cost side of
the comparison; or if `semantic_dedup` is turned off or narrowed, since the
chunk-meets-parent case is currently absorbed there; or if the chunk fraction rises far
enough that the 40 chunk-meets-parent collapses stop being a rounding error against the 304
sibling collapses.

### T-5 · Close [#404](https://github.com/ronsse/trellis-ai/issues/404) with a known gap, rather than hold it for the wire contract

**No panel — reversible, and the alternative was to keep a shipped improvement unmerged.**
Taken 2026-08-30/31 by the implementing agent and its gate; recorded here 2026-08-31
because it was not recorded anywhere at the time, and it is exactly the
*shipped-the-safe-subset-and-filed-the-rest* call this ledger exists to hold.

#404 ("do not silent-drop withheld items") carried **four** acceptance criteria. `d635fcc`
(PR #434) met three outright: a withheld item is absent *and* counted with a reason; no
path copies withheld content into another served document; and a test pins the marker's
emission with the log level fixed. **The third criterion — "the marker is observable on the
surface a caller actually reads, not only in the event payload" — holds for MCP only.**

**Why it stopped there, and why that is defensible.** The summary rides
`Pack.metadata["withholding"]`, and `PackResponse` returns no `metadata`, so the SDK/REST
family is *structurally* unreachable — closing it is a wire-contract change and an
`openapi-check` change, which is a different review with a different blast radius. Folding
it in would have made an observability fix into a breaking API change. Splitting was right.

**What the split costs, stated plainly rather than left implied.** The residue is worse
than "MCP is done and REST is pending": `hooks.for_intent` **returns `""` on an empty
pack**, so a REST-backed agent hook reproduces the #404 defect *verbatim* — an agent whose
every candidate was demoted receives an empty string, indistinguishable from greenfield.
That is worse than the MCP case #404 was originally filed about, where at least
`No context found for: …` named the intent. And section routing is an unreported eleventh
gate: a sectioned pack can serve zero items and report `total: 0` withheld.

**[#439](https://github.com/ronsse/trellis-ai/issues/439) and
[#440](https://github.com/ronsse/trellis-ai/issues/440) are #404's unfinished half, not new
work.** Both open. Treat them as the remainder of an accepted panel proposal that has been
partially delivered — not as fresh enhancements competing on merit with the rest of the
queue. #439 also names a decision the taker must make: whether `PackResponse` grows a
`withholding` field or the note is rendered server-side, and whether
`trellis_sdk/_format.py`'s duplicate formatters should exist at all (they are a second
renderer of the same object — the shape that let `content_type` and `document_form` drift
apart in #325/#326).

**One correction #434's body needs and did not get:** it claimed "no withheld id gains a
new exposure". Strictly the ids *are* new — `POST /packs` `retrieval_report.rejected_items`
now carries `{'item_id': …, 'reason': 'archived'}` and the `noise` equivalent. No excerpts
leak and it is the same field and auth scope that already exposed eight other gates' ids,
so it is not a new exposure *class* — but the claim as written was false.

**Reopen if:** #439 lands and the SDK formatters are unified, at which point this entry's
"MCP only" scoping is spent and #404 can be read as fully delivered.

### T-4 · #375 option 2 is a one-kwarg stamp, not a write-path redesign

**No panel — the alternative is refuted by the code, and the mechanism already ships.**
Taken 2026-08-31 by the orchestrator while dispatching the #375 implementation.

The [#375 plan](./plan-375-graph-candidates.md) §3 option 2 left one fork open: the 200
`cli.*` `Activity` rows crowding out half the graph axis's served slots "need a write-path
decision about what these rows are", between stamping `node_role="structural"` (retrieval
semantics fit exactly, definition fits loosely) and the "stronger reading" that a cron
invocation is an **Operational-Plane fact** the Knowledge Plane should not hold at all.

**Take the stamp. The plane-violation reading is wrong on the evidence**: the Activity is
the anchor for this graph's `wasGeneratedBy` / `wasInformedBy` provenance edges, so not
minting it deletes real structure — 973 of the graph's 977 edges are PROV.

Three facts found while grounding the dispatch, none of which were in the plan doc:

- **The filter already exists and is in live use.** `GraphSearch` excludes
  `node_role == "structural"` client-side (`retrieve/strategies.py:875-876`) with
  `include_structural=True` as the escape hatch, and production already carries **279
  `SoftwareApplication` nodes stamped `structural`**. The mechanism is proven on live
  data, not theoretical.
- **Filtering these was always the design — and, corrected below, the filter *did* land.**
  `meta/recorder.py:543-545` reads *"Stamp the wasAssociatedWith edge so PackBuilder's
  eventual filter ... matches without scanning Activity properties."*
- **`_create_activity` passes no `node_role`**, so it takes the `"semantic"` default from
  `GraphStore.upsert_node`. The whole fix is one kwarg at `meta/recorder.py:533`.

**Verified against production before dispatch** (read-only): 200 `Activity`/`semantic`
rows named `cli.*`, **80 `Activity`/`semantic` rows that are not** — real trace-extraction
records that must stay semantic, which is why the stamp goes at the meta-recorder's mint
site and not on `Activity` as a type. Also checked `_materialise_node_if_absent`, which I
suspected of being a second churn source: it is not — ~10 nodes total.

**Correction, same day, found by the implementing agent.** This entry first claimed the
cohort-F2 filter "never landed", and both this ledger and PR #432 said so. **That is
false.** `PackBuilder._is_meta_activity` (`retrieve/pack_builder.py:1621`) exists on
`main`, is on by default (`include_meta=False`), requires *both* `node_type == ACTIVITY`
and an `agent_id` prefixed `trellis_meta_` so a user-authored Activity is not caught, and
emits `reason="meta_activity_filter"`. It fires on every recent production pack.

The plan doc's §2.3 is wrong in the same direction — "nothing filters them" — and that is
also why those node types read **0 servings** in §2.1 rather than 54: they were filtered
*downstream*, not never served.

**The correction strengthens the decision rather than undermining it, and by a mechanism
neither the plan nor this entry had.** `_is_meta_activity` runs *after* `GraphSearch`
slices `nodes[:limit]`, so the 200 rows were **spending candidate slots and then being
discarded** — production's own `rejected_items[]` shows 11–14 `meta_activity_filter`
rejections on each of the eight most recent 50-item packs. The `node_role == "structural"`
filter runs *before* the slice. So the stamp **frees slots**, where the existing filter
merely hides rows after they have already cost the budget. That is the §2.3 effect by a
shorter path than the edge-traversal filter `recorder.py`'s comment planned.

Recorded rather than quietly edited because the original claim was reasoned from a code
comment describing future work, without checking whether the future had arrived — the
"a closed issue hiding an open gate" failure run in reverse, and the second time this
week a confident claim of mine about what "never landed" was wrong.

**Left open for review, not resolved silently:** `NodeRole.STRUCTURAL`'s *definition*
(`schemas/enums.py:24-25`, "regenerated from source (e.g., columns, function parameters)")
does not describe a meta-Activity, even though its retrieval semantics do. Widening a
definition to fit a new case is how `content_type` and `document_form` drifted apart in
#325/#326, so the implementing agent must argue the widening explicitly in the enum
docstring and surface it at the top of its PR.

**Operator half, not the swarm's:** `node_role` is immutable across SCD-2 versions
(`stores/base/graph.py:157`), so the 200 existing rows cannot be re-stamped. They need
`retention.prune` — or simply time, since only ~5/day are minted and they fall past rank
50 within days once minting stops. That is production data; it comes to Nate.

**Reopen if:** the stamp turns out to raise on the merge-within-window dedup path (it
should not — that path appends edges rather than re-upserting the node), or if suppressing
`cli.*` fails to move the three cited gotchas into the served window within a week.

### T-3 · Govern the document and vector planes (issue #360)

**Panel: unanimous** (2026-08-27, $0.0243) — `openai/gpt-5.5` → B (0.74),
`moonshotai/kimi-k3` → B (0.70). Of three options — (A) scope the hard rule honestly to
the planes it actually covers, (B) promote a governed `evidence.ingest` to core, (C)
govern only the policy-relevant subset — both chose **B**, and for the same reason: the
failure B prevents has occurred **twice in one month in production** (#337, #338), and a
guarantee held by ten callers remembering to mirror is a convention, not a guarantee.

**Measured state that prompted it:** `create_curate_handlers` registers 13 operations and
**not one writes a document or vector row**, so 100% of those writes are direct across
~10 caller sites. `sync_vector_metadata` and `trellis admin resync-vector-metadata` exist
solely to paper over, and repair, the resulting divergence.

**Verified the panel's falsifiable condition before accepting.** Both panelists named the
*same* risk and the same thing that would change their mind: per-embed events causing
event-log write amplification on the highest-frequency path. Measured on the reference
deployment 2026-08-27:

| | |
|---|---|
| event log | 5,325 events, **6.7 MB** (~1.26 KB/event) |
| events, last 30d | 4,684 |
| documents | 1,238 rows, 16 MB — **1,182 created in last 30d** |
| vectors | 1,164 rows, 11 MB |

Governing both planes adds roughly **2,350 events / 30d — a +50% event count but only
~+3 MB/month**, against 27 MB of documents+vectors that those events describe. **The risk
does not materialise at this scale**, so B stands.

**Two things the measurement adds that the panel could not.** Document writes are
**bursty, not steady** — the 1,182 is dominated by corpus and conversation-export ingest
runs, so a single bulk ingest emits thousands of events at once; the implementation should
support a batched emit rather than strictly one-event-per-document. And governing today
buys **validation + idempotency + an audit event, not access control**: stage 2 is a
no-op everywhere until a policy gate is wired (C1), so B should not be sold as a security
improvement.

> **Amended 2026-08-28 — C1 landed ([#370](https://github.com/ronsse/trellis-ai/pull/370)).**
> "Stage 2 is a no-op everywhere" is no longer true: `build_curate_executor` now wires a
> gate and stage 2 runs on every governed write. **The conclusion survives unchanged**,
> because the shipped posture is **zero policies**, and an empty gate is transparent by
> construction (`DefaultPolicyGate.check` returns `(True, "", [])` when nothing matches,
> pinned by test). So B still buys validation + idempotency + an audit event, and becomes
> a security improvement only for a deployment that actually declares a policy. Restate it
> that way rather than as "stage 2 does nothing".

**Reopen if:** a deployment ingests at ~100× this rate (≈100k documents/month), where
+3 MB/month becomes +300 MB/month and the burst case dominates; or if a store-layer
transactional mirror lands that makes a direct write structurally incapable of forgetting
the vector row — `kimi-k3` named that as the alternative that would change its answer, and
it would make B redundant rather than wrong.

> **Amended 2026-09-12 — the premise was stale twice over, and the reopen clause is
> what shipped ([#360](https://github.com/ronsse/trellis-ai/issues/360)).**
> "`create_curate_handlers` registers 13 operations and **not one writes a document or
> vector row**" was wrong on both halves by the time it was acted on: it registers **15**,
> and `EvidenceIngestHandler` ([#544](https://github.com/ronsse/trellis-ai/pull/544),
> `7cbe3a3`) writes both planes through the governed pipeline. So option B — promote a
> governed `evidence.ingest` to core — had **already landed**. It did not fix #337 or
> #338, and could not have: both are *mirror* failures, entirely inside the population of
> direct writers #544 did not govern. **#544 governed the half that never failed.**
>
> What shipped instead is the second reopen condition, taken deliberately: a seam
> (`trellis/core/document_write.py`) that makes a direct write structurally incapable of
> forgetting the vector row, plus an AST rule
> (`tests/unit/core/test_document_write_rule.py`) that keeps it the only way through. Note
> `kimi-k3` called that "the alternative that would change its answer" — it makes B
> **redundant rather than wrong**, which is exactly what the measured state shows: the
> governance B buys is real, and it was never the thing standing between production and
> two months of stale vector rows.
>
> **The correction worth carrying forward is the method, not the count.** The 13 was a
> hand-read roster in a prose ledger, and rosters rot — the same failure
> [#443](https://github.com/ronsse/trellis-ai/issues/443)/[#466](https://github.com/ronsse/trellis-ai/issues/466)
> record for rules, now observed in a decision record. A premise stated as a number should
> be re-derived at implementation time, not quoted; this one had been quoted into three
> successive briefs.

### T-2 · Ship #338's fix wider than the issue specified

The write-through [#338](https://github.com/ronsse/trellis-ai/issues/338) asked for would
have fixed nothing observable. `_build_filters` **returns early when `tag_filters is
None`**, so the noise default was never constructed on the path MCP `get_context` uses
without a `domain` — exclusion held on *neither* axis. Shipping only the specified change
would have made vector rows honest while the reported symptom continued.

**Blast radius, accepted knowingly:** this changes what production packs return for
**every** `get_context` call, not just the 45 divergent rows.

**Reopen if:** pack quality visibly degrades — the change excludes more than intended.

---

## Deferred

### F-7 · Kind-of-work domain names already stored

After T-9 an agent's job belongs in `workflow_id`/`agent_id`. Names already stored that
describe a kind of work get no alias, and the resolver records them as new. Whether the
exact-match readers stop joining on them is decided with D-5. **Trigger:** the 2026-12-23
readout.

### F-6 · Audience (personal / team / organisation) is neither domain nor sensitivity

Shared memory needs a way to say who may see a memory: one person's, a team's, the
organisation's. `domain` is a retrieval scope and sensitivity is a clearance ceiling;
using either as an audience would turn every tagging mistake into an access mistake.
Shape when built: an audience on each memory, a ceiling on each key, enforced at the
layer the sensitivity floor uses. **Trigger:** a second person or team writes into the
same store, or personal-fact capture resumes.

### F-5 · Advisory-cap exploration and lift-based fitness ([#502](https://github.com/ronsse/trellis-ai/issues/502))

The 2026-09-04 panel split. One position recommended one bounded exploration slot plus
lift-based suppression; the adversarial position required the owner to settle
presentation, actuator, exploration cost, and corpus-growth semantics first. Both
rejected score-on-domain-match and preserving the absolute-rate actuator while claiming
lift-based learning.

**Owner decision (2026-09-04): defer.** Keep the current five confidence-ranked served
advisories. Preserve `advisory_ids` as the exposure set and dispatch no #502
implementation. [#503](https://github.com/ronsse/trellis-ai/issues/503) remains
signal-gated. *(Resolved 2026-10-29: #503 closed, selector unchanged; no category is
structurally shut out, so no per-category reservation is built.)*

**Cost of being wrong:** the never-served tail remains unmeasured and cannot participate
in fitness. This avoids spending one-fifth of the advisory budget on an experiment that
may take months to reach both-arm sample floors.

**Trigger:** materially higher attributed-feedback volume, a demonstrated advisory
starvation incident, or an owner request to spend a bounded slot on exploration. Any
reopened design must still define presentation and the zero-comparison-arm policy, cap
per-pack cost, and prove sampling service is not silently outpaced by corpus growth.

#### Re-measured 2026-09-12 — three of this entry's premises are false

The owner decision above stands. Its *reasons* do not, and one of them inverts.

**1 · The cap is not deployed, so "keep the current five" describes a build that has never
assembled a production pack.** All **92** organic `PACK_ASSEMBLED` events (2026-07-07 →
2026-09-12 07:08) lack `advisories_matched` entirely — a build predating #392/#499. **41**
carried at least one advisory, and the served count tracks the whole *active* population
rather than a cap: 1, 16, 18, 25, 27, 28, 29, 44, 52, and **56 advisories in a single
pack**. The only 118 packs that carry `advisories_matched` were written by one probe run
spanning 1m50s on 2026-09-12 and are excluded from everything below. The deferral has been
free because the mechanism it defers is not running.

**2 · There is no never-served tail, and the loop has already used its absence.** Over the
30 days to 2026-09-12: **54** graded packs (feedback joined to a pack), 10 successes
(0.185), **35** carrying ≥1 advisory. All **85** stored advisories were presented and **83**
cleared `_ADVISORY_MIN_PRESENTATIONS = 3`. The loop suppressed **56 of 85** — including
every one of the 44 `approach` rows. The store is 85 (approach 44, anti_pattern 22, entity
16, query 3) with **29 active** (entity 16, anti_pattern 10, query 3) and **zero active
`approach` rows**; all 29 are `scope: global`. The cost this entry accepted — *"the
never-served tail remains unmeasured and cannot participate in fitness"* — has not been
paid, because uncapped serving **is** full exploration.

**3 · #502's coupling is real, larger than the issue stated, and it fires on deployment
rather than accruing over time.** Replaying the same 54 graded packs through
`_select_advisories`' own ordering truncated to five: advisories ever presented **85 → 11**;
scoreable rows **83 → 11** (72 lost, none gained); of the 56 rows the loop actually
suppressed, only **5** would have been scoreable. The cap bites on 31 of the 54. So the next
deployment past #499 does not slow the suppression half — it removes **87%** of its input in
one step, and does so on day one. *Caveat:* the replay ranks by today's confidence, not the
confidence at each pack's assembly time. The direction is insensitive to that (a
deterministic argmax over 29 rows serves 5 however they are ordered); the exact membership
is not.

**4 · The argument *for* the cap that #502 did not make: the cost is real and it is
unbudgeted.** Advisories attach *after* the budget walk
([`pack_builder.py:821`](../../src/trellis/retrieve/pack_builder.py)) and `Pack.total_tokens`
sums items only ([`schemas/pack.py:221`](../../src/trellis/schemas/pack.py)), so a
56-advisory pack spends nothing from `max_tokens` and **reports nothing**. Extrapolating
#392's measured five-advisory cost (191 tokens, ~38 each), that is ~2,100 unbudgeted tokens
against a 2,000-token pack — the delivery is roughly double what the pack's own accounting
says. Extrapolated, not measured; #392's per-advisory figure is the whole basis.

**5 · Option 2 (score on match) should be refused, and the measurement makes refusing it
cheap.** Score-on-match attributes a pack's outcome to an advisory the caller never saw.
With the window success rate at 0.185, every broadly-matching row drifts toward suppression
on outcomes it could not have influenced — the mirror of the #336 failure the demotion gate
exists to stop, arriving with two denominators sharing one name. The 56 suppressions already
banked were earned on **served** rows, so the corpus did not need score-on-match to be
pruned. Both 2026-09-04 panelists rejected it independently; nothing measured since argues
for reopening it.

**6 · Recommendation — same verdict, attached to the deployment instead of the calendar.**
Keep the deferral. Make **the first production deployment of a build carrying #499** the
trigger, in place of a volume threshold: that is the moment the coupling goes from latent to
87%. When it happens, ship one exploration slot (#502 Option 1) and price it honestly — at
35 advisory-carrying graded packs per 30 days against 29 active rows, one slot yields
≈**1.2** presentations per row per window, below the floor of 3. Reaching the floor needs
~3 of the 5 slots on exploration, or a scoring window near 90 days. That arithmetic, not a
principle, is what makes exploration expensive here, and it is what to re-derive before
spending a slot.

**7 · [#503](https://github.com/ronsse/trellis-ai/issues/503)'s gate has fired, and the
hazard inverted.** #503 held itself until *"the first `entity` advisory reaching a pack"*.
Entity rows have reached packs: 16 are active and, under the cap's own ordering, occupy
ranks 1, 2, 4, 5, 6, 7 and 8 of the active set (rank 3 is a `query` row). But the hazard
#503 named was *entity starved by approach*, and there are no active approach rows left —
under a cap of five the starved category is now **`anti_pattern`** (10 active rows, none in
the top 5). Both #503's premise (*"all 44 rows that matched were approach"*) and its
conclusion need restating before it is worked. Still **not work**: its own rule against
tuning a reservation to the present corpus applies with equal force to the inverted one.

**8 · The audience question migrated rather than closing.** The advisory it was about —
*"packs using the `keyword` strategy succeeded less often"*, addressed to a reader that
cannot select strategies — is suppressed with its whole family, so the loop answered it. It
did not answer the class. The top-ranked active rows read *"Entity
`conversation:claude-ai:b2869174-…` appears in 45% of successful packs"* (an opaque id an
agent can act on no better than a strategy name) and, at rank 3, *"Including 'for' in your
context query correlates with 33% success"* — a stopword artifact. That is a **generation**
question (#502's *"should not have been generated"*), not a delivery one, and capping
delivery will not touch it.

*Re-derive before acting: the 30-day window rolls, and the nightly generator and fitness
loop both move these counts daily. The `advisories_matched`-absent finding is the stable
one — it is a property of the deployed build, not of the window.*

### F-4 · The two richer shapes in [#365](https://github.com/ronsse/trellis-ai/issues/365)

E2's PR shipped #365's **third** option: `analyze health` now states that
`untargeted_feedback` assumes non-retrieval and that retrieval availability is
unmeasured. The other two remain open, and both were considered and deliberately not
built.

- **Record a retrieval attempt on arrival at the MCP server.** Cannot see a call that
  never arrives — which is the only failure actually observed. The issue says this
  itself. It would still be worth having as a denominator for `packs_assembled`, but it
  does not close the gap it was proposed for.
- **Client-side reporting through the surviving path** (skills / `trellis-skynet` write
  a failed retrieval via CLI or REST, since in every observed instance at least one path
  stayed up). This is the one that would actually work, and it is also the one that adds
  a **second unmeasured write path to compensate for an unmeasured read path** — it
  fails the same way and hides it the same way. Building it needs its own health signal
  first, or it is measurement debt paid with more measurement debt.

**Recommendation: leave both deferred until there is a second incident.** The one that
prompted #365 was partial and time-boxed; the issue is explicit that it is filed for the
structural gap, not as damage control. The disclosure now prevents the specific harm —
`untargeted_feedback` being read as stronger evidence than it is — at zero new failure
surface. A second incident would change the calculus, and the client-side reporter is
then the one to build.

**Cost of being wrong:** an availability outage overlapping a measurement window goes
undetected. Bounded now by the disclosure, which tells the reader the number is an upper
bound on non-retrieval rather than a count of it.

**Trigger:** a second transport-level retrieval outage, or anyone proposing to move
`attribution_rate` by changing feedback ergonomics.

### F-3 · Should capture-health warn on a surface that has gone *quiet*, not just one being rejected?

> **Correction 2026-09-02, made while fixing [#461](https://github.com/ronsse/trellis-ai/issues/461).**
> The reading below — *"the grading half of the loop has produced nothing for a week"* —
> is **false**, and it is false *because of the defect #461 fixes*. `mcp:record_feedback`
> can **never** register an "accepted" write in the channel that number came from:
> `analyze health` counts accepts as `MUTATION_EXECUTED` keyed on `requested_by`, the
> surface's success path is `FEEDBACK_RECORDED`, and all-time `MUTATION_EXECUTED` with
> `requested_by='mcp:record_feedback'` is **0**. Its "0 accepted" is a property of the
> instrument, not of the deployment.
>
> What was actually happening, measured on the reference deployment **2026-09-02**
> (read-only, `trellis_operational`): **47 `feedback.recorded` events in the trailing 30
> days, 17 in the trailing 7**, out of 71 all time. Grading was not silent — it was one of
> the busier things on the deployment. (Rolling window; re-derive rather than trusting the
> figure. All-time `mutation.executed` with `requested_by='mcp:record_feedback'` is the
> number that does not roll: **0**.)
>
> The entry's *question* survives intact, and so does its recommendation: nothing today
> detects a surface that stops being called. But it must be re-motivated from a surface
> that really did go quiet, because this one had not. The generalisable lesson is the one
> this ledger keeps relearning — **a zero read off a channel the subject cannot write to
> is not a measurement** (cf. the `advisories-were-never-starved` correction, and #443).
> Before reading a surface's counter as behaviour, check the surface can move it.

**Measured 2026-08-27**, 7-day window on the reference deployment: `mcp:record_feedback`
shows **0 accepted, 1 rejected**. ~~The grading half of the loop has produced nothing for a
week~~, and **nothing warned**.

The banner ([`ops/capture_health.py`](../../src/trellis/ops/capture_health.py), #309)
fires on ≥3 rejections **and** zero accepted for a surface. Here rejections were 1, so
the condition was not met — working as specified. But the specified condition cannot
detect a surface that simply stops being called, which for `record_feedback` is the more
likely failure: an agent that never grades produces no rejections at all.

~~This interacts with everything downstream. `pack_attribution_rate` is 0.875 over 8
pack-targeted events, and no amount of surface ergonomics can move it while nothing is
being graded~~ — the "nothing is being graded" premise is withdrawn above; the
`pack_attribution_rate` figure stands as measured, and the parallel with A4's conclusion
about retrieve-adoption is unaffected.

**Recommendation: yes, but as a distinct signal — "was active, now silent" rather than
"silent".** Bare silence is not evidence: most surfaces are unused most of the time, and a
banner that fires on every quiet tool is one nobody reads. A surface with a *prior* accept
history that has since gone to zero is a real signal, and it is the shape of the
motivating incident. Keep it advisory, keep it failing soft, and keep it out of
`write_config.py` — like the existing thresholds these are **read-side** knobs.

**Cost of being wrong:** a noisier banner. Reversible in a threshold.

**Trigger:** anyone touching `capture_health.py`, or the next time a write surface goes
dark unnoticed. *(Fired 2026-09-02 — #461. `mcp:record_feedback` is now excluded from the
capture banner outright, which removes it as a candidate for a "went quiet" signal too: it
captures nothing, so its silence is not a capture question. The open half of this entry is
now about `save_memory`, `save_experience` and `save_knowledge` only.)*

### F-2 · `trellis-evals` has no CI at all

Measured 2026-08-27: `ronsse/trellis-evals` (private) has **no `.github/workflows/`
directory** and was last pushed 2026-07-12 — six weeks and roughly 25 merged PRs behind
`trellis-ai` `main`. Nothing runs the eval suite automatically, on any trigger.

This matters more than a normal missing-CI gap because of *what that repo is for*.
Evals are the mechanism that is supposed to catch behavioural regressions in retrieval
and the learning loop — and [#342](https://github.com/ronsse/trellis-ai/issues/342)
proposes putting the promote→review→serve chain there specifically so it is
"known-working rather than merely unexercised" (ledger T-1). A scenario added to a suite
nothing executes is unexercised in exactly the way T-1 was trying to fix.

It also breaks the merge gate: [`swarm-handoff.md`](./swarm-handoff.md) §4 is written
around eight green checks, and an agent opening a PR there has nothing to be green
against.

**Trigger:** before #342 lands, or before any agent is dispatched to that repo. Whoever
takes it should decide whether the suite is cheap enough to run per-PR or needs a
nightly, and whether it can run without live LLM credentials — several scenarios
(`*_real_llm`) plainly cannot.

### F-1 · Sectioned packs cannot contribute per-item rows

`build_sectioned` emits no `injected_items[]`, so sectioned packs (4 of 40 all-time) can
never join the learning loop however carefully an agent cites. Not urgent at 10% of
volume. **Trigger:** sectioned packs exceed ~25% of packs served, or a consumer asks why
their citations vanish.
