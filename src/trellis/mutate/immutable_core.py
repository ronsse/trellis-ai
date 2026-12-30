"""The immutable core — what a self-tuning system may never retune.

Trellis has two loops that write without a human in the call: the
parameter tuner (:mod:`trellis.learning.tuners`), which proposes and can
auto-promote a :class:`~trellis.schemas.parameters.ParameterSet`, and the
unattended writers in ``trellis_workers``, which submit
:class:`~trellis.mutate.commands.Command` objects from cron. Both are
deliberate. What neither may do is change the things that *bound* them —
a loop that can move its own stop is not gated, it is decorated.

Two rosters, one per loop, and they fail in opposite directions on
purpose.

**:data:`GOVERNING_KEYS` is a deny-list** over
``ParameterScope.component_id``. A proposal's scope is copied verbatim
from the outcome event it aggregates
(``rule_tuner.py``'s ``ParameterScope(component_id=event.component_id,
...)``), and :func:`~trellis.learning.tuners.promotion.promote_proposal`
validated the proposal's *status* and the *policy gate* and inspected
nothing about the scope. A proposal naming ``learning.schema_evolution``
would therefore have written the snapshot that
``schema_evolution._resolve_thresholds`` reads — one learning loop
re-tuning the stop of another, and in that particular case the stop on
the pass that auto-mutates ``trellis.schemas.well_known``. Denying is
right here because the population is small, named, and enumerable from
``src/``: a *new* learning loop that forgets to register would otherwise
be silently tunable, and the AST rule in
``tests/unit/test_immutable_core_rule.py`` is what stops that roster
rotting.

**:data:`UNATTENDED_WRITERS` is an allow-list** over
``Command.requested_by``. Here the population that must not grow is the
*operations*, not the writers: a new ``Operation`` member added next year
must be refused to an unattended writer until somebody decides otherwise,
so the roster names what each writer may issue and everything else is
refused. Deny-listing the destructive verbs instead would have handed
every future verb to cron by default.

**Measured before it was written, and it is inert on arrival.** As of
2026-09-20 exactly two identities exist under ``src/trellis_workers``
(both behind module constants, which is why a literal-only sweep found
neither): ``worker:embed-traces`` issues ``evidence.ingest`` and
``worker:session-capture`` issues ``entity.create`` / ``link.create`` via
``memory_ingest_hook``. **No unattended writer issues a delete, redact or
purge operation today**, so this rule changes no behaviour the day it
lands. That is the point rather than a weakness — the same argument #424
makes about Stage 2: a constraint written once the actuator exists is a
constraint written after the incident.

Scope, stated rather than assumed. The allow-list binds ``worker:``
identities because those are the only ones whose *unattendedness is a
property of the identity*. A nightly ``trellis curate`` run submits under
a ``cli:`` identity indistinguishable from the same command typed at a
terminal, so binding it would refuse the human, and refusing the human is
not what this module is for. Making cron legible to the audit trail needs
a distinct surface, which is a separate change.
"""

from __future__ import annotations

from collections.abc import Mapping

from trellis.mutate.commands import Command, Operation

# ---------------------------------------------------------------------------
# Half 1 — the parameter keys that govern another loop
# ---------------------------------------------------------------------------

#: ``ParameterScope.component_id`` values whose parameters are another
#: learning loop's gate, and which therefore cannot be the *target* of a
#: tuner proposal.
#:
#: Spelled as literals rather than imported from the four owning modules
#: because ``trellis.mutate`` sits below ``trellis.learning`` in the
#: import order (``learning/scoring.py`` imports ``mutate``; nothing in
#: ``mutate`` imports ``learning``) and this module is not worth
#: inverting that for. The duplication is bounded two ways, both in
#: ``tests/unit/test_immutable_core_rule.py``: an equality test that
#: imports the four live constants (a subset check, since the roster also
#: carries the settings-registry keys below), and an AST scan of ``src/``
#: that fails on a sixth governing constant nobody added here.
#:
#: Two shapes share this one set on purpose. The first four are whole-loop
#: ``ParameterScope.component_id`` values — moving them moves another
#: loop's gate. The remaining entries are ``SETTINGS_REGISTRY`` leaf keys
#: for ``LearningCandidateAutoPromotePolicy`` and its predecessor
#: ``AutoPromotePolicy``: no ``rule_tuner`` proposal can ever
#: name one as a ``component_id`` — they are env/settings/config knobs,
#: not tuner scopes — but the AST scan in
#: ``tests/unit/test_immutable_core_rule.py`` collects every
#: ``learning.``-prefixed module-level string under ``src/trellis/learning``
#: on purpose, by shape rather than by role, because *that* is what caught
#: the three-against-four roster the scan replaced. Denying a
#: ``component_id`` no proposal will ever name costs nothing; leaving one
#: off the roster because it "doesn't really count" is the failure mode
#: this module exists to close off. If a future knob trips the scan,
#: add it here rather than narrowing the scan.
GOVERNING_KEYS: frozenset[str] = frozenset(
    {
        # schema_evolution's thresholds gate the pass that auto-mutates
        # trellis.schemas.well_known — the sharpest of the four.
        "learning.schema_evolution",
        # tag_evolution's support/lift floors gate keyword promotion into
        # the domain facet, which hard-excludes on mismatch (#282).
        "learning.tag_evolution",
        # domain_normalization's alias floors gate tag merges, which
        # redirect every document carrying the alias.
        "learning.domain_normalization",
        # scoring's promote/noise thresholds gate which precedents reach
        # get_lessons at all.
        "learning.scoring",
        # AutoPromotePolicy's SETTINGS_REGISTRY keys
        # (trellis.learning.tuners.auto_promote) — not a component_id any
        # proposal can name, but shaped like one and swept up by the scan.
        "learning.auto_promote.enabled",
        "learning.auto_promote.min_sample_size",
        "learning.auto_promote.min_effect_size",
        # LearningCandidateAutoPromotePolicy's SETTINGS_REGISTRY keys
        # (trellis.learning.candidate_auto_promote) — same reasoning.
        "learning.candidate_auto_promote.enabled",
        "learning.candidate_auto_promote.mode",
        "learning.candidate_auto_promote.min_helpful_count",
        "learning.candidate_auto_promote.min_distinct_sessions",
        "learning.candidate_auto_promote.require_zero_unhelpful",
        "learning.candidate_auto_promote.max_promotions_per_run",
        # PrecedentAutoDemotePolicy's SETTINGS_REGISTRY keys
        # (trellis.learning.precedent_auto_demote) — same reasoning.
        "learning.precedent_auto_demote.enabled",
        "learning.precedent_auto_demote.mode",
        "learning.precedent_auto_demote.max_demotions_per_run",
    }
)


def governing_key_refusal(component_id: str) -> str | None:
    """Reason to refuse a proposal targeting *component_id*, or ``None``.

    Returns a string in the ``PromotionPolicy`` rejection vocabulary so
    it rides the existing ``TUNER_PROPOSAL_REJECTED`` payload's
    ``reason`` field unchanged — this is a new reason, not a new event
    and not a new channel.
    """
    if component_id in GOVERNING_KEYS:
        return f"governing_key_immutable:{component_id}"
    return None


# ---------------------------------------------------------------------------
# Half 2 — what the writers that already run unattended may issue
# ---------------------------------------------------------------------------

#: Operations that remove or overwrite information the store already
#: holds, such that a later read cannot recover it.
#:
#: This set still does **not** enforce anything itself. Two different
#: things now gate on the *other* half of the partition instead:
#:
#: * :data:`UNATTENDED_WRITERS` is the enforcement primitive for the
#:   unattended writers below, and it fails closed without consulting
#:   this set at all.
#: * The REST ``/commands/batch`` route and the MCP ``execute_mutation``
#:   tool (:func:`requires_admin_scope`) require the ``admin`` scope for
#:   any command whose operation is **not** in
#:   :data:`NON_DESTRUCTIVE_OPERATIONS` — the explicit allow-list, not
#:   this deny-list. A caller holding only ``mutate`` can therefore reach
#:   none of the operations this set names through either surface.
#:
#: Gating either surface on membership *here* instead would fail open
#: for a future ``Operation`` member nobody has classified yet: a deny-
#: list that gates real traffic is one forgotten enum member away from
#: being wrong, and this one would rot exactly the way #443's
#: three-against-six control-key roster did. Keeping this set out of
#: both enforcement paths is deliberate, and what it remains useful for
#: is making the claim *"no unattended writer may delete, redact or
#: purge"* checkable against the allow-list rather than merely asserted
#: in prose, which a test does by intersecting the two, plus the
#: per-operation rationale below.
#:
#: ``entity.update`` is *not* here: the graph is SCD-2, so an update adds
#: a version and ``get_node_history`` still returns the prior one.
#: ``alias.upsert`` *is*, because a rebind detaches the alias from its
#: previous owner and nothing retains that binding. ``settings.update``
#: *is* too, for the same reason: ``SettingsStore`` has no SCD-2 or
#: history read — a write (including a null-value reset) overwrites or
#: removes the prior override in place, and only the audit event, not the
#: store, still has it. ``classify_rule.apply`` is here for the identical
#: reason: ``ClassifyOverridesStore`` keys a row by ``(kind, key)`` and
#: re-applying that key with a *different* ``target`` silently overwrites
#: the prior row in place (AGENTS.md: "a wrong rule hides content").
#: ``classify_rule.revoke`` removes the row outright with no SCD-2 or
#: history read either.
DESTRUCTIVE_OPERATIONS: frozenset[Operation] = frozenset(
    {
        Operation.ENTITY_MERGE,
        Operation.ALIAS_UPSERT,
        Operation.LINK_REMOVE,
        Operation.LABEL_REMOVE,
        Operation.REDACTION_APPLY,
        Operation.RETENTION_PRUNE,
        # retention.archive overwrites one document's lifecycle stamp in
        # place, and clears the superseded stamp of every document that named
        # it as successor; neither row keeps the stamp it replaced.
        Operation.RETENTION_ARCHIVE,
        # content_tags.lift_noise overrides the feedback loop's demotion of
        # one document in place, a serving change the loop cannot see coming:
        # an agent must not lift the verdict on its own content, so it takes
        # the admin scope on the generic surfaces (#1456).
        Operation.CONTENT_TAGS_LIFT_NOISE,
        # schedule.update overwrites a flat ``DegradableJsonStore`` row in
        # place (no SCD-2 history, unlike ``entity.update``) — the same
        # "a later read cannot recover it" rationale as ``alias.upsert``.
        Operation.SCHEDULE_UPDATE,
        Operation.SETTINGS_UPDATE,
        Operation.CLASSIFY_RULE_APPLY,
        Operation.CLASSIFY_RULE_REVOKE,
        # A credential change: minting adds a standing grant and revoking
        # closes one, neither of which a later read can undo.
        Operation.API_KEY_MINT,
        Operation.API_KEY_REVOKE,
        # Changing a key's defaults changes the domain every trace it writes
        # without one is stored under, and a stored trace is immutable.
        Operation.API_KEY_UPDATE,
    }
)

#: Every other operation, named explicitly so that adding a member to
#: :class:`Operation` without classifying it fails a test rather than
#: quietly landing on the safe side of a subtraction.
NON_DESTRUCTIVE_OPERATIONS: frozenset[Operation] = frozenset(
    {
        Operation.TRACE_INGEST,
        Operation.TRACE_APPEND_STEP,
        Operation.TRACE_RECORD_OUTCOME,
        Operation.EVIDENCE_INGEST,
        Operation.EVIDENCE_ATTACH,
        Operation.PRECEDENT_PROMOTE,
        Operation.ENTITY_CREATE,
        Operation.ENTITY_UPDATE,
        Operation.LINK_CREATE,
        Operation.LABEL_ADD,
        Operation.FEEDBACK_RECORD,
        Operation.OBSERVATION_RECORD,
        Operation.MEASUREMENT_RECORD,
        Operation.RETENTION_RESTORE,
        # job.run_request only coalesces a ``run_requested_at`` signal for
        # the dispatcher to pick up — a record character, like
        # feedback.record / observation.record / measurement.record.
        Operation.JOB_RUN_REQUEST,
        # precedent.demote is, like entity.update, an SCD-2 rewrite: it
        # stamps ``Lifecycle.state="demoted"`` on a new version of the
        # node, and the pre-demotion version stays readable via
        # ``get_node_history``/``as_of`` — nothing a later read cannot
        # recover.
        Operation.PRECEDENT_DEMOTE,
        # precedent.reinstate is demote's own reversal verb — the same
        # SCD-2 rewrite in the other direction, so the demoted version
        # stays readable via get_node_history/as_of too.
        Operation.PRECEDENT_REINSTATE,
        # precedent.candidate appends one event and writes to no document,
        # graph or vector store: a record character, like
        # observation.record, and nothing serves it.
        Operation.PRECEDENT_CANDIDATE,
        # correction.propose, correction.apply_start and correction.resolve
        # each append one event and write to no content store; a proposal's
        # text lives only in its event, and applying one writes through
        # evidence.ingest separately.
        Operation.CORRECTION_PROPOSE,
        Operation.CORRECTION_APPLY_START,
        Operation.CORRECTION_RESOLVE,
        # classification.set rewrites one metadata key in place, but the
        # authority over it is the caller's clearance, not the admin scope:
        # the handler and Stage 2 refuse a caller whose clearance does not
        # cover both the old and the new label (``sensitivity_floor``), so a
        # ``mutate`` key holding ``restricted`` can relabel what it can read
        # and no other key can touch what it cannot.
        Operation.CLASSIFICATION_SET,
        # classification.tag_regulatory rewrites one field of that same record
        # (``regulatory_tags``) under the same clearance authority, and refuses
        # any document whose label it could not leave serving-neutral (a
        # ``public`` one, a corrupt record). The tags it replaces are named in
        # its result message, which the audit event carries.
        Operation.CLASSIFICATION_TAG_REGULATORY,
    }
)


def requires_admin_scope(operation: Operation) -> bool:
    """Whether a caller-driven surface must require the ``admin`` scope
    before executing a command naming *operation*.

    ``True`` for everything **not** in :data:`NON_DESTRUCTIVE_OPERATIONS`
    — gated on membership in that explicit allow-list, not on membership
    in :data:`DESTRUCTIVE_OPERATIONS`. The difference matters for a
    future ``Operation`` member: landing in neither set leaves it
    unclassified (caught by ``tests/unit/test_immutable_core_rule.py``),
    but if it *were* classified only by the deny-list's absence, an
    unclassified member would silently read as non-destructive. Gating
    on the allow-list instead means an unclassified member requires
    admin until somebody decides otherwise — the same fail-closed shape
    :data:`UNATTENDED_WRITERS` already takes over the same partition.

    Used by the REST ``/commands/batch`` route and the MCP
    ``execute_mutation`` tool, both of which accept an ``Operation``
    chosen by the caller rather than by the code path that invokes them.
    """
    return operation not in NON_DESTRUCTIVE_OPERATIONS


#: ``Command.requested_by`` → the operations that writer may issue.
#:
#: Hand-read off ``src/trellis_workers`` on 2026-09-20 and pinned by an
#: AST scan, because both identities live behind module constants
#: (``REQUESTED_BY`` / ``_REQUESTED_BY``) and a sweep for a quoted value
#: after ``requested_by=`` finds neither — which is how the 22 ``cli:`` /
#: ``api:`` / ``mcp:`` identities got enumerated while the two that
#: actually matter were missed on the first pass.
#:
#: An entry is the *complete* set for that writer. Widening one is a
#: deliberate act with a review attached; forgetting to widen one shows
#: up as a rejected write with ``reason="immutable_core"`` in the audit
#: log and on the ``trellis analyze health`` capture banner, not as a
#: silent no-op.
UNATTENDED_WRITERS: Mapping[str, frozenset[Operation]] = {
    # trellis_workers/trace_embed/handler.py — build_trace_summary_command
    "worker:embed-traces": frozenset({Operation.EVIDENCE_INGEST}),
    # trellis_workers/session_capture/capture.py — sync_records, whose
    # drafts reach result_to_batch as creates only.
    "worker:session-capture": frozenset(
        {Operation.ENTITY_CREATE, Operation.LINK_CREATE}
    ),
    # trellis/learning/candidate_auto_promote.py — run_candidate_auto_promotion,
    # via trellis/learning/scoring.py::submit_learning_promotion, the same
    # three-command sequence the human Review-queue approval path uses.
    "auto:learning_candidate": frozenset(
        {Operation.ENTITY_CREATE, Operation.LINK_CREATE, Operation.PRECEDENT_PROMOTE}
    ),
    # trellis/learning/precedent_auto_demote.py — run_precedent_auto_demotion.
    "auto:learning_candidate_demote": frozenset({Operation.PRECEDENT_DEMOTE}),
}


def unattended_writer_refusal(command: Command) -> str | None:
    """Reason to refuse *command*, or ``None`` if it is permitted.

    Only ever refuses a ``requested_by`` that is *in* the roster: an
    unrecognised identity is not an unattended writer and is none of this
    function's business. Completeness of the roster over
    ``src/trellis_workers`` is the AST rule's job, not this call's —
    trying to infer unattendedness from the identity string at runtime
    would make every future surface's naming choice load-bearing.
    """
    permitted = UNATTENDED_WRITERS.get(command.requested_by)
    if permitted is None:
        return None
    if command.operation in permitted:
        return None
    return (
        f"unattended_writer_operation_not_allowed:"
        f"{command.requested_by}:{command.operation}"
    )
