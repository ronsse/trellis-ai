"""Offline model evals of pipeline stages: arms x cases, rows on disk.

A stage plugs in as a sample builder, a runner and a scorer
(:mod:`~trellis_workers.model_eval.contract`); the shared loop in
:mod:`~trellis_workers.model_eval.runner` runs every arm on every case,
resumably, and never touches a store. The session-capture judge
(``trellis-session-capture eval-judge``) is the first stage; embeddings
recall (``eval-embeddings``) is the second, and the first with a corpus step;
tag agreement (``eval-tags``) is the third. See
``docs/agent-guide/model-eval-stages.md`` for adding one.

This package lives in ``trellis_workers``, not ``trellis``: a stage adapter
imports the worker code it evaluates (the capture judge does), and core must
not depend on workers. Stages that evaluate core code import it from here.
"""

from trellis_workers.model_eval.contract import (
    CORE_CALL_COLUMNS,
    CORPUS_READY_OUTCOMES,
    OUTCOME_EMPTY,
    OUTCOME_FAILED,
    OUTCOME_OK,
    OUTCOME_SKIPPED,
    OUTCOME_WITHHELD,
    CallResult,
    CallUsage,
    CorpusBuilder,
    CorpusStep,
    EvalArm,
    EvalCase,
    EvalConfigError,
    EvalStage,
    SampleBuilder,
    Scorer,
    StageRunner,
)
from trellis_workers.model_eval.runner import run_stage
from trellis_workers.model_eval.summary import CoreScorer, core_summary

__all__ = [
    "CORE_CALL_COLUMNS",
    "CORPUS_READY_OUTCOMES",
    "OUTCOME_EMPTY",
    "OUTCOME_FAILED",
    "OUTCOME_OK",
    "OUTCOME_SKIPPED",
    "OUTCOME_WITHHELD",
    "CallResult",
    "CallUsage",
    "CoreScorer",
    "CorpusBuilder",
    "CorpusStep",
    "EvalArm",
    "EvalCase",
    "EvalConfigError",
    "EvalStage",
    "SampleBuilder",
    "Scorer",
    "StageRunner",
    "core_summary",
    "run_stage",
]
