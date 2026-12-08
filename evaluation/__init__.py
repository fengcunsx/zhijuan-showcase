"""Phase-aware, provider-neutral evaluation runtime for Zhijuan."""

from evaluation.bridge import AgentEvaluationBridge
from evaluation.contracts import (
    EvaluationBundle,
    EvaluationFinding,
    EvaluationPhase,
    EvaluationReport,
    EvaluationStatus,
    EvaluatorSpec,
)
from evaluation.evaluators import (
    AgentCompletionEvaluator,
    ChapterInvariantEvaluator,
    ModelOutputEvaluator,
    ToolOutcomeEvaluator,
    UsageBudgetEvaluator,
)
from evaluation.edit_fixture import EditFixtureBuilder, EditFixtureReceipt, build_edit_request
from evaluation.edit_gold import EditGoldCase, EditGoldManifest
from evaluation.edit_oracle import EditPlanComparator, EditStateOracle, project_agent_trace
from evaluation.edit_runner import (
    EditCaseReport,
    EditEvaluationRunner,
    aggregate_edit_reports,
    materialize_gold_plan,
    validate_gold_case,
)
from evaluation.gold import ChapterGoldComparator, GoldChapter, GoldCorpus
from evaluation.graph_health import TenantGraphHealthEvaluator
from evaluation.manifest import CorpusManifest
from evaluation.reporter import EvaluationReporter
from evaluation.runtime import EvaluationRegistry, EvaluationRunner

__all__ = [
    "AgentCompletionEvaluator",
    "AgentEvaluationBridge",
    "ChapterInvariantEvaluator",
    "ChapterGoldComparator",
    "EvaluationBundle",
    "EvaluationFinding",
    "EvaluationPhase",
    "EvaluationRegistry",
    "EvaluationReport",
    "EvaluationReporter",
    "EvaluationRunner",
    "EvaluationStatus",
    "EvaluatorSpec",
    "EditCaseReport",
    "EditEvaluationRunner",
    "EditFixtureBuilder",
    "EditFixtureReceipt",
    "EditGoldCase",
    "EditGoldManifest",
    "EditPlanComparator",
    "EditStateOracle",
    "ModelOutputEvaluator",
    "GoldChapter",
    "GoldCorpus",
    "CorpusManifest",
    "TenantGraphHealthEvaluator",
    "ToolOutcomeEvaluator",
    "UsageBudgetEvaluator",
    "aggregate_edit_reports",
    "build_edit_request",
    "materialize_gold_plan",
    "project_agent_trace",
    "validate_gold_case",
]
