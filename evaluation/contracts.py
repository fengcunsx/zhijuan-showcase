"""Immutable public contracts shared by evaluation adapters and providers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


class EvaluationPhase(str, Enum):
    """
    Name the lifecycle point at which an evaluator may inspect a projected run.

    Args:
        None; each member is a fixed phase identifier.

    Returns:
        String-valued enum members used in evaluator specs, bundles, and serialized reports.

    Example:
        The chapter-12 pre-commit gate serializes ``EvaluationPhase.PRE_COMMIT.value`` as ``"pre_commit"``.
    """
    BEFORE_AGENT = "before_agent"
    AFTER_MODEL = "after_model"
    AFTER_TOOL = "after_tool"
    AFTER_AGENT = "after_agent"
    PRE_COMMIT = "pre_commit"
    POST_FINALIZE = "post_finalize"
    AFTER_BATCH = "after_batch"


class EvaluationStatus(str, Enum):
    """
    Name the outcome carried by one EvaluationFinding.

    Args:
        None; each member is a fixed evaluator outcome.

    Returns:
        String-valued PASS, WARN, FAIL, or UNKNOWN labels; the EvaluationRunner applies required-failure precedence to them.

    Example:
        A missing required chapter invariant is reported as ``EvaluationStatus.FAIL.value == "fail"``.
    """
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    UNKNOWN = "unknown"


def freeze_value(value: Any) -> Any:
    """
    Recursively freeze the JSON-like projection crossing into evaluator contracts.

    Domain adapters must explicitly project rich runtime objects before this boundary. Dataclasses are converted with ``asdict``; enums and Paths become strings; mappings become read-only MappingProxyType values; lists, tuples, and sets become tuples; unsupported objects become a type marker rather than an unsafe repr.

    Args:
        value: Scalar, mapping, sequence/set, dataclass, Enum, or Path included in a bounded evaluator artifact.

    Returns:
        Deeply frozen value. Nested mappings are read-only, sequences are tuples, and unsupported object instances are represented as ``<module.TypeName>``.

    Example:
        ``freeze_value({"chapter": "ch.12", "path": Path("chapters/12.txt"), "status": EvaluationStatus.PASS, "checks": [True]})`` returns an immutable mapping whose path/status are strings and whose checks value is ``(True,)``.
    """

    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): freeze_value(item) for key, item in value.items()})
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(freeze_value(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return f"<{type(value).__module__}.{type(value).__name__}>"


def thaw_value(value: Any) -> Any:
    """
    Convert frozen contract mappings and tuples back to JSON-friendly containers.

    Args:
        value: MappingProxyType, tuple, or unchanged scalar produced by a frozen evaluation contract.

    Returns:
        Recursively mutable dictionaries and lists, with scalar leaves unchanged.

    Example:
        ``thaw_value(MappingProxyType({"chapter": "ch.12", "checks": (True, False)}))`` returns ``{"chapter": "ch.12", "checks": [True, False]}`` for report serialization.
    """
    if isinstance(value, Mapping):
        return {str(key): thaw_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_value(item) for item in value]
    return value


@dataclass(frozen=True)
class EvaluatorSpec:
    """
    Declare stable execution policy for one registered evaluator.

    Attributes:
        evaluator_id: Unique nonblank identifier used for ordering and report attribution.
        phase: Lifecycle phase in which the provider runs.
        version: Nonblank contract version, default ``"1"``.
        required: Whether FAIL/UNKNOWN blocks the gate.
        deterministic: Whether repeated inputs are expected to produce identical findings.
        timeout_seconds: Positive timeout used when an evaluation is awaitable.

    Args:
        evaluator_id: Stable provider ID such as ``"core.agent_completion"``.
        phase: Evaluation phase such as AFTER_AGENT or PRE_COMMIT.
        version: Provider contract version label.
        required: Whether a failure or unknown result is blocking.
        deterministic: Whether evaluation results are expected to be repeatable.
        timeout_seconds: Positive run limit for awaitable providers.

    Returns:
        Frozen policy value consumed by EvaluationRegistry and EvaluationRunner.

    Example:
        ``EvaluatorSpec("core.agent_completion", EvaluationPhase.AFTER_AGENT, required=True, timeout_seconds=5.0)`` declares a blocking completion check after extraction.
    """

    evaluator_id: str
    phase: EvaluationPhase
    version: str = "1"
    required: bool = False
    deterministic: bool = True
    timeout_seconds: float = 10.0

    def __post_init__(self) -> None:
        """
        Validate finding identity/confidence and recursively freeze metrics and evidence.

        Args:
            None; the frozen dataclass fields are checked in place.

        Returns:
            None. Frozen values replace metrics and evidence using ``object.__setattr__`` during initialization.

        Raises:
            ValueError: Evaluator ID or dimension is blank, or confidence is outside [0, 1].

        Example:
            ``EvaluationFinding("core.chapter_invariants", "workspace", EvaluationStatus.PASS, confidence=1.0, metrics={"text_matches": True})`` stores a read-only metrics mapping after validation.
        """
        if not self.evaluator_id.strip():
            raise ValueError("evaluator_id must not be empty")
        if not self.version.strip():
            raise ValueError("evaluator version must not be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("evaluator timeout_seconds must be positive")


@dataclass(frozen=True)
class EvaluationBundle:
    """
    Provide immutable, bounded input to evaluators for one lifecycle phase.

    Attributes:
        phase: Lifecycle point being evaluated.
        run_id: Required nonblank orchestration/evaluation run identity.
        novel_id: Optional tenant scope.
        chapter_id: Optional chapter label.
        primary_world_id: Optional primary world.
        active_world_ids: Active worlds stored as a tuple.
        artifacts: Deep-frozen domain projections the evaluator may inspect.
        metadata: Deep-frozen correlation/context mapping kept separate from artifacts.

    Args:
        phase: Evaluation phase selected by the caller.
        run_id: Nonblank run identifier.
        novel_id: Optional novel tenant ID.
        chapter_id: Optional chapter ID such as ``"ch.12"``.
        primary_world_id: Optional primary world such as ``"W0"``.
        active_world_ids: Iterable of world IDs included in the run.
        artifacts: Bounded projection such as ``{"verification": {"ok": True}}``.
        metadata: Bounded correlation fields such as the request key and draft digest.

    Returns:
        Frozen bundle that prevents evaluators from mutating the orchestration-owned projection.

    Example:
        ``EvaluationBundle(EvaluationPhase.PRE_COMMIT, "run-tcjbf-ch12", novel_id="tcjbf", chapter_id="ch.12", primary_world_id="W0", active_world_ids=("W0",), artifacts={"verification": {"ok": True}})`` supplies the chapter gate only its verification projection.
    """

    phase: EvaluationPhase
    run_id: str
    novel_id: str = ""
    chapter_id: str = ""
    primary_world_id: str = ""
    active_world_ids: tuple[str, ...] = ()
    artifacts: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """
        Require a nonblank run ID and freeze nested world/artifact/metadata values.

        Args:
            None; construction validates and normalizes the instance fields.

        Returns:
            None. Active world IDs become a tuple, and nested artifact/metadata containers are recursively frozen.

        Raises:
            ValueError: ``run_id`` contains only whitespace or is empty.

        Example:
            A blank run ID raises ValueError; a valid tcjbf chapter-12 bundle stores a nested verification list as a tuple inside a read-only artifact mapping.
        """
        if not self.run_id.strip():
            raise ValueError("evaluation bundle run_id must not be empty")
        object.__setattr__(self, "active_world_ids", tuple(self.active_world_ids))
        object.__setattr__(self, "artifacts", freeze_value(self.artifacts))
        object.__setattr__(self, "metadata", freeze_value(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the bundle into plain JSON-friendly field values.

        Args:
            None; all fields are read from this immutable bundle.

        Returns:
            Mapping with phase string, run/novel/chapter/world IDs, active world list, and thawed artifact/metadata dictionaries.

        Example:
            For a tcjbf chapter-12 pre-commit bundle with W0 scope and a verification artifact, ``bundle.to_dict()`` contains ``"phase": "pre_commit"``, ``"active_world_ids": ["W0"]``, and a regular nested ``artifacts`` dict.
        """
        return {
            "phase": self.phase.value,
            "run_id": self.run_id,
            "novel_id": self.novel_id,
            "chapter_id": self.chapter_id,
            "primary_world_id": self.primary_world_id,
            "active_world_ids": list(self.active_world_ids),
            "artifacts": thaw_value(self.artifacts),
            "metadata": thaw_value(self.metadata),
        }


@dataclass(frozen=True)
class EvaluationFinding:
    """
    Record one evaluator's result for a named quality or invariant dimension.

    Attributes:
        evaluator_id: Provider ID later stamped by EvaluationRunner.
        dimension: Stable finding category.
        status: PASS, WARN, FAIL, or UNKNOWN outcome.
        message: Human-readable explanation.
        score: Optional numeric score.
        confidence: Optional confidence constrained to [0, 1].
        required: Whether FAIL/UNKNOWN blocks the phase decision.
        metrics: Deep-frozen measured values.
        evidence: Tuple of deep-frozen evidence mappings.

    Args:
        evaluator_id: Nonblank evaluator identity.
        dimension: Nonblank metric/invariant dimension.
        status: EvaluationStatus outcome.
        message: Optional explanation text.
        score: Optional score; not range-validated here.
        confidence: Optional value between zero and one, inclusive.
        required: Whether negative/unknown outcomes block the gate.
        metrics: Mapping of measured values, frozen recursively.
        evidence: Iterable of evidence mappings, stored as a tuple of frozen mappings.

    Returns:
        Frozen finding. Construction rejects blank identity/dimension and invalid confidence; metrics/evidence cannot be mutated through the stored value.

    Example:
        ``EvaluationFinding("core.agent_completion", "agent_completion", EvaluationStatus.PASS, message="agent completed", required=True, metrics={"status": "completed", "iterations": 3})`` records a successful extraction completion check.
    """

    evaluator_id: str
    dimension: str
    status: EvaluationStatus
    message: str = ""
    score: float | None = None
    confidence: float | None = None
    required: bool = False
    metrics: Mapping[str, Any] = field(default_factory=dict)
    evidence: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        """
        Validate finding identity/confidence and recursively freeze metrics and evidence.

        Args:
            None; the frozen dataclass fields are checked in place.

        Returns:
            None. Frozen values replace metrics and evidence using ``object.__setattr__`` during initialization.

        Raises:
            ValueError: Evaluator ID or dimension is blank, or confidence is outside [0, 1].

        Example:
            ``EvaluationFinding("core.chapter_invariants", "workspace", EvaluationStatus.PASS, confidence=1.0, metrics={"text_matches": True})`` stores a read-only metrics mapping after validation.
        """
        if not self.evaluator_id.strip():
            raise ValueError("finding evaluator_id must not be empty")
        if not self.dimension.strip():
            raise ValueError("finding dimension must not be empty")
        if self.confidence is not None and not 0 <= self.confidence <= 1:
            raise ValueError("finding confidence must be between 0 and 1")
        object.__setattr__(self, "metrics", freeze_value(self.metrics))
        object.__setattr__(self, "evidence", tuple(freeze_value(item) for item in self.evidence))

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the finding, thawing metrics and evidence for JSON output.

        Args:
            None; all output fields come from this finding.

        Returns:
            Mapping with evaluator ID, dimension, status string, message, score,
            confidence, required flag, and mutable JSON-friendly metrics/evidence.

        Example:
            A tcjbf chapter-12 completion finding serializes PASS as ``"pass"`` and
            retains metrics ``{"status": "completed", "iterations": 3}`` in
            ``finding.to_dict()``.
        """
        return {
            "evaluator_id": self.evaluator_id,
            "dimension": self.dimension,
            "status": self.status.value,
            "message": self.message,
            "score": self.score,
            "confidence": self.confidence,
            "required": self.required,
            "metrics": thaw_value(self.metrics),
            "evidence": thaw_value(self.evidence),
        }


@dataclass(frozen=True)
class EvaluationReport:
    """
    Aggregate ordered findings and their gate decision for one phase/run.

    Attributes:
        phase: Evaluation lifecycle phase.
        run_id: Evaluated run identity.
        decision: Caller-computed pass, warn, or fail decision; this value is not recalculated or validated by the dataclass.
        findings: Ordered tuple of EvaluationFinding records.

    Args:
        phase: Evaluation phase associated with the findings.
        run_id: Run ID copied from the input bundle.
        decision: Aggregate decision produced by EvaluationRunner.
        findings: Ordered evaluator findings, default empty.

    Returns:
        Immutable report whose summary/blocking properties derive from its findings.

    Example:
        ``EvaluationReport(EvaluationPhase.PRE_COMMIT, "run-tcjbf-ch12", "pass", ())`` represents a gate with no matching evaluators.
    """

    phase: EvaluationPhase
    run_id: str
    decision: str
    findings: tuple[EvaluationFinding, ...] = ()

    @property
    def summary(self) -> dict[str, int]:
        """
        Count findings by every EvaluationStatus, including statuses with zero findings.

        Args:
            None; counts are computed from the report's findings tuple.

        Returns:
            Dictionary from status strings to integer counts for pass, warn, fail, and unknown.

        Example:
            A report with two PASS findings and no other outcomes returns ``{"pass": 2, "warn": 0, "fail": 0, "unknown": 0}`` from ``report.summary``.
        """
        counts = {status.value: 0 for status in EvaluationStatus}
        for finding in self.findings:
            counts[finding.status.value] += 1
        return counts

    @property
    def blocking_findings(self) -> tuple[EvaluationFinding, ...]:
        """
        Select required findings whose status is FAIL or UNKNOWN.

        Args:
            None; the report's findings and each finding's required flag determine selection.

        Returns:
            Tuple preserving report order. Required WARN findings are not blocking, and optional FAIL/UNKNOWN findings are excluded.

        Example:
            A required chapter-invariant UNKNOWN finding appears in ``report.blocking_findings``; an optional WARN does not.
        """
        return tuple(
            finding
            for finding in self.findings
            if finding.required and finding.status in {
                EvaluationStatus.FAIL,
                EvaluationStatus.UNKNOWN,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the aggregate, summary counts, and nested findings.

        Args:
            None; values are read from this report and its findings.

        Returns:
            Mapping with phase string, run ID, decision, status count mapping, and
            a list of thawed finding dictionaries.

        Example:
            A no-finding pass report for ``run-tcjbf-ch12`` serializes with phase
            ``"pre_commit"``, all-zero summary counts, and an empty findings list."""
        return {
            "phase": self.phase.value,
            "run_id": self.run_id,
            "decision": self.decision,
            "summary": self.summary,
            "findings": [finding.to_dict() for finding in self.findings],
        }
