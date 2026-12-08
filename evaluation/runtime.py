"""Deterministic evaluator registration, isolation, timeout, and aggregation."""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import replace
from typing import Protocol

from evaluation.contracts import (
    EvaluationBundle,
    EvaluationFinding,
    EvaluationPhase,
    EvaluationReport,
    EvaluationStatus,
    EvaluatorSpec,
)


class Evaluator(Protocol):
    """
    Protocol implemented by an evaluation provider registered for one lifecycle phase.

    Attributes:
        spec: EvaluatorSpec declaring unique ID, phase, required/blocking policy, and timeout.

    Args:
        None; implementations are concrete evaluator classes, not instances of this Protocol.

    Returns:
        An object exposing ``spec`` and ``evaluate(bundle)`` that can be registered with EvaluationRegistry.

    Example:
        ``EvaluationRegistry([AgentCompletionEvaluator()])`` registers a concrete implementation whose spec targets AFTER_AGENT.
    """

    spec: EvaluatorSpec

    def evaluate(self, bundle: EvaluationBundle):
        """
        Evaluate one immutable bundle and return one finding or a sequence of findings.

        Args:
            bundle: Frozen phase/run projection containing only the artifacts needed by this evaluator.

        Returns:
            EvaluationFinding or list/tuple of findings. EvaluationRunner stamps each finding with this evaluator's ID and required flag before reporting it.

        Example:
            Given an AFTER_AGENT bundle whose ``agent_result`` artifact is ``{"status": "completed", "iterations": 3}``, ``AgentCompletionEvaluator().evaluate(bundle)`` returns a PASS finding in the ``agent_completion`` dimension with that artifact as metrics.
        """
        ...


class EvaluationRegistry:
    """
    Store evaluators by unique ID and select matching phases in deterministic ID order.

    Args:
        evaluators: Iterable of evaluator implementations to register during construction; defaults to empty.

    Returns:
        Registry that rejects missing/invalid specs and duplicate evaluator IDs.

    Example:
        ``registry = EvaluationRegistry([AgentCompletionEvaluator()])`` makes the required AFTER_AGENT check available to EvaluationRunner.
    """

    def __init__(self, evaluators=()):
        """
        Create an empty registry or register the supplied evaluator implementations.

        Args:
            evaluators: Iterable of objects exposing an EvaluatorSpec as ``spec`` and an ``evaluate(bundle)`` method.

        Returns:
            None; registered providers are indexed by ``spec.evaluator_id``.

        Raises:
            TypeError: A provider has no EvaluatorSpec-valued ``spec``.
            ValueError: An evaluator ID is already registered.

        Example:
            ``registry = EvaluationRegistry([AgentCompletionEvaluator()])`` creates a registry with one required AFTER_AGENT evaluator.
        """
        self._evaluators: dict[str, Evaluator] = {}
        for evaluator in evaluators:
            self.register(evaluator)

    def register(self, evaluator: Evaluator) -> None:
        """
        Validate and register one evaluator under its unique spec ID.

        Args:
            evaluator: Provider exposing an EvaluatorSpec and callable ``evaluate(bundle)`` implementation.

        Returns:
            None; the provider is indexed for lookup by ID and phase.

        Raises:
            TypeError: ``spec`` is absent or is not EvaluatorSpec.
            ValueError: Another provider already uses this evaluator ID.

        Example:
            ``registry.register(AgentCompletionEvaluator())`` makes the required completion check available to AFTER_AGENT runs.
        """
        spec = getattr(evaluator, "spec", None)
        if not isinstance(spec, EvaluatorSpec):
            raise TypeError("evaluator must expose an EvaluatorSpec as .spec")
        if spec.evaluator_id in self._evaluators:
            raise ValueError(f"duplicate evaluator_id: {spec.evaluator_id}")
        self._evaluators[spec.evaluator_id] = evaluator

    def for_phase(self, phase: EvaluationPhase) -> tuple[Evaluator, ...]:
        """
        Return registered evaluators for one phase in evaluator-ID order.

        Args:
            phase: Evaluation lifecycle phase selected from the bundle by EvaluationRunner.

        Returns:
            Tuple of matching evaluator providers; an empty tuple means the phase has no checks.

        Example:
            With only AgentCompletionEvaluator registered, ``registry.for_phase(EvaluationPhase.AFTER_AGENT)`` returns a one-item tuple and PRE_COMMIT returns an empty tuple.
        """
        return tuple(
            evaluator
            for evaluator_id, evaluator in sorted(self._evaluators.items())
            if evaluator.spec.phase == phase
        )

    def __len__(self) -> int:
        """
        Return the number of uniquely registered evaluator providers.

        Args:
            None.

        Returns:
            Non-negative integer count, independent of lifecycle phase.

        Example:
            ``len(EvaluationRegistry([AgentCompletionEvaluator()]))`` is 1.
        """
        return len(self._evaluators)


class EvaluationRunner:
    """
    Run phase-matched evaluators with timeout isolation and deterministic aggregation.

    Args:
        registry: Optional EvaluationRegistry. If omitted or falsey, an empty registry is used.

    Returns:
        Runner whose report decision is fail for required FAIL/UNKNOWN, warn for any remaining non-pass finding, and pass when all findings pass or none match the phase.

    Example:
        ``runner = EvaluationRunner(EvaluationRegistry([AgentCompletionEvaluator()]))`` configures the post-agent completion gate.
    """

    def __init__(self, registry: EvaluationRegistry | None = None):
        """
        Use a supplied registry or create an empty one.

        Args:
            registry: Optional EvaluationRegistry; ``None`` or an empty registry selects no evaluators for any phase.

        Returns:
            None. The selected registry is exposed as ``runner.registry``.

        Example:
            ``runner = EvaluationRunner(EvaluationRegistry([AgentCompletionEvaluator()]))`` configures the required AFTER_AGENT completion check.
        """
        self.registry = registry or EvaluationRegistry()

    async def run(self, bundle: EvaluationBundle) -> EvaluationReport:
        """
        Run evaluators registered for the bundle's phase and aggregate normalized findings.

        Args:
            bundle: Frozen evaluation input carrying phase/run IDs, optional novel/chapter/world scope, artifacts, and metadata.

        Returns:
            EvaluationReport with the bundle phase/run ID, findings in registry ID order, and decision computed by required-failure/warning/pass precedence. With no registered evaluator for the phase, it returns pass with an empty finding tuple.

        Example:
            A PRE_COMMIT ``EvaluationBundle`` for ``tcjbf`` chapter 12 with an empty PRE_COMMIT registry returns ``decision="pass"`` and ``findings=()``.
        """
        findings: list[EvaluationFinding] = []
        for evaluator in self.registry.for_phase(bundle.phase):
            findings.extend(await self._run_one(evaluator, bundle))
        return EvaluationReport(
            phase=bundle.phase,
            run_id=bundle.run_id,
            decision=_decision(findings),
            findings=tuple(findings),
        )

    async def _run_one(self, evaluator: Evaluator, bundle: EvaluationBundle):
        """
        Run one evaluator, enforce its timeout when it returns an awaitable, and normalize/stamp its findings.

        Args:
            evaluator: Registered provider selected for the bundle phase.
            bundle: Immutable input passed unchanged to that provider.

        Returns:
            List of findings with evaluator ID and required policy copied from the provider spec. Timeout or provider exceptions become one UNKNOWN ``evaluator_execution`` finding; cancellation propagates.

        Example:
            If the chapter invariant evaluator raises during the tcjbf chapter-12 PRE_COMMIT gate, ``_run_one`` returns an UNKNOWN finding tagged with that evaluator ID rather than aborting the remaining evaluation report.
        """
        spec = evaluator.spec
        try:
            value = evaluator.evaluate(bundle)
            if inspect.isawaitable(value):
                value = await asyncio.wait_for(value, timeout=spec.timeout_seconds)
            normalized = _normalize(value)
            return [
                replace(
                    finding,
                    evaluator_id=spec.evaluator_id,
                    required=spec.required,
                )
                for finding in normalized
            ]
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return [EvaluationFinding(
                evaluator_id=spec.evaluator_id,
                dimension="evaluator_execution",
                status=EvaluationStatus.UNKNOWN,
                message=f"{type(exc).__name__}: {str(exc)[:1000]}",
                required=spec.required,
            )]


def _normalize(value) -> tuple[EvaluationFinding, ...]:
    """
    Normalize one finding or a finding sequence to an immutable tuple.

    Args:
        value: EvaluationFinding, list, or tuple whose members are all EvaluationFinding objects.

    Returns:
        Tuple containing the single finding or each sequence member; an empty list/tuple becomes an empty tuple.

    Raises:
        TypeError: The value is not a finding or contains a non-finding member.

    Example:
        ``finding = EvaluationFinding("core.agent_completion", "agent_completion", EvaluationStatus.PASS, message="agent completed", metrics={"status": "completed", "iterations": 3})`` followed by ``_normalize(finding)`` returns ``(finding,)``.
    """
    if isinstance(value, EvaluationFinding):
        return (value,)
    if isinstance(value, (list, tuple)) and all(
        isinstance(item, EvaluationFinding) for item in value
    ):
        return tuple(value)
    raise TypeError("evaluator must return EvaluationFinding or a sequence of findings")


def _decision(findings: list[EvaluationFinding]) -> str:
    """
    Apply required-failure, warning, and pass precedence to ordered findings.

    Args:
        findings: Ordered EvaluationFinding list produced by the matching evaluators.

    Returns:
        ``"fail"`` if any required finding is FAIL or UNKNOWN; otherwise ``"warn"`` if any finding is WARN, FAIL, or UNKNOWN; otherwise ``"pass"`` including an empty list.

    Example:
        A required AgentCompletionEvaluator UNKNOWN finding makes ``_decision([finding])`` return ``"fail"``; a non-required WARN finding with no required failure returns ``"warn"``.
    """
    if any(
        item.required and item.status in {EvaluationStatus.FAIL, EvaluationStatus.UNKNOWN}
        for item in findings
    ):
        return "fail"
    if any(item.status in {EvaluationStatus.WARN, EvaluationStatus.FAIL, EvaluationStatus.UNKNOWN}
           for item in findings):
        return "warn"
    return "pass"
