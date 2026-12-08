"""Small deterministic evaluators used by the first R6 vertical slice."""

from __future__ import annotations

from evaluation.contracts import (
    EvaluationBundle,
    EvaluationFinding,
    EvaluationPhase,
    EvaluationStatus,
    EvaluatorSpec,
)


class ModelOutputEvaluator:
    """
    Pass when the projected model response has content or at least one tool call.

    The evaluator runs at AFTER_MODEL. A nonzero tool-call count is usable output even when response text is empty.

    Args:
        None; the evaluator uses a fixed core.model_output spec.

    Returns:
        Non-required AFTER_MODEL evaluator instance.

    Example:
        In a chapter-12 extraction run, a model turn with content or a requested search tool call passes; an empty response fails with ``"empty model output"``.
    """

    spec = EvaluatorSpec("core.model_output", EvaluationPhase.AFTER_MODEL)

    def evaluate(self, bundle: EvaluationBundle):
        """
        Check the projected model output for content or tool calls.

        Args:
            bundle: AFTER_MODEL EvaluationBundle whose ``artifacts["model_output"]`` mapping contains ``has_content`` and ``tool_calls`` values.

        Returns:
            EvaluationFinding in dimension ``model_output``. It is PASS with message ``"model produced content or ToolCalls"`` when either signal is truthy, otherwise FAIL with message ``"empty model output"``; the original artifact mapping is included as metrics.

        Example:
            ``bundle = EvaluationBundle(EvaluationPhase.AFTER_MODEL, "run-tcjbf-ch12", novel_id="tcjbf", chapter_id="ch.12", artifacts={"model_output": {"has_content": False, "tool_calls": 1}})`` produces PASS because the model requested a tool despite returning no text.
        """
        output = bundle.artifacts.get("model_output", {})
        valid = bool(output.get("has_content") or output.get("tool_calls", 0))
        return EvaluationFinding(
            evaluator_id=self.spec.evaluator_id,
            dimension="model_output",
            status=EvaluationStatus.PASS if valid else EvaluationStatus.FAIL,
            message="model produced content or ToolCalls" if valid else "empty model output",
            metrics=output,
        )


class ToolOutcomeEvaluator:
    """
    Map a projected tool result to a deterministic success/warning finding.

    Args:
        None; the evaluator uses a fixed core.tool_outcome spec.

    Returns:
        Non-required AFTER_TOOL evaluator instance; unsuccessful tool status produces WARN rather than a blocking FAIL.

    Example:
        A chapter-12 ``search_chapter`` result with status success passes; denied or failed status returns WARN and retains the tool mapping as metrics.
    """

    spec = EvaluatorSpec("core.tool_outcome", EvaluationPhase.AFTER_TOOL)

    def evaluate(self, bundle: EvaluationBundle):
        """
        Map the projected tool status ``success`` to PASS and every other status to WARN.

        Args:
            bundle: AFTER_TOOL EvaluationBundle with a ``tool`` artifact containing the tool name and status.

        Returns:
            EvaluationFinding in ``tool_outcome``. PASS uses message ``"tool completed"``; any non-success/missing status uses WARN and ``"tool did not complete successfully"``. The original tool artifact is retained as metrics.

        Example:
            ``bundle = EvaluationBundle(EvaluationPhase.AFTER_TOOL, "run-tcjbf-ch12", artifacts={"tool": {"name": "search_chapter", "status": "denied"}})`` returns a WARN finding with the denied result in metrics.
        """
        tool = bundle.artifacts.get("tool", {})
        ok = tool.get("status") == "success"
        return EvaluationFinding(
            evaluator_id=self.spec.evaluator_id,
            dimension="tool_outcome",
            status=EvaluationStatus.PASS if ok else EvaluationStatus.WARN,
            message="tool completed" if ok else "tool did not complete successfully",
            metrics=tool,
        )


class AgentCompletionEvaluator:
    """
    Require the projected MemoryAgent result status to be completed.

    Args:
        None; the evaluator uses a fixed required core.agent_completion spec.

    Returns:
        Required AFTER_AGENT evaluator instance; a FAIL blocks the evaluation decision when the agent did not complete.

    Example:
        A chapter extraction result artifact with status completed and three iterations passes; a suspended result fails and remains blocking.
    """

    spec = EvaluatorSpec(
        "core.agent_completion",
        EvaluationPhase.AFTER_AGENT,
        required=True,
    )

    def evaluate(self, bundle: EvaluationBundle):
        """
        Require ``artifacts["agent_result"]["status"]`` to equal ``"completed"``.

        Args:
            bundle: AFTER_AGENT EvaluationBundle containing the projected ``agent_result`` mapping.

        Returns:
            Required EvaluationFinding in ``agent_completion``. Completed status yields PASS and ``"agent completed"``; any other or missing status yields FAIL with the observed status in its message. The result mapping is included as metrics.

        Example:
            ``bundle = EvaluationBundle(EvaluationPhase.AFTER_AGENT, "run-tcjbf-ch12", artifacts={"agent_result": {"status": "completed", "iterations": 3}})`` returns PASS with those metrics.
        """
        result = bundle.artifacts.get("agent_result", {})
        completed = result.get("status") == "completed"
        return EvaluationFinding(
            evaluator_id=self.spec.evaluator_id,
            dimension="agent_completion",
            status=EvaluationStatus.PASS if completed else EvaluationStatus.FAIL,
            message="agent completed" if completed else f"agent status={result.get('status', '')}",
            metrics=result,
        )


class ChapterInvariantEvaluator:
    """
    Require chapter verification and novel/world scope invariants before commit.

    Args:
        None; the evaluator uses a fixed required core.chapter_invariants spec at PRE_COMMIT.

    Returns:
        Required PRE_COMMIT evaluator instance whose failures block the chapter gate.

    Example:
        For ``tcjbf`` chapter 12, successful verification, matching scope, and primary W0 in active worlds pass; omitting W0 fails with ``"primary world is not active"``.
    """

    spec = EvaluatorSpec(
        "core.chapter_invariants",
        EvaluationPhase.PRE_COMMIT,
        required=True,
    )

    def evaluate(self, bundle: EvaluationBundle):
        """
        Check verification, bundle identity, primary-world scope, and optional scope artifact consistency.

        Args:
            bundle: PRE_COMMIT EvaluationBundle. ``artifacts`` may contain ``verification`` and ``scope`` mappings; the bundle carries novel ID, primary world ID, and active world IDs.

        Returns:
            Required EvaluationFinding in ``chapter_invariants``. It passes only when verification ``ok`` is truthy, novel and primary-world IDs are present, primary world is active, and scope novel ID is absent or matches the bundle. Failures are joined in the message; verification and scope mappings are returned in metrics.

        Example:
            A ``tcjbf`` chapter-12 bundle with successful verification and matching scope, primary W0 and active worlds ``("W0",)`` returns PASS; changing scope novel ID to ``"other"`` adds ``scope novel_id mismatch`` and returns FAIL.
        """
        verification = bundle.artifacts.get("verification", {})
        scope = bundle.artifacts.get("scope", {})
        failures = []
        if not verification.get("ok"):
            failures.append("orchestrator verification failed")
        if not bundle.novel_id:
            failures.append("novel_id missing")
        if not bundle.primary_world_id:
            failures.append("primary_world_id missing")
        if bundle.primary_world_id not in bundle.active_world_ids:
            failures.append("primary world is not active")
        if scope.get("novel_id") not in (None, bundle.novel_id):
            failures.append("scope novel_id mismatch")
        status = EvaluationStatus.FAIL if failures else EvaluationStatus.PASS
        return EvaluationFinding(
            evaluator_id=self.spec.evaluator_id,
            dimension="chapter_invariants",
            status=status,
            message="; ".join(failures) if failures else "required chapter invariants passed",
            metrics={"verification": verification, "scope": scope},
        )


class UsageBudgetEvaluator:
    """
    Compare prompt-plus-completion usage to a configured total-token ceiling.

    Args:
        phase: Evaluation phase where the usage artifact exists, default AFTER_AGENT.
        max_total_tokens: Positive token ceiling.
        required: Whether an over-budget FAIL blocks the containing gate, default false.
        evaluator_id: Stable registry ID, default ``"ops.usage_budget"``.

    Returns:
        Evaluator instance with an EvaluatorSpec using the selected phase, blocking policy, and ID.

    Example:
        ``UsageBudgetEvaluator(phase=EvaluationPhase.AFTER_AGENT, max_total_tokens=10000, required=True)`` configures the required post-agent token check.
    """

    def __init__(
        self,
        *,
        phase: EvaluationPhase = EvaluationPhase.AFTER_AGENT,
        max_total_tokens: int,
        required: bool = False,
        evaluator_id: str = "ops.usage_budget",
    ):
        """
        Configure evaluation phase, blocking policy, registry ID, and token ceiling.

        Args:
            phase: Lifecycle phase whose bundle contains usage values.
            max_total_tokens: Positive prompt-plus-completion limit.
            required: Whether a FAIL finding is blocking.
            evaluator_id: Nonblank registry identity.

        Returns:
            None; stores the limit and creates ``self.spec`` for registry selection.

        Raises:
            ValueError: Token limit is nonpositive or evaluator ID is blank under EvaluatorSpec validation.

        Example:
            ``UsageBudgetEvaluator(phase=EvaluationPhase.AFTER_AGENT, max_total_tokens=10000, required=True, evaluator_id="ops.tcjbf_usage")`` creates a required 10,000-token budget check for post-agent evaluation.
        """
        if max_total_tokens <= 0:
            raise ValueError("max_total_tokens must be positive")
        self.max_total_tokens = max_total_tokens
        self.spec = EvaluatorSpec(
            evaluator_id,
            phase,
            required=required,
        )

    def evaluate(self, bundle: EvaluationBundle):
        """
        Sum prompt and completion tokens from the usage artifact and compare with the configured ceiling.

        Args:
            bundle: EvaluationBundle whose ``usage`` artifact may contain ``prompt``/``completion`` or provider-style fallback keys ``prompt_tokens``/``completion_tokens``.

        Returns:
            EvaluationFinding in ``token_budget``. Score is the total as float; metrics contain integer ``total_tokens`` and ``max_total_tokens``. Total above the limit is FAIL with an exceeded message; an equal or lower total is PASS. Required policy follows this evaluator's spec.

        Example:
            With limit 10,000, usage ``{"prompt": 8000, "completion": 1500}`` yields PASS, score 9500.0, and matching metrics; completion 2500 yields FAIL with ``token budget exceeded: 10500>10000``.
        """
        usage = bundle.artifacts.get("usage", {})
        total = int(usage.get("prompt", usage.get("prompt_tokens", 0)) or 0) + int(
            usage.get("completion", usage.get("completion_tokens", 0)) or 0
        )
        exceeded = total > self.max_total_tokens
        return EvaluationFinding(
            evaluator_id=self.spec.evaluator_id,
            dimension="token_budget",
            status=EvaluationStatus.FAIL if exceeded else EvaluationStatus.PASS,
            message=(
                f"token budget exceeded: {total}>{self.max_total_tokens}"
                if exceeded
                else "token budget respected"
            ),
            score=float(total),
            metrics={"total_tokens": total, "max_total_tokens": self.max_total_tokens},
        )
