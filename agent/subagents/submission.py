from __future__ import annotations

from agent.tool_effects import ToolEffectKind

from dataclasses import replace
import json
from typing import Any, Mapping

from agent.hooks import Directive
from agent.tools import ToolBinding, ToolDefinition, ToolPolicy, ToolResult

from .errors import SubAgentError
from .output_policy import HARD_CHECK_REJECTION_LIMIT, OutputRetryPolicy, SubmissionGate
from .models import RESULT_KIND_BY_MODE, StructuredSubAgentResult, SubAgentMode
from .review import ReviewCallArguments, SubmissionReview


SUBMISSION_CAPABILITY = "subagent.result.submit"
SUBMISSION_TOOL = "subagent.submit_result"

_PAYLOAD_SCHEMAS = {
    SubAgentMode.READ: {
        "type": "object",
        "properties": {
            "findings": {"type": "array", "items": {"type": "object"}},
            "gaps": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["findings"],
    },
    SubAgentMode.PLAN: {
        "type": "object",
        "properties": {
            "steps": {"type": "array", "items": {"type": "object"}},
            "risks": {"type": "array", "items": {"type": "object"}},
            "required_capabilities": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["steps"],
    },
    SubAgentMode.EXECUTE: {
        "type": "object",
        "properties": {
            "changes": {"type": "array", "items": {"type": "object"}},
            "checks": {"type": "array", "items": {"type": "object"}},
            "remaining_risks": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["changes", "checks"],
    },
}


class SubmissionCollector:
    """Mode-specific structured terminal channel owned by the host.

    Args:
        mode: Delegation mode selecting the required result payload, such as
            ``SubAgentMode.READ`` for findings and gaps.

    Example:
        ``SubmissionCollector(SubAgentMode.EXECUTE)`` accepts a terminal payload
        containing both ``changes`` and ``checks``.
    """

    def permits(self, state: Mapping[str, Any]) -> bool:
        """Allow only pending submission correction after the ordinary work budget.

        Failure count and pending state are checkpointed with the Agent. Ordinary
        tool calls clear pending state, so earlier failures cannot buy extra work.

        Args:
            state: Current or restored host-owned Agent domain state.

        Returns:
            True only for a pending declared format correction or a chapter
            hard-check correction. The runner enforces the total extra ceiling.
        """
        return bool(state.get("hard_check_retry_pending")) or (
            bool(state.get("submission_retry_pending"))
            and int(state.get("submission_failures", 0)) <= self.retry_policy.malformed_retries)

    def __init__(self, mode: SubAgentMode, retry_policy: OutputRetryPolicy | None = None,
                 gate: SubmissionGate | None = None, review: SubmissionReview | None = None):
        """Initialize an empty structured result collector for one SubAgent mode.

        Args:
            mode: Mode whose result schema this collector validates, for example
                ``SubAgentMode.READ`` for ``findings`` and optional ``gaps``.
            retry_policy: Immutable format budget; omitted means no format retry.
            gate: Injected workflow check. Only gated drafts have three hard-check corrections.
            review: Optional application-owned candidate inspection/suspension port.

        Returns:
            ``None``; ``self.result`` starts as ``None`` until the first accepted
            ``submit`` call.

            ``None``. No result is accepted until ``submit`` succeeds.

        Raises:
            ValueError: Mode is not a supported SubAgent mode.

        Transactions:
            In-memory state only. Runner owns journal snapshots; review owns
            candidate/check persistence and the publisher owns suspension.

        Example:
            ``collector = SubmissionCollector(SubAgentMode.READ)``
        """
        self.mode = SubAgentMode(mode)
        self.retry_policy = retry_policy or OutputRetryPolicy()
        self.gate = gate
        self.review = review
        self.max_extra_iterations = self.retry_policy.malformed_retries + (HARD_CHECK_REJECTION_LIMIT if gate else 0)
        self.hard_check_rejections = 0
        self.hard_check_evidence: dict = {}
        self.result: StructuredSubAgentResult | None = None

    def journal_state(self) -> dict:
        """Snapshot the accepted structured result; no submission is JSON null."""
        result: dict[str, Any] = {"submission_result": self.result.to_dict() if self.result is not None else None}
        if self.gate is not None:
            result.update(hard_check_rejections=self.hard_check_rejections,
                          hard_check_evidence=self.hard_check_evidence)
        return result

    def restore_journal_state(self, state: Mapping[str, Any]) -> None:
        """Restore an already accepted result; validate its mode without resubmitting."""
        self.hard_check_rejections = int(state.get("hard_check_rejections", 0))
        self.hard_check_evidence = dict(state.get("hard_check_evidence", {}))
        value = state.get("submission_result")
        payload = dict(value) if value is not None else None
        if payload is not None:
            payload.pop("acceptance_status", None)  # Derived export field, not mutable collector state.
        result = StructuredSubAgentResult(**payload) if payload is not None else None
        if result is not None and result.kind != RESULT_KIND_BY_MODE[self.mode]:
            raise ValueError("submission result belongs to another mode")
        self.result = result

    async def repair_submission(self, ctx, next_call):
        """Return safe, mode-specific repair guidance before Tool results are recorded.

        Malformed submissions consume the declared per-Run format budget in
        domain state. Workflow hard failures use their own collector counter.
        Neither input values nor unknown model-supplied keys are echoed.
        Successful submission and the one-success invariant are unchanged.

        Args:
            ctx: Tool hook context, including the Agent's checkpointed state.
            next_call: Remaining runtime chain; never called for an ordinary
                tool attempted in a correction-only round.

        Returns:
            Original successful/non-submission result, a value-free submission
            diagnostic, or a refusal with no tool effect in a correction round.
        """
        binding = ctx.tool_view.binding(ctx.tool_call.name)
        submission = binding is not None and binding.capability_id == SUBMISSION_CAPABILITY
        if not submission:
            ctx.agent.state["submission_retry_pending"] = False
            ctx.agent.state["hard_check_retry_pending"] = False
            if ctx.iteration > ctx.agent.max_iterations:
                return ToolResult(status="failed", error_code="submission_correction_only",
                                  message="The work budget is exhausted; extra rounds may only correct subagent.submit_result. No tool was executed.",
                                  error_kind="change_strategy")
        result = await next_call()
        if not submission or result.status in {"success", "paused"}:
            ctx.agent.state["submission_retry_pending"] = False
            ctx.agent.state["hard_check_retry_pending"] = False
            return result
        if result.error_code in {"chapter_hard_check_rejected", "chapter_uncommittable"}:
            ctx.agent.state["hard_check_retry_pending"] = True
            ctx.agent.state["submission_retry_pending"] = False
            return result
        ctx.agent.state["hard_check_retry_pending"] = False
        ctx.agent.state["submission_retry_pending"] = True
        failures = int(ctx.agent.state.get("submission_failures", 0)) + 1
        ctx.agent.state["submission_failures"] = failures
        required = _PAYLOAD_SCHEMAS[self.mode]["required"]
        reason = self._submission_reason(ctx.tool_call.arguments)
        message = (f"Submission rejected: {reason}. Expected one JSON object with nonblank string summary and object payload; "
                   f"payload requires array fields {', '.join(required)}. Optional artifact_ids and remaining_risks are string arrays; "
                   "claimed_checks is an object array; self_assessment is an object. "
                   "Escape quotes, backslashes and newlines inside strings; return arguments as a JSON object, not a nested JSON string. "
                   f"Remaining submission retries: {max(0, self.retry_policy.malformed_retries + 1 - failures)}. Reuse your draft and correct only the call structure.")
        return replace(result, data=None, message=message, error_kind="fix_arguments")

    async def require_submission(self, ctx):
        """Correct a prose-only final answer under the declared format budget.

        The response and next request are journal boundaries; state changes are
        persisted before another model call. Tool-bearing replies are untouched.
        """
        if ctx.message.tool_calls:
            return None
        failures = int(ctx.agent.state.get("submission_failures", 0)) + 1
        ctx.agent.state["submission_failures"] = failures
        ctx.agent.state["submission_retry_pending"] = True
        if failures > self.retry_policy.malformed_retries:
            return Directive.fail(SubAgentError("structured_result_rejected",
                "Structured result format budget exhausted; no complete submission exists. Inspect the declared subagent.submit_result schema."))
        return Directive.reinvoke("A prose-only answer is not a structured result. Reuse the draft and call subagent.submit_result with summary and the mode-specific payload; do not repeat source reads.")

    def _submission_reason(self, arguments) -> str:
        try:
            value = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError as error:
            return f"invalid JSON at line {error.lineno}, column {error.colno}"
        if not isinstance(value, Mapping):
            return "arguments must be an object"
        if not isinstance(value.get("summary"), str) or not value["summary"].strip():
            return "summary must be a nonblank string"
        payload = value.get("payload")
        if not isinstance(payload, Mapping):
            return "payload must be an object"
        for key in _PAYLOAD_SCHEMAS[self.mode]["required"]:
            if not isinstance(payload.get(key), list):
                return f"payload.{key} must be an array"
        return "the call does not match the declared submission schema"

    def submit(
        self,
        summary: str,
        payload: dict,
        artifact_ids: list[str] | None = None,
        claimed_checks: list[dict] | None = None,
        self_assessment: dict | None = None,
        remaining_risks: list[str] | None = None,
    ) -> dict:
        """Validate and retain exactly one structured terminal result for this SubAgent mode.

        Args:
            summary: Human-readable summary of the delegated result.
            payload: Mode-specific object: READ requires ``findings`` (and may include ``gaps``); PLAN requires ``steps``; EXECUTE requires ``changes`` and ``checks``.
            artifact_ids: Optional artifact identifiers attached to the result.
            claimed_checks: Optional structured claims about checks performed; the host still decides acceptance.
            self_assessment: Optional structured assessment by the child.
            remaining_risks: Optional risk strings retained for the parent review.

        Returns:
            Receipt mapping ``{"accepted": True, "kind": <mode result kind>}``; the stored ``StructuredSubAgentResult`` is available through ``self.result``. It does not accept the parent Task.

        Raises:
            SubAgentError: A result was already submitted; the previous result remains unchanged.
            ValueError: The summary is blank; no result is accepted.

        Example:
            In READ mode, ``collector.submit("Two clues support the alias", {"findings": [{"claim": "林弦 is the same person as 林越", "source": "ch.00050"}], "gaps": []})`` returns ``{"accepted": True, "kind": "findings"}``; the host must separately review and accept the parent Task.
        """
        if self.result is not None:
            raise SubAgentError("result_already_submitted", "SubAgent result was already submitted")
        self._check_submission(payload)
        self.result = StructuredSubAgentResult(
            kind=RESULT_KIND_BY_MODE[self.mode],
            summary=summary,
            payload=payload,
            artifact_ids=tuple(artifact_ids or ()),
            claimed_checks=tuple(claimed_checks or ()),
            self_assessment=self_assessment or {},
            remaining_risks=tuple(remaining_risks or ()),
            host_checks=self.hard_check_evidence,
        )
        return {"accepted": True, "kind": self.result.kind}

    def _check_submission(self, payload: Mapping[str, Any]) -> None:
        """Assess before acceptance; the runner commits state with the Tool result.

        Raises:
            SubAgentError: The draft must be corrected. No candidate is retained.
                Uncommittable drafts remain rejected after the three-round cap.
        """
        if self.gate is None:
            return
        assessment = self.gate.assess(payload)
        evidence = dict(assessment.evidence)
        evidence["rejections"] = self.hard_check_rejections
        evidence["review_override"] = False
        self.hard_check_evidence = evidence
        if not assessment.committable:
            raise SubAgentError("chapter_uncommittable",
                "Provide nonblank payload.text, title, summary and next_plan as strings and the target integer chapter; empty or malformed drafts cannot be reviewed.")
        if not evidence["passed"] and self.hard_check_rejections < HARD_CHECK_REJECTION_LIMIT:
            self.hard_check_rejections += 1
            self.hard_check_evidence["rejections"] = self.hard_check_rejections
            raise SubAgentError("chapter_hard_check_rejected",
                "Correct this draft in the same Run and resubmit: " + "; ".join(evidence["findings"])
                + f" Hard-check rejections: {self.hard_check_rejections}/{HARD_CHECK_REJECTION_LIMIT}. After this limit, the next complete submission goes to user review with remaining failures marked.")
        self.hard_check_evidence["review_override"] = not evidence["passed"]

    async def review_submit(self, *, _run_id: str, _call_id: str, **arguments):
        """Validate, persist and inspect a candidate before suspending this call.

        Args:
            _run_id: Trusted Run identity injected by ToolRuntime.
            _call_id: Trusted original submission call identity.
            **arguments: Schema-validated structured submission fields.

        Returns:
            Host ToolQuestion; no decision request is published by this method.

        Raises:
            SubAgentError: Submission fails deterministic checks.
            Exception: The application review port fails before suspension.

        Transactions:
            The review port owns candidate/check transactions. Existing ask
            publication later commits request, wait and journal together.
        """
        self.submit(**arguments)
        assert self.result is not None and self.review is not None
        return await self.review.submit(self.result.to_dict(), _run_id, _call_id)

    def binding(self) -> ToolBinding:
        """Build the host-owned ``subagent.submit_result`` ToolBinding for this collector's mode.

        Returns:
            ToolBinding with the capability ID ``subagent.result.submit``, a schema requiring summary/payload, and this collector's submit handler. The payload schema is selected from READ findings/gaps, PLAN steps/risks/capabilities, or EXECUTE changes/checks/risks.

        Example:
            For an EXECUTE child, ``collector.binding()`` exposes a payload requiring both ``changes`` and ``checks``; a successful handler result returns accepted=True plus the mode-specific result kind."""
        kind = RESULT_KIND_BY_MODE[self.mode]
        return ToolBinding(
            capability_id=SUBMISSION_CAPABILITY,
            definition=ToolDefinition(
                name=SUBMISSION_TOOL,
                description=f"Submit the final structured {kind}; this ends the isolated run but does not accept the parent Task.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"},
                        "payload": _PAYLOAD_SCHEMAS[self.mode],
                        "artifact_ids": {"type": "array", "items": {"type": "string"}},
                        "claimed_checks": {"type": "array", "items": {"type": "object"}},
                        "self_assessment": {"type": "object"},
                        "remaining_risks": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["summary", "payload"],
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "properties": {"accepted": {"type": "boolean"}, "kind": {"type": "string"}},
                    "required": ["accepted", "kind"],
                },
            ),
            handler=self.review_submit if self.review is not None else self.submit,
            handler_arguments=ReviewCallArguments(self.review) if self.review is not None else None,
            policy=ToolPolicy(
                possible_effects=frozenset({"metadata"}),
                default_risk="low",
                reversibility="not_applicable",
                idempotency="conditional",
            ),
            provider="subagent-host",
            effect_kind=ToolEffectKind.NONE,
        )

    async def finish_after_submission(self, ctx):
        """Stop the isolated run after the structured result tool was submitted.

        Args:
            ctx: Tool lifecycle context containing the invoked tool name and result
                status; the method uses its ToolView binding to recognize this
                collector's submission capability.

        Returns:
            ``Directive.fail`` after three failed submissions, otherwise allow
            correction; ``Directive.finish``
            with ``structured_result_submitted`` after success; ``None`` for calls
            bound to other capabilities.

        Example:
            After a successful READ submission, the matching lifecycle hook returns
            ``Directive.finish("structured_result_submitted")`` to stop the isolated
            child run.
        """
        binding = ctx.tool_view.binding(ctx.tool_call.name)
        if binding is not None and binding.capability_id == SUBMISSION_CAPABILITY:
            if self.review is not None and ctx.tool_result.status == 'success':
                if isinstance(ctx.tool_result.data, Mapping) and ctx.tool_result.data.get('decision') == 'revise':
                    self.result = None
                return None  # The runner owns the explicit review terminal branch.
            if ctx.tool_result.status != "success" or self.result is None:
                if ctx.tool_result.error_code in {"chapter_hard_check_rejected", "chapter_uncommittable"}:
                    return None
                if int(ctx.agent.state.get("submission_failures", 0)) <= self.retry_policy.malformed_retries:
                    return None
                return Directive.fail(
                    SubAgentError("structured_result_rejected", "structured result format retry budget exhausted; inspect the submission Tool error and declared JSON structure")
                )
            return Directive.finish("structured_result_submitted")
        return None
