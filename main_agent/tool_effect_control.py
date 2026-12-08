"""One coordinator-owned effect path for ordinary and approval-gated tools."""

from typing import Any, Mapping, Protocol
from agent.recovery import ToolEffectUncertain
from agent.run_state import content_digest
from agent.tool_effects import ToolEffectKind, VerificationState, JournalProgress
from agent.tools import PreparedToolCall, ToolResult
from agent.execution.errors import ExecutionPolicyError, tool_failure_disposition
from main_agent.continuation_models import ExecutionRecord, ExecutionState
from main_agent.tool_effect_results import restore_verified_result
from main_agent.tool_retry_gate import ToolRetryGate


class ToolEffectRecords(Protocol):
    """Application effect persistence, with transactions owned by each operation."""
    def find_call(self, run_id: str, tool_call_id: str) -> ExecutionRecord | None: ...
    def begin_inline(self, *, execution_id: str, session_id: str, run_id: str,
                     tool_call_id: str, journal_seq: int, contract: Mapping[str, Any]) -> ExecutionRecord: ...
    def attach_contract(self, execution: ExecutionRecord, contract: Mapping[str, Any]) -> ExecutionRecord: ...
    def mark_started(self, execution_id: str) -> ExecutionRecord: ...
    def mark_uncertain(self, execution: ExecutionRecord) -> ExecutionRecord: ...
    def mark_finished(self, execution_id: str, *, succeeded: bool,
                      outcome: Mapping[str, Any] | None = None) -> ExecutionRecord: ...


def inline_execution_id(run_id: str, call_id: str) -> str:
    """Namespace ordinary identities separately from approval suspension IDs."""
    return "inline-effect:" + content_digest({"run_id": run_id, "tool_call_id": call_id})


class ToolEffectControl:
    """Implement the injected effect port using the existing effect state machine."""

    def __init__(self, effects: ToolEffectRecords, journal: JournalProgress, *, recovering: bool,
                 session_id: str, retry_gate: ToolRetryGate | None = None):
        self.effects, self.journal, self.recovering = effects, journal, recovering
        self.session_id = session_id
        self.retry_gate = retry_gate

    async def before(self, prepared):
        """Verify an unfinished marker, or persist intent before handler dispatch.

        Verification runs outside storage transactions. Unknown effects stay
        recorded and the Runner decides how to close the model's tool batch.
        """
        binding, ctx = prepared.binding, prepared.context
        execution = (None if binding.effect_kind is ToolEffectKind.NONE
                     else self.effects.find_call(ctx.run_id, ctx.tool_call_id))
        if execution is not None:
            if execution.state in {ExecutionState.SUCCEEDED, ExecutionState.FAILED}:
                if "tool_result" in execution.outcome:
                    return ToolResult.from_durable_dict(execution.outcome["tool_result"])
                raise ValueError("finished effect has no replayable tool result")
            if execution.state is ExecutionState.UNCERTAIN:
                raise ToolEffectUncertain(execution.execution_id)
            saved = execution.outcome.get("effect_contract")
            if execution.state is ExecutionState.EXECUTION_STARTED and (saved is not None or self.recovering):
                verified = self._verify_started(prepared, execution, saved)
                if verified is not None:
                    return verified
                return self._check_prior_writes(prepared)
        prior = self._check_prior_writes(prepared)
        if prior is not None or binding.effect_kind is ToolEffectKind.NONE:
            return prior
        try:
            contract = self._contract(prepared)
        except ExecutionPolicyError as error:
            if execution is not None:
                raise
            # Intent preparation is read-only. A known policy refusal before
            # inserting the marker is a normal correctable tool rejection.
            disposition = tool_failure_disposition(error.code, error.kind)
            return ToolResult(status=disposition.status, error_code=error.code, message=error.message,
                              error_kind=disposition.kind,
                              assessment=prepared.assessment)
        if execution is None:
            self.effects.begin_inline(execution_id=inline_execution_id(ctx.run_id, ctx.tool_call_id),
                session_id=self.session_id, run_id=ctx.run_id, tool_call_id=ctx.tool_call_id,
                journal_seq=self.journal.seq, contract=contract)
        else:
            execution = self.effects.attach_contract(execution, contract)
            if execution.state is ExecutionState.AUTHORIZED:
                self.effects.mark_started(execution.execution_id)
            elif execution.state is not ExecutionState.EXECUTION_STARTED:
                raise ValueError("effect was not authorized for execution")
        return None

    def _check_prior_writes(self, prepared: PreparedToolCall) -> ToolResult | None:
        if self.retry_gate is None:
            return None
        return self.retry_gate.check(prepared, session_id=self.session_id)

    async def recover_call(self, runtime, view, name, arguments, context):
        """Observe prior accepted authority before asking for a fresh approval.

        Never replay an old decision. The stored prepared receipt binds this
        Run/call/turn/view and current capability; only NOT_DONE may reach a
        fully revalidated handler. DONE and UNKNOWN do not run current mutation
        preconditions, which can legitimately change after a successful write.
        """
        execution = self.effects.find_call(context.run_id, context.tool_call_id)
        if execution is None:
            return None
        saved = execution.outcome.get("effect_contract")
        if saved is None:
            if self.recovering and execution.state is ExecutionState.EXECUTION_STARTED:
                self.effects.mark_uncertain(execution)
                raise ToolEffectUncertain(execution.execution_id)
            return None
        prepared = runtime.restore_effect_call(view, name, arguments, context, saved["prepared_tool"])
        if prepared.binding.effect_kind != saved["kind"]:
            raise ValueError("recovery call does not match its persisted effect authority")
        result = await self.before(prepared)
        if result is not None:
            return result
        return runtime.restore_prepared(view, saved["prepared_tool"])

    def _verify_started(self, prepared, execution, saved):
        binding = prepared.binding
        if saved is not None:
            if saved.get("version") != 1 or saved["call_digest"] != self._call_digest(prepared):
                raise ValueError("effect verification contract changed")
        if saved is not None and saved["kind"] == ToolEffectKind.QUERYABLE:
            if binding.effect_kind is not ToolEffectKind.QUERYABLE or binding.effect_verifier is None:
                raise ValueError("effect verification capability is unavailable")
            try:
                finding = binding.effect_verifier.verify(saved["verify"])
            except Exception as error:
                self.effects.mark_uncertain(execution)
                raise ToolEffectUncertain(execution.execution_id) from error
            if finding.state is VerificationState.DONE:
                result = restore_verified_result(finding.result, prepared.assessment)
                self.effects.mark_finished(execution.execution_id, succeeded=True,
                                           outcome={"tool_result": result.to_durable_dict(), "verified": True})
                return result
            if finding.state is VerificationState.NOT_DONE:
                # The original before/expected states remain the authoritative intent.
                self.effects.attach_contract(execution, saved)
                return None
            if finding.state is not VerificationState.UNKNOWN:
                raise ValueError("verifier did not return a three-way finding")
        self.effects.mark_uncertain(execution)
        raise ToolEffectUncertain(execution.execution_id)

    @staticmethod
    def _call_digest(prepared):
        return content_digest({"capability": prepared.binding.capability_id,
            "arguments": dict(prepared.arguments), "context": prepared.context.__dict__})

    def _contract(self, prepared):
        binding = prepared.binding
        verify = (binding.effect_verifier.prepare(prepared.arguments, prepared.context)
                  if binding.effect_kind is ToolEffectKind.QUERYABLE else {})
        return {"version": 1, "kind": binding.effect_kind, "call_digest": self._call_digest(prepared),
                "prepared_tool": prepared.to_durable_dict(), "verify": dict(verify)}

    async def after(self, prepared, result):
        """Record an accepted result or a positively verified pre-effect refusal.

        Args:
            prepared: Exact authorized call whose intent was already recorded.
            result: Original dispatch result, including any model-safe error.

        Returns:
            None after storing success or a known NOT_DONE failure. The original
            failed Tool result remains unchanged and can reach the model.

        Raises:
            ValueError: No matching execution marker exists.
            ToolEffectUncertain: Failure has no positive NOT_DONE evidence.
            Exception: Effect persistence fails; execution must stop.

        Transactions:
            Verification runs outside transactions. The effect store owns its
            terminal-state CAS transaction; runner later commits the Tool message.
            A crash between them replays the saved original error, not the effect.
        """
        if prepared.binding.effect_kind is ToolEffectKind.NONE:
            return
        execution = self.effects.find_call(prepared.context.run_id, prepared.context.tool_call_id)
        if execution is None:
            raise ValueError("effect completed without its start marker")
        if result.status == 'paused' and prepared.binding.effect_kind is ToolEffectKind.QUERYABLE:
            verifier = prepared.binding.effect_verifier
            saved = execution.outcome.get('effect_contract')
            if verifier is not None and saved is not None and verifier.verify(saved['verify']).state is VerificationState.DONE:
                self.effects.mark_finished(execution.execution_id, succeeded=True,
                    outcome={'tool_result': result.to_durable_dict()})
                return
        if result.status != "success":
            if self._known_not_done(prepared, execution):
                self.effects.mark_finished(execution.execution_id, succeeded=False,
                    outcome={"tool_result": result.to_durable_dict(), "verification": VerificationState.NOT_DONE.value})
                return
            self.effects.mark_uncertain(execution)
            raise ToolEffectUncertain(execution.execution_id)
        self.effects.mark_finished(execution.execution_id, succeeded=True,
                                  outcome={"tool_result": result.to_durable_dict()})

    def _known_not_done(self, prepared, execution) -> bool:
        binding = prepared.binding
        saved = execution.outcome.get("effect_contract")
        if (binding.effect_kind is not ToolEffectKind.QUERYABLE or binding.effect_verifier is None
                or saved is None or saved.get("version") != 1
                or saved.get("kind") != ToolEffectKind.QUERYABLE
                or saved.get("call_digest") != self._call_digest(prepared)):
            return False
        try:
            return binding.effect_verifier.verify(saved["verify"]).state is VerificationState.NOT_DONE
        except Exception:
            return False  # Failed observation never proves absence of effects.
