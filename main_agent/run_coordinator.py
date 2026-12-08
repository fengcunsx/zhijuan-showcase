"""Shared durable execution boundary for MainAgent and SubAgent runs."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Awaitable, Callable, Mapping
from uuid import uuid4

from agent.agent_types import AgentInvocation, AgentResult
from agent.model import Usage
from agent.run_state import (
    RunCheckpoint,
    RuntimeSuspension,
    SuspensionDecision,
    content_digest,
)
from agent.suspension_policies import suspension_policy
from main_agent.continuation_models import ExecutionRecord, ExecutionState
from main_agent.persistence.continuations import AgentContinuationStore
from main_agent.session_store import utc_now
from main_agent.tool_retry_gate import ToolRetryGate


def _invocation_session(invocation: Any) -> str | None:
    """Read host identity only from structured invocations; legacy fakes may use tuples."""
    metadata = getattr(invocation, "metadata", {})
    session = metadata.get("host_session_id") or getattr(invocation, "session_id", None)
    return str(session) if session is not None else None


class UncertainExecution(RuntimeError):
    """Signal that continuation cannot safely determine the outcome of a non-idempotent Tool effect.

    Use this error when a started effect has no durable terminal journal result; recovery must reconcile it rather than invoke the handler again.

    Example:
        When ``run-ch12-2`` has a started non-idempotent write but no terminal journal record, raising ``UncertainExecution("run-ch12-2 chapter write outcome requires reconciliation")`` prevents replay of that write."""


class AgentRunCoordinator:
    """Persist Agent suspensions and resume the exact owning run without making turn/task policy decisions.

    It owns checkpoint and effect-journal continuation semantics. A started non-idempotent effect with unknown outcome becomes ``UNCERTAIN`` and requires reconciliation; it is not replayed.

    Example:
        After a chapter extraction suspends on ``search``, ``await coordinator.start(agent, invocation, persist_suspension=True)`` returns the suspended ``AgentResult`` and persists its checkpoint/effect state so ``resume`` continues the same Run."""

    def __init__(self, store: AgentContinuationStore, *, retry_gate: ToolRetryGate | None = None):
        """Bind the coordinator to durable Agent continuation and tool-effect storage.

        Args:
            store: Continuation store that persists checkpoints, version-bound decisions, effect records, and lifecycle traces.
            retry_gate: Scoped verifier for earlier write effects in the Session.

        Returns:
            ``None``; retains the store for start, restore, and resume operations.

        Example:
            The durable runtime constructs ``AgentRunCoordinator(continuation_store)`` and uses it for both MainAgent and nested SubAgent runs."""
        self.store = store
        self.retry_gate = retry_gate

    def unfinished_run_tool_effects(self, session_id: str, run_id: str) -> tuple[ExecutionRecord, ...]:
        """Read this Run's unresolved inline Tool effects from its session journal."""
        return tuple(effect for effect in self.store.effects.unfinished_in_session(session_id)
                     if effect.run_id == run_id)

    async def start(
        self,
        agent,
        invocation: AgentInvocation,
        *,
        verbose: bool = False,
        persist_suspension: bool = True,
    ) -> AgentResult:
        """Invoke a fresh Agent invocation and persist any suspension at the configured boundary.

        Args:
            agent: Agent implementing ``invoke`` and exposing the temporary suspension sink used by the host.
            invocation: Typed ``AgentInvocation`` that starts the new Agent run.
            verbose: Whether the Agent emits progress output; defaults to quiet.
            persist_suspension: Whether this coordinator publishes suspended checkpoints; disable when an outer owner persists them.

        Returns:
            The Agent's exact ``AgentResult``. A suspended result is saved and traced only when ``persist_suspension`` is true.

        Example:
            Starting extraction of chapter 12 calls ``start(agent, invocation, verbose=False)``; if the Agent pauses for approval, the returned result retains ``status="suspended"`` and the coordinator stores its checkpoint."""
        result = await self._invoke_agent(
            agent,
            lambda: agent.invoke(invocation, verbose=verbose),
            persist_suspension=persist_suspension,
            host_session_id=_invocation_session(invocation),
        )
        self._persist_result_if_enabled(result, persist_suspension)
        return result

    async def recover(self, agent, run_id: str, *, verbose: bool = False, persist_suspension: bool = True):
        """Read one trusted journal snapshot and continue without consuming a decision.

        Errors propagate to the durable Adapter's uncertain-effect failure guard.
        No model/tool work runs while the database read transaction is held.
        """
        snapshot = self.store.load_recovery(run_id)
        agent.recovering_journal = True
        try:
            result = await self._invoke_agent(agent, lambda: agent.recover(snapshot, verbose=verbose),
                persist_suspension=persist_suspension,
                host_session_id=str(snapshot.invocation.get("metadata", {}).get("host_session_id") or snapshot.invocation["session_id"]))
        finally:
            agent.recovering_journal = False
        self._persist_result_if_enabled(result, persist_suspension)
        return result

    def restore(self, run_id: str) -> RunCheckpoint:
        """Load the authoritative checkpoint for the next continuation of a logical Agent run.

        Args:
            run_id: Logical Agent Run ID whose checkpoint is required.

        Returns:
            Open suspension checkpoint when one exists; after its decision closes that suspension, returns the latest saved checkpoint for the same run.

        Raises:
            RuntimeError: No open or latest checkpoint exists for the run.

        Example:
            After process restart, ``restore("run-tcjbf-ch12")`` returns the checkpoint containing the chapter extraction's pending tool call and saved ToolView identity."""
        stored = self.store.load_open(run_id) or self.store.load_latest(run_id)
        if stored is None:
            raise RuntimeError(f"Agent run {run_id!r} has no open suspension")
        return stored.checkpoint

    async def resume(
        self,
        agent,
        run_id: str,
        decision: SuspensionDecision | Mapping[str, Any],
        *,
        verbose: bool = False,
        persist_suspension: bool = True,
    ) -> AgentResult:
        """Record a version-bound decision, reconcile or prepare its effect journal, then continue the exact saved Agent run.

        Args:
            agent: Fresh or existing Agent instance that owns the saved checkpoint.
            run_id: Logical Agent Run ID to continue.
            decision: ``SuspensionDecision`` or its serialized mapping; must target the saved suspension/checkpoint version and an allowed decision.
            verbose: Whether resumed Agent progress is emitted; defaults to quiet.
            persist_suspension: Whether a new suspended checkpoint/result is persisted locally.

        Returns:
            ``AgentResult`` from the resumed run, or a new suspended result if a started non-idempotent effect must first be reconciled. Terminal effect journal data is projected after a successful Agent continuation.

        Raises:
            RevisionConflict or ValueError from the store/Agent when the decision is stale, already conflicting, or disallowed; runtime errors for invalid effect lifecycle states also propagate.

        Example:
            Resuming chapter extraction after ``approve`` records the exact checkpoint-bound decision before invoking ``agent.resume``; an uncertain non-idempotent chapter write returns a reconciliation suspension rather than rerunning the write."""
        checkpoint = self.restore(run_id)
        decision = self._normalize_decision(decision)
        self._record_decision(checkpoint, decision)
        self._reconcile_effect_if_needed(checkpoint, decision)
        execution_started, routed = self._prepare_effect_for_resume(
            checkpoint,
            decision,
            persist_suspension=persist_suspension,
        )
        if routed is not None:
            return routed
        result = await self._invoke_agent(
            agent,
            lambda: agent.resume(checkpoint, decision, verbose=verbose),
            persist_suspension=persist_suspension,
            host_session_id=str(checkpoint.invocation.get("metadata", {}).get("host_session_id") or checkpoint.invocation["session_id"]),
        )
        if execution_started:
            self._project_terminal_effect(checkpoint, result)
        self._persist_result_if_enabled(result, persist_suspension)
        return result

    @staticmethod
    def _normalize_decision(
        decision: SuspensionDecision | Mapping[str, Any],
    ) -> SuspensionDecision:
        """Materialize a serialized host decision as the immutable suspension decision contract.

        Args:
            decision: Existing ``SuspensionDecision`` or serialized mapping with the required suspension ID, kind, checkpoint ID, and version.

        Returns:
            The same decision object when already typed; otherwise ``SuspensionDecision.from_dict`` constructs the value used by storage and Agent resume.

        Example:
            Normalizing ``{"suspension_id": "approval-17", "kind": "approve", "expected_checkpoint_id": "checkpoint-2", "expected_checkpoint_version": 2}`` returns a typed decision bound to that exact approval checkpoint."""
        return (
            decision
            if isinstance(decision, SuspensionDecision)
            else SuspensionDecision.from_dict(decision)
        )

    def _record_decision(
        self,
        checkpoint: RunCheckpoint,
        decision: SuspensionDecision,
    ) -> None:
        """Commit the decision through continuation storage, then append its diagnostic trace.

        Args:
            checkpoint: Checkpoint targeted by the decision.
            decision: Immutable decision already normalized and bound to that checkpoint.

        Returns:
            ``None``. The decision is stored before ``RuntimeSuspensionDecided`` trace append.

        Raises:
            Store revision/decision errors propagate; in that case the trace append is not attempted.

        Example:
            An approved chapter-search suspension first becomes ``decided`` in the continuation store, then emits a trace containing decision kind and checkpoint version."""
        self.store.decide(decision)
        self._trace(
            checkpoint,
            "RuntimeSuspensionDecided",
            {"decision": decision.kind, "checkpoint_version": checkpoint.version},
            status="decided",
        )

    def _reconcile_effect_if_needed(
        self,
        checkpoint: RunCheckpoint,
        decision: SuspensionDecision,
    ) -> None:
        """Apply a host confirmation/cancellation to an uncertain Tool effect when this suspension policy requires reconciliation.

        Args:
            checkpoint: Checkpoint carrying the suspension and its ``execution_id`` payload.
            decision: Host answer; ``confirm_effect`` marks the effect confirmed, while the other allowed reconciliation answer records that it was not confirmed.

        Returns:
            ``None``. Non-reconciliation suspension kinds are a no-op; matching kinds update only the named effect record with decision and checkpoint correlation.

        Example:
            A chapter write in ``UNCERTAIN`` state is reconciled against the exact execution ID in the checkpoint before the Agent is allowed to continue."""
        if not suspension_policy(
            checkpoint.suspension.kind
        ).reconciles_uncertain_effect:
            return
        execution_id = str(checkpoint.suspension.payload["execution_id"])
        execution = self.store.effects.get(execution_id)
        if execution.outcome.get("checkpoint_id") == checkpoint.checkpoint_id:
            if execution.outcome.get("reconciliation") != decision.kind:
                raise ValueError("conflicting inline effect decision for this checkpoint")
            return  # The exact decision committed before its result batch did.
        confirmed = {"confirm_effect": True, "confirm_no_effect": False,
                     "effect_unknown": None, "cancel": False}[decision.kind]
        self.store.effects.reconcile(
            execution_id,
            effect_confirmed=confirmed,
            outcome={
                "reconciliation": decision.kind,
                "checkpoint_id": checkpoint.checkpoint_id,
                "reason": str(decision.payload.get("reason", "")),
            },
        )

    def _prepare_effect_for_resume(
        self,
        checkpoint: RunCheckpoint,
        decision: SuspensionDecision,
        *,
        persist_suspension: bool,
    ) -> tuple[bool, AgentResult | None]:
        """Check the journal state before authorizing the resumed Tool call; route unsafe states to reconciliation.

        Args:
            checkpoint: Suspended checkpoint containing the pending Tool call and execution ID.
            decision: Host decision for that suspension.
            persist_suspension: Whether generated uncertainty checkpoints should be persisted.

        Returns:
            ``(execution_started, routed_result)``. An authorized approved effect is marked started and returns ``(True, None)``; an already started idempotent effect also proceeds; an unsafe started/uncertain effect returns ``(False, suspended_result)``; denial or non-journaled suspensions return ``(False, None)``.

        Raises:
            RuntimeError: Journal is already terminal or has a state that cannot be resumed with this checkpoint.

        Example:
            An approved chapter-save permission with a ``AUTHORIZED`` journal transitions to ``EXECUTION_STARTED`` before Agent resume and returns ``(True, None)`` so its terminal tool result can be journaled."""
        policy = suspension_policy(checkpoint.suspension.kind)
        execution_started = policy.journals_tool_effect and decision.kind == "approve"
        if not execution_started:
            return False, None

        execution_id = checkpoint.suspension.suspension_id
        execution = self.store.effects.get(execution_id)
        if execution.state == ExecutionState.AUTHORIZED:
            self._start_authorized_effect(execution_id)
            return True, None
        if execution.state == ExecutionState.EXECUTION_STARTED:
            return self._resume_started_effect(
                checkpoint,
                execution,
                persist_suspension=persist_suspension,
            )
        if execution.state == ExecutionState.UNCERTAIN:
            return False, self._suspend_uncertain_effect(
                checkpoint,
                execution_id,
                "Tool execution outcome is uncertain and requires reconciliation",
                persist_suspension=persist_suspension,
            )
        if execution.state in {ExecutionState.SUCCEEDED, ExecutionState.FAILED}:
            raise RuntimeError(
                "Tool execution is terminal but its Agent continuation is unavailable"
            )
        raise RuntimeError(
            f"Tool execution cannot resume from {execution.state.value}"
        )

    def _start_authorized_effect(self, execution_id: str) -> None:
        """Persist ``EXECUTION_STARTED`` before entering an authorized Tool handler.

        Args:
            execution_id: Exact journal row for the approved suspension.

        Returns:
            ``None``. A crash after this mark is recovered as uncertain for non-idempotent calls, preventing blind replay.

        Example:
            Before retrying the approved chapter write, the coordinator marks its execution ID started; only then may Agent resume enter the handler."""
        # A process death after this line is recovered as UNCERTAIN unless the
        # Tool declared itself idempotent; it is never silently replayed.
        self.store.effects.mark_started(execution_id)

    def _resume_started_effect(
        self,
        checkpoint: RunCheckpoint,
        execution: ExecutionRecord,
        *,
        persist_suspension: bool,
    ) -> tuple[bool, AgentResult | None]:
        """Allow a started idempotent Tool to replay, or mark an unsafe started effect uncertain and suspend.

        Args:
            checkpoint: Saved call owning the effect.
            execution: Existing ``EXECUTION_STARTED`` journal record.
            persist_suspension: Whether to persist the generated uncertainty suspension.

        Returns:
            ``(True, None)`` for idempotent replay. For a non-idempotent effect, recovers only this execution as uncertain and returns ``(False, suspended_result)``.

        Example:
            A chapter search declared idempotent can be retried after a crash; a chapter commit declared non-idempotent is instead marked uncertain and routed to author reconciliation."""
        if "effect_contract" in execution.outcome:
            # The injected ToolEffectControl verifies this exact marker at the
            # authorized dispatch seam; do not convert QUERYABLE to blind replay.
            return True, None
        if self._allow_idempotent_replay(execution):
            return True, None
        self._recover_started_effect(execution, run_id=checkpoint.run_id)
        return False, self._suspend_uncertain_effect(
            checkpoint,
            checkpoint.suspension.suspension_id,
            "non-idempotent Tool execution started without a durable result",
            persist_suspension=persist_suspension,
        )

    @staticmethod
    def _allow_idempotent_replay(execution: ExecutionRecord) -> bool:
        """Return whether the journal explicitly declares an effect safe to replay.

        Args:
            execution: Journal record for the started tool effect.

        Returns:
            ``True`` only when ``execution.idempotency == "idempotent"``; missing or any other declaration is not replay-safe.

        Example:
            A ``chapter.search`` effect marked ``idempotent`` returns ``True``; a started ``chapter.commit`` with ``non_idempotent`` returns ``False``."""
        return execution.idempotency == "idempotent"

    def _recover_started_effect(self, execution: ExecutionRecord, *, run_id: str) -> None:
        """Mark exactly this Run's started execution uncertain; do not recover sibling effects.

        Args:
            execution: Started journal row selected for continuation.
            run_id: Run ID that must own that journal row.

        Returns:
            ``None`` after the effect store records its uncertain recovery.

        Raises:
            EffectRecoveryRefused: The record belongs to another run, is idempotent, or is in a state that cannot be recovered.

        Example:
            Recovering a chapter commit for ``run-ch12`` touches only that execution ID; another started effect in the same Session stays byte-identical."""
        self.store.effects.recover_started(execution.execution_id, run_id=run_id)

    async def _invoke_agent(
        self,
        agent: Any,
        invocation: Callable[[], Awaitable[AgentResult]],
        *,
        persist_suspension: bool,
        host_session_id: str | None = None,
    ) -> AgentResult:
        """Temporarily install this coordinator's suspension sink for one Agent invocation and restore the prior sink in all cases.

        Args:
            agent: Agent with a writable ``suspension_sink`` attribute.
            invocation: Zero-argument async callable that starts or resumes the Agent and returns its ``AgentResult``.
            persist_suspension: When true, installs ``_persist_if_suspended``; when false, clears the sink for this call.

        Returns:
            The exact ``AgentResult`` returned by ``invocation``.

        Example:
            During chapter extraction, the coordinator installs its checkpoint publisher around ``agent.invoke(invocation)``; a preexisting sink is restored even if the invocation raises."""
        previous_sink = getattr(agent, "suspension_sink", None)
        from agent.tool_effects import JournalProgress
        from main_agent.tool_effect_control import ToolEffectControl
        runtime = getattr(agent, "tool_runtime", None)
        journal = agent.cm.conversation.journal if hasattr(agent, "cm") else None
        previous_effects = getattr(runtime, "effect_port", None)
        if runtime is not None and isinstance(journal, JournalProgress):
            runtime.effect_port = ToolEffectControl(self.store.effects, journal,
                recovering=getattr(agent, "recovering_journal", False),
                session_id=host_session_id or agent.session_id, retry_gate=self.retry_gate)
        agent.suspension_sink = (
            self._persist_if_suspended if persist_suspension else None
        )
        try:
            result = await invocation()
            if not persist_suspension and isinstance(journal, JournalProgress) and journal.failed:
                from agent.journal import JournalWriteError
                raise JournalWriteError("durable journal write failed; stop this Worker execution")
            return result
        finally:
            agent.suspension_sink = previous_sink
            if runtime is not None:
                runtime.effect_port = previous_effects

    def _persist_result_if_enabled(
        self,
        result: AgentResult,
        persist_suspension: bool,
    ) -> None:
        """Persist a returned suspension only when this caller owns the persistence boundary.

        Args:
            result: Agent result that may contain serialized checkpoint data.
            persist_suspension: Whether to forward suspended results to ``_persist_if_suspended``.

        Returns:
            ``None``; terminal results and disabled persistence are no-ops.

        Example:
            A suspended chapter run with ``persist_suspension=False`` leaves persistence to the outer host; with ``True`` its checkpoint is saved."""
        if persist_suspension:
            self._persist_if_suspended(result)

    def _suspend_uncertain_effect(
        self,
        checkpoint: RunCheckpoint,
        execution_id: str,
        reason: str,
        *,
        persist_suspension: bool = True,
    ) -> AgentResult:
        """Create a new uncertainty suspension for an effect whose execution outcome cannot be proven.

        Args:
            checkpoint: Last durable checkpoint for the owning run.
            execution_id: Journal identity of the effect requiring reconciliation.
            reason: Human-readable explanation attached to the suspension.
            persist_suspension: Whether to publish the generated suspended result; defaults to true.

        Returns:
            ``AgentResult(status="suspended")`` with incremented checkpoint version, phase ``"suspended_uncertain_effect"``, allowed ``confirm_effect``/``cancel`` decisions, and serialized suspension/checkpoint in output.

        Example:
            If chapter commit execution ``effect-12`` started but has no recorded result, the returned checkpoint names ``effect-12`` and waits for a reconciliation decision instead of replaying the commit."""
        suspension = RuntimeSuspension(
            suspension_id=f"uncertain:{execution_id}:{checkpoint.version + 1}",
            kind="uncertain_effect",
            owner_run_id=checkpoint.run_id,
            root_run_id=checkpoint.root_run_id,
            subject_digest=content_digest({
                "execution_id": execution_id,
                "checkpoint_digest": checkpoint.digest,
            }),
            reason=reason,
            allowed_decisions=suspension_policy("uncertain_effect").allowed_decisions,
            payload={
                "execution_id": execution_id,
                "tool_call_id": checkpoint.current_tool_call.get("id"),
                "tool_name": checkpoint.current_tool_call.get("name"),
            },
        )
        uncertain = replace(
            checkpoint,
            checkpoint_id=uuid4().hex,
            version=checkpoint.version + 1,
            phase="suspended_uncertain_effect",
            suspension=suspension,
        )
        usage = uncertain.usage
        result = AgentResult(
            status="suspended",
            usage=Usage(
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                cache_hit_tokens=int(usage.get("cache_hit_tokens", 0)),
                cache_miss_tokens=int(usage.get("cache_miss_tokens", 0)),
            ),
            iterations=uncertain.iteration,
            output={
                "run_id": uncertain.run_id,
                "invocation_id": uncertain.invocation["invocation_id"],
                "model_calls": uncertain.model_calls,
                "model_turns": list(uncertain.model_turns),
                "tool_calls": list(uncertain.tool_calls),
                "suspension": suspension.to_dict(),
                "checkpoint": uncertain.to_dict(),
            },
        )
        if persist_suspension:
            self._persist_if_suspended(result)
        return result

    def _persist_if_suspended(self, result: AgentResult) -> None:
        """Persist the serialized checkpoint from a suspended AgentResult and append its open lifecycle trace.

        Args:
            result: Agent result that may be suspended and include ``output["checkpoint"]``.

        Returns:
            ``None``; non-suspended results are ignored.

        Raises:
            RuntimeError: A suspended result omits a mapping-valued checkpoint.
            ValueError: Serialized checkpoint cannot be materialized; propagates from ``RunCheckpoint.from_dict``.

        Example:
            A permission-paused chapter extraction saves its RunCheckpoint and emits ``RuntimeSuspended`` with suspension kind, digest, version, parent, and root IDs."""
        if result.status != "suspended":
            return
        raw = result.output.get("checkpoint")
        if not isinstance(raw, Mapping):
            raise RuntimeError("suspended AgentResult omitted its RunCheckpoint")
        checkpoint = RunCheckpoint.from_dict(raw)
        self.store.save_suspension(checkpoint)
        self._trace(
            checkpoint,
            "RuntimeSuspended",
            {
                "kind": checkpoint.suspension.kind,
                "subject_digest": checkpoint.suspension.subject_digest,
                "checkpoint_version": checkpoint.version,
                "parent_run_id": checkpoint.parent_run_id,
                "root_run_id": checkpoint.root_run_id,
            },
            status="open",
        )

    def _project_terminal_effect(
        self,
        checkpoint: RunCheckpoint,
        result: AgentResult,
    ) -> None:
        """Record the terminal Tool outcome returned by Agent resume in the effect journal.

        Args:
            checkpoint: Suspended checkpoint identifying the exact tool-call and execution IDs.
            result: AgentResult after continuation, potentially containing tool-call records.

        Returns:
            ``None``. If no terminal record for the exact tool-call ID appears, leaves the journal started so later recovery classifies it safely; otherwise marks the effect succeeded or failed with tool/run status metadata.

        Example:
            After the resumed chapter-save call returns a tool record with status ``"success"``, the matching journal row is marked ``SUCCEEDED``; unrelated tool-call records are ignored."""
        tool_call_id = str(checkpoint.current_tool_call["id"])
        records = [
            dict(record)
            for record in result.output.get("tool_calls", ())
            if record.get("id") == tool_call_id
        ]
        if not records:
            # The process is alive but cannot prove whether the handler returned.
            # Leave EXECUTION_STARTED intact; recovery will classify it safely.
            return
        record = records[-1]
        succeeded = record.get("status") == "success"
        execution = self.store.effects.get(checkpoint.suspension.suspension_id)
        if (execution.state in {ExecutionState.SUCCEEDED, ExecutionState.FAILED}
                and "effect_contract" in execution.outcome and "tool_result" in execution.outcome):
            cached = execution.outcome["tool_result"]
            if cached["status"] != record["status"]:
                raise RuntimeError("accepted tool result differs from its effect receipt")
            return  # The injected port already committed the exact completion.
        self.store.effects.mark_finished(
            checkpoint.suspension.suspension_id,
            succeeded=succeeded,
            outcome={
                "tool_status": str(record.get("status") or ""),
                "error_code": record.get("error_code"),
                "result_run_status": result.status,
            },
        )

    def _trace(
        self,
        checkpoint: RunCheckpoint,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        status: str,
    ) -> None:
        """Append a deterministic diagnostic trace correlated to the checkpoint's Session, Run, root, phase, and tool call.

        Args:
            checkpoint: Checkpoint providing invocation metadata and lifecycle identity.
            event_type: Stable trace event name such as ``"RuntimeSuspended"``.
            payload: Structured trace data hashed into the trace ID.
            status: Lifecycle status represented by the trace, such as ``"open"`` or ``"decided"``.

        Returns:
            ``None`` after delegating the trace append to the session store.

        Example:
            A persisted chapter approval checkpoint emits ``RuntimeSuspended`` with its ``open`` status and checkpoint version; the event ID remains stable for the same event/checkpoint/payload."""
        metadata = dict(checkpoint.invocation.get("metadata") or {})
        session_id = str(
            metadata.get("host_session_id")
            or checkpoint.invocation["session_id"]
        )
        self.store.sessions.append_trace({
            "trace_id": (
                f"{event_type}:{checkpoint.checkpoint_id}:"
                f"{content_key(payload)}"
            ),
            "session_id": session_id,
            "event_type": event_type,
            "occurred_at": utc_now(),
            "agent_run_id": checkpoint.run_id,
            "tool_call_id": str(checkpoint.current_tool_call.get("id") or "") or None,
            "correlation_id": checkpoint.root_run_id,
            "phase": checkpoint.phase,
            "status": status,
            "payload": dict(payload),
        })


def content_key(payload: Mapping[str, Any]) -> str:
    """Return the first 20 hexadecimal characters of a deterministic digest for structured trace payload data.

    Args:
        payload: Mapping serialized by the shared content-digest function; the body is not copied into the trace ID.

    Returns:
        20-character lowercase hexadecimal prefix used as a compact deterministic trace-ID component.

    Example:
        The same ``{"decision": "approve", "checkpoint_version": 2}`` payload always produces the same ``content_key`` and therefore the same corresponding trace ID component."""
    from agent.run_state import content_digest
    return content_digest(dict(payload))[:20]


__all__ = ["AgentRunCoordinator", "UncertainExecution"]
