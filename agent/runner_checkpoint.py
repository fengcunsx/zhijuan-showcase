"""Checkpoint projection shared by every AgentRunner suspension path."""

from __future__ import annotations
from agent.recovery import RecoverySnapshot

from typing import Any, Mapping

from agent.agent_types import AgentInvocation, RunState
from agent.conversation import ConversationRecord
from agent.model import Message, ToolCall, Usage
from agent.progress_guard import ProgressGuardState
from agent.run_state import RunCheckpoint, RuntimeSuspension
from agent.runner_host import AgentRunnerHost
from agent.tools import ToolView


class RunCheckpointBuilder:
    """Serialize one suspended run without copying product Session history.

        ADR-0016 requires tool-permission and external suspensions to preserve the
        same continuation fields.  Keeping this projection in one component prevents
        either path from silently omitting usage, context anchors, or remaining calls.
        The builder is intentionally side-effect free; ``AgentRunner`` publishes the
        resulting version only after construction succeeds.

    Args:
        host: Agent host whose invocation-local state and conversation are copied into the checkpoint.

    Example:
        In the chapter extraction flow, ``AgentRunner`` uses this builder to capture the invocation and pending search call when the run suspends for approval.
    """

    def __init__(self, host: AgentRunnerHost) -> None:
        """Bind the host whose Agent-local state is projected into checkpoints.

        Args:
            host: Owning Agent host exposing its profile, state, and context; the runner supplies its configured ``ReactAgent``.

        Returns:
            ``None``.

        Example:
            On restart, construct ``RunCheckpointRestorer(host)`` for the Agent host that will resume the saved run.
        """
        self._host = host

    @staticmethod
    def _tool_call(call: ToolCall) -> dict[str, Any]:
        """Convert a normalized call to its checkpoint-safe primitive mapping.

        Args:
            call: Provider-neutral tool call; for example, a ``search`` request with ID ``"call-search-12"`` and arguments ``{"query": "ch.00012"}``.

        Returns:
            Primitive mapping with the call ID, canonical tool name, and JSON-safe arguments.

            Dictionary with id/name/arguments; mapping arguments become plain dicts.

        Example:
            A chapter search call is serialized as ``{"id": "call-search-12", "name": "search", "arguments": {"query": "ch.00012"}}``.
        """
        arguments = call.arguments
        return {
            "id": call.id,
            "name": call.name,
            "arguments": (
                dict(arguments) if isinstance(arguments, Mapping) else arguments
            ),
        }

    def build(
        self,
        run_state: RunState,
        *,
        tool_view: ToolView,
        suspension: RuntimeSuspension,
        current_tool_call: Mapping[str, Any] | None = None,
        remaining_tool_calls: tuple[ToolCall, ...] = (),
    ) -> RunCheckpoint:
        """Build the next checkpoint snapshot for a suspended run.

        Args:
            run_state: Current Agent invocation, loop counters, and continuation phase at suspension.
            tool_view: Exact immutable capability view used for the model request that produced the suspended call.
            suspension: Durable suspension identity and allowed decisions, such as a tool-approval suspension for ``call-search-12``.
            current_tool_call: Optional suspended call mapping; for a pending search it records the call ID, name, and ``{"query": "ch.00012"}`` arguments.
            remaining_tool_calls: Later calls from the same assistant batch, kept in provider order for exact continuation.

        Returns:
            ``RunCheckpoint`` containing the original invocation, provider-visible conversation, context summary, domain state, usage, pending calls, suspension, and incremented checkpoint version.

        Example:
            When a chapter extraction pauses for write approval, ``builder.build(run_state, tool_view=view, suspension=approval_suspension, current_tool_call=search_call)`` captures the same view and pending call; the runner then publishes the returned checkpoint.
        """
        host = self._host
        invocation = run_state.invocation
        return RunCheckpoint(
            run_id=run_state.run_id,
            root_run_id=run_state.root_run_id,
            parent_run_id=run_state.parent_run_id,
            agent_id=host.profile.agent_id,
            invocation={
                "invocation_id": invocation.invocation_id,
                "session_id": invocation.session_id,
                "message": invocation.message.to_provider_dict(),
                "mode": invocation.mode,
                "metadata": dict(invocation.metadata),
            },
            iteration=run_state.iteration,
            phase=run_state.phase,
            tool_view_id=tool_view.id,
            current_tool_call=dict(current_tool_call or {}),
            remaining_tool_calls=tuple(
                self._tool_call(call) for call in remaining_tool_calls
            ),
            conversation=tuple(
                {
                    "message": dict(record.message),
                    "pinned": record.pinned,
                    "kind": record.kind,
                }
                for record in host.cm.conversation.records
            ),
            context={
                "summary": host.cm.summary,
                "compress_count": host.cm.compress_count,
                "last_compress_tokens": host.cm._last_compress_tokens,
                "last_rebuilt_owned_tokens": host.cm.last_rebuilt_owned_tokens,
            },
            domain_state=dict(host.state),
            usage=run_state.usage.to_dict(),
            model_calls=run_state.model_calls,
            model_turns=tuple(run_state.model_turns),
            tool_calls=tuple(run_state.tool_calls),
            truncation_retries=run_state.truncation_retries,
            suspension=suspension,
            version=run_state.checkpoint_version + 1,
            progress_guard=run_state.progress_guard.to_dict(),
            runtime_state={"pending_tool_calls": run_state.pending_tool_calls,
                           "after_tool_pending": run_state.after_tool_pending,
                           "approval_resolution": run_state.approval_resolution,
                           **host.runner_journal_state()},
        )


class RunCheckpointRestorer:
    """Hydrate exactly the provider-visible continuation stored in a checkpoint.

        Session messages and product Tasks remain outside this component.  Ownership
        validation happens before mutation so a checkpoint for another Agent or
        Session cannot partially replace the current host state.

    Args:
        host: Agent host whose invocation-local state and conversation are copied into the checkpoint.

    Example:
        After restart, the runner validates ownership with this restorer before restoring the Agent's transcript and counters.
    """

    def __init__(self, host: AgentRunnerHost) -> None:
        """Bind the host whose local state will be restored after validation.

        Args:
            host: Agent host owning the suspended run and session.

        Returns:
            ``None``.

        Example:
            On restart, construct ``RunCheckpointRestorer(host)`` for the Agent host that will resume the saved run.
        """
        self._host = host

    def invocation(self, checkpoint: RunCheckpoint | RecoverySnapshot) -> AgentInvocation:
        """Reconstruct and ownership-check the invocation stored in a checkpoint.

        Args:
            checkpoint: Materialized checkpoint whose Agent and Session IDs must match this host.

        Returns:
            Invocation reconstructed from the saved provider-neutral message and metadata.

            AgentInvocation with normalized Message and metadata mapping.

        Raises:
            ValueError: If checkpoint belongs to another Agent or Session.

        Example:
            For a checkpoint belonging to this Agent and Session, ``restorer.invocation(checkpoint)`` returns its original chapter prompt and mode.
        """
        host = self._host
        if checkpoint.agent_id != host.profile.agent_id:
            raise ValueError("run checkpoint belongs to another Agent")
        raw = checkpoint.invocation
        invocation = AgentInvocation(
            invocation_id=str(raw["invocation_id"]),
            session_id=str(raw["session_id"]),
            message=Message.from_dict(raw["message"]),
            mode=str(raw.get("mode") or "run"),
            metadata=raw.get("metadata") or {},
        )
        if invocation.session_id != host.session_id:
            raise ValueError("run checkpoint belongs to another Session")
        return invocation

    def restore(
        self,
        checkpoint: RunCheckpoint | RecoverySnapshot,
        invocation: AgentInvocation,
    ) -> RunState:
        """Restore Agent-local conversation/context/state and resume counters.

        Args:
            checkpoint: Ownership-validated checkpoint whose conversation, context, and state are restored.
            invocation: Invocation returned by ``invocation`` after its Session identity was checked.

        Returns:
            Resumed ``RunState`` positioned at ``resume_tool`` with the saved usage counters, remaining calls, suspension, and progress-guard state.

            RunState positioned at ``resume_tool`` with saved pending calls,
            usage, turn history, suspension, and progress state.

        Example:
            After restart, ``restorer.restore(checkpoint, restorer.invocation(checkpoint))`` rebuilds the saved ch.00012 conversation and returns the state for tool continuation.
        """
        host = self._host
        host.cm.conversation.replace(
            ConversationRecord(
                dict(record["message"]),
                pinned=bool(record.get("pinned", False)),
                kind=str(record.get("kind") or "message"),
            )
            for record in checkpoint.conversation
        )
        host.cm.summary = str(checkpoint.context.get("summary") or "")
        host.cm.compress_count = int(checkpoint.context.get("compress_count", 0))
        host.cm._last_compress_tokens = checkpoint.context.get(
            "last_compress_tokens"
        )
        host.cm.last_rebuilt_owned_tokens = int(checkpoint.context.get("last_rebuilt_owned_tokens", 0))
        host.state.clear()
        host.state.update(dict(checkpoint.domain_state))
        if checkpoint.runtime_state:
            host.runner_restore_journal_state(checkpoint.runtime_state)
        usage = checkpoint.usage
        return RunState(
            run_id=checkpoint.run_id,
            root_run_id=checkpoint.root_run_id,
            parent_run_id=checkpoint.parent_run_id,
            invocation=invocation,
            iteration=checkpoint.iteration,
            phase=checkpoint.phase if isinstance(checkpoint, RecoverySnapshot) else "resume_tool",
            usage=Usage(
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                cache_hit_tokens=int(usage.get("cache_hit_tokens", 0)),
                cache_miss_tokens=int(usage.get("cache_miss_tokens", 0)),
            ),
            model_calls=checkpoint.model_calls,
            model_turns=[dict(item) for item in checkpoint.model_turns],
            tool_calls=[dict(item) for item in checkpoint.tool_calls],
            pending_tool_calls=[dict(item) for item in checkpoint.runtime_state["pending_tool_calls"]] if "pending_tool_calls" in checkpoint.runtime_state else [
                *(
                    [dict(checkpoint.current_tool_call)]
                    if checkpoint.current_tool_call
                    else []
                ),
                *(dict(item) for item in checkpoint.remaining_tool_calls),
            ],
            domain_state=host.state,
            conversation=host.cm.conversation,
            truncation_retries=checkpoint.truncation_retries,
            suspension=checkpoint.suspension,
            checkpoint_version=checkpoint.version,
            after_tool_pending=bool(checkpoint.runtime_state.get("after_tool_pending", False)),
            approval_resolution=bool(checkpoint.runtime_state.get("approval_resolution", False)),
            progress_guard=ProgressGuardState.from_dict(checkpoint.progress_guard),
        )


__all__ = ["RunCheckpointBuilder", "RunCheckpointRestorer"]
