"""Structural contracts between turn coordination and the MainAgent facade."""
from __future__ import annotations

from typing import Any, Mapping, Protocol
from enum import Enum

from agent.agent_types import AgentInvocation, AgentResult
from agent.run_state import RunCheckpoint
from agent.runner_host import AgentRunnerHost
from typing import runtime_checkable


@runtime_checkable
class ChildrenProgress(Protocol):
    """Display-only internal waiting progress; it is never a user approval."""

    def waiting_children(self) -> tuple[str, ...]: ...
from main_agent.context_projection import ContextBlock, SessionContextProjection


class MainAgentHost(AgentRunnerHost, Protocol):
    """Protocol for the MainAgent operations needed to prepare and execute one durable attempt.

    The turn layer depends on this host boundary instead of the concrete ``MainAgent`` class, so a different facade can still participate if it loads Session context, creates an invocation, and satisfies ``AgentRunnerHost``.

    Example:
        ``invocation = host.create_invocation("Find the unresolved clue in ch.00012.", invocation_id="invoke-ch12", mode="run", metadata={"turn_id": "turn-ch12"})`` returns an ``AgentInvocation`` bound to the host session and carrying that turn metadata."""

    def load_projection(
        self,
        session_projection: SessionContextProjection,
        *,
        project_memory: ContextBlock | None = None,
        exclude_turn_id: str | None = None,
    ) -> None:
        """Load the bounded durable conversation projection and optional project memory before creating an invocation.

        Args:
            session_projection: Session projection containing ordered history, session revision, and volatile state blocks.
            project_memory: Optional trusted project-memory block placed in the prompt prefix.
            exclude_turn_id: Current turn omitted from replayed history when its user message is supplied as the new invocation.

        Returns:
            ``None``; prepares the host's conversation for the next invocation.

        Example:
            Before resuming ``turn-ch12``, the turn executor loads its Session projection with ``exclude_turn_id="turn-ch12"`` so the current chapter question is not duplicated in replay history."""
        ...

    def create_invocation(
        self,
        user_msg: str,
        *,
        invocation_id: str | None = None,
        mode: str = "run",
        metadata: Mapping[str, Any] | None = None,
    ) -> AgentInvocation:
        """Build a typed invocation bound to this host's session for one user prompt.

        Args:
            user_msg: Prompt text to submit, such as ``"Find the unresolved clue in ch.00012."``.
            invocation_id: Optional stable invocation identity; omitted to let the Agent create its normal identity.
            mode: Agent mode, normally ``"run"`` for a conversational MainAgent attempt.
            metadata: Optional structured routing/domain metadata associated with the invocation.

        Returns:
            ``AgentInvocation`` carrying the prompt, host session ID, requested mode, and metadata.

        Example:
            ``host.create_invocation("Find the unresolved clue in ch.00012.", mode="run", metadata={"turn_id": "turn-ch12"})`` creates the typed request passed to the MainAgent runner."""
        ...


class MainRunExecutor(Protocol):
    """Durable root-Agent operations visible to the Turn application service.

    Implementations derive stable run IDs, start/resume the matching Agent attempt, and expose saved checkpoints. The application layer uses this port to keep turn event ordering outside the concrete executor.

    Example:
        Starting attempt 2 for ``turn-ch12`` returns ``(run_id, result)`` where ``result`` is the invocation's ``AgentResult`` and ``run_id`` is the stable ID recorded in ``AGENT_RUN_STARTED`` before execution."""

    def run_id(
        self,
        session_id: str,
        turn_id: str,
        prompt: str,
        *,
        sequence: int,
    ) -> str:
        """Derive a stable durable ID for one root-Agent attempt.

        Args:
            session_id: Session that owns the attempt.
            turn_id: Turn receiving the attempt.
            prompt: Exact prompt text included in the implementation's attempt identity.
            sequence: One-based attempt number within the turn.

        Returns:
            Stable Agent Run ID string; calling the implementation with the same identity inputs returns its defined deterministic identity.

        Example:
            When ``turn-ch12`` has its second MainAgent attempt, ``executor.run_id("session-novel-17", "turn-ch12", prompt, sequence=2)`` supplies the ID that is recorded in ``AGENT_RUN_STARTED`` before start."""
        ...

    async def start(
        self,
        session_id: str,
        turn_id: str,
        prompt: str,
        *,
        active_task_id: str | None,
        sequence: int,
    ) -> tuple[str, AgentResult]:
        """Start one durable root-Agent attempt for a Turn.

        Args:
            session_id: Session owning the run.
            turn_id: Turn being driven.
            prompt: Prompt delivered to the MainAgent.
            active_task_id: Current primary Task ID, or ``None`` for a turn-level response.
            sequence: One-based attempt number used with ``run_id``.

        Returns:
            ``(run_id, AgentResult)`` for the attempt. The returned run ID must equal ``run_id(session_id, turn_id, prompt, sequence=sequence)`` so the TurnCoordinator can verify identity.

        Example:
            The coordinator starts attempt 2 for chapter 12 with the active outline Task; it receives the durable run ID and AgentResult for that exact invocation."""
        ...

    async def resume(
        self,
        run_id: str,
        *,
        approval_id: str,
        decision: str,
        reason: str = "",
    ) -> AgentResult:
        """Continue the exact suspended root Agent run after its approval has been decided.

        Args:
            run_id: Durable MainAgent run owning the pending checkpoint.
            approval_id: Exact durable approval applied to that checkpoint.
            decision: Policy-selected Agent decision token, such as ``"approve"`` for a tool permission or ``"confirm_effect"`` for an uncertain effect.
            reason: Human rationale forwarded to the resumed Agent; defaults to empty text.

        Returns:
            Resumed run's ``AgentResult``, including its terminal or newly suspended status and output.

        Example:
            After authorizing the chapter-save call, the approval coordinator invokes ``await executor.resume("run-ch12-2", approval_id="approval-17", decision="approve", reason="The revised scene is ready")`` and passes the result to Turn completion."""
        ...

    def open_checkpoint(self, run_id: str) -> RunCheckpoint | None:
        """Read the open suspension checkpoint for a durable root Agent run.

        Args:
            run_id: Exact run to inspect.

        Returns:
            Its currently open ``RunCheckpoint``, or ``None`` when no suspension is open. A decided/closed checkpoint is not considered open.

        Example:
            Before approving chapter-save suspension ``approval-17``, identity validation calls ``open_checkpoint("run-ch12-2")`` to compare the saved call against that exact checkpoint."""
        ...

    def latest_checkpoint(self, run_id: str) -> RunCheckpoint | None:
        """Read the newest persisted checkpoint for a durable root Agent run, whether its suspension remains open or has been decided.

        Args:
            run_id: Exact run to inspect.

        Returns:
            Latest ``RunCheckpoint`` for the run, or ``None`` if the run has never persisted one.

        Example:
            After an approved chapter-search continuation creates another suspension, recovery calls ``latest_checkpoint("run-ch12-2")`` when it needs the newest saved state for that run."""
        ...


class ServiceRunExecutor(Protocol):
    """Application-facing boundary for executing an accepted canonical-service Task.

    The Task acceptance and service request are revalidated by the implementation before crossing its commit boundary; service-specific idempotency/journal semantics remain with the executor.

    Example:
        For accepted Task ``task-commit-ch12``, build its request envelope as ``request = {"chapter_id": "ch.00012", "expected_revision": "r8"}`` and ``service_request = {"service_id": "chapter.commit", "request": request, "request_digest": content_digest(request), "idempotency_key": "turn-ch12-commit"}``. Calling ``await executor.execute("session-novel-17", "task-commit-ch12", service_request, turn_id="turn-ch12")`` returns the successful chapter service result mapping; for example, ``{"chapter_id": "ch.00012", "status": "committed"}``."""

    async def execute(
        self,
        session_id: str,
        task_id: str,
        service_request: Mapping[str, Any],
        *,
        turn_id: str | None,
    ) -> dict[str, Any]:
        """Execute a canonical service request for its already accepted Task.

        Args:
            session_id: Session owning the Task and service journal.
            task_id: Accepted service-mode Task ID.
            service_request: Structured canonical request mapping prepared for that Task.
            turn_id: Optional owning turn ID for event correlation.

        Returns:
            JSON-compatible mapping containing the canonical service's result/status; the protocol leaves service-specific keys to the registered executor.

        Example:
            After the author accepts the prepared chapter-12 commit candidate, the coordinator invokes the service executor with that Task's stored request and turn ID; the returned mapping reports the canonical commit result."""
        ...


class ServiceFailureClassification(str, Enum):
    """Trusted coordinator evidence; message wording cannot authorize a retry."""
    NOT_EXECUTED = 'service_not_executed'
    FAILED = 'service_failed'
    REMOTE_STOP_UNCONFIRMED = 'service_remote_stop_unconfirmed'


class ServiceNotExecuted(RuntimeError):
    """The executor proves Run creation was refused before any handler could run."""


class RemoteStopUnconfirmed(RuntimeError):
    """Signal that a canonical service returned without proving that its remote work stopped.

    The application layer can persist the Task's uncertainty classification using this typed boundary without depending on the concrete service executor.

    Example:
        A service that returns while its remote chapter export may still be running raises ``RemoteStopUnconfirmed("remote export stop not confirmed for run-export-ch12")`` so recovery records uncertainty rather than treating the Task as stopped."""


__all__ = ["MainAgentHost", "MainRunExecutor", "ServiceRunExecutor", "RemoteStopUnconfirmed",
           "ServiceNotExecuted", "ServiceFailureClassification"]
