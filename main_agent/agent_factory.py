"""Factories that project Session state into MainAgent and SubAgent inputs."""

from __future__ import annotations

from typing import Any, Callable, cast

from agent.context import ConversationSummarizer
from agent.hooks import Directive, HookRegistry
from agent.run_state import RuntimeSuspension, SuspensionKind
from agent.suspension_policies import suspension_policy
from agent.subagents import TaskBrief, SubAgentMode
from main_agent.acceptance import content_digest
from main_agent.approval_policies import approval_policy
from main_agent.agent import MainAgent
from main_agent.builtin_tools import BuiltinToolPlatform
from main_agent.events import EventType
from main_agent.models import TaskMode
from main_agent.observability import AgentTraceObserver
from main_agent.session_store import SessionStore
from main_agent.chapter_draft_backend import apply_draft_brief, draft_origin
from main_agent.chapter_review_events import revision_input


class SessionTaskBriefProvider:
    """Project one durable non-service Task into the immutable brief consumed by a generic SubAgent.

    The projection preserves the Task's goal, mode, required capabilities, resource scopes, input revision, acceptance specification, and any revision feedback. Service-mode Tasks are rejected because they must run through their canonical domain adapter.

    Example:
        ``provider = SessionTaskBriefProvider(session_store, "session-novel-17")`` followed by ``brief = provider("task-review-ch12")`` projects that read Task into a ``TaskBrief`` with the same Task and session IDs; service-mode Tasks raise ``ValueError``."""

    def __init__(self, store: SessionStore, session_id: str) -> None:
        """Bind the provider to the store and session whose Tasks it may project.

        Args:
            store: SessionStore used to load durable Task records.
            session_id: Session ID fixed for every Task lookup performed by this provider.

        Returns:
            ``None``; stores the session boundary used by later calls.

        Example:
            The SubAgent composition creates ``SessionTaskBriefProvider(session_store, "session-novel-17")`` before asking it to project a chapter-revision Task."""
        self.store = store
        self.session_id = session_id

    def __call__(self, task_id: str) -> TaskBrief:
        """Convert one durable Task into a SubAgent TaskBrief without granting a service Task to a generic Agent.

        Args:
            task_id: Existing Task ID in the provider's bound session.

        Returns:
            ``TaskBrief`` containing the Task identity, session, goal, non-service mode, required capabilities, read/write resource tuples, optional input revision, acceptance specification, and revision feedback.

        Raises:
            KeyError: The Task ID is absent from the bound session.
            ValueError: The Task mode is ``service``; service work must use a canonical domain adapter.

        Example:
            For a read-mode Task that reviews ``chapters/ch.00012.md``, ``provider("task-review-ch12")`` projects that Task's declared read resource and acceptance specification into a TaskBrief for its SubAgent."""
        return self.for_dispatch(task_id, None)

    def for_dispatch(self, task_id: str, attempt: int | None) -> TaskBrief:
        """Project the post-commit attempt for a planned dispatch without writing first."""
        task = self.store.load_state(self.session_id).tasks[task_id]
        mode = TaskMode(task.mode)
        if mode == TaskMode.SERVICE:
            raise ValueError(
                "service Tasks use canonical domain adapters, not generic SubAgents"
            )
        from main_agent.memory_edit import edit_brief_input

        brief = TaskBrief(
            task_id=task.task_id,
            session_id=self.session_id,
            goal=task.goal,
            mode=SubAgentMode(mode.value),
            input_artifacts=edit_brief_input(self.store, self.session_id, task_id),
            required_capabilities=frozenset(task.required_capabilities),
            read_resources=tuple(
                str(item.get("resource", item)) for item in task.read_set
            ),
            write_resources=tuple(
                str(item.get("resource", item)) for item in task.write_set
            ),
            input_revisions=(
                {"task_input": task.input_revision} if task.input_revision else {}
            ),
            acceptance_spec=task.acceptance_spec,
            revision_feedback=task.revision_feedback or {},
        )
        origin = draft_origin(self.store, self.session_id, task_id)
        if origin is None:
            return brief
        revision = revision_input(self.store, self.session_id, task_id, task.revision_count)
        if revision:
            revision = {**revision, "execution_attempt": attempt if attempt is not None else task.attempt_count}
        brief = apply_draft_brief(brief, origin, revision)
        return brief


class ScopedMainAgentFactory:
    """Create a per-session MainAgent with scoped builtin tools, model access, trace observation, and durable decision/context hooks.

    The factory constructs fresh platform, gateway, hook registry, and summarizer components for each ``(session_id, turn_id)`` call. Its after-tool hook suspends on the earliest matching pending approval; its before-model hook persists successful context compression.

    Example:
        ``agent = factory("session-novel-17", "turn-ch12")`` returns a MainAgent bound to that session and turn, with fresh scoped tools and hooks for the chapter attempt."""

    def __init__(
        self,
        *,
        store: SessionStore,
        platform_factory: Callable[[str, str], BuiltinToolPlatform],
        model_gateway_factory: Callable[[str], Any],
        summarizer_factory: Callable[[Any], Any] | None = None,
        chapter_status: Callable[[], list[dict]] | None = None,
    ) -> None:
        """Configure the session/turn platform factory, session model gateway factory, optional summarizer factory, and shared event store.

        Args:
            store: SessionStore receiving trace and context-compaction events.
            platform_factory: Callable that builds a BuiltinToolPlatform from the requested session and turn IDs.
            model_gateway_factory: Callable that builds the provider-neutral model gateway from the session ID.
            summarizer_factory: Optional callable receiving the constructed gateway and returning a conversation summarizer; when absent the standard ``ConversationSummarizer`` is used.

        Returns:
            ``None``; retains the supplied factories and event store for each MainAgent construction.

        Example:
            Runtime composition passes ``platform_factory=create_platform`` and ``model_gateway_factory=create_gateway``; each call later asks them for the exact active session and turn."""
        self.store = store
        self.platform_factory = platform_factory
        self.model_gateway_factory = model_gateway_factory
        self.summarizer_factory = summarizer_factory
        self.chapter_status = chapter_status

    def __call__(self, session_id: str, turn_id: str) -> MainAgent:
        """Build a MainAgent attempt and install its trace, approval-suspension, and context-compaction hooks.

        Args:
            session_id: Durable session bound to the new platform and model gateway.
            turn_id: Turn ID attached to trace events, platform scope, and context anchors.

        Returns:
            A ``MainAgent`` configured with the created platform/gateway/summarizer, an installed ``AgentTraceObserver``, an after-tool durable-approval hook, and a before-model context-anchor hook.

        Example:
            Creating the attempt for ``("session-novel-17", "turn-ch12")`` returns a MainAgent whose platform is scoped to that chapter turn and whose later successful compression records a correlated context event."""
        platform = self.platform_factory(session_id, turn_id)
        hooks = HookRegistry()
        AgentTraceObserver(self.store, turn_id=turn_id).install(hooks)
        gateway = self.model_gateway_factory(session_id)
        summarizer = (
            self.summarizer_factory(gateway)
            if self.summarizer_factory is not None
            else ConversationSummarizer(gateway)
        )
        agent = MainAgent(
            platform=platform,
            model_gateway=gateway,
            session_id=session_id,
            hooks=hooks,
            summarizer=summarizer,
            chapter_status=self.chapter_status,
        )
        agent.journal_anchor_turn_id = turn_id
        agent.hooks.on(
            "after_tool",
            self._durable_decision_hook(session_id),
        )
        agent.hooks.on(
            "before_model",
            self._context_anchor_hook(session_id, turn_id),
        )
        return agent

    def _durable_decision_hook(self, session_id: str):
        """Create an after-tool hook that suspends only for the current run's earliest pending approval.

        Args:
            session_id: Session whose pending approvals are checked after each tool call.

        Returns:
            Async hook accepting the runner's hook context. It returns ``None`` when no
            pending approval belongs to ``ctx.run_state.run_id``. Otherwise it returns a
            suspend directive carrying the saved approval ID, policy-defined suspension
            kind/allowed decisions, current run and root IDs, subject digest, risk
            reason, and approval/Task/kind payload.

        Example:
            If chapter-save approval ``approval-17`` is pending for run ``run-12``, the
            hook returns a directive for that approval and run; a pending approval owned
            by another run does not suspend this agent.
        """
        async def suspend_for_durable_decision(ctx):
            """Suspend the current run only when its own pending approval exists.

            Args:
                ctx: After-tool hook context; ``ctx.run_state.run_id`` and ``root_run_id`` bind the suspension to the current durable Agent run.

            Returns:
                ``None`` when no pending approval belongs to this run. Otherwise returns a suspend directive whose ``RuntimeSuspension`` uses the approval policy's suspension kind and decisions, the saved approval ID, run ownership, digest, risk reason, and approval/Task/kind payload.

            Example:
                If the current run has pending ``approval-17`` of kind ``TOOL_PERMISSION``, the hook returns a ``user_input`` suspension allowing the policy-defined decisions; an approval belonging to a different run is ignored."""
            if ctx.tool_result is not None and isinstance(ctx.tool_result.data, dict) and ctx.tool_result.data.get('human_review'):
                return None
            state = self.store.load_state(session_id)
            pending = [
                approval
                for approval in state.approvals.values()
                if approval.status.value == "pending"
                and approval.agent_run_id == ctx.run_state.run_id
            ]
            if not pending:
                return None
            pending = [item for item in pending if not approval_policy(item.kind).binds_task_acceptance
                       or (not ctx.get("progress_approval_resolution", False) and ctx.tool_call and ctx.tool_call.name in {"task.decide", "task.request_approval"})]
            if not pending:
                return None
            approval = sorted(
                pending, key=lambda item: (item.requested_at, item.approval_id)
            )[0]
            kind = cast(SuspensionKind, approval_policy(approval.kind).suspension_kind)
            return Directive.suspend(RuntimeSuspension(
                suspension_id=approval.approval_id,
                kind=kind,
                owner_run_id=ctx.run_state.run_id,
                root_run_id=ctx.run_state.root_run_id,
                subject_digest=(
                    approval.identity.subject_digest
                    or content_digest({
                        "approval_id": approval.approval_id,
                        "identity": approval.identity.arguments_digest,
                    })
                ),
                reason=approval.risk_summary or "durable host decision required",
                allowed_decisions=suspension_policy(kind).allowed_decisions,
                payload={
                    "approval_id": approval.approval_id,
                    "task_id": approval.task_id,
                    "approval_kind": approval.kind.value,
                },
            ))

        return suspend_for_durable_decision

    def _context_anchor_hook(self, session_id: str, turn_id: str):
        """Create a before-model hook that records successful conversation compression for this session and turn.

        Args:
            session_id: Session receiving the durable ``CONTEXT_COMPACTED`` event.
            turn_id: Turn ID correlated to that event.

        Returns:
            Async hook returning ``None``. Durable journal runs defer the anchor
            to their mandatory batch commit. Standalone runs append the anchor
            with identity derived from Run ID and compression count.

        Example:
            For a compressed summary during turn ``turn-ch12``, calling the returned hook appends ``CONTEXT_COMPACTED`` with ``{"anchor_summary": summary}``; a normal uncompressed iteration appends nothing."""
        async def persist_context_anchor(ctx):
            """Persist the compressed summary as a durable context anchor when the hook context reports successful compression.

            Args:
                ctx: Before-model context containing compression status, Agent context manager, run identity, and iteration.

            Returns:
                ``None``. A durable journal writes the anchor atomically with its
                batch; otherwise compression appends an event with identity
                ``context-compacted:{run_id}:{compress_count}``.

            Example:
                When turn ``turn-ch12`` compresses its chapter discussion on iteration 4, the hook appends the resulting summary for that run; if status is not ``compressed``, it exits without writing."""
            if ctx.get("compression_status") != "compressed":
                return None
            from agent.journal import RunJournal
            if isinstance(ctx.agent.cm.conversation.journal, RunJournal):
                return None
            summary = ctx.agent.cm.summary
            self.store.append(
                session_id,
                EventType.CONTEXT_COMPACTED,
                {"anchor_summary": summary},
                actor="context-runtime",
                event_id=(
                    f"context-compacted:{ctx.run_state.run_id}:"
                    f"{ctx.agent.cm.compress_count}"
                ),
                turn_id=turn_id,
                agent_run_id=ctx.run_state.run_id,
            )
            return None

        return persist_context_anchor


__all__ = ["ScopedMainAgentFactory", "SessionTaskBriefProvider"]
