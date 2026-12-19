"""Sequential, event-driven MainAgent turn coordination."""
from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Mapping, Protocol
from uuid import uuid4

from agent.agent_types import AgentResult
from agent.run_state import RunCheckpoint
from agent.user_question import MAX_ANSWER_LENGTH
from durable_control.model.enums import RunKind
from main_agent.approval_resolution import ApprovalCoordinator
from main_agent.events import EventType, SessionEvent, SessionEventDraft
from main_agent.memory_reference import MemoryReference
from main_agent.models import TurnStatus
from main_agent.session_store import SessionStore
from main_agent.runtime_contracts import ChildrenProgress, MainRunExecutor
from main_agent.service_commit import CanonicalServiceCoordinator
from main_agent.turn_completion import TurnCompletionService
from main_agent.turn_recovery import TurnRecoveryService
from main_agent.turn_blockers import TurnBlockers
from main_agent.turn_result import TurnResult
from main_agent.user_questions import AuthorQuestion, AuthorQuestions
from main_agent.run_human_view import (
    DurableRunReader,
    MainRunFailureView,
    main_run_failure_message,
    project_inline_approval,
    project_reconciliation,
    project_run_view,
)

if TYPE_CHECKING:
    from durable_control.caller.decisions import DecidableObligation
    from durable_control.model.human_decision import DecisionResult, HumanAnswer
    from main_agent.dreaming import DreamingWorker


class EffectDecisions(Protocol):
    """Optional host port for listing and deciding durable uncertain-effect obligations (Q23).

    It is independent of turn submission: a person's answer updates the durable reconciliation record, and a later turn reads the adopted decision.

    Example:
        For a session with no unresolved remote effects, ``await effects.decidable("session-novel-17")`` returns ``()``; an open chapter-export reconciliation appears as a ``DecidableObligation`` in that tuple."""

    def decide(
        self, session_id: str, principal_id: str, reconciliation_id: str, answer: HumanAnswer
    ) -> DecisionResult:
        """Record the principal's answer to one reconciliation obligation.

        Args:
            session_id: Session owning the obligation.
            principal_id: Principal submitting the answer; the implementation validates it against session ownership.
            reconciliation_id: Exact durable obligation ID.
            answer: Structured ``HumanAnswer`` such as a RESOLVE assertion or WAIVE choice.

        Returns:
            ``DecisionResult`` describing the persisted decision outcome, including whether it was applied.

        Example:
            For a chapter-save effect whose outcome could not be established, a host passes the authenticated principal's ``HumanAnswer`` for that exact reconciliation ID; an applied result is visible to the next turn's context."""
        ...

    def decidable(self, session_id: str) -> tuple[DecidableObligation, ...]:
        """List the obligations in one Session that currently allow a human decision.

        Args:
            session_id: Session whose reconciliation obligations are queried.

        Returns:
            Tuple of ``DecidableObligation`` records available to answer now; terminal, refused, or otherwise non-decidable obligations are omitted by the implementation.

        Example:
            Before asking the author to resolve an uncertain chapter write, the host calls ``decidable("session-novel-17")`` and presents the returned obligation for that session."""
        ...


class NovelCommitLifecycle(Protocol):
    """Foreground missing-hook recovery and read-only novel status snapshots.

    Recovery may publish the one foreground start audit and returns diagnostics;
    the background executions themselves never append conversation events.
    """

    async def recover(self) -> tuple[str, ...] | None: ...
    def snapshot(self) -> list[dict]: ...
    def has_active_commit(self) -> bool: ...


class TurnCoordinator:
    """Own durable event ordering around short-lived MainAgent invocations.

    The coordinator persists user input and turn start before invoking MainAgent, delegates reply/blocker decisions to completion/recovery services, and keeps task, tool, and approval execution under their canonical owners. It also closes acquired runtime resources through ``aclose``.

    Example:
        Submitting a chapter-12 question with ``await coordinator.submit("session-novel-17", "What does the mark in chapter 12 reveal?", turn_id="turn-ch12")`` returns a ``TurnResult``: while approval is pending it has ``status="paused"`` and ``reply_message_id=None``; after reply commit it has ``status="responded"`` and the committed message ID, for example ``"reply-0123456789abcdef"``."""

    def __init__(
        self,
        *,
        store: SessionStore,
        main_executor: MainRunExecutor,
        services: CanonicalServiceCoordinator,
        approvals: ApprovalCoordinator,
        completion: TurnCompletionService,
        recovery: TurnRecoveryService,
        archiver: Callable[[str], None] | None = None,
        effects: EffectDecisions | None = None,
        closers: Sequence[Callable[[], Awaitable[Any] | Any]] = (),
        novel_commits: NovelCommitLifecycle | None = None,
        run_reader: DurableRunReader | None = None,
        user_questions: AuthorQuestions | None = None,
    ) -> None:
        """Bind the durable store, MainAgent executor, service/approval/completion/recovery services, and optional host lifecycle ports.

        Args:
            store: Session state and append-only event boundary.
            main_executor: Starts and resumes MainAgent runs and derives their stable run IDs.
            services: Canonical service preparation/execution coordinator.
            approvals: Trusted approval decision coordinator.
            completion: Converts completed/suspended Agent results into durable Turn outcomes.
            recovery: Reconstructs the next action for an existing Turn.
            archiver: Optional gate used to archive a session only when it has no outstanding durable work.
            effects: Optional Q23 human decision channel for uncertain-effect obligations.
            closers: Ordered resources released once by ``aclose``; awaitable and synchronous closers are supported.
            novel_commits: Optional novel-owned recovery/status port. Its Runs
                never become conversation Tasks or background Session writers.
            run_reader: Optional read-only durable Run reader. Production
                composition supplies it so the status projection can include
                SUBAGENT, TOOL, SERVICE and inline effect evidence; tests may
                omit it and still receive the Session-state projection.

        Returns:
            ``None``; stores these collaborators and marks the coordinator open.

        Example:
            Runtime composition supplies a shared SessionStore and the durable MainAgent/services/approval/completion/recovery components; it passes the durable host's close callback in ``closers`` so ``aclose`` drains that host."""
        self.store = store
        self.novel_commits = novel_commits
        self.dreaming: DreamingWorker | None = None
        # Opaque host-only maintenance capability, supplied by the composition root.
        self.durable_gateway: Any | None = None
        self.main_executor = main_executor
        self.services = services
        self.approvals = approvals
        self.completion = completion
        self.recovery = recovery
        self._archiver = archiver
        self._effects = effects
        self._closers = tuple(closers)
        self._run_reader = run_reader
        self._user_questions = user_questions
        self._closed = False

    async def aclose(self) -> None:
        """Run each registered closer once, in registration order, and mark the coordinator closed before invoking them.

        Returns:
            ``None``. Repeated calls after the first return without invoking closers again. Awaitable closer results are awaited; synchronous closer results are ignored.

        Example:
            Application shutdown calls ``await coordinator.aclose()``; the durable host's closer drains and closes it, while a second call is a no-op."""
        if self._closed:
            return
        self._closed = True
        for closer in self._closers:
            outcome = closer()
            if inspect.isawaitable(outcome):
                await outcome

    def archive(self, session_id: str) -> None:
        """Delegate session archival to the configured durable-work gate.

        Args:
            session_id: Session to archive.

        Returns:
            ``None`` after the gate archives the session.

        Raises:
            RuntimeError: This runtime has no configured archive gate.
            Exception: The configured archive gate refuses while obligations or nonterminal runs remain; its refusal is propagated and the gate owns whether any write occurred.

        Example:
            Before archiving a completed chapter session, ``coordinator.archive("session-novel-17")`` delegates to the composition's archive gate; a session with an unresolved effect obligation is refused there."""
        if self._archiver is None:
            raise RuntimeError("this runtime composition cannot archive sessions")
        self._archiver(session_id)

    def decide_effect(
        self,
        session_id: str,
        reconciliation_id: str,
        answer: HumanAnswer,
        *,
        principal_id: str,
    ) -> DecisionResult:
        """Submit a human resolution for one uncertain-effect obligation without starting or changing a turn.

        Args:
            session_id: Session that owns the reconciliation obligation.
            reconciliation_id: Exact obligation being answered.
            answer: Structured RESOLVE assertion or WAIVE decision.
            principal_id: Authenticated session principal answering the obligation.

        Returns:
            The effect port's ``DecisionResult`` for the recorded answer.

        Raises:
            RuntimeError: No effect decision port is configured.
            EffectDecisionRefused: The answer is refused without committing an applied decision.
            EffectDecisionConflict: The decision lost a conflict; the conflicting record remains committed for audit.

        Example:
            The author answers an uncertain chapter-save obligation with a RESOLVE assertion; ``decide_effect`` records it for the next turn's context and does not launch another turn."""
        if self._effects is None:
            raise RuntimeError("this runtime composition cannot take effect decisions")
        return self._effects.decide(session_id, principal_id, reconciliation_id, answer)

    def decidable_effects(self, session_id: str) -> tuple[DecidableObligation, ...]:
        """List the currently answerable uncertain-effect obligations for a session.

        Args:
            session_id: Session to inspect.

        Returns:
            Tuple of exact ``DecidableObligation`` records returned by the configured Q23 decision port.

        Raises:
            RuntimeError: No effect decision port is configured.

        Example:
            The UI calls ``coordinator.decidable_effects("session-novel-17")`` before showing the author's outstanding effect-resolution choices."""
        if self._effects is None:
            raise RuntimeError("this runtime composition cannot take effect decisions")
        return self._effects.decidable(session_id)

    async def submit(self, session_id: str, content: str, *, turn_id: str | None = None,
                     memory_reference: MemoryReference | None = None) -> TurnResult:
        """Persist a new user message and Turn start, then drive the MainAgent for that Turn.

        Args:
            session_id: Existing durable Session to receive the message.
            content: User's message text, such as a question about a chapter clue.
            turn_id: Optional caller-chosen Turn ID; a generated ``turn-`` ID is used when omitted.
            memory_reference: Optional host-verified selection attached to this new turn.

        Returns:
            ``TurnResult`` produced by completion, including response text/reply identity or a paused/blocked outcome.

        Raises:
            RuntimeError: An active Turn is not waiting for candidate review; no new
                user-message or Turn-start event is appended. Candidate review chat
                resumes the existing Run without deciding its pending approval.
            KeyError: Session ID is absent from the store.

        Example:
            ``await coordinator.submit("session-novel-17", "What does the mark in chapter 12 reveal?", turn_id="turn-ch12")`` appends the user message and ``TURN_STARTED`` before invoking the MainAgent."""
        state = self.store.load_state(session_id)
        if state.session.active_turn_id:
            if memory_reference is not None:
                raise RuntimeError("a memory reference requires a new turn")
            return await self._submit_review_message(session_id, content, state)

        turn_id = turn_id or f"turn-{uuid4().hex[:16]}"
        message_id = f"message-{uuid4().hex[:16]}"
        payload: dict[str, Any] = {"message_id": message_id, "turn_id": turn_id, "content": content}
        if memory_reference is not None:
            payload["memory_reference"] = memory_reference.to_dict()
        self._append(
            session_id, EventType.USER_MESSAGE_RECEIVED,
            payload,
            actor=f"principal:{state.session.principal_id}", turn_id=turn_id,
        )
        self._append(session_id, EventType.TURN_STARTED, {}, actor="turn-coordinator", turn_id=turn_id)
        return await self._drive(session_id, turn_id, content)

    def question_history(self, session_id: str) -> tuple[AuthorQuestion, ...]:
        """Read author questions for the given Session from the durable port."""
        return self._user_questions.history(session_id) if self._user_questions else ()

    def pending_question(self, session_id: str) -> AuthorQuestion | None:
        """Return the active Turn's current open question, if any."""
        state = self.store.load_state(session_id)
        turn_id = state.session.active_turn_id
        turn = state.turns.get(turn_id or "")
        if turn is None or not turn.agent_run_ids:
            return None
        return next((item for item in reversed(self.question_history(session_id))
                     if item.turn_id == turn_id and item.run_id == turn.agent_run_ids[-1]
                     and item.status == "pending"), None)

    async def answer_question(self, session_id: str, question_id: str, answer: str) -> TurnResult:
        """Settle the bound question and resume its Turn with the persisted answer."""
        answer = answer.strip()
        if not answer or len(answer) > MAX_ANSWER_LENGTH:
            raise ValueError(f"请输入 1 至 {MAX_ANSWER_LENGTH} 字的答复。")
        question, questions = self._require_question(session_id, question_id)
        questions.answer(question, answer)
        return await self.resume(session_id, question.turn_id)

    async def cancel_question(self, session_id: str, question_id: str) -> TurnResult:
        """Stop the precise Run tree waiting on this author question."""
        question, questions = self._require_question(session_id, question_id)
        principal = self.store.load_state(session_id).session.principal_id
        questions.cancel(question, principal)
        return await self.resume(session_id, question.turn_id)

    def _require_question(self, session_id: str, question_id: str) -> tuple[AuthorQuestion, AuthorQuestions]:
        question = self.pending_question(session_id)
        if self._user_questions is None or question is None or question.question_id != question_id:
            raise ValueError("这个问题已经处理，请查看当前轮次。")
        return question, self._user_questions

    def accepts_review_message(self, session_id: str) -> bool:
        """Check whether chat may interrupt the current candidate HUMAN wait.

        Args:
            session_id: Session whose active MainAgent checkpoint is inspected.

        Returns:
            True only for a pending candidate review owned by the active Run.

        Raises:
            KeyError: The session does not exist.
            Exception: Checkpoint read errors propagate.

        Transactions:
            Read only; accepting chat never records an approval decision.
        """
        return self._review_message_checkpoint(self.store.load_state(session_id)) is not None

    def _review_message_checkpoint(self, state) -> RunCheckpoint | None:
        turn = state.turns.get(state.session.active_turn_id or '')
        if turn is None:
            return None
        for run_id in reversed(turn.agent_run_ids):
            checkpoint = self.main_executor.open_checkpoint(run_id)
            if checkpoint is None or not checkpoint.suspension.payload.get('human_review'):
                continue
            approval = state.approvals.get(str(checkpoint.suspension.payload['approval_id']))
            if approval is not None and approval.status.value == 'pending':
                return checkpoint
        return None

    async def _submit_review_message(self, session_id, content, state):
        """Persist chat against one exact review checkpoint before answering its wait."""
        checkpoint = self._review_message_checkpoint(state)
        if checkpoint is None:
            raise RuntimeError('another turn is still active; resume or finish it first')
        turn_id = state.session.active_turn_id
        identity = 'review-message:' + checkpoint.checkpoint_id
        self.store.append(session_id, EventType.REVIEW_MESSAGE_RECEIVED,
            {'message_id': identity, 'content': content, 'approval_id': checkpoint.suspension.payload['approval_id']},
            actor=f'principal:{state.session.principal_id}', event_id=identity,
            turn_id=turn_id, agent_run_id=checkpoint.run_id)
        return await self.resume(session_id, turn_id)

    async def resume(self, session_id: str, turn_id: str) -> TurnResult:
        """Recover the next action for an existing Turn and execute it without duplicating a committed reply.

        Args:
            session_id: Session that owns the Turn.
            turn_id: Existing durable Turn to recover.

        Returns:
            The already reconstructed ``TurnResult`` when recovery found a terminal result; otherwise the result of finishing a resumed MainAgent run or driving the recovered prompt.

        Raises:
            RuntimeError: Recovery returns no existing result, resumed run, or prompt to drive.

        Example:
            After process restart during chapter 12, ``await coordinator.resume("session-novel-17", "turn-ch12")`` first asks ``TurnRecoveryService`` whether to return a committed reply, resume a run, or start the next attempt."""
        state = self.store.load_state(session_id)
        stopped = self._stopped_question_turn(state, turn_id)
        if stopped is not None:
            return stopped
        outcome = await self.recovery.recover(session_id, turn_id, on_continue=self._release_interrupted)
        if outcome.result is not None:
            return outcome.result
        if outcome.resumed_main is not None:
            resumed = outcome.resumed_main
            result = await self.completion.finish_resumed(
                session_id,
                resumed.turn_id,
                resumed.run_id,
                resumed.result,
                task_id=resumed.task_id,
            )
            if (result.error or {}).get("code") == "durable_main_cancelled":
                return self._stopped_question_turn(self.store.load_state(session_id), turn_id) or result
            return result
        if outcome.drive_prompt is None:
            raise RuntimeError("Turn recovery produced no continuation action")
        return await self._drive(session_id, turn_id, outcome.drive_prompt, reserved_sequence=outcome.reserved_sequence)

    def _stopped_question_turn(self, state, turn_id: str) -> TurnResult | None:
        """Close a cancelled question's Turn after its Run tree is terminal.

        Completed effects and work from other Turns retain their ownership.
        Unresolved effects use the ordinary reconciliation path.
        """
        turn = state.turns.get(turn_id)
        if state.session.active_turn_id != turn_id or turn is None or not turn.agent_run_ids:
            return None
        run_id = turn.agent_run_ids[-1]
        ref = state.agent_runs.get(run_id)
        if ref is None or ref.failure_code != "durable_main_cancelled":
            return None
        session_id = state.session.session_id
        if not any(item.run_id == run_id and item.status == "cancelled"
                   for item in self.question_history(session_id)):
            return None
        runs = self._runs_for_turn(self._durable_runs(session_id), turn, turn_id)
        if not runs or any(str(run.stage) != "TERMINAL" for run in runs):
            return TurnResult(session_id, turn_id, TurnStatus.PAUSED_USER.value)
        run_by_id = {run.run_id: run for run in runs}
        effects = self._effect_views(
            state, session_id, run_by_id, self._task_goals(state, turn_id), turn_id=turn_id,
        )
        if any(effect.state == "OPEN" for effect in effects):
            return TurnResult(session_id, turn_id, TurnStatus.PAUSED_USER.value)
        self._end_cancelled_question_turn(state, turn_id, set(run_by_id))
        return TurnResult(session_id, turn_id, "ended", reply="已结束本轮。")

    def _end_cancelled_question_turn(self, state, turn_id: str, run_ids: set[str]) -> None:
        """Commit cancellation of still-open Turn-owned records and finish the Turn."""
        actor = f"principal:{state.session.principal_id}"
        reason = "作者结束了等待答复的轮次"
        blockers = TurnBlockers.from_state(state)
        drafts = [
            SessionEventDraft(EventType.APPROVAL_INVALIDATED, {"approval_id": aid, "reason": reason, "invalidated_by": actor},
                              actor, turn_id=turn_id)
            for aid in blockers.pending_approval_ids if state.approvals[aid].agent_run_id in run_ids
        ]
        drafts.extend(
            SessionEventDraft(EventType.TASK_CANCELLED, {"reason": reason}, actor,
                              turn_id=turn_id, task_id=task_id)
            for task_id in blockers.active_task_ids if state.tasks[task_id].created_turn_id == turn_id
        )
        drafts.append(SessionEventDraft(EventType.TURN_FINISHED, {"status": TurnStatus.FAILED.value},
                                        actor, turn_id=turn_id))
        self.store.append_many(state.session.session_id, tuple(drafts), expected_revision=state.session.event_revision)

    def end_failed_turn(self, session_id: str, turn_id: str) -> None:
        """End the author's current failed Turn after rechecking its blockers.

        Cancel unfinished Tasks in the same batch that releases the Turn.
        Live Runs, unresolved approvals and uncertain effects still block closure.

        Raises:
            ValueError: The requested Turn is stale or still owns unfinished work.
            RevisionConflict: The session changed after admission was checked.
        """
        state = self.store.load_state(session_id)
        if state.session.active_turn_id != turn_id:
            raise ValueError("当前轮次已变化，请查看最新状态。")
        failure = self._recovery_status_dict(state, turn_id, expected_phase=None).get("failure")
        if not failure or not failure["can_end"]:
            raise ValueError("当前轮次还有未完成事项，暂时无法结束。")
        actor = f"principal:{state.session.principal_id}"
        batch = [
            SessionEventDraft(EventType.TASK_CANCELLED, {"reason": "user_ended_failed_turn"},
                              actor=actor, turn_id=turn_id, task_id=task.task_id)
            for task in state.tasks.values() if task.active and task.created_turn_id == turn_id
        ]
        batch.append(SessionEventDraft(EventType.TURN_FINISHED, {"status": TurnStatus.FAILED.value},
                                       actor=actor, turn_id=turn_id))
        self.store.append_many(session_id, tuple(batch), expected_revision=state.session.event_revision)

    def _release_interrupted(self, state, turn) -> tuple[SessionEventDraft, ...]:
        """Detach only definitively stopped executors when continuing a failed Turn.

        The caller appends the returned events together with TurnResumed under
        the inspected revision. Successful but unread results remain retrievable.
        """
        if turn.status != TurnStatus.PAUSED_USER:
            return ()
        status = self._recovery_status_dict(state, turn.turn_id, expected_phase=None)
        failure = status.get("failure")
        if not failure:
            return ()
        if not failure["can_end"]:
            raise ValueError("请等待本轮执行结束并处理待确认事项后再继续。")
        runs = {run.run_id: run for run in self._durable_runs(state.session.session_id)}
        batch = []
        for task in state.tasks.values():
            if task.created_turn_id != turn.turn_id or not task.active or not task.current_run_id:
                continue
            run_id = task.current_run_id
            run = runs.get(run_id)
            ref = state.agent_runs.get(run_id)
            if ref is None or run is None or str(run.stage) != "TERMINAL":
                continue
            outcome = str(run.verdict.verdict)
            if outcome not in {"FAILURE", "CANCELLED"}:
                continue
            if ref.status == "running":
                batch.append(SessionEventDraft(EventType.AGENT_RUN_FINISHED,
                    {"agent_run_id": run_id, "status": "cancelled" if outcome == "CANCELLED" else "failed"},
                    actor="turn-coordinator", turn_id=turn.turn_id, task_id=task.task_id, agent_run_id=run_id))
            batch.append(SessionEventDraft(EventType.TASK_EXECUTION_RELEASED, {"reason": "owner_failed"},
                actor="turn-coordinator", turn_id=turn.turn_id, task_id=task.task_id, agent_run_id=run_id))
        return tuple(batch)

    async def decide_approval(
        self,
        session_id: str,
        approval_id: str,
        *,
        approved: bool,
        decided_by: str,
        reason: str = "",
        inline_decision: str | None = None,
    ) -> dict[str, Any]:
        """Record a trusted approval decision and finish any continuation returned by the approval coordinator.

        Args:
            session_id: Session containing the pending approval.
            approval_id: Exact approval record ID.
            approved: Human decision polarity.
            decided_by: Authenticated principal/host actor recorded in the decision.
            reason: Optional rationale persisted and passed to the resumed Agent.

        Returns:
            Mapping with exactly ``approval_id``, ``approved``, ``grant_id``, and ``turn_result``. ``grant_id`` is ``None`` for a denial; ``turn_result`` is ``None`` when continuation did not produce a resumed/finished turn.

        Example:
            Approving ``approval-17`` for chapter 12 returns a mapping whose IDs match that approval and whose ``turn_result`` is the completion outcome if its MainAgent run or paused turn was resumed."""
        outcome = await self.approvals.decide(
            session_id,
            approval_id,
            approved=approved,
            decided_by=decided_by,
            reason=reason,
            inline_decision=inline_decision,
        )
        resumed_turn = None
        if outcome.resumed_main is not None:
            resumed = outcome.resumed_main
            resumed_turn = await self._finish_resumed_main_run(
                session_id,
                resumed.turn_id,
                resumed.run_id,
                resumed.result,
                task_id=resumed.task_id,
            )
        elif outcome.resume_turn_id is not None:
            resumed_turn = await self.resume(session_id, outcome.resume_turn_id)
        return {
            "approval_id": outcome.approval_id,
            "approved": outcome.approved,
            "grant_id": outcome.grant_id,
            "turn_result": resumed_turn,
        }

    async def decide_inline_effect(
        self, session_id: str, approval_id: str, *, decision: str, decided_by: str, reason: str = "",
    ) -> dict[str, Any]:
        """Record a human effect finding and resume its bound Inline checkpoint."""
        return await self.decide_approval(
            session_id, approval_id, approved=decision == "confirm_effect",
            decided_by=decided_by, reason=reason, inline_decision=decision,
        )

    async def prepare_service(
        self,
        session_id: str,
        task_id: str,
        service_id: str,
        request: dict[str, Any],
        *,
        request_digest: str,
    ) -> dict[str, Any]:
        """Prepare a candidate for a canonical service request through the service coordinator.

        Args:
            session_id: Session owning the service Task.
            task_id: Durable Task requesting the service.
            service_id: Canonical route, such as ``"chapter.commit"``.
            request: Structured service payload.
            request_digest: Digest binding that exact request to Task preparation.

        Returns:
            JSON-compatible candidate mapping returned by ``CanonicalServiceCoordinator.prepare``; its exact candidate fields and persistence rules are owned by that service coordinator.

        Example:
            The chapter-12 commit Task supplies its structured candidate and matching request digest to ``prepare_service``; the returned mapping is the candidate that must be accepted before execution."""
        return await self.services.prepare(
            session_id,
            task_id,
            service_id,
            request,
            request_digest=request_digest,
        )

    async def execute_service(
        self,
        session_id: str,
        task_id: str,
    ) -> dict[str, Any]:
        """Execute the accepted canonical service request for a Task.

        Args:
            session_id: Session owning the service Task.
            task_id: Accepted Task ID whose prepared request is executed.

        Returns:
            JSON-compatible result mapping returned by ``CanonicalServiceCoordinator.execute``; canonical service owns its idempotency journal and commit semantics.

        Example:
            After chapter-12 candidate acceptance, ``execute_service("session-novel-17", "task-commit-ch12")`` delegates the commit to the canonical service coordinator and returns its structured commit result."""
        return await self.services.execute(session_id, task_id)

    def turn_recovery_status(
        self,
        session_id: str,
        turn_id: str | None = None,
        *,
        expected_phase: str | None = None,
    ) -> dict[str, Any] | None:
        """Return an author-readable, read-only recovery snapshot for one Turn.

        Args:
            session_id: Session whose materialized and durable Run state is read.
            turn_id: Exact Turn to inspect; defaults to the session's active Turn.
                Supplying an old/non-active Turn is allowed for display but never
                grants a continuation.
            expected_phase: Optional phase observed by a caller immediately
                before admission. A mismatch marks this snapshot stale and sets
                ``can_resume`` false; no event or Run mutation is performed.

        Returns:
            JSON-safe ``RecoveryStatusView`` data, or ``None`` when the session
            has no active Turn and no explicit ``turn_id``. The existing resume
            path remains the authority for all writes and transaction fences.

        Raises:
            KeyError: If ``session_id`` is absent from the SessionStore.

        Example:
            The Web host reads ``runtime.turn_recovery_status("session-novel-17")``
            to render ``可以继续原轮次`` or a concrete approval/effect blocker;
            it then calls the existing ``resume`` path, which rechecks state.
        """
        state = self.store.load_state(session_id)
        selected_turn_id = turn_id or state.session.active_turn_id
        if not selected_turn_id:
            return None
        return self._recovery_status_dict(state, selected_turn_id, expected_phase=expected_phase)

    def describe_effects(
        self, session_id: str, *, turn_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Describe durable and inline effect obligations without raw arguments.

        Args:
            session_id: Session whose effect records are read.
            turn_id: Optional Turn filter. With no filter, read session obligations.

        Returns:
            A stable list of bounded effect dictionaries with ``title``,
            ``goal``, ``target``, ``known``, ``unknown`` and ``check`` fields.
            This method performs no probing, retry, decision or model call.
        """
        state = self.store.load_state(session_id)
        selected_turn_id = turn_id
        runs = self._durable_runs(session_id)
        if selected_turn_id:
            turn = state.turns.get(selected_turn_id)
            runs = self._runs_for_turn(runs, turn, selected_turn_id)
        run_by_id = {str(getattr(run, "run_id", "")): run for run in runs}
        task_goals = self._task_goals(state, selected_turn_id)
        effects = self._effect_views(
            state, session_id, run_by_id, task_goals, turn_id=selected_turn_id,
        )
        return [effect.to_dict() for effect in effects]

    def _recovery_status_dict(self, state: Any, turn_id: str, *, expected_phase: str | None) -> dict[str, Any]:
        """Build one status view from a loaded state without performing writes."""
        from main_agent.run_human_view import RecoveryStatusView

        turn = state.turns.get(turn_id)
        if turn is None:
            return RecoveryStatusView(
                session_id=state.session.session_id,
                turn_id=turn_id,
                phase="stale",
                message="找不到请求的轮次，无法续跑。",
                can_resume=False,
                description="该轮次不在当前会话的持久化状态中。",
                blockers=("请求的轮次不存在或已被归档。",),
                updated_at=state.session.updated_at,
            ).to_dict()

        plan = self.store.recover(
            state.session.session_id,
        )
        durable_runs = self._runs_for_turn(
            self._durable_runs(state.session.session_id), turn, turn_id,
        )
        run_by_id = {str(getattr(run, "run_id", "")): run for run in durable_runs}
        task_goals = self._task_goals(state, turn_id)
        effects = self._effect_views(
            state, state.session.session_id, run_by_id, task_goals, turn_id=turn_id,
        )
        blockers = self._turn_blocker_texts(
            state,
            turn,
            turn_id,
            effects,
            durable_runs,
        )
        phase = self._recovery_phase(turn, effects, durable_runs, blockers)
        if state.session.active_turn_id != turn_id and phase != "completed":
            phase = "stale"
            blockers = (*blockers, "当前会话已切换到另一轮。")
        if expected_phase is not None and expected_phase != phase:
            blockers = (*blockers, "状态已变化，请重新加载后再续跑。")
        can_resume = bool(
            turn_id in plan.resumable_turn_ids
            and state.session.active_turn_id == turn_id
            and phase == "resume"
            and not blockers
            and (expected_phase is None or expected_phase == phase)
        )
        runs = self._run_views(state, turn, turn_id, durable_runs, blockers, can_resume)
        description = self._turn_description(state, turn)
        message = self._recovery_message(phase, blockers, turn.reply_committed)
        failure = self._main_run_failure(state, turn, durable_runs, effects, phase, blockers)
        return RecoveryStatusView(
            session_id=state.session.session_id,
            turn_id=turn_id,
            phase=phase,
            message=message,
            can_resume=can_resume,
            description=description,
            blockers=blockers,
            runs=tuple(runs),
            effects=tuple(effects),
            updated_at=turn.updated_at,
            failure=failure,
        ).to_dict()

    @staticmethod
    def _main_run_failure(state, turn, runs, effects, phase, blockers) -> MainRunFailureView | None:
        """Project the most recent MainAgent failure and safe close permission."""
        if (turn.status is not TurnStatus.PAUSED_USER
                or state.session.active_turn_id != turn.turn_id):
            return None
        latest = next((
            run for run_id in reversed(turn.agent_run_ids)
            if (run := state.agent_runs.get(run_id)) is not None and run.agent_id == "main-agent"
        ), None)
        if latest is None or latest.status not in {"failed", "max_iterations"}:
            return None
        code = latest.failure_code or ("max_iterations" if latest.status == "max_iterations" else "main_agent_failed")
        # Distinguish an exhausted count from other reasons the retry window closed.
        if code == "recovery_exhausted":
            terminal = next((run for run in runs if run.run_id == latest.agent_run_id), None)
            policy = getattr(terminal, "policy", None)
            if terminal is not None and policy is not None and terminal.retry_budget_used >= policy.max_retries:
                code = "recovery_budget_exhausted"
        can_end = (
            phase == "resume" and not blockers
            and all(str(run.stage) == "TERMINAL" for run in runs)
            and all(effect.state != "OPEN" for effect in effects)
        )
        return MainRunFailureView(code, main_run_failure_message(code), can_end)

    def _durable_runs(self, session_id: str) -> tuple[Any, ...]:
        reader = self._run_reader
        if reader is None:
            return ()
        return tuple(reader.runs_of_session(session_id))

    @staticmethod
    def _runs_for_turn(runs: Sequence[Any], turn: Any, turn_id: str) -> tuple[Any, ...]:
        if not runs:
            return ()
        owned = set(getattr(turn, "agent_run_ids", ()) if turn is not None else ())
        roots = {
            str(getattr(run, "root_run_id", ""))
            for run in runs
            if str(getattr(run, "run_id", "")) in owned
        }
        return tuple(
            run for run in runs
            if str(getattr(run, "turn_id", "")) == turn_id
            or str(getattr(run, "run_id", "")) in owned
            or str(getattr(run, "root_run_id", "")) in roots
            or (turn is not None and getattr(run, "task_id", None) in turn.touched_task_ids)
        )

    @staticmethod
    def _task_goals(state: Any, turn_id: str | None) -> dict[str, str]:
        if turn_id is None:
            return {
                task_id: str(task.goal)
                for task_id, task in state.tasks.items()
                if getattr(task, "goal", "")
            }
        turn = state.turns.get(turn_id)
        task_ids = set(getattr(turn, "touched_task_ids", ()) if turn else ())
        return {
            task_id: str(task.goal)
            for task_id, task in state.tasks.items()
            if task_id in task_ids and getattr(task, "goal", "")
        }

    def _effect_views(
        self,
        state: Any,
        session_id: str,
        run_by_id: Mapping[str, Any],
        task_goals: Mapping[str, str],
        *,
        turn_id: str | None,
    ) -> tuple[Any, ...]:
        from main_agent.run_human_view import HumanEffectView

        effects: list[HumanEffectView] = []
        turn = state.turns.get(turn_id or "")
        related_run_ids = set(run_by_id) | set(getattr(turn, "agent_run_ids", ()))
        reader = self._run_reader
        if reader is not None:
            records = reader.reconciliations_of_session(session_id)
            for occurrence in records:
                run = run_by_id.get(str(getattr(occurrence, "run_id", "")))
                if turn_id and str(getattr(occurrence, "run_id", "")) not in related_run_ids:
                    continue
                goal = task_goals.get(str(getattr(run, "task_id", "")), "") if run else ""
                effects.append(project_reconciliation(occurrence, run=run, task_goal=goal))
        task_ids = set(getattr(turn, "touched_task_ids", ()) if turn else ())
        for approval in state.approvals.values():
            if str(getattr(getattr(approval, "kind", None), "value", getattr(approval, "kind", ""))) != "uncertain_effect":
                continue
            if str(getattr(getattr(approval, "status", None), "value", getattr(approval, "status", ""))) != "pending":
                continue
            approval_run_id = str(getattr(approval, "agent_run_id", "") or "")
            approval_task_id = getattr(approval, "task_id", None)
            if turn_id and (approval_run_id or approval_task_id) and (
                approval_run_id not in related_run_ids and approval_task_id not in task_ids
            ):
                continue
            run = run_by_id.get(approval_run_id)
            goal = task_goals.get(str(getattr(approval, "task_id", "")), "")
            effects.append(project_inline_approval(approval, run=run, task_goal=goal))
        describe_inline = getattr(self._effects, "describe_inline", None)
        if describe_inline is not None:
            effects.extend(effect for effect in describe_inline(session_id)
                           if turn_id is None or effect.run_id in related_run_ids)
        effects.sort(key=lambda item: (item.state != "OPEN", item.reconciliation_id))
        return tuple(effects)

    def _turn_blocker_texts(
        self,
        state: Any,
        turn: Any,
        turn_id: str,
        effects: Sequence[Any],
        runs: Sequence[Any],
    ) -> tuple[str, ...]:
        blockers: list[str] = []
        task_ids = set(getattr(turn, "touched_task_ids", ()))
        for approval in state.approvals.values():
            approval_status = str(getattr(getattr(approval, "status", None), "value", getattr(approval, "status", "")))
            if approval_status != "pending":
                continue
            related = (
                getattr(approval, "agent_run_id", None) in set(getattr(turn, "agent_run_ids", ()))
                or getattr(approval, "task_id", None) in task_ids
                or not getattr(approval, "agent_run_id", None) and not getattr(approval, "task_id", None)
            )
            if related:
                if str(getattr(approval, "kind", "")) != "uncertain_effect":
                    blockers.append("有一项操作正在等待审批。")
        for effect in effects:
            if self._effect_blocks_turn(effect, runs):
                blockers.append(f"待核对：{effect.title}")
        reader = self._run_reader
        if reader is not None:
            for run in runs:
                if str(getattr(run, "stage", "")) != "WAITING":
                    continue
                waits = reader.open_waits(str(getattr(run, "run_id", "")))
                if waits:
                    blockers.append("等待子任务或后台服务完成。")
        return _unique_preserving_order(blockers)

    @staticmethod
    def _effect_blocks_turn(effect: Any, runs: Sequence[Any]) -> bool:
        """Keep explicit waits and unidentified effects at their existing host boundary."""
        if effect.state != "OPEN" or effect.reason == "INLINE_AGENT_REVIEW":
            return False
        if effect.inline or effect.reason == "REMOTE_UNCONFIRMED":
            return True
        run = next((item for item in runs if str(getattr(item, "run_id", "")) == effect.run_id), None)
        return str(getattr(run, "kind", "")) not in {"TOOL", "SUBAGENT"}

    @staticmethod
    def _recovery_phase(turn: Any, effects: Sequence[Any], runs: Sequence[Any], blockers: Sequence[str]) -> str:
        if getattr(turn, "reply_committed", False):
            return "completed"
        if any(TurnCoordinator._effect_blocks_turn(effect, runs) for effect in effects):
            return "effect"
        if any("等待审批" in item for item in blockers):
            return "approval"
        if any("等待子任务" in item for item in blockers):
            return "waiting"
        if any(str(getattr(run, "stage", "")) in {"RUNNING", "READY", "FINALIZING", "CANCELLING"} for run in runs):
            return "running"
        return "resume"

    @staticmethod
    def _recovery_message(phase: str, blockers: Sequence[str], completed: bool) -> str:
        if completed or phase == "completed":
            return "本轮已完成。"
        if phase == "running":
            return "本轮仍有执行正在运行或收尾，状态会在宿主完成后更新。"
        if phase == "stale":
            return "当前轮次已变化，请查看最新状态。"
        if blockers:
            return {
                "approval": "请先处理待审批事项，再继续本轮。",
                "effect": "请先核对外部操作结果，再决定是否继续。",
                "waiting": "正在等待子任务或后台服务完成。",
            }.get(phase, "当前轮次仍有未完成事项。")
        return "可以继续原轮次。"

    def _run_views(
        self,
        state: Any,
        turn: Any,
        turn_id: str,
        durable_runs: Sequence[Any],
        blockers: Sequence[str],
        can_resume: bool,
    ) -> tuple[Any, ...]:
        from main_agent.run_human_view import HumanRunView

        runs: list[HumanRunView] = []
        task_map = state.tasks
        message = state.messages.get(getattr(turn, "user_message_id", None))
        user_message = getattr(message, "content", None)
        for run in durable_runs:
            task = task_map.get(getattr(run, "task_id", None))
            runs.append(project_run_view(
                run,
                task=task,
                user_message=user_message,
                blockers=blockers,
                can_resume=can_resume and str(getattr(run, "kind", "")) == "MAIN_AGENT",
            ))
        known_ids = {str(getattr(run, "run_id", "")) for run in durable_runs}
        for run_id in getattr(turn, "agent_run_ids", ()):
            if str(run_id) in known_ids:
                continue
            ref = state.agent_runs.get(run_id)
            if ref is None:
                continue
            fallback = SimpleNamespace(
                run_id=ref.agent_run_id,
                kind=RunKind.MAIN_AGENT.value,
                stage="TERMINAL" if ref.status in {"completed", "failed"} else "RUNNING",
                verdict=None,
                adapter_id=ref.agent_id,
                input_json="{}",
                turn_id=ref.turn_id,
                task_id=ref.task_id,
                updated_at_us=None,
            )
            task = task_map.get(ref.task_id)
            runs.append(project_run_view(
                fallback,
                task=task,
                user_message=user_message,
                blockers=blockers,
                can_resume=can_resume,
            ))
        return tuple(runs)

    @staticmethod
    def _turn_description(state: Any, turn: Any) -> str:
        for task_id in getattr(turn, "touched_task_ids", ()):
            task = state.tasks.get(task_id)
            if task is not None and getattr(task, "goal", ""):
                return str(task.goal)
        message = state.messages.get(getattr(turn, "user_message_id", None))
        content = getattr(message, "content", "")
        if content:
            return " ".join(str(content).split())[:180]
        return str(getattr(state.session, "anchor_summary", "") or "")

    def waiting_children(self) -> tuple[str, ...]:
        """Expose internal wait progress without projecting a permission pause."""
        return self.main_executor.waiting_children() if isinstance(self.main_executor, ChildrenProgress) else ()

    async def _drive(self, session_id: str, turn_id: str, prompt: str, *,
                     reserved_sequence: int | None = None) -> TurnResult:
        """Start the next MainAgent run for an active Turn and pass its result to durable completion handling.

        Args:
            session_id: Session owning the active Turn.
            turn_id: Turn to drive.
            prompt: User or recovered prompt for this attempt.
            reserved_sequence: Sequence already reserved before a creation interruption.

        Returns:
            ``TurnResult`` from ``TurnCompletionService.finish_started``. If the reply was already committed, returns a responded result reconstructed from that stored message without starting a duplicate run.

        Raises:
            RuntimeError: A committed Turn lacks its reply message or the executor's durable Run ID differs from the deterministically requested ID.
            KeyError: Session or Turn is absent.

        Example:
            When turn ``turn-ch12`` has no committed reply, ``_drive`` chooses the primary active Task, increments its run sequence, records ``AGENT_RUN_STARTED`` if needed, then starts that exact MainAgent run."""
        state = self.store.load_state(session_id)
        turn = state.turns[turn_id]
        if turn.reply_committed:
            reply_message_id = turn.reply_message_id
            if reply_message_id is None:
                raise RuntimeError("committed Turn is missing its reply message")
            message = state.messages[reply_message_id]
            return TurnResult(session_id, turn_id, "responded", message.content, message.message_id)
        blockers = TurnBlockers.from_state(state)
        active_task_id = blockers.primary_active_task_id
        sequence = reserved_sequence if reserved_sequence is not None else len(turn.agent_run_ids) + 1
        run_id = self.main_executor.run_id(
            session_id, turn_id, prompt, sequence=sequence
        )
        if reserved_sequence is not None:
            if not turn.agent_run_ids or turn.agent_run_ids[-1] != run_id:
                raise RuntimeError("轮次已有另一项执行，无法复用原 Run。")
            active_task_id = state.agent_runs[run_id].task_id
        if run_id not in state.agent_runs:
            self.store.append(
                session_id,
                EventType.AGENT_RUN_STARTED,
                {"agent_run_id": run_id, "agent_id": "main-agent", "task_id": active_task_id},
                actor="turn-coordinator",
                turn_id=turn_id,
                task_id=active_task_id,
                agent_run_id=run_id,
            )
        durable_run_id, result = await self.main_executor.start(
            session_id,
            turn_id,
            prompt,
            active_task_id=active_task_id,
            sequence=sequence,
        )
        if durable_run_id != run_id:
            raise RuntimeError("durable MainAgent Run identity drift")
        return await self.completion.finish_started(
            session_id,
            turn_id,
            run_id,
            result,
            task_id=active_task_id,
        )

    async def _finish_resumed_main_run(
        self,
        session_id: str,
        turn_id: str,
        run_id: str,
        result: AgentResult,
        *,
        task_id: str | None,
    ) -> TurnResult:
        """Delegate the terminal or suspended result of a resumed MainAgent run to durable Turn completion.

        Args:
            session_id: Session owning the resumed run.
            turn_id: Turn that originally suspended.
            run_id: Exact MainAgent Run ID returned by continuation routing.
            result: Resumed run's ``AgentResult``.
            task_id: Associated Task ID, or ``None`` for a turn-level run.

        Returns:
            ``TurnResult`` returned by ``TurnCompletionService.finish_resumed`` after it applies blockers and reply commit rules.

        Example:
            Once an approved chapter-tool call resumes ``run-ch12-2``, this adapter sends its AgentResult and Task correlation to completion before the runtime exposes the turn outcome."""
        return await self.completion.finish_resumed(
            session_id,
            turn_id,
            run_id,
            result,
            task_id=task_id,
        )

    def _append(
        self,
        session_id: str,
        kind: EventType | str,
        payload: Mapping[str, Any],
        *,
        actor: str,
        turn_id: str | None = None,
        event_id: str | None = None,
    ) -> SessionEvent:
        """Append one semantic event with turn correlation through the durable SessionStore.

        Args:
            session_id: Session event stream receiving the event.
            kind: EventType member or serialized event kind.
            payload: Event-specific structured mapping.
            actor: Principal or host component responsible for the event.
            turn_id: Optional owning turn ID.
            event_id: Optional deterministic ID used by the store's idempotency semantics.

        Returns:
            The appended ``SessionEvent`` with the store-assigned revision/timestamp and the supplied correlation fields.

        Example:
            Submitting a new user message appends ``TURN_STARTED`` with empty payload, actor ``"turn-coordinator"``, and the new turn ID; the returned event is the durable append result."""
        return self.store.append(
            session_id, kind, payload, actor=actor, turn_id=turn_id, event_id=event_id,
        )

__all__ = ["TurnCoordinator", "TurnResult"]


def _unique_preserving_order(values: Sequence[Any]) -> tuple[str, ...]:
    """Bound blocker text to stable, duplicate-free strings for presentation."""
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value or "").split())
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return tuple(result)
