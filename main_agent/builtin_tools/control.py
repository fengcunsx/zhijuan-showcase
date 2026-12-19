"""Durable Session/Task/Artifact control-plane adapters for builtin handlers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from agent.execution import ExecutionPolicyError, bounded_text
from main_agent.acceptance import (
    AcceptanceHarness,
    AcceptanceReport,
    AcceptanceSpec,
    AcceptanceVerdict,
    CandidateEnvelope,
    content_digest,
    validate_verdict,
)
from main_agent.approval_policies import approval_policy
from main_agent.events import EventType, SessionEventDraft
from main_agent.models import TaskMode, TaskStatus, record_to_dict
from main_agent.session_store import SessionStore
from main_agent.session_mutation_receipts import SessionMutationReceipt, verify_mutation_receipt
from agent.tool_effects import VerificationState


@dataclass(frozen=True)
class ControlContext:
    """Correlation context injected into durable Session control backends.

        Attributes:
            session_id: Durable session ID, such as ``"session-novel-17"``.
            turn_id: Current turn ID, such as ``"turn-outline-50"``.
            actor: Event actor; the host uses ``"main-agent"`` for its own control events.
            agent_run_id: Optional current Agent run ID. Shape: ``str | None``; example value shape: ``None``.

        Example:
            ``ControlContext(session_id="session-novel-17", turn_id="turn-outline-50", agent_run_id="run-outline-50")``

        Args:
            session_id: ``str``; for example: ``session_id="session-novel-17"``.
            turn_id: ``str``; for example: ``turn_id="turn-outline-50"``.
            actor: ``str``; for example: ``actor="main-agent"``.
            agent_run_id: ``str | None``; for example: ``agent_run_id="run-outline-50"``.
    """
    session_id: str
    turn_id: str
    actor: str = "main-agent"
    agent_run_id: str | None = None


@dataclass(frozen=True)
class _TaskDecisionInput:
    """Carry the same validated state through acceptance planning so no branch reloads different candidate/report inputs.

    Args:
        state: Reduced SessionState at the observed event revision.
        task: Current verifying Task, including candidate/revision/acceptance spec identity.
        candidate: Exact CandidateEnvelope currently under review.
        report: AcceptanceReport whose digest/check results are bound to the decision.
        spec: AcceptanceSpec defining verdict rules, approval requirement, and revision budget.

    Example:
        The chapter-50 decision loads the verifying outline Task, its submitted candidate and report, and the matching spec into one value before validating the requested ``accept`` verdict."""

    state: Any
    task: Any
    candidate: CandidateEnvelope
    report: AcceptanceReport
    spec: AcceptanceSpec


@dataclass(frozen=True)
class _TaskDecisionPlan:
    """Hold the response projection and ordered event drafts until one revision-checked append.

    Args:
        response: Tool response metadata such as acceptance_id, awaiting-user-approval status, or service authorization status.
        drafts: Ordered SessionEventDraft tuple for the acceptance record and any Task transition.
        expected_revision: Session revision from the state used to calculate the decision; append_many compares against it.

    Example:
        For chapter-50 acceptance at revision 77, the plan carries ACCEPTANCE_RECORDED plus the appropriate TASK_ACCEPTED draft and ``expected_revision=77``; persistence appends both atomically or raises on a stale revision."""

    response: dict[str, Any]
    drafts: tuple[SessionEventDraft, ...]
    expected_revision: int


class SessionControlBackend:
    """Translate scoped built-in control operations into the current Session's semantic events and acceptance checks.

    The backend reads aggregate state through ``SessionStore`` and persists
    lifecycle changes as events correlated with its configured session/turn. It
    keeps task creation, approvals, acceptance, and artifact control in one
    session-specific surface.

    Args:
        store: Durable ``SessionStore`` used to load this session and append events.
        context: Correlation values for the owning session and current turn.
        acceptance_harness: Optional deterministic acceptance checker; defaults to
            ``AcceptanceHarness()``.
        input_revision_provider: Optional callable used to bind acceptance to
            current task input revision.
        max_results: Maximum number of rows returned by bounded list methods.
        max_goal_chars: Maximum accepted Task goal length.
        max_control_output_bytes: Maximum serialized acceptance/task control data.

    Example:
        Constructed for ``session-novel-17`` and ``turn-outline-50``, this backend creates a chapter-outline Task and records its lifecycle transitions in that Session's event stream."""

    def __init__(
        self,
        store: SessionStore,
        context: ControlContext,
        *,
        acceptance_harness: AcceptanceHarness | None = None,
        input_revision_provider=None,
        execution_view: Callable[[str], dict | None] | None = None,
        max_results: int = 100,
        max_goal_chars: int = 10_000,
        max_control_output_bytes: int = 500_000,
    ) -> None:
        """Bind the SessionStore, active turn context, acceptance harness, and response bounds.

        Args:
            store: Store that loads aggregate state and appends Session events.
            context: Current session/turn correlation context.
            acceptance_harness: Optional deterministic checker; when omitted, a new
                ``AcceptanceHarness`` is used.
            input_revision_provider: Optional current-input revision lookup used when
                acceptance evaluates a Task candidate.
            max_results: Positive upper bound for task/approval lists; defaults to 100.
            max_goal_chars: Positive maximum Task goal length; defaults to 10000.
            max_control_output_bytes: Positive serialized payload bound; defaults to
                500000 bytes.

        Returns:
            ``None``; retains the collaborators and configured bounds for later calls.

        Raises:
            ValueError: Any configured result, goal, or output limit is not positive.

        Example:
            ``backend = SessionControlBackend(store, ControlContext("session-novel-17", "turn-outline-50"), max_results=25)`` binds control operations to the chapter-50 outline turn."""
        if min(
            max_results,
            max_goal_chars,
            max_control_output_bytes,
        ) <= 0:
            raise ValueError("control result limit must be positive")
        self.store = store
        self.context = context
        self.acceptance_harness = acceptance_harness or AcceptanceHarness()
        self.input_revision_provider = input_revision_provider
        self.execution_view = execution_view
        self.max_results = max_results
        self.max_goal_chars = max_goal_chars
        self.max_control_output_bytes = max_control_output_bytes

    def session_status(self) -> dict:
        """Read the Session record and bounded IDs for active Tasks and pending approvals.

                Args:
            None.

        Returns:
                    Mapping with serialized ``session``, ``active_task_ids``, and
                    ``pending_approval_ids``. Active excludes completed, failed, and cancelled
                    Tasks; both ID lists are capped at ``max_results``.

                Example:
                    For an outline turn paused on approval, ``backend.session_status()`` returns the session's paused lifecycle record plus the still-active outline Task ID and its pending approval ID."""
        state = self.store.load_state(self.context.session_id)
        return {
            "session": record_to_dict(state.session),
            "active_task_ids": [
                item.task_id for item in state.tasks.values()
                if item.status not in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
            ][:self.max_results],
            "pending_approval_ids": [
                item.approval_id for item in state.approvals.values()
                if item.status.value == "pending"
            ][:self.max_results],
        }

    def task_create(
        self,
        goal: str,
        *,
        mode: str = "read",
        task_id: str | None = None,
        parent_task_id: str | None = None,
        dependencies: list[str] | None = None,
        required_capabilities: list[str] | None = None,
        read_set: list[dict] | None = None,
        write_set: list[dict] | None = None,
        input_revision: str | None = None,
        idempotency_key: str | None = None,
        acceptance_spec: dict | None = None,
    ) -> dict:
        """Create a durable task and append its TaskCreated event.

            Args:
                goal: Nonblank task description within ``max_goal_chars``. Shape: ``str``; example: ``goal="Summarize chapter 50 outline for tcjbf."``.
                mode: Task mode string, e.g. ``"read"``, ``"plan"``, ``"execute"``, or ``"service"``. Shape: ``str``; example: ``mode="read"``.
                task_id: Optional caller-supplied task ID; one is generated when omitted. Shape: ``str | None``; example: ``task_id=None``.
                parent_task_id: Optional parent task ID string. Shape: ``str | None``; example: ``parent_task_id=None``.
                dependencies: Optional list of task ID strings. Shape: ``list[str] | None``; example: ``dependencies=None``.
                required_capabilities: Optional list of capability ID strings. Shape: ``list[str] | None``; example: ``required_capabilities=None``.
                read_set: Optional list of resource/revision object mappings. Shape: ``list[dict] | None``; example: ``read_set=None``.
                write_set: Optional list of resource/write intent mappings. Shape: ``list[dict] | None``; example: ``write_set=None``.
                input_revision: Optional task input revision string. Shape: ``str | None``; example: ``input_revision=None``.
                idempotency_key: Required string for execute/service tasks. Shape: ``str | None``; example: ``idempotency_key=None``.
                acceptance_spec: Optional mapping of acceptance policy fields. Shape: ``dict | None``; example: ``acceptance_spec=None``.

            Returns:
                Returns a mapping with a serialized ``task`` record and the committed event ``revision``.

                Mapping with serialized ``task`` and integer event ``revision``.

            Raises:
                ExecutionPolicyError: If goal, mode/idempotency contract, or output size is invalid.

            Example:
                ``created = backend.task_create("Summarize chapter 50 outline for tcjbf.", mode="read", task_id="task-outline-50")``
        """
        if not goal.strip() or len(goal) > self.max_goal_chars:
            raise ExecutionPolicyError("invalid_task", "task goal must not be empty")
        spec = AcceptanceSpec.from_dict(acceptance_spec)
        if mode in {"execute", "service"} and not idempotency_key:
            raise ExecutionPolicyError(
                "idempotency_key_required",
                "execute/service Tasks require an idempotency key",
            )
        if len(json.dumps(spec.to_dict(), ensure_ascii=False, default=str).encode("utf-8")) > self.max_control_output_bytes:
            raise ExecutionPolicyError("task_spec_too_large", "task acceptance spec exceeds limit")
        identifier = task_id or f"task-{uuid4().hex[:16]}"
        event = self.store.append(
            self.context.session_id,
            EventType.TASK_CREATED,
            {
                "task_id": identifier,
                "created_turn_id": self.context.turn_id,
                "goal": goal,
                "mode": mode,
                "parent_task_id": parent_task_id,
                "dependencies": list(dependencies or ()),
                "required_capabilities": list(required_capabilities or ()),
                "read_set": list(read_set or ()),
                "write_set": list(write_set or ()),
                "input_revision": input_revision,
                "idempotency_key": idempotency_key,
                "acceptance_spec": spec.to_dict(),
            },
            actor=self.context.actor,
            turn_id=self.context.turn_id,
            task_id=identifier,
            agent_run_id=self.context.agent_run_id,
        )
        return {"task": record_to_dict(self.store.load_state(self.context.session_id).tasks[identifier]), "revision": event.revision}

    def task_get(self, task_id: str) -> dict:
        """Read one task record from the current session.

            Args:
                task_id: Durable task ID string, e.g. ``"task-1"``. Shape: ``str``; example: ``task_id="task-outline-50"``.

            Returns:
                Returns the serialized ``task-outline-50`` record, including its status, goal, mode, and acceptance state.

                Serialized task record dictionary.

            Raises:
                ExecutionPolicyError: If the task does not exist in this session.

            Example:
                ``task = backend.task_get("task-outline-50")``
        """
        task = self.store.load_state(self.context.session_id).tasks.get(task_id)
        if task is None:
            raise ExecutionPolicyError("task_not_found", "task does not exist in this session")
        return self._task_view(task)

    def _task_view(self, task) -> dict:
        """Join live execution on read. Never persist a second lifecycle on the Task."""
        run_id = task.current_run_id
        execution = self.execution_view(run_id) if run_id and self.execution_view else None
        return {**record_to_dict(task), "execution": execution, "has_candidate": task.has_candidate}

    def task_list(self, *, include_terminal: bool = False, limit: int = 50) -> dict:
        """List Tasks in stable creation order, optionally including terminal records.

        Args:
            include_terminal: Include completed, failed, and cancelled Tasks when true;
                defaults to false.
            limit: Positive requested count, capped at ``max_results``.

        Returns:
            Mapping with serialized ``tasks`` in ``(created_at, task_id)`` order and
            boolean ``truncated`` indicating whether additional matching Tasks were
            omitted.

        Raises:
            ExecutionPolicyError: ``limit`` is zero or negative.

        Example:
            After creating the chapter-50 outline Task, ``backend.task_list(limit=10)`` includes its serialized record while it is active; completed Tasks appear only when ``include_terminal=True``."""
        if limit <= 0:
            raise ExecutionPolicyError("invalid_limit", "task list limit must be positive")
        bound = min(limit, self.max_results)
        tasks = self.store.load_state(self.context.session_id).tasks.values()
        if not include_terminal:
            tasks = [
                task for task in tasks
                if task.status not in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
            ]
        ordered = sorted(tasks, key=lambda item: (item.created_at, item.task_id))
        return {
            "tasks": [self._task_view(item) for item in ordered[:bound]],
            "truncated": len(ordered) > bound,
        }

    def task_update(
        self, task_id: str, action: str, *, reason: str = '',
        _receipt: SessionMutationReceipt | None = None,
    ) -> dict:
        """Apply a supported ready, pause, resume, or fail transition to a task.

            Args:
                task_id: Durable task ID string. Shape: ``str``; example: ``task_id="task-outline-50"``.
                action: One of ``"ready"``, ``"pause"``, ``"resume"``, or ``"fail"``. Shape: ``str``; example: ``action="pause"``.
                reason: Optional explanation string, used for failure payloads. Shape: ``str``; example: ``reason="waiting for chapter review"``.

            Returns:
                Returns a mapping with the updated serialized ``task`` and the event ``revision``.

                Mapping with serialized updated ``task`` and integer event ``revision``.

            Raises:
                ExecutionPolicyError: If action is unsupported; reducer transition errors are
                propagated by the event store.

            Example:
                ``result = backend.task_update("task-outline-50", "pause", reason="waiting for chapter review")``
        """
        events = {
            "ready": EventType.TASK_READY,
            "pause": EventType.TASK_PAUSED,
            "resume": EventType.TASK_RESUMED,
            "fail": EventType.TASK_FAILED,
        }
        kind = events.get(action)
        if kind is None:
            raise ExecutionPolicyError("invalid_task_action", "unsupported task transition")
        payload: dict[str, Any] = {"task_id": task_id}
        if action == "fail":
            payload.update({"reason": reason, "error": {"message": reason}})
        return self._commit_task_mutation(
            task_id, kind, payload, _receipt,
            {'task_id': task_id, 'action': action, 'reason': reason},
        )

    def _commit_task_mutation(
        self, task_id: str, kind: EventType, payload: dict[str, Any],
        receipt: SessionMutationReceipt | None, arguments: dict[str, Any],
    ) -> dict:
        """Commit one mutation event and reconstruct its immutable result receipt."""
        if receipt is not None:
            if receipt.arguments_digest != content_digest(arguments):
                raise ValueError('Session mutation receipt does not match arguments')
            finding = verify_mutation_receipt(self.store, self.context.session_id, receipt, task_id)
            if finding.state is VerificationState.DONE:
                assert finding.result is not None
                return dict(finding.result)
            if finding.state is VerificationState.UNKNOWN:
                raise ValueError('Session mutation identity already binds another intent')
            payload = {**payload, '_tool_receipt': record_to_dict(receipt)}
        event = self.store.append(
            self.context.session_id,
            kind,
            payload,
            actor=self.context.actor,
            turn_id=self.context.turn_id,
            task_id=task_id,
            agent_run_id=receipt.run_id if receipt else self.context.agent_run_id,
            tool_call_id=receipt.tool_call_id if receipt else None,
            event_id=receipt.event_id if receipt else None,
        )
        if receipt is not None:
            finding = verify_mutation_receipt(
                self.store, self.context.session_id, receipt, task_id,
            )
            assert finding.state is VerificationState.DONE and finding.result is not None
            return dict(finding.result)
        return {"task": record_to_dict(self.store.load_state(self.context.session_id).tasks[task_id]),
                "revision": event.revision}

    def task_cancel(
        self, task_id: str, *, reason: str = '',
        _receipt: SessionMutationReceipt | None = None,
    ) -> dict:
        """Append a cancellation event for the identified task.

            Args:
                task_id: Durable task ID in the current session.
                reason: Cancellation explanation stored in the event.
                _receipt: Trusted dispatcher identity, never model-supplied. The
                    receipt and mutation share one event transaction; replay
                    returns the exact original revision's response.

            Returns:
                Returns a mapping with the cancelled serialized ``task`` and its event ``revision``.

                Mapping with serialized cancelled ``task`` and event ``revision``.

            Example:
                ``result = backend.task_cancel("task-outline-50", reason="outline request withdrawn")``
        """
        return self._commit_task_mutation(
            task_id, EventType.TASK_CANCELLED,
            {'task_id': task_id, 'reason': reason}, _receipt,
            {'task_id': task_id, 'reason': reason},
        )

    def approval_list(self, *, limit: int = 50) -> dict:
        """List approval records ordered by request time.

        Args:
            limit: Positive requested count, capped at ``max_results``; defaults to 50.

        Returns:
            Mapping with serialized ``approvals`` and boolean ``truncated``. The list
            is sorted by ``requested_at`` before applying the bound.

        Raises:
            ExecutionPolicyError: ``limit`` is zero or negative.

        Example:
            While the chapter-50 outline write waits for user approval, ``backend.approval_list(limit=20)`` includes that pending request in request-time order and reports truncation if more records remain."""
        if limit <= 0:
            raise ExecutionPolicyError("invalid_limit", "approval list limit must be positive")
        bound = min(limit, self.max_results)
        approvals = self.store.load_state(self.context.session_id).approvals.values()
        ordered = sorted(approvals, key=lambda item: item.requested_at)
        return {
            "approvals": [record_to_dict(item) for item in ordered[:bound]],
            "truncated": len(ordered) > bound,
        }

    def task_verify(self, task_id: str) -> dict:
        """Run deterministic acceptance checks for the task's current candidate.

            Args:
                task_id: ID of a task currently in verifying state. Shape: ``str``; example: ``task_id="task-outline-50"``.

            Returns:
                Returns the serialized acceptance report and digest-bound decision fields for the current candidate.

                Mapping containing the serialized acceptance report and its digest-bound
                identity/decision fields as produced by the implementation.

            Raises:
                ExecutionPolicyError: If task has no current candidate or candidate binding
                is invalid.

            Example:
                ``report = backend.task_verify("task-outline-50")``
        """
        task = self._verifying_task(task_id)
        candidate = self._candidate(task)
        state = self.store.load_state(self.context.session_id)
        report = self.acceptance_harness.verify(
            AcceptanceSpec.from_dict(task.acceptance_spec),
            candidate,
            artifacts=state.artifacts,
            current_input_revision=(
                self.input_revision_provider(task)
                if self.input_revision_provider is not None
                else None
            ),
            expected_input_revision=task.input_revision,
        )
        return {"report": report.to_dict(), "harness_report_digest": report.digest}

    def validate_model_decision(self, task_id: str) -> None:
        """Reserve declared executor review decisions for their mailbox authority.

        Args:
            task_id: Task addressed by a model task.decide call.

        Returns:
            None for generic legacy Tasks whose acceptance API remains available.

        Raises:
            ExecutionPolicyError: A host chapter declares executor review authority;
                the model must use request_approval or reply instead.

        Transactions:
            Read only; runs before permission/effect preparation and writes nothing.
        """
        declared = any(event.event_type == EventType.TASK_CREATED
            and event.actor == 'chapter-draft-host' and event.payload.get('chapter_draft', {}).get('review_authority')
            for event in self.store.events(self.context.session_id, task_id=task_id))
        if declared:
            raise ExecutionPolicyError('chapter_review_use_mailbox',
                'This chapter executor is waiting for review. Use task.request_approval to ask the user, approval is delivered automatically. For a MainAgent return use agent.reply(revise); do not use task.decide to spend or bypass user revision budgets.')

    def task_request_approval(self, task_id: str) -> dict:
        """Record host acceptance evidence and request exact candidate review.

        Args:
            task_id: Verifying Task whose immutable policy requires user approval.

        Returns:
            Approval identity, status and candidate digest. A matching approval
            is reused; no second business approval is created for that digest.
            The MainAgent tool binding converts a pending result to a HUMAN wait.

        Raises:
            ExecutionPolicyError: The Task is not verifying, approval is not
                required, or the host harness cannot accept this candidate.
            Exception: Event CAS/storage errors propagate; committed events remain
                replayable under their stable identities.

        Transactions:
            task_decide owns the acceptance/request CAS batch. This method never
            answers a wait, commits a chapter, or records a user decision.
        """
        task = self._verifying_task(task_id)
        spec = AcceptanceSpec.from_dict(task.acceptance_spec)
        if not spec.user_approval_required:
            raise ExecutionPolicyError(
                "approval_not_required", "Task acceptance does not require user approval"
            )
        candidate = self._candidate(task)
        state = self.store.load_state(self.context.session_id)
        existing = next((
            approval for approval in state.approvals.values()
            if approval_policy(approval.kind).binds_task_acceptance
            and approval.task_id == task_id
            and approval.identity.subject_digest == candidate.digest
        ), None)
        if existing is not None:
            return {
                "approval_id": existing.approval_id,
                "status": existing.status.value,
                "candidate_digest": candidate.digest,
            }
        report = self.task_verify(task_id)
        outcome = self.task_decide(task_id, "accept", "Request exact user candidate review",
            spec.digest, candidate.digest, report["harness_report_digest"])
        return {"approval_id": outcome["approval_id"], "status": "pending", "candidate_digest": candidate.digest}

    def _acceptance_approval(
        self,
        task_id: str,
        candidate: CandidateEnvelope,
        spec: AcceptanceSpec,
    ) -> tuple[dict, SessionEventDraft]:
        """Build the approval response and its idempotent event draft.

            Args:
                task_id: Verifying Task associated with the candidate. Shape: ``str``; example: ``task_id="task-outline-50"``.
                candidate: Exact candidate whose digest is being approved. Shape: ``CandidateEnvelope``; example: ``candidate=current_candidate``.
                spec: Acceptance policy used to bind the approval identity. Shape: ``AcceptanceSpec``; example: ``spec=acceptance_spec``.

            Returns:
                Returns ``(response, draft)`` where ``response`` carries the requested approval identity and ``draft`` is the matching ``ApprovalRequested`` event.

                A response mapping and the event draft that requests approval.

            Example:
                ``response, event_draft = backend._acceptance_approval("task-outline-50", current_candidate, acceptance_spec)``
        """
        approval_id = f"approval-accept-{task_id}-{candidate.digest[:20]}"
        identity_payload = {
            "capability_id": "task.accept",
            "tool_view_id": f"acceptance:{spec.digest}",
            "arguments_digest": content_digest({
                "task_id": task_id, "candidate_digest": candidate.digest,
            }),
            "assessment_fingerprint": content_digest({
                "kind": "acceptance", "task_id": task_id,
                "acceptance_spec_digest": spec.digest,
                "candidate_digest": candidate.digest,
            }),
            "resource_scope": [f"task:{task_id}"],
            "subject_digest": candidate.digest,
        }
        return (
            {
                "approval_id": approval_id,
                "status": "pending",
                "candidate_digest": candidate.digest,
            },
            SessionEventDraft(
                EventType.APPROVAL_REQUESTED,
                {
                "approval_id": approval_id,
                "kind": "acceptance",
                "identity": identity_payload,
                "risk_summary": "Accept the exact digest-bound Task candidate",
                "task_id": task_id,
                },
                self.context.actor,
                event_id=f"approval-requested:{approval_id}",
                turn_id=self.context.turn_id,
                task_id=task_id,
                agent_run_id=self.context.agent_run_id,
            ),
        )

    def _load_task_decision_input(
        self,
        task_id: str,
        harness_report_digest: str,
    ) -> _TaskDecisionInput:
        """Load and validate the current candidate and harness report.

            Args:
                task_id: Verifying Task whose candidate is being decided. Shape: ``str``; example: ``task_id="task-outline-50"``.
                harness_report_digest: Digest supplied by the caller. Shape: ``str``; example: ``harness_report_digest=report_digest``.

            Returns:
                Returns ``_TaskDecisionInput`` containing the current Task record, digest-checked candidate, harness report, and acceptance specification.

                Durable Task state plus the reconstructed candidate, report, and
                acceptance specification.

            Raises:
                ExecutionPolicyError: If the Task is not verifying or its report is
                stale.

            Example:
                ``decision_input = backend._load_task_decision_input(task_id="task-outline-50", harness_report_digest=report_digest)``
        """
        state = self.store.load_state(self.context.session_id)
        task = state.tasks.get(task_id)
        if task is None or not task.has_candidate:
            raise ExecutionPolicyError(
                "task_not_verifying", "Task has no current candidate"
            )
        candidate = self._candidate(task)
        verification = self.task_verify(task_id)
        report = AcceptanceReport(**{
            **verification["report"],
            "checks": tuple(verification["report"]["checks"]),
        })
        if harness_report_digest != report.digest:
            raise ExecutionPolicyError(
                "stale_acceptance_report", "harness report changed"
            )
        spec = AcceptanceSpec.from_dict(task.acceptance_spec)
        return _TaskDecisionInput(
            state=state,
            task=task,
            candidate=candidate,
            report=report,
            spec=spec,
        )

    def _validate_task_decision(
        self,
        inputs: _TaskDecisionInput,
        *,
        task_id: str,
        decision: str,
        reason: str,
        acceptance_spec_digest: str,
        candidate_digest: str,
        harness_report_digest: str,
        remaining_risks: list[str] | None,
    ) -> tuple[AcceptanceVerdict, str]:
        """Validate the requested semantic verdict and map its durable state.

            Args:
                inputs: Current Task, candidate, report, and acceptance spec. Shape: ``_TaskDecisionInput``; example: ``inputs=decision_input``.
                task_id: Stable Task identity supplied by the caller. Shape: ``str``; example: ``task_id="task-outline-50"``.
                decision: Requested semantic acceptance decision. Shape: ``str``; example: ``decision="accept"``.
                reason: Human- or evaluator-provided rationale. Shape: ``str``; example: ``reason="All required chapter-50 outline checks passed."``.
                acceptance_spec_digest: Digest of the policy being used. Shape: ``str``; example: ``acceptance_spec_digest=spec_digest``.
                candidate_digest: Digest of the candidate being decided. Shape: ``str``; example: ``candidate_digest=candidate_digest``.
                harness_report_digest: Digest of the report being decided. Shape: ``str``; example: ``harness_report_digest=report_digest``.
                remaining_risks: Risks retained with the verdict. Shape: ``list[str] | None``; example: ``remaining_risks=None``.

            Returns:
                Returns ``(AcceptanceVerdict, durable_decision)`` for the supplied, digest-matched candidate and report.

                A validated ``AcceptanceVerdict`` and its durable decision value.

            Raises:
                ExecutionPolicyError: If semantic validation rejects the verdict.
                ValueError: If the verdict decision identity is malformed.

            Example:
                ``verdict, durable_decision = backend._validate_task_decision(inputs=decision_input, task_id="task-outline-50", decision="accept", reason="All required chapter-50 outline checks passed.", acceptance_spec_digest=spec_digest, candidate_digest=candidate_digest, harness_report_digest=report_digest, remaining_risks=[])``
        """
        verdict = AcceptanceVerdict(
            task_id=task_id,
            acceptance_spec_digest=acceptance_spec_digest,
            candidate_digest=candidate_digest,
            harness_report_digest=harness_report_digest,
            decision=decision,
            reason=reason,
            remaining_risks=tuple(remaining_risks or ()),
        )
        try:
            validate_verdict(
                inputs.spec,
                inputs.candidate,
                inputs.report,
                verdict,
            )
        except ValueError as exc:
            raise ExecutionPolicyError("acceptance_rejected", str(exc)) from exc
        durable_decision = {
            "accept": "accepted",
            "needs_revision": "needs_revision",
            "reject": "rejected",
            "escalate": "rejected",
        }[decision]
        return verdict, durable_decision

    def _plan_task_decision(
        self,
        inputs: _TaskDecisionInput,
        *,
        task_id: str,
        verdict: AcceptanceVerdict,
        durable_decision: str,
        reason: str,
        harness_report_digest: str,
    ) -> _TaskDecisionPlan:
        """Build acceptance metadata and the semantic Session event batch for the validated verdict.

        Args:
            inputs: Consistent validated Session state, Task, candidate, harness report, and acceptance spec.
            task_id: Stable Task ID used for event correlation.
            verdict: AcceptanceVerdict selected by domain validation, such as accept, needs_revision, reject, or escalate.
            durable_decision: Session event decision string normalized from the requested verdict.
            reason: Decision rationale stored in ACCEPTANCE_RECORDED and relevant Task transition.
            harness_report_digest: Digest identifying the exact harness report being recorded.

        Returns:
            _TaskDecisionPlan containing response metadata, ordered ACCEPTANCE_RECORDED plus optional transition drafts, and the exact session revision used to build them.

        Example:
            For an accepted chapter-50 outline, the plan response includes an acceptance_id and drafts an acceptance record plus either TASK_ACCEPTED, a user approval request, or service authorization branch according to the Task spec."""
        acceptance_id = f"acceptance-{harness_report_digest[:20]}-{inputs.task.revision_count}"
        common = {
            "turn_id": self.context.turn_id,
            "task_id": task_id,
            "agent_run_id": self.context.agent_run_id,
        }
        drafts = [
            SessionEventDraft(
                EventType.ACCEPTANCE_RECORDED,
                {
                    "acceptance_id": acceptance_id,
                    "decision": durable_decision,
                    "acceptance_spec_digest": inputs.spec.digest,
                    "candidate_digest": inputs.candidate.digest,
                    "harness_report": inputs.report.to_dict(),
                    "harness_report_digest": inputs.report.digest,
                    "checks": [dict(item) for item in inputs.report.checks],
                    "reason": reason,
                },
                "acceptance-coordinator",
                event_id=f"acceptance-recorded:{self.context.session_id}:{acceptance_id}",
                **common,
            )
        ]
        existing_acceptance = inputs.state.acceptances.get(acceptance_id)
        if existing_acceptance is not None:
            if (existing_acceptance.decision.value != durable_decision
                    or existing_acceptance.candidate_digest != inputs.candidate.digest
                    or existing_acceptance.harness_report_digest != inputs.report.digest):
                raise ExecutionPolicyError('acceptance_already_recorded',
                    'This exact report already has a different verdict; inspect task.get and request user review instead of replacing host evidence.')
            drafts = []
        response: dict[str, Any] = {"acceptance_id": acceptance_id}
        if verdict.decision == "accept":
            updates, next_draft = self._accepted_task_transition(
                inputs.state,
                inputs.task,
                inputs.candidate,
                inputs.spec,
                task_id,
                acceptance_id,
                common,
            )
            response.update(updates)
            if next_draft is not None:
                drafts.append(next_draft)
        elif verdict.decision == "needs_revision" and inputs.task.revision_count < inputs.spec.max_revisions:
            drafts.append(self._revision_transition(
                inputs.task,
                inputs.candidate,
                inputs.spec,
                inputs.report,
                reason,
                acceptance_id,
                common,
            ))
        else:
            drafts.append(self._escalation_transition(
                verdict.decision,
                inputs.report,
                reason,
                acceptance_id,
                common,
            ))
        return _TaskDecisionPlan(
            response=response,
            drafts=tuple(drafts),
            expected_revision=inputs.state.session.event_revision,
        )

    def _persist_task_decision(self, plan: _TaskDecisionPlan) -> None:
        """Append the planned acceptance batch at one Session revision.

            Args:
                plan: Event drafts and expected revision prepared by the domain Shape: ``_TaskDecisionPlan``; example: ``plan=decision_plan``.
                decision phase.

            Returns:
                Returns ``None`` after appending the acceptance and Task transition events in one revision-checked ``append_many`` transaction.

                None. All acceptance and Task transition events share one atomic
                ``append_many`` operation.

            Example:
                ``backend._persist_task_decision(decision_plan)``
        """
        self.store.append_many(
            self.context.session_id,
            plan.drafts,
            expected_revision=plan.expected_revision,
        )

    def _restore_task_decision_result(
        self,
        task_id: str,
        plan: _TaskDecisionPlan,
    ) -> dict:
        """Project the committed Task state into the public Tool result.

            Args:
                task_id: Task whose post-append projection should be returned. Shape: ``str``; example: ``task_id="task-outline-50"``.
                plan: Persisted response metadata for the decision. Shape: ``_TaskDecisionPlan``; example: ``plan=decision_plan``.

            Returns:
                Returns the approval/acceptance response metadata with the Task record reloaded after the commit.

                The original acceptance response with the refreshed Task record.

            Example:
                ``result = backend._restore_task_decision_result(task_id="task-outline-50", plan=decision_plan)``
        """
        response = dict(plan.response)
        response["task"] = record_to_dict(self.store.load_state(self.context.session_id).tasks[task_id])
        return response

    def task_decide(
        self,
        task_id: str,
        decision: str,
        reason: str,
        acceptance_spec_digest: str,
        candidate_digest: str,
        harness_report_digest: str,
        *,
        remaining_risks: list[str] | None = None,
    ) -> dict:
        """Record an acceptance verdict and advance the Task atomically.

            Args:
                task_id: Verifying Task whose candidate was checked. Shape: ``str``; example: ``task_id="task-outline-50"``.
                decision: Acceptance decision such as ``accept`` or ``reject``. Shape: ``str``; example: ``decision="accept"``.
                reason: Human- or evaluator-provided rationale for the decision. Shape: ``str``; example: ``reason="All required chapter-50 outline checks passed."``.
                acceptance_spec_digest: Digest of the policy used for verification. Shape: ``str``; example: ``acceptance_spec_digest=spec_digest``.
                candidate_digest: Digest of the candidate being decided. Shape: ``str``; example: ``candidate_digest=candidate_digest``.
                harness_report_digest: Digest of the current acceptance report. Shape: ``str``; example: ``harness_report_digest=report_digest``.
                remaining_risks: Optional risks retained with the verdict. Shape: ``list[str] | None``; example: ``remaining_risks=None``.

            Returns:
                Returns a mapping with the acceptance response, committed event revision, and refreshed Task record.

                The updated Task projection and acceptance identifier, with approval
                status when the decision is waiting for the user.

            Raises:
                ExecutionPolicyError: If the Task, report, candidate, or verdict
                does not match the current durable acceptance state.

            Example:
                ``result = backend.task_decide(task_id="task-outline-50", decision="accept", reason="Required outline checks passed.", acceptance_spec_digest=spec.digest, candidate_digest=candidate.digest, harness_report_digest=report.digest, remaining_risks=["Scene 4 still needs a continuity review."])``
        """
        plan = self.plan_task_decision(task_id=task_id, decision=decision, reason=reason,
            acceptance_spec_digest=acceptance_spec_digest, candidate_digest=candidate_digest,
            harness_report_digest=harness_report_digest, remaining_risks=remaining_risks)
        self._persist_task_decision(plan)
        return self._restore_task_decision_result(task_id, plan)

    def plan_task_decision(self, *, task_id: str, decision: str, reason: str,
                           acceptance_spec_digest: str, candidate_digest: str,
                           harness_report_digest: str, remaining_risks: list[str] | None = None) -> _TaskDecisionPlan:
        """Validate and plan one atomic acceptance write, without appending events.

        Execution and recovery capture use this same plan, so verification checks
        exact stable event IDs and payloads rather than guessing from Task status.
        The caller still owns the eventual CAS append transaction.
        """
        inputs = self._load_task_decision_input(
            task_id,
            harness_report_digest,
        )
        verdict, durable_decision = self._validate_task_decision(
            inputs,
            task_id=task_id,
            decision=decision,
            reason=reason,
            acceptance_spec_digest=acceptance_spec_digest,
            candidate_digest=candidate_digest,
            harness_report_digest=harness_report_digest,
            remaining_risks=remaining_risks,
        )
        plan = self._plan_task_decision(
            inputs,
            task_id=task_id,
            verdict=verdict,
            durable_decision=durable_decision,
            reason=reason,
            harness_report_digest=harness_report_digest,
        )
        return plan

    def _accepted_task_transition(
        self,
        state,
        task,
        candidate: CandidateEnvelope,
        spec: AcceptanceSpec,
        task_id: str,
        acceptance_id: str,
        common: dict,
    ) -> tuple[dict, SessionEventDraft | None]:
        """Select the approval, service-authorization, or Task-accepted branch after an accept verdict.

        Args:
            state: Current reduced Session state used to find a matching existing task-acceptance approval.
            task: Verifying Task whose mode determines whether service dispatch is authorized.
            candidate: Accepted CandidateEnvelope whose digest binds any approval.
            spec: AcceptanceSpec, including whether human approval is required.
            task_id: Task identity correlated to the approval/accepted event.
            acceptance_id: Stable acceptance record ID used for the Task event ID.
            common: Shared turn/task/parent-Run correlation fields for the SessionEventDraft.

        Returns:
            Pair of response metadata and optional SessionEventDraft. An existing unapproved matching approval returns awaiting_user_approval with no new draft; service Tasks return service_authorized without a TaskAccepted draft; ordinary accepted Tasks return an empty response and TASK_ACCEPTED draft.

        Example:
            For task ``task-outline-50`` in a session requiring human acceptance, the first call returns ``status="awaiting_user_approval"`` plus an approval draft bound to the candidate digest; once that same approval is approved, the branch can return a TASK_ACCEPTED draft."""
        if spec.user_approval_required:
            existing = next((
                approval for approval in state.approvals.values()
                if approval_policy(approval.kind).binds_task_acceptance
                and approval.task_id == task_id
                and approval.identity.subject_digest == candidate.digest
            ), None)
            if existing is not None and existing.status.value != "approved":
                return ({
                    "approval_id": existing.approval_id,
                    "candidate_digest": candidate.digest,
                    "status": "awaiting_user_approval",
                }, None)
            if existing is None:
                response, draft = self._acceptance_approval(task_id, candidate, spec)
                return ({**response, "status": "awaiting_user_approval"}, draft)
        if task.mode == TaskMode.SERVICE:
            return {"status": "service_authorized"}, None
        return ({}, SessionEventDraft(
            EventType.TASK_ACCEPTED,
            {},
            "acceptance-coordinator",
            event_id=f"task-accepted:{self.context.session_id}:{acceptance_id}",
            **common,
        ))

    def _revision_transition(
        self,
        task,
        candidate: CandidateEnvelope,
        spec: AcceptanceSpec,
        report: AcceptanceReport,
        reason: str,
        acceptance_id: str,
        common: dict,
    ) -> SessionEventDraft:
        """Build the TaskRevisionRequested draft for a needs_revision verdict within the remaining revision budget.

        Args:
            task: Verifying Task whose revision_count determines the remaining budget.
            candidate: CandidateEnvelope being revised; its digest is retained in the event.
            spec: AcceptanceSpec setting maximum revisions.
            report: AcceptanceReport whose failed check IDs and classification explain the requested revision.
            reason: Human/evaluator rationale attached to feedback.
            acceptance_id: Stable ID used to derive the event ID.
            common: Shared turn/task/agent-run event correlation mapping.

        Returns:
            SessionEventDraft of type TASK_REVISION_REQUESTED containing candidate_digest and feedback with failed_check_ids, reason, remaining_revision_budget, and report classification/fallback.

        Example:
            If chapter-50's outline report fails its continuity check and one revision remains, the draft identifies that failed check and sets remaining_revision_budget to zero."""
        return SessionEventDraft(
            EventType.TASK_REVISION_REQUESTED,
            {
                "candidate_digest": candidate.digest,
                "feedback": {
                    "failed_check_ids": [
                        item["check_id"] for item in report.checks if not item["passed"]
                    ],
                    "reason": reason,
                    "remaining_revision_budget": spec.max_revisions - task.revision_count - 1,
                    "classification": report.classification or "semantic_revision",
                },
            },
            "acceptance-coordinator",
            event_id=f"task-revision:{self.context.session_id}:{acceptance_id}",
            **common,
        )

    def _escalation_transition(
        self,
        decision: str,
        report: AcceptanceReport,
        reason: str,
        acceptance_id: str,
        common: dict,
    ) -> SessionEventDraft:
        """Build a TaskEscalated draft for a rejection or exhausted revision request.

        Args:
            decision: Validated verdict string used to choose fallback classification when the report has none.
            report: AcceptanceReport supplying an explicit escalation classification when present.
            reason: Decision rationale persisted in the Task escalation payload.
            acceptance_id: Stable decision identity used to derive event ID.
            common: Shared Session event correlation fields.

        Returns:
            TASK_ESCALATED SessionEventDraft with classification from the report, otherwise ``revision_exhausted`` for exhausted needs_revision or the decision string for rejection/escalation.

        Example:
            Rejecting the chapter-50 outline with reason ``"Missing the required reveal"`` and no report classification creates a draft classified ``rejected`` with that reason."""
        classification = report.classification or (
            "revision_exhausted" if decision == "needs_revision" else decision
        )
        return SessionEventDraft(
            EventType.TASK_ESCALATED,
            {"classification": classification, "reason": reason},
            "acceptance-coordinator",
            event_id=f"task-escalated:{self.context.session_id}:{acceptance_id}",
            **common,
        )

    def _append_task(self, kind, task_id, *, actor, payload=None, agent_run_id=None):
        """Append one Session event with the backend's session and turn correlation fields.

        Args:
            kind: Semantic ``EventType`` to reduce, such as ``TASK_READY``.
            task_id: Task ID attached to the event for replay and projection.
            actor: Event actor string recorded by ``SessionStore``.
            payload: Optional event-body mapping; copied to a plain dictionary, default
                empty.
            agent_run_id: Optional child Agent Run ID; defaults to the configured
                context's Agent Run ID.

        Returns:
            ``SessionEvent`` created by the store, including its assigned event ID and
            revision.

        Example:
            ``event = backend._append_task(EventType.TASK_READY, "task-outline-50", actor="main-agent", payload={"task_id": "task-outline-50"})`` appends a ready transition correlated to the current outline turn."""
        return self.store.append(
            self.context.session_id, kind, dict(payload or {}), actor=actor,
            turn_id=self.context.turn_id, task_id=task_id,
            agent_run_id=agent_run_id or self.context.agent_run_id,
        )

    def _verifying_task(self, task_id):
        """Load a Task from the current Session and require a candidate-verification state.

        Args:
            task_id: Durable Task ID in the backend's configured Session.

        Returns:
            Current ``TaskRecord`` when it has a current candidate.

        Raises:
            ExecutionPolicyError: The Task is absent or is not currently verifying.

        Example:
            After the outline worker submits a candidate, ``backend._verifying_task("task-outline-50")`` returns that Task before deterministic acceptance checks run."""
        task = self.store.load_state(self.context.session_id).tasks.get(task_id)
        if task is None or not task.has_candidate:
            raise ExecutionPolicyError("task_not_verifying", "Task has no current candidate")
        return task

    @staticmethod
    def _candidate(task):
        """Reconstruct a Task's CandidateEnvelope and verify it still matches the stored digest.

        Args:
            task: TaskRecord containing serialized candidate fields and
                ``candidate_digest``.

        Returns:
            Validated ``CandidateEnvelope`` with tuple-valued artifact IDs, claimed
            checks, and remaining risks restored from the stored mapping.

        Raises:
            KeyError: Required envelope fields are missing from ``task.candidate``.
            ExecutionPolicyError: The reconstructed canonical candidate digest differs
                from the digest persisted on the Task.
            TypeError or ValueError: CandidateEnvelope field validation fails.

        Example:
            ``candidate = SessionControlBackend._candidate(verifying_task)`` admits the exact chapter-outline candidate to acceptance validation; a changed result body fails the digest check."""
        value = dict(task.candidate or {})
        candidate = CandidateEnvelope(
            task_id=value["task_id"],
            task_brief_digest=value["task_brief_digest"],
            acceptance_spec_digest=value["acceptance_spec_digest"],
            result=value["result"],
            artifact_ids=tuple(value.get("artifact_ids", ())),
            claimed_checks=tuple(value.get("claimed_checks", ())),
            self_assessment=value.get("self_assessment", {}),
            remaining_risks=tuple(value.get("remaining_risks", ())),
        )
        if candidate.digest != task.candidate_digest:
            raise ExecutionPolicyError("candidate_digest_mismatch", "candidate identity changed")
        return candidate

class ArtifactBackend:
    """Content-addressed workspace artifacts with bounded bodies and Session refs.

        Args:
            workspace_root: ``str | Path``; Shape: ``str | Path``; example: ``workspace_root=workspace_root``.
            store: ``SessionStore | None``; Shape: ``SessionStore | None``; example: ``store=None``.
            context: ``ControlContext | Callable[[], ControlContext] | None``; Shape: ``ControlContext | Callable[[], ControlContext] | None``; example: ``context=None``.
            max_artifact_bytes: ``int``; Shape: ``int``; example: ``max_artifact_bytes=2000000``.
            max_results: ``int``; Shape: ``int``; example: ``max_results=100``.

        Example:
            ``artifacts = ArtifactBackend(workspace_root=Path("workspace/tcjbf"), store=session_store, context=lambda: control_context, max_artifact_bytes=2_000_000, max_results=100)``
    """

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        store: SessionStore | None = None,
        context: ControlContext | Callable[[], ControlContext] | None = None,
        max_artifact_bytes: int = 2_000_000,
        max_results: int = 100,
    ) -> None:
        """Configure content-addressed artifact storage below a workspace root.

            Args:
                workspace_root: Existing workspace directory path. Shape: ``str | Path``; example: ``workspace_root=workspace_root``.
                store: Optional SessionStore for publishing artifact references. Shape: ``SessionStore | None``; example: ``store=None``.
                context: Optional context value or callable returning ``ControlContext``; Shape: ``ControlContext | Callable[[], ControlContext] | None``; example: ``context=None``.
                must be supplied together with ``store``.
                max_artifact_bytes: Positive maximum UTF-8 body size; defaults to 2000000. Shape: ``int``; example: ``max_artifact_bytes=2000000``.
                max_results: Positive artifact listing cap; defaults to 100. Shape: ``int``; example: ``max_results=100``.

            Returns:
                Returns ``None`` after binding the store, context, acceptance harness, and configured size limits.

                ``None``.

            Raises:
                ValueError: If workspace/limits are invalid or only one of store/context is supplied.

            Example:
                ``backend = ArtifactBackend(workspace_root, store=store, context=context)``
        """
        root = Path(workspace_root).resolve()
        if not root.is_dir() or min(max_artifact_bytes, max_results) <= 0:
            raise ValueError("artifact backend requires a workspace and positive limit")
        if bool(store) != bool(context):
            raise ValueError("store and context must be provided together")
        self.workspace_root = root
        self.root = root / ".novelagi" / "artifacts"
        self.store = store
        self.context = context
        self.max_artifact_bytes = max_artifact_bytes
        self.max_results = max_results

    def _context(self) -> ControlContext | None:
        """Resolve the artifact backend's configured control context, evaluating a provider when supplied.

                Args:
            None.

        Returns:
                    The ``ControlContext`` returned by a callable or stored directly, or
                    ``None`` when the backend is configured without a Session reference.

                Example:
                    A backend with ``context=lambda: current_control_context`` returns the current turn's ``ControlContext``; a workspace-only backend constructed with ``context=None`` returns ``None`` and uses the filesystem artifact index."""
        return self.context() if callable(self.context) else self.context

    def prepare_effect(self, operation, arguments):
        """Capture the content-addressed artifact intent without publishing it."""
        raw = arguments["content"].encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        identifier = arguments.get("artifact_id") or f"artifact-{digest[:20]}"
        if not identifier.replace("-", "").replace("_", "").isalnum():
            raise ExecutionPolicyError("invalid_artifact_id", "artifact ID contains unsafe characters")
        target = self.root / f"{identifier}.txt"
        return {"artifact_id": identifier, "digest": digest,
                "before": hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else None}

    def verify_effect(self, snapshot):
        """Require both durable body and metadata; half-published artifacts wait."""
        from agent.tool_effects import EffectVerification, VerificationState
        identifier = snapshot["artifact_id"]
        target = self.root / f"{identifier}.txt"
        digest = hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else None
        if digest == snapshot["digest"]:
            try:
                metadata = self._metadata(identifier)
            except (KeyError, ExecutionPolicyError):
                return EffectVerification(VerificationState.UNKNOWN)
            if metadata.get("digest") == digest:
                return EffectVerification(VerificationState.DONE, metadata)
        return EffectVerification(VerificationState.NOT_DONE if digest == snapshot["before"] else VerificationState.UNKNOWN)

    def publish(
        self,
        content: str,
        *,
        kind: str,
        mime_type: str = "text/plain",
        summary: str = "",
        artifact_id: str | None = None,
        producer_task_id: str | None = None,
        scope: list[str] | None = None,
        supersedes: str | None = None,
    ) -> dict:
        """Store a content-addressed artifact and optionally publish its Session reference.

            Args:
                content: UTF-8 text body string. Shape: ``str``; example: ``content="Outline: Lin finds the brass key in ch.00050."``.
                kind: Nonblank artifact kind string, e.g. ``"report"``. Shape: ``str``; example: ``kind="chapter-outline"``.
                mime_type: Media type string; defaults to ``"text/plain"``. Shape: ``str``; example: ``mime_type="text/markdown"``.
                summary: Human-readable summary, stored up to 2000 characters. Shape: ``str``; example: ``summary="Chapter 50 outline with the brass-key reveal."``.
                artifact_id: Optional safe stable ID; generated from content digest when omitted. Shape: ``str | None``; example: ``artifact_id=None``.
                producer_task_id: Optional task ID string for event correlation. Shape: ``str | None``; example: ``producer_task_id=None``.
                scope: Optional list of scope strings. Shape: ``list[str] | None``; example: ``scope=None``.
                supersedes: Optional prior artifact ID string. Shape: ``str | None``; example: ``supersedes=None``.

            Returns:
                Returns metadata containing the content-derived digest, artifact ID, workspace-relative reference, byte size, and optional Session revision.

                Mapping with artifact ID, digest, workspace-relative storage reference, MIME
                type, byte size, summary, scope, and supersedes; may include revision.

            Raises:
                ExecutionPolicyError: If kind/body/ID is invalid or a stable ID conflicts with
                different content.

            Example:
                ``artifact = backend.publish("# Chapter 50 outline\\n\\nLin finds the brass key.", kind="chapter-outline", mime_type="text/markdown", summary="Brass-key reveal")``
        """
        raw = content.encode("utf-8")
        if not kind.strip() or len(raw) > self.max_artifact_bytes:
            raise ExecutionPolicyError("invalid_artifact", "artifact kind is missing or content exceeds limit")
        digest = hashlib.sha256(raw).hexdigest()
        identifier = artifact_id or f"artifact-{digest[:20]}"
        if not identifier.replace("-", "").replace("_", "").isalnum():
            raise ExecutionPolicyError("invalid_artifact_id", "artifact ID contains unsafe characters")
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / f"{identifier}.txt"
        created = not target.exists()
        if not created:
            if target.read_bytes() != raw:
                raise ExecutionPolicyError("artifact_id_conflict", "artifact ID already refers to different content")
        else:
            descriptor, temporary = tempfile.mkstemp(prefix=f".{identifier}.", dir=self.root)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, target)
            except Exception:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
                raise
        storage_ref = target.relative_to(self.workspace_root).as_posix()
        result = {
            "artifact_id": identifier,
            "kind": kind,
            "digest": digest,
            "storage_ref": storage_ref,
            "mime_type": mime_type,
            "size": len(raw),
            "summary": summary[:2_000],
            "scope": list(scope or ()),
            "supersedes": supersedes,
        }
        context = self._context()
        if self.store is not None and context is not None:
            existing = self.store.load_state(context.session_id).artifacts.get(identifier)
            if existing is not None:
                if existing.digest != digest:
                    raise ExecutionPolicyError("artifact_id_conflict", "Session artifact ID has a different digest")
                return record_to_dict(existing)
            try:
                event = self.store.append(
                    context.session_id,
                    EventType.ARTIFACT_PUBLISHED,
                    result,
                    actor=context.actor,
                    turn_id=context.turn_id,
                    task_id=producer_task_id,
                    agent_run_id=context.agent_run_id,
                )
            except Exception:
                if created:
                    target.unlink(missing_ok=True)
                raise
            result["revision"] = event.revision
        return result

    def read(self, artifact_id: str, *, limit: int | None = None) -> dict:
        """Read one artifact's metadata and a bounded UTF-8 body from the backend's artifact root.

        Args:
            artifact_id: Stable artifact ID from a Session artifact record or the
                workspace artifact index, such as ``"outline-ch00050"``.
            limit: Optional maximum byte count passed to ``bounded_text``. ``None`` or
                zero selects ``max_artifact_bytes``; larger values are capped at that
                configured maximum.

        Returns:
            Mapping containing the artifact's metadata (including ``artifact_id`` and
            workspace-relative ``storage_ref``), decoded ``content``, and boolean
            ``truncated``. Metadata fields also include the Session reference data or,
            in filesystem-index mode, digest and byte size.

        Raises:
            ExecutionPolicyError: The ID is invalid/unknown, its artifact body is
                missing, or the resolved body is outside this backend's artifact root.
            OSError: Reading an existing artifact body fails.

        Example:
            ``artifact = backend.read("outline-ch00050", limit=10_000)`` returns that chapter-outline artifact's metadata and at most the configured byte bound of its text; ``artifact["truncated"]`` says whether the body was shortened."""
        metadata = self._metadata(artifact_id)
        target = (self.workspace_root / metadata["storage_ref"]).resolve()
        if target.parent != self.root.resolve() or not target.is_file():
            raise ExecutionPolicyError("artifact_missing", "artifact body is unavailable")
        bound = min(limit or self.max_artifact_bytes, self.max_artifact_bytes)
        content, truncated = bounded_text(target.read_bytes(), bound)
        return {**metadata, "content": content, "truncated": truncated}

    def list(self, *, limit: int = 50) -> dict:
        """List artifact metadata in creation order, bounded by the requested and configured result limits.

        Args:
            limit: Positive maximum item count requested by the caller, capped at
                ``max_results``; defaults to 50.

        Returns:
            Mapping with ``artifacts`` and ``truncated``. In Session-backed mode each
            item is a serialized ``ArtifactRef``. In workspace-only mode each item has
            ``artifact_id`` and workspace-relative ``storage_ref``. The flag is true
            only when additional artifacts were omitted by the bound.

        Raises:
            ExecutionPolicyError: ``limit`` is zero or negative.

        Example:
            If the Session has two published artifacts and ``backend.list(limit=1)`` is called, the result contains the oldest artifact in ``artifacts`` and sets ``truncated`` to true."""
        if limit <= 0:
            raise ExecutionPolicyError("invalid_limit", "artifact list limit must be positive")
        bound = min(limit, self.max_results)
        context = self._context()
        if self.store is None or context is None:
            entries = [
                {"artifact_id": path.stem, "storage_ref": path.relative_to(self.workspace_root).as_posix()}
                for path in sorted(self.root.glob("*.txt"))
            ] if self.root.exists() else []
            return {"artifacts": entries[:bound], "truncated": len(entries) > bound}
        artifacts = self.store.load_state(context.session_id).artifacts.values()
        ordered = sorted(artifacts, key=lambda item: item.created_at)
        return {
            "artifacts": [record_to_dict(item) for item in ordered[:bound]],
            "truncated": len(ordered) > bound,
        }

    def _metadata(self, artifact_id: str) -> dict:
        """Resolve the metadata record for one artifact without reading its body.

        Args:
            artifact_id: Stable artifact identifier, such as
                ``"outline-ch00050"``.

        Returns:
            Workspace-index mode returns ``artifact_id``, SHA-256 ``digest``,
            workspace-relative ``storage_ref``, and byte ``size``. Session-backed mode
            returns the serialized fields of the matching ``ArtifactRef``, including
            its digest, storage reference, and provenance metadata.

        Raises:
            ExecutionPolicyError: The workspace-index ID contains unsafe characters,
                the artifact is absent from the index, or the Session has no such
                artifact record.

        Example:
            After publishing the chapter-50 outline, ``metadata = backend._metadata("outline-ch00050")`` resolves its Session ``ArtifactRef``; the public ``read`` method uses its ``storage_ref`` to load the text body."""
        context = self._context()
        if self.store is None or context is None:
            if not artifact_id.replace("-", "").replace("_", "").isalnum():
                raise ExecutionPolicyError("invalid_artifact_id", "artifact ID contains unsafe characters")
            target = self.root / f"{artifact_id}.txt"
            if not target.is_file():
                raise ExecutionPolicyError("artifact_not_found", "artifact does not exist")
            raw = target.read_bytes()
            return {
                "artifact_id": artifact_id,
                "digest": hashlib.sha256(raw).hexdigest(),
                "storage_ref": target.relative_to(self.workspace_root).as_posix(),
                "size": len(raw),
            }
        artifact = self.store.load_state(context.session_id).artifacts.get(artifact_id)
        if artifact is None:
            raise ExecutionPolicyError("artifact_not_found", "artifact does not exist in this session")
        return record_to_dict(artifact)
