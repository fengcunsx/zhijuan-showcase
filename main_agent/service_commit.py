"""Acceptance-gated canonical service candidate and commit application service."""
from __future__ import annotations

from typing import Any

from main_agent.acceptance import CandidateEnvelope, content_digest
from main_agent.approval_policies import approval_policy
from main_agent.domain_services import CanonicalServiceRouter
from main_agent.events import EventType, SessionEventDraft
from main_agent.models import TaskStatus
from main_agent.runtime_contracts import RemoteStopUnconfirmed, ServiceRunExecutor
from main_agent.runtime_contracts import ServiceNotExecuted, ServiceFailureClassification
from main_agent.session_store import SessionStore


class ServiceExecutionFailed(RuntimeError):
    """Report executor failure after the service Task has been durably escalated.

    Example:
        When the canonical executor cannot stop a remote commit and the coordinator
        first appends ``TASK_ESCALATED`` with classification
        ``"service_remote_stop_unconfirmed"``, it raises ``ServiceExecutionFailed``
        chained from the executor exception.
    """


def _failure_classification(error: Exception) -> ServiceFailureClassification:
    """Classify trusted executor evidence without interpreting diagnostic wording."""
    if isinstance(error, ServiceNotExecuted):
        return ServiceFailureClassification.NOT_EXECUTED
    if isinstance(error, RemoteStopUnconfirmed):
        return ServiceFailureClassification.REMOTE_STOP_UNCONFIRMED
    return ServiceFailureClassification.FAILED


class CanonicalServiceCoordinator:
    """Order service candidate persistence, exact acceptance, authorization, and effect execution.

    The coordinator owns the session events and checks the candidate against the
    current Task and acceptance records; the injected router and executor own the
    domain effect.

    Args:
        store: SessionStore that persists service Task state and events.
        router: Registry of allowed canonical service IDs.
        executor: Service Run executor that invokes the accepted service request.

    Example:
        Runtime composition shares its session store, canonical service router, and
        service-run executor in ``CanonicalServiceCoordinator(store=store, router=router, executor=executor)``.
    """

    def __init__(
        self,
        *,
        store: SessionStore,
        router: CanonicalServiceRouter,
        executor: ServiceRunExecutor,
    ) -> None:
        """Bind the durable session boundary and the service dispatch ports.

        Args:
            store: SessionStore used to read Tasks and append candidate/completion events.
            router: Canonical service registry used to reject unknown service IDs.
            executor: Service-run port invoked only after exact acceptance and any
                required user approval.

        Returns:
            ``None``; the coordinator retains these three dependencies.

        Example:
            Composition creates the coordinator with the same ``store`` used by the
            turn coordinator, plus its canonical ``router`` and ``service_executor``.
        """
        self.store = store
        self.router = router
        self.executor = executor

    async def prepare(
        self,
        session_id: str,
        task_id: str,
        service_id: str,
        request: dict[str, Any],
        *,
        request_digest: str,
    ) -> dict[str, Any]:
        """Claim a ready service Task and persist its exact request as a candidate, without invoking the effect.

        Args:
            session_id: Session containing the ready service-mode Task.
            task_id: Task ID that must exist, be in READY state, and have completed dependencies.
            service_id: ID present in the injected canonical service registry.
            request: Structured service request mapping; its canonical digest must equal
                ``request_digest``.
            request_digest: Digest of the exact request mapping.

        Returns:
            Plain mapping serialized from ``CandidateEnvelope``: it binds the Task ID,
            Task-brief digest, acceptance-spec digest, service request result, and
            candidate digest. The persisted candidate also stores the service ID,
            request digest, and the Task's idempotency key.

        Raises:
            RuntimeError: If the request digest differs, the service is unregistered,
                the Task is missing/not READY/not service-mode, or any dependency is
                incomplete. No service effect is called. Event append is one batch; if
                its expected revision loses a race, the SessionStore's conflict
                exception propagates.

        Example:
            For a READY chapter-12 service Task and registered ``"chapter.commit"``,
            prepare with ``request={"chapter_id": "ch.00012", "expected_revision": "r8"}``
            and ``request_digest=content_digest(request)`` persists the candidate and
            returns its digest-bound envelope; the chapter effect has not run yet.
        """

        if content_digest(request) != request_digest:
            raise RuntimeError("canonical service request digest mismatch")
        if service_id not in self.router.services:
            raise RuntimeError("canonical service is unavailable")
        state = self.store.load_state(session_id)
        task = state.tasks.get(task_id)
        if task is None or task.mode.value != "service" or task.status != TaskStatus.READY:
            raise RuntimeError("service Task is missing or not ready")
        incomplete = [
            dependency
            for dependency in task.dependencies
            if dependency not in state.tasks
            or state.tasks[dependency].status != TaskStatus.COMPLETED
        ]
        if incomplete:
            raise RuntimeError("service Task dependencies are incomplete")
        turn_id = state.session.active_turn_id or task.last_touched_turn_id
        service_result = {
            "kind": "service_request",
            "service_id": service_id,
            "request": dict(request),
            "request_digest": request_digest,
            "idempotency_key": task.idempotency_key or "",
        }
        envelope = CandidateEnvelope(
            task_id=task_id,
            task_brief_digest=content_digest({
                "task_id": task.task_id,
                "goal": task.goal,
                "idempotency_key": task.idempotency_key,
            }),
            acceptance_spec_digest=task.acceptance_spec_digest,
            result=service_result,
        )
        event_prefix = f"service-prepare:{session_id}:{task_id}"
        common = {"turn_id": turn_id, "task_id": task_id}
        self.store.append_many(
            session_id,
            (
                SessionEventDraft(
                    EventType.TASK_CLAIMED,
                    {"assignee": service_id},
                    "turn-coordinator",
                    event_id=f"{event_prefix}:claimed",
                    **common,
                ),
                SessionEventDraft(
                    EventType.TASK_STARTED,
                    {},
                    "turn-coordinator",
                    event_id=f"{event_prefix}:started",
                    **common,
                ),
                SessionEventDraft(
                    EventType.TASK_ATTEMPT_STARTED,
                    {},
                    "turn-coordinator",
                    event_id=f"{event_prefix}:attempt-started",
                    **common,
                ),
                SessionEventDraft(
                    EventType.TASK_CANDIDATE_SUBMITTED,
                    {
                        "candidate": envelope.to_dict(),
                        "candidate_digest": envelope.digest,
                    },
                    "turn-coordinator",
                    event_id=f"{event_prefix}:candidate-submitted",
                    **common,
                ),
            ),
            expected_revision=state.session.event_revision,
        )
        return envelope.to_dict()

    async def execute(self, session_id: str, task_id: str) -> dict[str, Any]:
        """Execute the Task's exact accepted request and append Task acceptance after success.

        Args:
            session_id: Session containing the candidate and its acceptance records.
            task_id: Service-mode Task in VERIFYING state whose current candidate was
                accepted against the current acceptance spec and harness report.

        Returns:
            Mapping with exactly ``service_id``, ``request_digest``,
            ``idempotency_key``, and a copied mapping under ``result``; these fields
            identify the effect that was executed.

        Raises:
            RuntimeError: If the Task/state, exact acceptance, required user approval,
                or executable candidate request is missing or stale.
            ServiceExecutionFailed: If the executor raises; before raising, the
                coordinator appends ``TASK_ESCALATED`` classified as
                ``service_failed`` or ``service_remote_stop_unconfirmed``. The original
                executor exception is chained.

        Example:
            After the chapter-12 candidate has a matching accepted decision and any
            required approval, executing its Task calls the executor with the persisted
            request and idempotency key, then returns those exact identity fields with
            the service result mapping.
        """

        state = self.store.load_state(session_id)
        task = state.tasks.get(task_id)
        if task is None or task.mode.value != "service" or task.status != TaskStatus.VERIFYING:
            raise RuntimeError("service Task is missing or not awaiting accepted execution")
        accepted = any(
            record.task_id == task_id
            and record.decision.value == "accepted"
            and record.acceptance_spec_digest == task.acceptance_spec_digest
            and record.candidate_digest == task.candidate_digest
            and record.harness_report_digest == task.acceptance_report_digest
            for record in state.acceptances.values()
        )
        if not accepted:
            raise RuntimeError("service request has not passed exact acceptance")
        if task.acceptance_spec.get("user_approval_required"):
            approved = any(
                approval_policy(approval.kind).binds_task_acceptance
                and approval.task_id == task_id
                and approval.status.value == "approved"
                and approval.identity.subject_digest == task.candidate_digest
                for approval in state.approvals.values()
            )
            if not approved:
                raise RuntimeError("service request still requires exact user approval")
        envelope = dict(task.candidate or {})
        service_request = dict(envelope.get("result") or {})
        if service_request.get("kind") != "service_request":
            raise RuntimeError("service candidate does not contain an executable request")
        turn_id = state.session.active_turn_id or task.last_touched_turn_id
        try:
            result = await self.executor.execute(
                session_id,
                task_id,
                service_request,
                turn_id=turn_id,
            )
        except Exception as exc:
            classification = _failure_classification(exc)
            self.store.append(
                session_id,
                EventType.TASK_ESCALATED,
                {"classification": classification.value, "reason": str(exc)},
                actor="turn-coordinator",
                turn_id=turn_id,
                task_id=task_id,
            )
            raise ServiceExecutionFailed(str(exc)) from exc
        self.store.append(
            session_id,
            EventType.TASK_ACCEPTED,
            {},
            actor="canonical-service-coordinator",
            turn_id=turn_id,
            task_id=task_id,
        )
        return {
            "service_id": result["service_id"],
            "request_digest": result["request_digest"],
            "idempotency_key": result["idempotency_key"],
            "result": dict(result["result"]),
        }

    async def execute_authorized(self, session_id: str) -> None:
        """Execute each currently accepted, approved service Task in the session projection.

        Args:
            session_id: Session whose projected service Tasks are examined.

        Returns:
            ``None``. Only VERIFYING service Tasks with an exact current acceptance are
            executed; those requiring user approval also need an approved record bound
            to the candidate digest. A failed effect is escalated and the loop continues
            with later eligible Tasks.

        Example:
            After an approval decision is recorded for the chapter-12 service candidate,
            ``await coordinator.execute_authorized("session-novel-17")`` runs that
            candidate and any other eligible service candidates in the session.
        """

        state = self.store.load_state(session_id)
        for task in tuple(state.tasks.values()):
            if task.mode.value != "service" or task.status != TaskStatus.VERIFYING:
                continue
            accepted = any(
                record.task_id == task.task_id
                and record.decision.value == "accepted"
                and record.candidate_digest == task.candidate_digest
                and record.acceptance_spec_digest == task.acceptance_spec_digest
                and record.harness_report_digest == task.acceptance_report_digest
                for record in state.acceptances.values()
            )
            if not accepted:
                continue
            if task.acceptance_spec.get("user_approval_required"):
                approved = any(
                    approval_policy(approval.kind).binds_task_acceptance
                    and approval.task_id == task.task_id
                    and approval.status.value == "approved"
                    and approval.identity.subject_digest == task.candidate_digest
                    for approval in state.approvals.values()
                )
                if not approved:
                    continue
            try:
                await self.execute(session_id, task.task_id)
            except ServiceExecutionFailed:
                continue


__all__ = ["CanonicalServiceCoordinator"]
