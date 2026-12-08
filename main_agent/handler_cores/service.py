"""Runtime-agnostic core of a canonical domain-service execution.

Used by the v2 Service Adapter (goal section 4.7). Two steps, deliberately
separate:

* :func:`require_exact_acceptance` re-proves, from session state, that the Task
  is still VERIFYING and exactly accepted for the same candidate. It reads and
  writes nothing else — the new Adapter runs it in ``prepare``, before T2.
* :func:`execute_accepted_service` calls the canonical service router with the
  request digest and idempotency key that were fixed when the Run was created,
  and returns the durable result payload.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from main_agent.models import TaskStatus


class ServiceNotAccepted(RuntimeError):
    """Signal that a service Task no longer matches the exact accepted candidate and request.

    The Service adapter uses this rejection during preparation, before invoking the
    canonical service router, so a changed or stale candidate cannot trigger the
    accepted side effect.

    Example:
        If the chapter-12 Task candidate digest changes after review, ``require_exact_acceptance`` raises ``ServiceNotAccepted`` and the service handler is not called."""


class ServiceRouter(Protocol):
    """Protocol for dispatching immutable, accepted requests to canonical domain services.

    The router receives the service ID, request mapping, request digest, and
    idempotency key fixed when the durable Run was created. The returned native
    service result exposes ``service_id``, ``request_digest``, ``idempotency_key``,
    and mapping-valued ``result`` fields.

    Example:
        ``CanonicalServiceRouter`` implements this protocol for configured Workspace/graph owners; the Service adapter calls it only after the Task's acceptance has been revalidated."""

    async def execute(
        self,
        service_id: str,
        request: dict[str, Any],
        *,
        request_digest: str,
        idempotency_key: str,
    ) -> Any:
        """Execute one canonical domain-service request with its accepted identity and deduplication key.

        Args:
            service_id: Canonical registered service identifier, such as a Workspace
                chapter operation.
            request: Object-shaped service request accepted for the owning Task.
            request_digest: Canonical digest fixed at Run creation and checked by the
                service owner against the request body.
            idempotency_key: Stable key the service owner uses to deduplicate retries
                of this accepted operation.

        Returns:
            Native service result exposing the same service ID, request digest, and
            idempotency key plus a mapping-valued result body; the adapter projects
            those fields into its durable payload.

        Raises:
            Exception: Canonical service validation, owner, or execution errors
                propagate to the adapter for durable failure handling.

        Example:
            A chapter-12 service Run calls ``await router.execute(service_id, accepted_request, request_digest=task_digest, idempotency_key="run-ch12")``; the owner returns its result under ``result`` with the same digest and key."""
        ...


def require_exact_acceptance(state: Any, task_id: str, value: Mapping[str, Any]) -> None:
    """Revalidate from the loaded Session state that this service request is still the accepted Task candidate.

    This read-only check requires a VERIFYING Task, matching candidate digest,
    and an acceptance record whose spec, candidate, and harness-report digests
    match the Task. It runs before the service call; it does not append events or
    mutate the loaded state.

    Args:
        state: Loaded ``SessionState`` containing task and acceptance records.
        task_id: Task whose accepted service operation is about to execute.
        value: Immutable Run input carrying ``candidate_digest`` for the request.

    Returns:
        ``None`` when a matching accepted record still binds the exact candidate,
        acceptance spec, and harness report.

    Raises:
        ServiceNotAccepted: The Task is absent or no longer VERIFYING, its
            candidate digest changed, or no acceptance record matches all Task
            digests.

    Example:
        Before executing the accepted chapter-12 summary service, ``require_exact_acceptance(state, "task-summary-ch12", run_input)`` verifies the current VERIFYING Task against its recorded acceptance; a revised candidate is rejected."""
    task = state.tasks.get(task_id or "")
    if task is None or task.status != TaskStatus.VERIFYING:
        raise ServiceNotAccepted("service Task is no longer awaiting execution")
    if task.candidate_digest != value.get("candidate_digest"):
        raise ServiceNotAccepted("service candidate changed before execution")
    accepted = any(
        record.task_id == task.task_id
        and record.decision.value == "accepted"
        and record.acceptance_spec_digest == task.acceptance_spec_digest
        and record.candidate_digest == task.candidate_digest
        and record.harness_report_digest == task.acceptance_report_digest
        for record in state.acceptances.values()
    )
    if not accepted:
        raise ServiceNotAccepted("service request is no longer exactly accepted")


async def execute_accepted_service(
    router: ServiceRouter, value: Mapping[str, Any]
) -> dict[str, Any]:
    """Call the canonical router using the immutable accepted service request and project its result for durable storage.

    Args:
        router: Canonical service dispatcher implementing ``ServiceRouter``.
        value: Run input mapping with ``service_id``, mapping-shaped ``request``,
            ``request_digest``, and ``idempotency_key`` fixed at creation.

    Returns:
        Mapping with the native result's ``service_id``, ``request_digest``,
        ``idempotency_key``, and a copied ``result`` mapping. This is the payload
        the Service adapter stores as its durable outcome.

    Raises:
        KeyError: A required immutable Run input field is missing.
        TypeError or ValueError: The request/result cannot be converted to the
            required mapping shape.
        Exception: Router/owner execution errors propagate unchanged.

    Example:
        ``payload = await execute_accepted_service(router, {"service_id": "workspace.chapter", "request": {"chapter_id": "ch.00012", "action": "summarize"}, "request_digest": accepted_digest, "idempotency_key": "run-summary-ch12"})`` returns the same accepted identity fields and the router's summary result mapping."""
    result = await router.execute(
        str(value["service_id"]),
        dict(value["request"]),
        request_digest=str(value["request_digest"]),
        idempotency_key=str(value["idempotency_key"]),
    )
    return {
        "service_id": result.service_id,
        "request_digest": result.request_digest,
        "idempotency_key": result.idempotency_key,
        "result": dict(result.result),
    }
