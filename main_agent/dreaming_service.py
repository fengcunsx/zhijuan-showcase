"""Durable host scheduling and Worker-side execution for Dreaming batches.

Dreaming is a host-started maintenance service, not a conversational Task.  A
single ``RunKind.SERVICE`` Run owns one bounded pass through both extraction and
consolidation.  The adapter deliberately does not route through the generic
accepted-Task service coordinator; its immutable input is the host's scoped
batch identity and its business progress is the existing Dreaming state file.
"""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import errno
import json
from typing import Any, Callable

from durable_control.adapters.contract import (
    AdapterPorts,
    AdapterRejected,
    EffectFinding,
    ExecutionContext,
)
from durable_control.model.enums import ReconciliationResolutionKind, RunKind, RunStage
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.model.rejection import RejectionReason
from main_agent.durable_v2.contracts import SERVICE_CONTRACT, SERVICE_VERSION
from main_agent.durable_v2.gateway import DurableGateway
from main_agent.durable_v2.identity import derive_run_id
from main_agent.durable_v2.service import (
    PreparedService,
    ServiceAdapter,
    ServiceCancelled,
    ServiceCompleted,
)
from main_agent.dreaming import DreamingBatchResult, DreamingPolicy, DreamingWorker
from main_agent.dreaming_state import DreamingStateFile
from main_agent.memory_models import MemoryScope
from orchestration.journal_transaction import journal_lock


DREAMING_SERVICE_ID = "dreaming.batch"
DREAMING_SERVICE_VERSION = SERVICE_VERSION


def dreaming_authorization_ref(input_digest: str) -> str:
    """Bind a Dreaming Run to the exact host-generated input digest."""
    return "dreaming-batch:" + input_digest


def dreaming_scope_payload(scope: MemoryScope) -> dict[str, Any]:
    """Return the tenant/scope fields a Worker must revalidate."""
    return {
        "principal_id": scope.principal_id,
        "project_id": scope.project_id,
        "workspace_id": scope.workspace_id,
        "novel_id": scope.novel_id,
        "primary_world_id": scope.primary_world_id,
        "active_world_ids": list(scope.active_world_ids),
    }


class DreamingServiceAdapter(ServiceAdapter):
    """Run one scoped Dreaming batch inside a durable Worker.

    The adapter accepts only host-created batch inputs.  It does not inspect or
    mutate Session Task acceptance, and it never creates a human Wait.  The
    worker's state file and the note writer's receipts provide the business
    idempotency boundary when a Worker dies after either phase.
    """

    adapter_id = DREAMING_SERVICE_ID
    adapter_version = DREAMING_SERVICE_VERSION
    contract = SERVICE_CONTRACT

    def __init__(self, worker: DreamingWorker, scope: MemoryScope) -> None:
        self._worker = worker
        self._scope = scope

    def prepare(self, context: ExecutionContext) -> PreparedService:
        """Validate the immutable batch and its tenant before T2."""
        if digest_of(context.input_json) != context.input_digest:
            raise AdapterRejected(RejectionReason.INPUT_DIGEST_MISMATCH,
                                  "Dreaming batch input does not match its digest")
        try:
            value = json.loads(context.input_json)
        except (TypeError, ValueError) as error:
            raise AdapterRejected(RejectionReason.INPUT_DIGEST_MISMATCH,
                                  "Dreaming batch input is not JSON") from error
        if not isinstance(value, dict) or value.get("service_id") != DREAMING_SERVICE_ID:
            raise AdapterRejected(RejectionReason.PRECONDITION_NOT_MET,
                                  "Run is not a Dreaming batch")
        if context.task_id is not None or context.turn_id is not None:
            raise AdapterRejected(RejectionReason.PRECONDITION_NOT_MET,
                                  "Dreaming service Runs cannot belong to a Task or turn")
        if context.authorization_ref != dreaming_authorization_ref(context.input_digest):
            raise AdapterRejected(RejectionReason.AUTHORIZATION_MISMATCH,
                                  "Dreaming batch authorization does not match its input")
        expected = dreaming_scope_payload(self._scope)
        if canonical_json(value.get("scope")) != canonical_json(expected):
            raise AdapterRejected(RejectionReason.PRECONDITION_NOT_MET,
                                  "Dreaming batch scope is outside this Worker")
        if not isinstance(value.get("batch_id"), str) or not value["batch_id"]:
            raise AdapterRejected(RejectionReason.PRECONDITION_NOT_MET,
                                  "Dreaming batch has no stable batch identity")
        if not isinstance(value.get("generation"), int) or value["generation"] <= 0:
            raise AdapterRejected(RejectionReason.PRECONDITION_NOT_MET,
                                  "Dreaming batch generation is invalid")
        if value.get("idempotency_key") != value["batch_id"]:
            raise AdapterRejected(RejectionReason.PRECONDITION_NOT_MET,
                                  "Dreaming batch does not match its service effect identity")
        return PreparedService(value=value)

    async def execute(self, prepared: PreparedService, ports: AdapterPorts) -> Any:
        """Execute extraction and consolidation once, without a human gate."""
        if ports.cancellation_requested():
            return ServiceCancelled()
        result: DreamingBatchResult = await self._worker.run_batch(prepared.value["batch_id"])
        return ServiceCompleted({
            "service_id": DREAMING_SERVICE_ID,
            "batch_id": prepared.value["batch_id"],
            "status": result.status,
            "report": result.report,
            "inner_batch_id": result.batch_id,
        })

    def query_effect(self, target_identity_json: str) -> EffectFinding:
        """Report a published batch only from its exact committed receipt."""
        target = json.loads(target_identity_json)
        observed = canonical_json(target)
        if target.get("service_id") == DREAMING_SERVICE_ID and isinstance(key := target.get("idempotency_key"), str):
            completed = self._worker.service_result(key)
            if completed is not None and completed.status == "published":
                return EffectFinding(ReconciliationResolutionKind.EFFECT_OCCURRED, observed,
                                     canonical_json(completed.to_dict()))
        return EffectFinding(
            None,
            observed,
            canonical_json({"reason": "no exact Dreaming publication receipt"}),
        )


@dataclass(slots=True)
class DurableDreamingScheduler:
    """Submit at most one scoped Dreaming SERVICE Run per schedule interval."""

    scope: MemoryScope
    state: DreamingStateFile
    gateway: DurableGateway
    session_id: str
    policy: DreamingPolicy = DreamingPolicy()
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    _task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)

    def start(self) -> None:
        """Start the non-blocking host scheduler loop."""
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="novelagi-dreaming-service")

    async def close(self) -> None:
        """Stop scheduling while leaving the durable Run and state replayable."""
        task = self._task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._task = None

    async def submit_once(self) -> str | None:
        """Observe the previous Run or submit the next deterministic batch Run."""
        with ExitStack() as slot:
            try:
                slot.enter_context(journal_lock(self.state.path, blocking=False))
            except OSError as error:
                if error.errno in {errno.EACCES, errno.EAGAIN}:
                    return None
                raise
            current = self.state.load()
            now = self.clock()
            if current.scheduled_run_id is not None:
                run = self.gateway.find(current.scheduled_run_id)
                if run is not None and run.stage is not RunStage.TERMINAL:
                    return None
                if run is not None:
                    current.clear_schedule()
                    self.state.save(current)
                    if not self._due(current, now):
                        return None
                # A missing Run means the process died after the state marker
                # was saved but before the gateway command. Recreate the same
                # generation immediately; ``run_id`` and idempotency key are
                # deterministic, so this cannot create a second logical batch.
            elif not self._due(current, now):
                return None

            generation = current.schedule_generation + 1
            run_input = self._input(generation)
            run_id = derive_run_id(
                RunKind.SERVICE,
                f"dreaming:{self.scope.novel_id}",
                run_input,
            )
            # Preserve a previously persisted generation when recreating a
            # missing Run. This branch is reached only with scheduled_run_id.
            if current.scheduled_run_id is not None:
                generation = current.schedule_generation
                run_input = self._input(generation)
                run_id = current.scheduled_run_id
            else:
                current.schedule(run_id, now.isoformat())
                self.state.save(current)
            input_digest = digest_of(canonical_json(run_input))
            self.gateway.create(
                run_id=run_id,
                kind=RunKind.SERVICE,
                adapter_id=DREAMING_SERVICE_ID,
                run_input=run_input,
                session_id=self.session_id,
                authorization_ref=dreaming_authorization_ref(input_digest),
                idempotency_key=str(run_input["batch_id"]),
            )
            return run_id

    async def _loop(self) -> None:
        while True:
            try:
                await self.submit_once()
            except Exception:
                # The durable marker remains; the next interval retries the
                # exact request. Hosts log the exception at their boundary.
                pass
            await asyncio.sleep(self.policy.scan_interval)

    def _due(self, state: Any, now: datetime) -> bool:
        if state.pending is not None or state.artifacts:
            return True
        if state.scheduled_at is None:
            return True
        scheduled = datetime.fromisoformat(state.scheduled_at)
        if scheduled.tzinfo is None:
            scheduled = scheduled.replace(tzinfo=timezone.utc)
        return now - scheduled >= timedelta(seconds=self.policy.scan_interval)

    def _input(self, generation: int) -> dict[str, Any]:
        batch_id = f"{self.scope.novel_id}:dreaming:{generation}"
        return {
            "service_id": DREAMING_SERVICE_ID,
            "batch_id": batch_id,
            "idempotency_key": batch_id,
            "generation": generation,
            "scope": dreaming_scope_payload(self.scope),
        }


__all__ = [
    "DREAMING_SERVICE_ID",
    "DREAMING_SERVICE_VERSION",
    "DreamingServiceAdapter",
    "DurableDreamingScheduler",
    "dreaming_authorization_ref",
    "dreaming_scope_payload",
]
