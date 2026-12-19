"""The application's one door into the durable control plane, outside Workers.

Everything application code does with durable Runs — the turn coordinator
creating a MainAgent Run, a service executor creating a SERVICE Run, the
SubAgent control port delegating, a person's approval answering a waiting Run,
a stop request — goes through this gateway, and the gateway only uses
``durable_control.caller``: the three caller commands, the read-only views and
the boundary waiter. It never ticks the Engine and never writes a table itself.

Every Run is created with a binding the trusted registry produced (AD16), the
RecoveryPolicy of its kind (``policies.py``) and a deterministic id
(``identity.py``), so creating it again is an idempotent replay.
"""

from __future__ import annotations

import json
from durable_control.model.enums import CompletionDelivery
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from agent.journal_checkpoint import CheckpointMaterializer, is_journal_checkpoint

from durable_control.adapters.registry import TrustedRegistry
from durable_control.caller import (
    BoundaryTimeout,
    BoundaryWaiter,
    CallerCommands,
    CancelRequest,
    CreateRunRequest,
    CreateRunResult,
    ResultBody,
    RunBoundary,
    RunReader,
    WaitSubmission,
)
from durable_control.model.enums import (
    CancellationMode,
    ResultKind,
    RunKind,
    StorageKind,
    WaitResolutionKind,
    WaitSubmissionSource,
)
from durable_control.model.evidence import canonical_json
from durable_control.model.run import Run
from durable_control.model.safety import AdapterBinding
from durable_control.model.wait import Wait
from durable_control.ports import Clock
from main_agent.durable_v2.contracts import adapter_version_for
from main_agent.durable_v2.identity import derive_ref
from main_agent.durable_v2.policies import recovery_policy


@dataclass(frozen=True, slots=True)
class DurableGateway:
    """Provide the application-facing durable Run commands, read views, and boundary waits over one control database.

    Args:
        commands: CallerCommands bound to that same database; owns create/answer/cancel commands.
        reader: Read-only RunReader for Runs, results, waits, and checkpoints on that database.
        waiter: BoundaryWaiter paired with the host clock/limits and serving check.
        registry: TrustedRegistry used to bind each Run to its registered adapter/version.
        clock: Host clock used to timestamp every command.

    Example:
        ``gateway = gateway_for(control_db, registry=registry, clock=clock, limits=limits, require_serving=host.require_serving)`` composes the gateway used by the v2 turn executor."""

    commands: CallerCommands
    reader: RunReader
    waiter: BoundaryWaiter
    registry: TrustedRegistry
    clock: Clock
    checkpoint_materializer: CheckpointMaterializer | None = None

    # ------------------------------------------------------------------ #
    # Writes
    # ------------------------------------------------------------------ #

    def create(
        self,
        *,
        run_id: str,
        kind: RunKind,
        adapter_id: str,
        run_input: Mapping[str, Any],
        session_id: str,
        authorization_ref: str,
        turn_id: str | None = None,
        task_id: str | None = None,
        owner_run_id: str | None = None,
        created_by_run_id: str | None = None,
        idempotency_key: str | None = None,
        completion_delivery: CompletionDelivery = CompletionDelivery.NONE,
        completion_recipient_run_id: str | None = None,
        attachment=None, live_limit: int = 1,
    ) -> CreateRunResult:
        """Create or idempotently replay a Run after resolving its trusted adapter binding and recovery policy.

        Args:
            run_id: Deterministic identity chosen by the caller for this logical Run.
            kind: Durable Run kind used to select policy and validate the adapter registration.
            adapter_id: Registered adapter ID for the work, such as the MainAgent adapter for a turn.
            run_input: JSON-serializable immutable input; the gateway canonicalizes a copied mapping before command submission.
            session_id: Owning durable session and idempotency scope.
            authorization_ref: Host authorization reference recorded on the Run; this gateway does not invent approval.
            turn_id: Optional user turn served by the Run.
            task_id: Optional Task the Run works on.
            owner_run_id: Optional Run that owns this child; conveys ownership semantics to durable control.
            created_by_run_id: Optional creator provenance for an independently owned root; it grants no cancellation rights.
            idempotency_key: Optional business key for deduplicating equivalent creation requests.

        Returns:
            ``CreateRunResult`` from CallerCommands, indicating the resulting durable Run and whether creation was new or idempotently replayed.

        Example:
            The turn executor creates ``run-tcjbf-ch12`` with kind MAIN_AGENT, the registered MainAgent adapter, session ``session-tcjbf``, turn ``turn-ch12``, and prompt/chapter metadata; repeating the same deterministic creation request replays the same Run instead of creating a second chapter attempt."""
        binding = self._creation_binding(run_id, kind, adapter_id)
        request = CreateRunRequest(
            run_id=run_id,
            session_id=session_id,
            kind=kind,
            input_json=canonical_json(dict(run_input)),
            idempotency_scope=f"session:{session_id}",
            binding=binding,
            authorization_ref=authorization_ref,
            policy=recovery_policy(kind, binding.contract),
            idempotency_key=idempotency_key,
            owner_run_id=owner_run_id,
            created_by_run_id=created_by_run_id,
            turn_id=turn_id,
            task_id=task_id,
            completion_delivery=completion_delivery,
            completion_recipient_run_id=completion_recipient_run_id,
        )
        if attachment is not None:
            return self.commands.create_run(request, now_us=self.clock.now_us(),
                participant=attachment, limit=live_limit)
        return self.commands.create_run(request, now_us=self.clock.now_us())

    def _creation_binding(self, run_id: str, kind: RunKind, adapter_id: str) -> AdapterBinding:
        """Retain an existing Run's exact version when replaying its creation.

        Only an identical Run kind and Adapter ID may select the stored version.
        The receipt command still validates all submitted fields and rejects
        conflicting input; this read neither migrates nor rewrites a Run.
        New Runs select the current version for their kind.
        """
        existing = self.reader.find(run_id)
        version = adapter_version_for(kind)
        if existing is not None and existing.kind is kind and existing.adapter_id == adapter_id:
            version = existing.adapter_version
        return self.registry.bind(kind, adapter_id, version)

    def answer(self, wait: Wait, *, decision: str, payload: Mapping[str, Any], approved: bool) -> None:
        """Submit a human answer for one open Wait belonging to a waiting Run.

        The Agent adapter receives an inline JSON result body with exactly ``decision`` and ``payload``; a separate resolution body records the decision. The accepted submission ID is derived from the Wait ID and canonical answer body, making an identical resubmission stable.

        Args:
            wait: Open Wait whose current round is being answered; a closed or stale Wait is rejected by CallerCommands.
            decision: Decision word interpreted by the suspended Agent, e.g. ``"approve"``.
            payload: Decision-specific details; for an approval this may carry the operator's short reason.
            approved: Human approval polarity recorded as HUMAN_APPROVED or HUMAN_REJECTED independently of the decision text.

        Returns:
            None; the command records the answer/result and control-plane resolution. The caller then awaits the Run boundary.

        Example:
            For the open alias-approval Wait on chapter 12, ``gateway.answer(wait, decision="approve", payload={"reason": "same person in chapter 12"}, approved=True)`` stores the exact decision and reason for the resumed extraction Agent."""
        body = canonical_json({"decision": decision, "payload": dict(payload)})
        submission_id = derive_ref("answer", wait.wait_id, body)
        self.commands.answer_wait(
            WaitSubmission(
                wait_id=wait.wait_id,
                resolution_kind=(
                    WaitResolutionKind.HUMAN_APPROVED if approved else WaitResolutionKind.HUMAN_REJECTED
                ),
                resolution_json=canonical_json({"decision": decision}),
                submission_source=WaitSubmissionSource.HUMAN,
                accepted_submission_id=submission_id,
                result_body=ResultBody(
                    result_ref=submission_id,
                    result_kind=ResultKind.RUN_OUTPUT,
                    storage_kind=StorageKind.INLINE,
                    payload_json=body,
                ),
            ),
            now_us=self.clock.now_us(),
        )

    def cancel(
        self, run_id: str, *, requested_by: str, reason: str, grace_us: int = 2_000_000
    ) -> None:
        """Request cooperative cancellation of a Run and its owned child Runs.

        Args:
            run_id: Target durable Run identity.
            requested_by: Caller identity recorded as the requester.
            reason: Human-readable cause stored in canonical cancellation JSON.
            grace_us: Cooperative-stop deadline interval in microseconds; after it expires the Engine may force-stop remaining execution.

        Returns:
            None; submits a graceful CancelRequest with a deterministic cancellation identity. It does not itself wait for cancellation completion.

        Example:
            ``gateway.cancel("run-tcjbf-ch12", requested_by="author-7", reason="stop chapter drafting")`` requests a two-second cooperative stop; the turn coordinator separately waits for the Run boundary."""
        cause = canonical_json({"reason": reason})
        deadline = self.clock.now_us() + grace_us
        self.commands.request_cancel(
            CancelRequest(
                # One request per call: a repeated stop is a new request that
                # joins the cancellation already under way.
                request_id=derive_ref("cancel-request", run_id, requested_by, cause, str(deadline)),
                requested_by=requested_by,
                target_run_id=run_id,
                requested_mode=CancellationMode.GRACEFUL,
                cause_json=cause,
                cancellation_id=derive_ref("cancellation", run_id, requested_by, cause),
                requested_deadline_at_us=deadline,
            ),
            now_us=self.clock.now_us(),
        )

    # ------------------------------------------------------------------ #
    # Reads and waits
    # ------------------------------------------------------------------ #

    def run(self, run_id: str) -> Run:
        """Read a durable Run by exact ID, propagating the reader's missing-Run error.

        Args:
            run_id: Durable Run identity to retrieve.

        Returns:
            Current Run model including its lifecycle stage, waits, verdict, and checkpoint/result references as stored by the control plane.

        Example:
            After MainAgent start, ``gateway.run("run-tcjbf-ch12").stage`` reports the current durable stage, such as WAITING while the chapter approval Wait is open."""
        return self.reader.run(run_id)

    def find(self, run_id: str) -> Run | None:
        """Look up a Run without treating absence as an exception.

        Args:
            run_id: Durable Run identity to retrieve.

        Returns:
            Run model when stored, otherwise None; the lookup is read-only.

        Example:
            Before the first chapter attempt, ``gateway.find("run-tcjbf-ch12")`` may return None; after creation it returns the persisted Run."""
        return self.reader.find(run_id)

    def result(self, run: Run) -> Any:
        """Decode the JSON body referenced by a Run verdict, when the verdict has a result.

        Args:
            run: Run whose persisted verdict/result reference should be read.

        Returns:
            Python value decoded from the stored result JSON (often a mapping accepted by the Agent result adapter), or None when verdict/result_ref is absent. Malformed stored JSON errors propagate from decoding.

        Example:
            For a completed MainAgent Run with a result body, ``gateway.result(run)`` returns that body's decoded mapping; for an interrupted Run with no verdict it returns None."""
        if run.verdict is None or run.verdict.result_ref is None:
            return None
        return json.loads(self.reader.result_payload(run.verdict.result_ref))

    def checkpoint_json(self, run: Run) -> str | None:
        """Load the JSON body referenced by a Run's accepted checkpoint.

        Args:
            run: Run whose checkpoint_ref is being resolved.

        Returns:
            Serialized checkpoint JSON string loaded through RunReader, or None when the Run has no checkpoint reference.

        Example:
            A waiting chapter-12 MainAgent Run returns its accepted checkpoint JSON so V2MainAgentExecutor can decode the exact suspended RunCheckpoint; a Run not yet suspended returns None."""
        if run.checkpoint_ref is None:
            return None
        body = self.reader.result_payload(run.checkpoint_ref)
        if is_journal_checkpoint(json.loads(body)):
            if self.checkpoint_materializer is None:
                raise ValueError("journal checkpoint materializer is unavailable")
            body = self.checkpoint_materializer.materialize_checkpoint_json(body)
        return body

    async def boundary(
        self, run_id: str, *, deadline_us: int | None = None, after_wait_generation: int | None = None
    ) -> RunBoundary | BoundaryTimeout:
        """Await a caller-visible lifecycle boundary for a durable Run.

        Args:
            run_id: Run to observe until it reaches terminal, waiting, blocked, or another caller boundary.
            deadline_us: Optional absolute host-clock deadline in microseconds; None leaves the wait policy to the BoundaryWaiter.

        Returns:
            RunBoundary containing the observed Run and boundary kind, or BoundaryTimeout when the supplied deadline expires first. It does not tick the Engine itself.

        Example:
            ``boundary = await gateway.boundary("run-tcjbf-ch12")`` returns EXTERNAL_WAIT while the alias approval is pending; the Worker/host advances the Run separately."""
        return await self.waiter.await_boundary(run_id, deadline_us=deadline_us, after_wait_generation=after_wait_generation)


def gateway_for(
    database: Any,
    *,
    registry: TrustedRegistry,
    clock: Clock,
    limits: Any,
    require_serving: Callable[[], None],
    checkpoint_materializer: CheckpointMaterializer | None = None,
) -> DurableGateway:
    """Compose the durable caller facade and boundary waiter over the host's shared control database.

    Args:
        database: ControlDatabase used by CallerCommands and RunReader; must be the same database advanced by the serving host.
        registry: Trusted adapter registry used to bind newly created Runs.
        clock: Host clock passed to BoundaryWaiter and retained by the gateway for command timestamps.
        limits: Engine limits used to bound/recheck boundary waiting.
        require_serving: Host guard that raises when no process is serving/advancing the control plane.

    Returns:
        DurableGateway with commands, read-only views, boundary waiter, registry, and clock bound to that database/host.

    Example:
        ``gateway = gateway_for(control_db, registry=registry, clock=clock, limits=limits, require_serving=host.require_serving)`` gives MainAgent and subagent adapters one entry point while the outer host remains the Engine owner."""
    return DurableGateway(
        commands=CallerCommands(database),
        reader=RunReader(database),
        waiter=BoundaryWaiter(database, clock=clock, limits=limits, require_serving=require_serving),
        registry=registry,
        clock=clock,
        checkpoint_materializer=checkpoint_materializer,
    )


__all__ = ["DurableGateway", "gateway_for"]
