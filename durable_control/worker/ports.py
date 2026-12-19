"""The closed set of things a Worker process may do to the control database.

Precheck C.4: a Worker calls exactly ``heartbeat_attempt``, ``seal_attempt``
under **WorkerAuthority**, ``suspend_with_waits`` under WorkerAuthority,
``consume_notifications``, ``append_journal_batch``, the atomic detached Tool
publication ``publish_background_tool``, the restricted Agent evidence
submission ``submit_reconciliation``, and immutable result/journal-head reads.
No claim, no T2, no stop, no Reaper fence, no reap, no terminal publication —
is reachable from this module, and ``SystemAuthority`` is never constructed
here.

Every write presents the launch fence, which each command re-checks against the
current Attempt, Run epoch, Worker and lease epoch. What a Worker owes after a
returned failure is decided by the same function the Engine and the commands
use (:func:`~durable_control.model.recovery.decide_recovery`), over the Run as
persisted; the command re-decides it anyway.

This is an architectural guardrail for trusted code, not a security boundary
(precheck C.8): code in the Worker process could open the database file itself.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from dataclasses import dataclass

from control_plane.database import ControlDatabase
from durable_control.adapters.contract import (
    ChildSpec,
    EffectReconciliation,
    RemoteCancelResult,
    RemoteStopControl,
    ExecutionContext,
    Failed,
    OutcomeBody,
    Suspended,
)
from durable_control.adapters.registry import TrustedRegistry, binding_ref_of
from durable_control.model.enums import (
    AttemptStage,
    CompletionDelivery,
    EvidenceProvenance,
    OutcomeKind,
    ReconciliationReason,
    ReconciliationTargetKind,
    ResultKind,
    RunKind,
    SealReason,
    StorageKind,
    TerminalReason,
    Verdict,
)
from durable_control.errors import (
    PreconditionFailed,
    ReconciliationConflictRecorded,
    RunIsCancelling,
)
from durable_control.model.evidence import ResolutionEvidence, canonical_json, digest_of
from durable_control.model.human_decision import DecisionOutcome
from durable_control.model.recovery import (
    RecoveryInputs,
    RetryPermitted,
    RetryRefused,
    child_recovery_policy,
    decide_recovery,
    retry_backoff_us,
)
from durable_control.model.rejection import RejectionReason, RejectionScope, scope_of
from durable_control.model.safety import BindingRef
from durable_control.persistence import commands, internals
from durable_control.persistence.internals import ResultBody, WorkerFence
from durable_control.persistence import reconciliation_authority
from durable_control.persistence.queries import inbox, lookups
from durable_control.persistence.wait_mechanics import WaitSpec
from durable_control.ports import CheckpointPublisher, Clock, ContextAppender, JournalMailboxReader

from durable_control.model.enums import WaitResolutionKind, WaitSubmissionSource
from durable_control.persistence.wait_mechanics import WaitSubmission
from durable_control.persistence.commands.settle_wait import settle_wait_participant
from durable_control.persistence.commands.publish_background_tool import (
    BackgroundToolChildPlan,
    TOOL_ADAPTER_ID,
    TOOL_ADAPTER_VERSION,
    background_tool_run_id,
)
from durable_control.ports import ApplicationMailbox
from durable_control.persistence.application import install_application_participants


@dataclass(frozen=True, slots=True)
class WorkerIdentity:
    """Everything the port needs to act for one execution.

    Attributes:
        fence: Lease and execution identity presented on every Worker write.
        binding: Exact Adapter kind, id, version and digest fixed when the Run
            was created.

    Example:
        A chapter-12 Worker identity carries the Run's attempt fence and the
        persisted ``chapter-extractor@2`` binding into its command port.
    """

    fence: WorkerFence
    binding: BindingRef


@dataclass(frozen=True)
class _MailboxAnswer:
    """Transaction-scoped bridge; the application never obtains durable commands."""

    connection: sqlite3.Connection
    now_us: int

    def __call__(self, wait_id: str, answer_id: str, answer_json: str) -> None:
        settle_wait_participant(self.connection, WaitSubmission(wait_id=wait_id,
            resolution_kind=WaitResolutionKind.EXTERNAL_ACCEPTED,
            resolution_json=canonical_json({'answer_id': answer_id}),
            submission_source=WaitSubmissionSource.EXTERNAL,
            accepted_submission_id=answer_id,
            result_body=ResultBody(result_ref=answer_id, result_kind=ResultKind.RUN_OUTPUT,
                storage_kind=StorageKind.INLINE, payload_json=answer_json)), now_us=self.now_us)


class WorkerCommandPort:
    """The only way a Worker process touches the control database.

    Args:
        database: Control database named by the Worker launch.
        identity: Fenced Run/Attempt identity and exact Adapter binding.
        clock: Source of timestamps submitted with Worker writes.
        registry: Worker-local trusted registry used to resolve child bindings
            and reconciliation Adapters.

    Example:
        After launch, a Worker builds this port for ``run-chapter-12``; every
        heartbeat and outcome write carries the same Attempt fence.
    """

    __slots__ = ("_database", "_identity", "_clock", "_registry")

    def __init__(
        self,
        database: ControlDatabase,
        identity: WorkerIdentity,
        *,
        clock: Clock,
        registry: TrustedRegistry,
    ) -> None:
        """Bind the port to one execution.

        Args:
            database: Control database path selected by the launch spec.
            identity: This Worker execution's fence and immutable binding.
            clock: Injected source of command timestamps.
            registry: Trusted registry used to resolve exact child bindings.

        Returns:
            None.

        Example:
            The chapter-12 Worker receives its identity from ``WorkerLaunchSpec``
            and can then heartbeat only that Attempt through this port.
        """
        self._database = database
        self._identity = identity
        self._clock = clock
        self._registry = registry
        if registry is not None:
            install_application_participants(database, registry)

    # ------------------------------------------------------------------ #
    # Reads
    # ------------------------------------------------------------------ #

    def remote_stop_grace_remaining_us(self) -> int:
        """Return the shortest active cancellation grace left for this Run.

        A missing or expired grace yields zero. The Worker only uses this
        bound to query a remote stop before submitting its fenced seal.

        Returns:
            Non-negative microseconds until the persisted remote-stop grace
            expires; returns ``0`` when no active grace exists.

        Example:
            With one second left in the chapter's cancellation window, this
            returns the remaining positive microsecond count; after expiry it
            returns ``0``.
        """
        connection = self._database.connect()
        try:
            deadline = lookups.remote_stop_grace_deadline(connection, self._identity.fence.run_id)
        finally:
            connection.close()
        return max(0, int(deadline) - self._clock.now_us()) if deadline is not None else 0

    def execution_context(self) -> ExecutionContext:
        """Read the immutable basis this Attempt executes from.

        Returns:
            Immutable ``ExecutionContext`` built from the Run's fixed
            definition, current Attempt and accepted checkpoint/Wait result.

        Raises:
            PreconditionFailed: If the Run or Attempt does not exist.

        Example:
            The chapter-12 Adapter receives the persisted input digest, exact
            binding and current Attempt identity from this projection.
        """
        fence = self._identity.fence
        connection = self._database.connect()
        try:
            run = lookups.read_run(connection, fence.run_id)
            attempt = lookups.read_attempt(connection, fence.attempt_id)
            source = (lookups.read_attempt(connection, attempt.origin.source_attempt_id)
                      if attempt.origin is not None else None)
        finally:
            connection.close()
        return ExecutionContext(
            run_id=run.run_id,
            attempt_id=attempt.attempt_id,
            run_execution_epoch=attempt.run_execution_epoch,
            binding=self._identity.binding,
            contract=run.contract,
            input_json=run.input_json,
            input_digest=run.input_digest,
            authorization_ref=run.authorization_ref,
            checkpoint_ref=run.checkpoint_ref,
            wait_result_ref=None if run.wait is None else run.wait.result_ref,
            session_id=run.session_id,
            task_id=run.task_id,
            turn_id=run.turn_id,
            execution_reason=attempt.execution_reason,
            source_attempt_id=source.attempt_id if source is not None else None,
            source_attempt_started_at_us=source.started_at_us if source is not None else None,
        )

    def read_result(self, result_ref: str) -> str:
        """Read an immutable result body.

        Args:
            result_ref: Immutable result reference, such as
                ``"result-run-chapter-12"``.

        Returns:
            Canonical JSON body persisted under that immutable result reference.

        Example:
            A resuming chapter Adapter reads the accepted checkpoint reference
            and receives its stored JSON body.
        """
        connection = self._database.connect()
        try:
            return lookups.read_result_payload(connection, result_ref)
        finally:
            connection.close()

    # ------------------------------------------------------------------ #
    # Writes
    # ------------------------------------------------------------------ #

    def append_journal_batch(self, batch_json: str, publisher, context_appender=None) -> None:
        """Append only this Worker's Run through a fenced journal command.

        The command owns one short transaction; application records and anchor
        publication participate through the injected publisher. Errors propagate.

        Args:
            batch_json: Canonicalizable batch for this Worker's Run and sequence.
            publisher: Application participant bound by the trusted registration.

        Raises:
            PreconditionFailed: Batch ownership or sequence is invalid.
            FenceRejected: The current RUNNING execution position was lost.
            IdempotencyConflict: An accepted Run/sequence has different content.

        Returns:
            None only after the batch is committed or identically replayed.
        """
        batch = json.loads(batch_json)
        if batch["run_id"] != self._identity.fence.run_id:
            raise PreconditionFailed("journal belongs to another run")
        commands.open_append_journal_batch(self._database, publisher,
            request=commands.JournalSubmission(self._identity.fence, batch["seq"], canonical_json(batch)),
            now_us=self._clock.now_us(), context_appender=context_appender)

    def publish_background_tool(
        self, receipt_json: str, batch_json: str, publisher, context_appender=None
    ) -> None:
        """Atomically admit one detached TOOL child and its parent journal batch.

        The Worker supplies only its fenced identity and trusted registry.  The
        command derives the child Run, ownership, Tool binding, authorization
        reference and completion notification from the prepared receipt; no
        model-provided child command is accepted.

        Args:
            receipt_json: Prepared Tool receipt serialized by the Agent runtime.
            batch_json: Parent journal batch containing the accepted launch.
            publisher: Trusted application journal participant.
            context_appender: Optional notification context participant carried
                by a context-bearing Agent Worker.

        Returns:
            ``None`` after child admission and journal publication commit in one
            fenced transaction.

        Raises:
            PreconditionFailed: If the receipt is not owned by this Run, the
                current fence is stale, or either payload is malformed.
        """
        if publisher is None:
            raise PreconditionFailed("background Tool publication requires an application journal")
        commands.open_publish_background_tool(
            self._database,
            commands.PublishBackgroundToolRequest(
                authority=commands.WorkerAuthority(self._identity.fence),
                receipt_json=receipt_json,
                batch_json=batch_json,
            ),
            publisher=publisher,
            now_us=self._clock.now_us(),
            context_appender=context_appender,
            child_factory=self._background_tool_child_request,
        )

    def read_mailbox(self, publisher) -> str:
        """Read only this current RUNNING recipient's mail without consuming it.

        Raises:
            FenceRejected: This Attempt was replaced or is no longer running.
        """
        connection = self._database.connect()
        try:
            connection.execute('BEGIN')
            internals.require_worker_fence(connection, self._identity.fence,
                allowed_stages=frozenset({AttemptStage.RUNNING}))
            return publisher.read_mailbox(connection, self._identity.fence.run_id) if isinstance(publisher, JournalMailboxReader) else '[]'
        finally:
            connection.close()

    def read_child_reconciliations(self, child_run_id: str):
        """Read a terminal direct child's actionable obligations under this Attempt's fence."""
        connection = self._database.connect()
        try:
            connection.execute("BEGIN")
            internals.require_worker_fence(connection, self._identity.fence,
                allowed_stages=frozenset({AttemptStage.RUNNING}))
            return lookups.open_child_reconciliations(connection, self._identity.fence.run_id, child_run_id)
        finally:
            connection.close()

    def validate_dispatch(self, connection, parent_id: str) -> None:
        """Reject stale or foreign Workers within the child creation transaction."""
        run, _ = internals.require_worker_fence(connection, self._identity.fence,
            allowed_stages=frozenset({AttemptStage.RUNNING}))
        if run["run_id"] != parent_id or run["stage"] != "RUNNING":
            raise PreconditionFailed("dispatch requires its running parent")

    def mailbox_command(self, command_json: str, publisher) -> str:
        """Enlist a trusted application mailbox under the current RUNNING fence.

        The application may answer a validated EXTERNAL wait through the narrow
        callback. Existing settle_wait owns all durable answer mechanics; neither
        this method nor the participant dispatches or wakes a Worker. Exceptions
        roll back both application and durable writes.
        """
        if not isinstance(publisher, ApplicationMailbox):
            raise PreconditionFailed('application mailbox is unavailable')
        with self._database.transaction() as connection:
            run, _ = internals.require_worker_fence(connection, self._identity.fence,
                allowed_stages=frozenset({AttemptStage.RUNNING}))
            if run['stage'] != 'RUNNING':
                raise PreconditionFailed('mailbox commands require a RUNNING Run')
            answer = _MailboxAnswer(connection, self._clock.now_us())
            return publisher.mailbox_command(connection, run_id=self._identity.fence.run_id,
                command_json=command_json, now_us=answer.now_us, answer=answer)

    def journal_head(self, publisher) -> int:
        """Read the accepted sequence without granting the Adapter SQL access."""
        connection = self._database.connect()
        try:
            return publisher.journal_head(connection, self._identity.fence.run_id)
        finally:
            connection.close()

    def read_journal_checkpoint(self, reference_json: str, publisher) -> str:
        """Read this Run's reference using one consistent database snapshot."""
        connection = self._database.connect()
        try:
            connection.execute("BEGIN")
            return publisher.read_journal_checkpoint(connection, self._identity.fence.run_id, reference_json)
        finally:
            connection.close()


    def heartbeat(self, lease_us: int) -> None:
        """Renew the lease.

        Args:
            lease_us: Positive lease duration in microseconds, added to the
                injected clock reading to form the new expiry.

        Returns:
            None.

        Raises:
            FenceRejected: If this Worker no longer holds the execution.

        Example:
            With ``now_us=1_800_000_000_000_000`` and a
            ``lease_us=30_000_000``, the Attempt expiry becomes
            ``1_800_000_030_000_000`` if the fence remains valid.
        """
        now = self._clock.now_us()
        commands.open_heartbeat_attempt(
            self._database, self._identity.fence, now_us=now, lease_expires_at_us=now + lease_us
        )

    def seal_success(self, result: OutcomeBody) -> None:
        """Submit a SUCCESS outcome.

        Args:
            result: Canonical serialized body returned by the Adapter after
                successful execution.

        Returns:
            None.

        Example:
            A successful chapter extractor passes its serialized extraction
            result; the method commits a SUCCESS seal under the Worker fence.
        """
        self._seal(
            OutcomeKind.SUCCESS,
            SealReason.HANDLER_RETURNED,
            commands.AcceptVerdict(Verdict.SUCCESS, TerminalReason.HANDLER_SUCCESS),
            result_body=self._body(result, "result"),
        )

    def seal_failure(self, failed: Failed) -> None:
        """Submit a returned FAILURE with the follow-up the decision permits.

        Args:
            failed: Normalized failure body and optional uncertain-effect report.

        Returns:
            None.

        Example:
            A returned chapter Handler failure with no uncertain effect follows
            the Run's persisted failure policy; an uncertain effect also opens a
            reconciliation obligation in the same seal transaction.
        """
        follow_up = self._failure_follow_up(
            handler_reported_uncertain_effect=failed.uncertain_effect is not None
        )
        reconciliation = None
        if failed.uncertain_effect is not None:
            effect = failed.uncertain_effect
            reconciliation = commands.ReconciliationSpec(
                reconciliation_id=f"{self._identity.fence.attempt_id}:reported-effect",
                effect_intent_id=effect.effect_intent_id,
                target_kind=_target_kind(self._identity.binding),
                target_identity_json=effect.target_identity_json,
                reason=ReconciliationReason.UNSAFE_EFFECT_UNKNOWN,
                reason_ref=self._identity.fence.attempt_id,
                evidence_json=effect.evidence_json,
            )
        self._seal(
            OutcomeKind.FAILURE,
            SealReason.HANDLER_RETURNED,
            follow_up,
            result_body=self._body(failed.result, "result"),
            reconciliation=reconciliation,
        )

    def seal_cancelled(
        self, remote: RemoteCancelResult | None = None, *,
        original_remote: RemoteCancelResult | None = None,
        query_stopped: bool = False,
    ) -> None:
        """Submit that the Handler observed cancellation and stopped.

        When the Adapter has a remote side, its stop result is recorded as typed
        evidence. Any result short of ``CONFIRMED`` leaves a
        ``REMOTE_UNCONFIRMED`` reconciliation; local cancellation completes while the
        remote uncertainty remains explicit.

        Args:
            remote: Final remote-stop result, or ``None`` when the Adapter has no
                remote side.
            original_remote: Initial idempotent stop-request result, retained when a
                later query confirms STOPPED.
            query_stopped: Whether a query, rather than the stop request, supplied the
                STOPPED confirmation.

        Returns:
            ``None`` after the CANCELLED seal and any remote reconciliation obligation
            commit together.

        Raises:
            PreconditionFailed: If a remote doubt needs reconciliation but the
                registered Adapter does not expose remote-stop control.
            FenceRejected: If this Worker no longer holds the execution fence.

        Example:
            A local-only chapter Adapter calls ``seal_cancelled()`` with no remote
            evidence. A remote Adapter whose initial stop returns UNKNOWN and whose
            query confirms STOPPED passes both results with ``query_stopped=True``.
        """
        reconciliation = None
        error = "{}"
        if remote is not None:
            fence = self._identity.fence
            evidence = {"remote_cancel": str(original_remote or remote)}
            if query_stopped:
                evidence["remote_query"] = "STOPPED"
            error = json.dumps(evidence, sort_keys=True)
            if remote is not RemoteCancelResult.CONFIRMED:
                adapter = self._registry.resolve(self._identity.binding).adapter
                if not isinstance(adapter, RemoteStopControl):
                    raise PreconditionFailed("a remote-stop doubt needs a registered stop control")
                target = adapter.remote_stop_target(self.execution_context().input_json)
                reconciliation = commands.ReconciliationSpec(
                    reconciliation_id=f"{fence.attempt_id}:remote-cancel",
                    effect_intent_id=f"{fence.run_id}:{fence.attempt_id}:remote-stop",
                    target_kind=target.target_kind,
                    target_identity_json=target.identity_json,
                    reason=ReconciliationReason.REMOTE_UNCONFIRMED,
                    reason_ref=fence.attempt_id,
                    evidence_json=error,
                )
        self._seal(
            OutcomeKind.CANCELLED,
            SealReason.HANDLER_RETURNED,
            commands.EnterCancelling(),
            reconciliation=reconciliation,
            error_json=error,
        )

    def consume_pending_notifications(self, appender: ContextAppender) -> tuple[str, ...]:
        """Consume one bounded batch of this Run's pending completions.

        Args:
            appender: Application context port whose append and context-version
                reads participate in the notification-consumption transaction.

        Returns:
            Tuple of consumed notification ids; ``()`` when no pending
            completion is eligible.

        Raises:
            FenceRejected: If this Worker no longer holds the execution.
            PreconditionFailed: If the context moved between read and append;
            the next safe boundary retries.

        Example:
            At a safe chapter boundary, the Agent receives the notification id
            for a completed extraction child after the event and context update
            commit together.
        """
        fence = self._identity.fence
        connection = self._database.connect()
        try:
            pending = inbox.pending_notifications(connection, recipient_run_id=fence.run_id)
            session_id = lookups.read_run(connection, fence.run_id).session_id
            version = appender.current_context_version(connection, session_id=session_id)
        finally:
            connection.close()
        if not pending:
            return ()
        ids = tuple(candidate.notification_id for candidate in pending)
        result = commands.open_consume_notifications(
            self._database,
            appender,
            fence=fence,
            context_submission_id=f"{fence.attempt_id}:context:{version}",
            notification_ids=ids,
            expected_context_version=version,
            now_us=self._clock.now_us(),
        )
        return result.consumed_notification_ids

    def reconcile_with_adapter(self, reconciliation_id: str) -> bool:
        """Query the obligation Run's own Adapter about its recorded target, then submit.

        The Adapter is resolved from this Worker's trusted registry using the
        obligation Run's fixed binding, never from caller-supplied identity. Authority
        is checked before any outside query: the obligation must be OPEN and this
        execution must still be live and authorized over it. Unauthorized callers do
        not cause a query, even when the Adapter would have returned no answer. The
        submission is authorized again inside the command transaction.

        Args:
            reconciliation_id: Persisted OPEN obligation id naming the uncertain
                outside effect.

        Returns:
            ``True`` when conclusive evidence was submitted; ``False`` when the
            authorized Adapter query returned no resolution.

        Raises:
            PreconditionFailed: If the obligation is not OPEN, this execution has no
                authority over it, or its bound Adapter cannot reconcile effects.
            FenceRejected: If this execution is no longer live.

        Example:
            The owner MainAgent calls this with the OPEN obligation id for its
            chapter-extraction Run. The trusted Adapter confirms the exact recorded
            target, the command submits that finding, and the call returns ``True``.
        """
        connection = self._database.connect()
        try:
            reconciliation_authority.authorize_before_query(
                connection, self._identity.fence, reconciliation_id, now_us=self._clock.now_us()
            )
            occurrence = lookups.read_reconciliation(connection, reconciliation_id)
            run = lookups.read_run(connection, occurrence.run_id)
        finally:
            connection.close()
        adapter = self._registry.resolve(binding_ref_of(run)).adapter
        if not isinstance(adapter, EffectReconciliation):
            raise PreconditionFailed(
                f"the Adapter of run {run.run_id!r} cannot query its effects"
            )
        finding = adapter.query_effect(occurrence.target_identity_json)
        if finding.resolution is None:
            return False
        self._submit(
            reconciliation_id,
            ResolutionEvidence(
                kind=finding.resolution,
                observed_target=finding.observed_target,
                detail=finding.detail_json,
            ),
            EvidenceProvenance.ADAPTER_QUERY,
        )
        return True

    def submit_evidence(self, reconciliation_id: str, evidence: ResolutionEvidence) -> None:
        """Submit evidence about an obligation under this execution's fence.

        Only the authority form is derived here — the owner's execution if this
        Run owns the obligation's Run, otherwise a user-turn Agent. Nothing is
        pre-checked: the command answers an identical resubmission from its
        receipt (even once the obligation is resolved and this fence expired)
        and authorizes a first submission in its own transaction; different
        evidence meets the receipt as a conflict, writing nothing.

        Args:
            reconciliation_id: OPEN obligation this execution is authorized to
                resolve.
            evidence: Typed finding tied to the obligation's exact target.

        Returns:
            None.

        Raises:
            ReconciliationConflictRecorded: If the obligation was already closed
            by another conclusion; raised after the conflict record committed.
            PreconditionFailed: If the command refuses this execution's authority.
            FenceRejected: If this execution is no longer live.

        Example:
            The owner Agent submits a confirmed finding for the chapter
            extraction target; the command records it under the live Worker
            fence.
        """
        self._submit(reconciliation_id, evidence, EvidenceProvenance.EXECUTION_REPORTED)

    def _submit(
        self,
        reconciliation_id: str,
        evidence: ResolutionEvidence,
        provenance: EvidenceProvenance,
    ) -> None:
        """Submit evidence and report a recorded loss only after it committed.

        Args:
            reconciliation_id: Persisted obligation identity.
            evidence: Typed target-specific finding submitted by this execution.
            provenance: Source class, such as ``EXECUTION_REPORTED`` or
                ``ADAPTER_QUERY``.

        Returns:
            None.

        Raises:
            ReconciliationConflictRecorded: If the submission lost (Q23 R11).

        Example:
            An identical replay reads its receipt; a different finding that
            loses to an already resolved obligation is recorded as a conflict
            before ``ReconciliationConflictRecorded`` is raised.
        """
        fence = self._identity.fence
        connection = self._database.connect()
        try:
            occurrence = lookups.read_reconciliation(connection, reconciliation_id)
            authority = reconciliation_authority.authority_form(
                connection, fence, reconciliation_id
            )
        finally:
            connection.close()
        result = commands.open_submit_reconciliation(
            self._database,
            commands.ReconciliationSubmission(
                effect_intent_id=occurrence.effect_intent_id,
                source_attempt_id=occurrence.source_attempt_id,
                evidence=evidence,
                authority=authority,
                provenance=provenance,
            ),
            now_us=self._clock.now_us(),
        )
        if result.conclusion is not DecisionOutcome.APPLIED:
            raise ReconciliationConflictRecorded(reconciliation_id, str(result.conclusion))

    def seal_rejected(self, reason: RejectionReason, detail: str) -> None:
        """Submit that the execution was refused before the Handler gate.

        The reason's scope decides the seal (AD04 as revised, ADR-0029 §20):

            * binding-scoped — ``ADAPTER_REJECTED``, the Run returns to admission;
            * Run-scoped — ``PREPARE_REFUSED`` with the structured refusal as the
                Run's result, and the Run ends FAILURE ``PREPARE_REFUSED``.

        Either way an already accepted cancellation wins (see :meth:`_seal`).

        Args:
            reason: Typed pre-Handler refusal and its binding/Run scope.
            detail: Diagnostic preserved in the seal and refusal result body.

        Returns:
            None.

        Example:
            A digest mismatch seals the binding-scoped refusal and returns the
            Run to admission; an invalid chapter input seals a Run-scoped
            ``PREPARE_REFUSED`` terminal failure.
        """
        binding = self._identity.binding
        if scope_of(reason) is RejectionScope.BINDING:
            self._seal(
                OutcomeKind.FAILURE,
                SealReason.ADAPTER_REJECTED,
                commands.ReturnToAdmission(),
                error_json=canonical_json({"adapter_rejected": str(reason), "detail": detail}),
            )
            return
        refusal = canonical_json(
            {
                "kind": "prepare_refused",
                "reason": str(reason),
                "binding": {
                    "kind": str(binding.kind),
                    "adapter_id": binding.adapter_id,
                    "adapter_version": binding.adapter_version,
                    "capability_digest": binding.capability_digest,
                },
                "detail": detail,
            }
        )
        self._seal(
            OutcomeKind.FAILURE,
            SealReason.PREPARE_REFUSED,
            commands.AcceptVerdict(Verdict.FAILURE, TerminalReason.PREPARE_REFUSED),
            result_body=self._body(OutcomeBody(refusal), "result"),
            error_json=canonical_json({"prepare_refused": str(reason)}),
        )

    def suspend(
        self, suspended: Suspended, *, checkpoint_publisher: CheckpointPublisher | None = None
    ) -> None:
        """Submit a suspension: checkpoint, one Wait round, and its children.

        Child Runs are bound through this Worker's trusted registry; the Adapter
        named them by exact binding only (AD05).

        Args:
            suspended: Normalized checkpoint, Wait round and exact child Run
                requests returned by the Adapter.
            checkpoint_publisher: Optional application continuation port; its
                write joins the checkpoint/Wait/child commit transaction.

        Returns:
            None.

        Example:
            A chapter planner suspending on two child extraction Runs submits
            one checkpoint, an ALL/SUCCESS Wait round and both exact child
            bindings in the same transaction.
        """
        fence = self._identity.fence
        commands.open_suspend_with_waits(
            self._database,
            commands.SuspendRequest(
                authority=commands.WorkerAuthority(fence),
                join_mode=suspended.join_mode,
                acceptance=suspended.acceptance,
                waits=tuple(
                    WaitSpec(
                        wait_id=wait.wait_id,
                        participant_key=wait.participant_key,
                        kind=wait.kind,
                        condition_json=wait.condition_json,
                        target_run_id=wait.target_run_id,
                        deadline_at_us=wait.deadline_at_us,
                    )
                    for wait in suspended.waits
                ),
                checkpoint_body=self._body(suspended.checkpoint, "checkpoint", ResultKind.CHECKPOINT),
                children=tuple(self._child_request(child) for child in suspended.children),
            ),
            now_us=self._clock.now_us(),
            checkpoint_publisher=checkpoint_publisher,
        )

    # ------------------------------------------------------------------ #
    # Implementation
    # ------------------------------------------------------------------ #

    def _seal(
        self,
        outcome_kind: OutcomeKind,
        seal_reason: SealReason,
        follow_up: commands.AcceptVerdict
        | commands.ArrangeRetry
        | commands.EnterCancelling
        | commands.ReturnToAdmission,
        *,
        result_body: ResultBody | None = None,
        reconciliation: commands.ReconciliationSpec | None = None,
        error_json: str = "{}",
    ) -> None:
        """Submit one seal under WorkerAuthority.

        The follow-up is proposed from what the Worker read; if the Run has been
        cancelled since, the command refuses anything but ``EnterCancelling``
        (:class:`~durable_control.errors.RunIsCancelling`) and the same outcome
        is submitted again following the cancellation. Nothing was written by
        the refused attempt, so this is not a conflicting re-submission.

        Args:
            outcome_kind: Closed outcome category produced by the Worker.
            seal_reason: Typed reason this Attempt stopped accepting writes.
            follow_up: Persisted next action: terminal verdict, retry
                arrangement, cancellation, or return to admission.
            result_body: Optional immutable result body published by this seal.
            reconciliation: Optional uncertain-effect obligation committed with
                the seal.
            error_json: Canonical JSON diagnostics attached to the seal.

        Returns:
            None.

        Example:
            If a chapter Handler succeeds while cancellation races its return,
            the first non-cancelling follow-up is refused without a write and
            this helper retries the same outcome with ``EnterCancelling``.
        """
        request = commands.SealAttemptRequest(
            authority=commands.WorkerAuthority(self._identity.fence),
            outcome_kind=outcome_kind,
            seal_reason=seal_reason,
            follow_up=follow_up,
            result_body=result_body,
            reconciliation=reconciliation,
            error_json=error_json,
        )
        try:
            commands.open_seal_attempt(self._database, request, now_us=self._clock.now_us())
        except RunIsCancelling:
            if isinstance(follow_up, commands.EnterCancelling):
                raise
            commands.open_seal_attempt(
                self._database,
                dataclasses.replace(request, follow_up=commands.EnterCancelling()),
                now_us=self._clock.now_us(),
            )

    def _failure_follow_up(
        self, *, handler_reported_uncertain_effect: bool
    ) -> commands.AcceptVerdict | commands.ArrangeRetry:
        """Decide what a returned failure permits, from the Run as persisted.

        Args:
            handler_reported_uncertain_effect: True when the Handler reports an
                uncertain outside effect; such a failure never arranges retry.

        Returns:
            ``ArrangeRetry`` when the persisted policy permits a safe retry;
            otherwise ``AcceptVerdict`` with the chosen terminal failure reason.

        Example:
            A normal chapter extraction failure may arrange a retry when budget
            remains; the same failure with uncertain graph-side effects returns
            a terminal verdict and is never blindly replayed.
        """
        fence = self._identity.fence
        now = self._clock.now_us()
        connection = self._database.connect()
        try:
            run = lookups.read_run(connection, fence.run_id)
            attempt = lookups.read_attempt(connection, fence.attempt_id)
        finally:
            connection.close()
        not_before = now + retry_backoff_us(run.policy, run.retry_budget_used)
        decision = decide_recovery(
            RecoveryInputs(
                policy=run.policy,
                contract=run.contract,
                retry_budget_used=run.retry_budget_used,
                outcome_kind=OutcomeKind.FAILURE,
                seal_reason=SealReason.HANDLER_RETURNED,
                handler_reported_uncertain_effect=handler_reported_uncertain_effect,
                attempt_started_at_us=attempt.started_at_us,
                not_before_at_us=not_before,
            )
        )
        if isinstance(decision, RetryPermitted):
            return commands.ArrangeRetry(
                not_before_at_us=not_before, reason=decision.reason, reason_ref=fence.attempt_id
            )
        terminal = (
            decision.terminal_reason
            if isinstance(decision, RetryRefused)
            else TerminalReason.HANDLER_FAILURE
        )
        return commands.AcceptVerdict(Verdict.FAILURE, terminal)

    def _body(
        self, body: OutcomeBody, role: str, kind: ResultKind = ResultKind.RUN_OUTPUT
    ) -> ResultBody:
        """Wrap an outcome body for publication under a stable reference.

        Args:
            body: Canonical JSON body to publish.
            role: Stable reference role, normally ``"result"`` or
                ``"checkpoint"``.
            kind: Stored result category; checkpoint publication uses
                ``CHECKPOINT`` and ordinary output defaults to ``RUN_OUTPUT``.

        Returns:
            ``ResultBody`` whose stable reference combines Attempt id, role and
            the body's content digest, so a
            re-submitted seal publishes the identical row.

        Example:
            A checkpoint for ``attempt-run-chapter-12-1`` published with role
            ``checkpoint`` receives a reference derived from that Attempt,
            role and the exact checkpoint payload digest.
        """
        attempt_id = self._identity.fence.attempt_id
        return ResultBody(
            result_ref=f"{attempt_id}:{role}:{digest_of(body.payload_json)[:16]}",
            result_kind=kind,
            storage_kind=StorageKind.INLINE,
            payload_json=body.payload_json,
        )

    def _child_request(self, child: ChildSpec) -> commands.CreateRunRequest:
        """Build the creation of a child Run from its exact binding.

        Args:
            child: Exact child kind, Adapter binding identity, input and
                authorization declared by the suspension.

        Returns:
            ``CreateRunRequest`` with binding and contract supplied by the
            trusted registry and a conservative policy the bound permits.

        Example:
            A chapter planner's child spec for ``chapter-extract-ch12`` becomes
            a child request owned by the parent Run, with its exact registry
            binding and bounded retry policy.
        """
        binding = self._registry.bind(child.kind, child.adapter_id, child.adapter_version)
        policy = child_recovery_policy(
            binding.contract,
            remote_stop_window_us=self._registry.remote_stop_window_for(
                child.kind, binding.contract
            ),
        )
        fence = self._identity.fence
        parent = self.execution_context()
        return commands.CreateRunRequest(
            run_id=child.run_id,
            session_id=parent.session_id,
            kind=child.kind,
            input_json=child.input_json,
            idempotency_scope=f"child-of:{fence.run_id}",
            binding=binding,
            authorization_ref=child.authorization_ref,
            policy=policy,
            owner_run_id=fence.run_id,
            created_by_run_id=fence.run_id,
            turn_id=parent.turn_id,
            task_id=parent.task_id,
        )

    def _background_tool_child_request(
        self, plan: BackgroundToolChildPlan
    ) -> commands.CreateRunRequest:
        """Translate one validated background Tool plan into a create request.

        The compound command owns receipt and fence validation; this Worker port
        owns the only background-specific ``CreateRunRequest`` construction.
        The identity checks here make the callback unusable for a model-selected
        owner or arbitrary child id even if it is called outside the command.
        """
        parent_run_id = self._identity.fence.run_id
        if plan.parent_run_id != parent_run_id:
            raise PreconditionFailed("background Tool child is not owned by this Worker")
        if plan.run_id != background_tool_run_id(parent_run_id, plan.tool_call_id):
            raise PreconditionFailed("background Tool child id does not match its Tool call")
        binding = self._registry.bind(
            RunKind.TOOL, TOOL_ADAPTER_ID, TOOL_ADAPTER_VERSION
        )
        policy = child_recovery_policy(
            binding.contract,
            remote_stop_window_us=self._registry.remote_stop_window_for(
                RunKind.TOOL, binding.contract
            ),
        )
        return commands.CreateRunRequest(
            run_id=plan.run_id,
            session_id=plan.session_id,
            kind=RunKind.TOOL,
            input_json=plan.input_json,
            idempotency_scope=f"child-of:{parent_run_id}",
            binding=binding,
            authorization_ref=plan.authorization_ref,
            policy=policy,
            owner_run_id=parent_run_id,
            created_by_run_id=parent_run_id,
            turn_id=plan.turn_id,
            task_id=plan.task_id,
            completion_delivery=CompletionDelivery.NOTIFY,
            completion_recipient_run_id=parent_run_id,
        )


def _target_kind(binding: BindingRef) -> ReconciliationTargetKind:
    """Return the reconciliation target kind for an Adapter's RunKind.

    Args:
        binding: Exact Adapter binding whose Run kind selects the target class.

    Returns:
        ``TOOL_EFFECT`` for a Tool, ``SERVICE_EFFECT`` for a Service,
        ``EXTERNAL_RESOURCE`` otherwise.

    Example:
        A Tool Run's uncertain effect is classified ``TOOL_EFFECT``; a chapter
        extraction Run falls through to ``EXTERNAL_RESOURCE``.
    """
    return {
        RunKind.TOOL: ReconciliationTargetKind.TOOL_EFFECT,
        RunKind.SERVICE: ReconciliationTargetKind.SERVICE_EFFECT,
    }.get(binding.kind, ReconciliationTargetKind.EXTERNAL_RESOURCE)
