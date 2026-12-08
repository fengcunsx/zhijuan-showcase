"""The Attempt: one execution authorisation, its fence, and what it produced."""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    AttemptStage,
    ExecutionReason,
    OutcomeKind,
    SealReason,
)

_SEALED_STAGES = frozenset({AttemptStage.SEALED, AttemptStage.FINALIZED})


@dataclass(frozen=True, slots=True)
class RetryOrigin:
    """Provenance for an attempt admitted as a recovery retry.

        Args:
            source_attempt_id: Earlier Attempt whose failed/lost execution led to recovery.
            retry_ordinal: One-based recovery retry count for this Run.

        Example:
            The replacement of ``attempt-run-novel7-ch12-1`` records ordinal 1, so a late
            submission from that source cannot be mistaken for the new chapter attempt.
    """

    source_attempt_id: str
    retry_ordinal: int

    def __post_init__(self) -> None:
        """Validate retry provenance before it is attached to an Attempt.

            Raises:
                InvariantViolation: The source id is empty or the retry ordinal is not positive.

            Returns:
                None when the source and ordinal form valid recovery provenance.

            Example:
                Source ``attempt-run-novel7-ch12-1`` with ordinal 1 passes; ordinal 0 is refused.
        """
        if not self.source_attempt_id:
            raise InvariantViolation("a retry origin must name its source attempt")
        if self.retry_ordinal <= 0:
            raise InvariantViolation("retry ordinals start at 1")


@dataclass(frozen=True, slots=True)
class AttemptSeal:
    """Typed outcome and stop reason accepted for one execution, with its durable references.

        Args:
            outcome_kind: Worker or system outcome such as SUCCESS or FAILURE.
            seal_reason: Specific reason the Attempt stopped accepting submissions.
            sealed_at_us: Positive instant in the injected clock domain.
            result_ref: Immutable published result, when the outcome has one.
            checkpoint_ref: Saved continuation checkpoint for a suspension, if applicable.
            error_json: Canonical failure details, defaulting to an empty object.
            reconciliation_id: Obligation created for an uncertain external effect, if any.

        Example:
            Successful extraction of chapter 12 can seal with SUCCESS/HANDLER_RETURNED at
            ``4_100_000`` and result ref ``result-run-novel7-ch12``; a suspended Agent uses its
            checkpoint ref and does not claim an ordinary completed result.
    """

    outcome_kind: OutcomeKind
    seal_reason: SealReason
    sealed_at_us: int
    result_ref: str | None = None
    checkpoint_ref: str | None = None
    error_json: str = "{}"
    reconciliation_id: str | None = None

    def __post_init__(self) -> None:
        """Require the seal instant to be positive in the persisted clock domain.

            Raises:
                InvariantViolation: ``sealed_at_us`` is zero or negative.

            Returns:
                None for a seal with a positive accepted instant.

            Example:
                A seal at ``4_100_000`` passes model construction; timestamp 0 is rejected.
        """
        if self.sealed_at_us <= 0:
            raise InvariantViolation("a seal needs the instant it was accepted")


@dataclass(frozen=True, slots=True)
class Attempt:
    """One claimed execution of a Run, owned by a Worker fence and lease epoch.

        Row-local invariants require unsealed CLAIMED/RUNNING and sealed SEALED/FINALIZED states,
        a start instant exactly when RUNNING, a finalize instant exactly when FINALIZED, and retry
        provenance exactly for RECOVERY_RETRY. The cross-row requirement that FINALIZED follows a
        REAPED Group is enforced transactionally by ``reap_and_finalize``.

        Args:
            attempt_id: Unique execution identity.
            run_id: Parent logical work item.
            attempt_number: One-based execution number within the Run.
            run_execution_epoch: Run-level fence captured by the claim.
            execution_reason: Initial dispatch or recovery retry reason.
            origin: Source Attempt and ordinal for recovery, or None on initial execution.
            execution_basis_json: Canonical immutable input/binding snapshot.
            execution_basis_digest: Digest of exactly that snapshot.
            stage: Attempt lifecycle stage.
            claimed_at_us: Claim instant in the shared clock domain.
            started_at_us: Worker start instant, or None while CLAIMED.
            finalized_at_us: Group-reap finalization instant, or None until FINALIZED.
            startup_deadline_at_us: Latest instant allowed for startup readiness.
            worker_id: Worker identity holding the current execution fence.
            lease_epoch: Positive owner generation for Worker submissions.
            lease_expires_at_us: Current lease deadline.
            heartbeat_at_us: Latest observed Worker heartbeat.
            first_heartbeat_at_us: Initial RUNNING heartbeat, or None before proof.
            seal: Accepted terminal outcome, or None before sealing.

        Example:
            The first execution of ``run-novel7-ch12`` starts as Attempt 1 at epoch 1 in CLAIMED
            with no start time or seal. After the Worker-ready transaction it is RUNNING with a
            start instant; the terminal seal arrives later, and finalization waits for Group reap.
    """

    attempt_id: str
    run_id: str
    attempt_number: int
    run_execution_epoch: int
    execution_reason: ExecutionReason
    origin: RetryOrigin | None
    execution_basis_json: str
    execution_basis_digest: str
    stage: AttemptStage
    claimed_at_us: int
    started_at_us: int | None
    finalized_at_us: int | None
    startup_deadline_at_us: int
    worker_id: str
    lease_epoch: int
    lease_expires_at_us: int
    heartbeat_at_us: int
    first_heartbeat_at_us: int | None
    seal: AttemptSeal | None

    def __post_init__(self) -> None:
        """Run every row-local invariant check before accepting an Attempt model.

            Raises:
                InvariantViolation: Any identity, lifecycle/seal, timing or retry-origin relation is
                    inconsistent. Cross-row Group state is intentionally checked by the command layer.

            Returns:
                None after all local checks pass.

            Example:
                A CLAIMED chapter Attempt with no start instant or seal passes; attaching a seal while
                it is still CLAIMED fails before a persistence command can write it.
        """
        self._check_identity()
        self._check_stage_and_seal()
        self._check_timing()
        self._check_origin()

    def _check_identity(self) -> None:
        """Require identities, digest and fencing/count fields to be present and positive.

            Raises:
                InvariantViolation: Attempt or Run id/Worker id/digest is empty, or an ordinal,
                    execution epoch or lease epoch is below 1.

            Returns:
                None after identity and monotonic sequence fields are valid.

            Example:
                Attempt ``attempt-run-novel7-ch12-1`` for ``run-novel7-ch12`` at attempt number 1,
                execution epoch 1 and lease epoch 1 passes; attempt number 0 is rejected.
        """
        if not self.attempt_id or not self.run_id:
            raise InvariantViolation("an attempt needs attempt and run identities")
        if self.attempt_number <= 0:
            raise InvariantViolation("attempt numbers start at 1")
        if self.run_execution_epoch <= 0:
            raise InvariantViolation("an attempt is created at execution epoch 1 or later")
        if not self.execution_basis_digest:
            raise InvariantViolation("an attempt needs an immutable execution basis digest")
        if not self.worker_id:
            raise InvariantViolation("an attempt needs a worker identity")
        if self.lease_epoch <= 0:
            raise InvariantViolation("lease epochs start at 1")

    def _check_stage_and_seal(self) -> None:
        """Keep seal presence exactly aligned with terminal Attempt stages.

            Raises:
                InvariantViolation: SEALED/FINALIZED lacks a seal, or CLAIMED/RUNNING already has one.

            Returns:
                None when stage and seal presence agree.

            Example:
                CLAIMED with ``seal=None`` passes; FINALIZED with ``seal=None`` is invalid.
        """
        is_sealed_stage = self.stage in _SEALED_STAGES
        if is_sealed_stage != (self.seal is not None):
            raise InvariantViolation(f"{self.stage} and seal presence disagree")

    def _check_timing(self) -> None:
        """Keep lifecycle stage aligned with claim, start and finalization timestamps.

            Raises:
                InvariantViolation: Claim time is non-positive, CLAIMED has started, RUNNING lacks a
                    start time, or ``finalized_at_us`` is present outside FINALIZED (or missing within it).

            Returns:
                None when timestamp presence matches the stage.

            Example:
                A RUNNING chapter Worker with ``started_at_us`` set and no finalize time passes;
                RUNNING with no start instant is refused.
        """
        if self.claimed_at_us <= 0:
            raise InvariantViolation("an attempt needs the instant it was claimed")
        if self.stage is AttemptStage.CLAIMED and self.started_at_us is not None:
            raise InvariantViolation("a CLAIMED attempt has not started")
        if self.stage is AttemptStage.RUNNING and self.started_at_us is None:
            raise InvariantViolation("a RUNNING attempt needs a start instant")
        if (self.stage is AttemptStage.FINALIZED) != (self.finalized_at_us is not None):
            raise InvariantViolation("finalized_at_us exists exactly in FINALIZED")

    def _check_origin(self) -> None:
        """Require recovery provenance exactly for RECOVERY_RETRY attempts.

            Raises:
                InvariantViolation: An initial dispatch carries retry origin or a recovery retry lacks it.

            Returns:
                None when reason and provenance agree.

            Example:
                An initial chapter Attempt with ``origin=None`` passes; its replacement after a failed
                source Attempt must include that source id and the Run's next retry ordinal.
        """
        is_recovery = self.execution_reason is ExecutionReason.RECOVERY_RETRY
        if is_recovery != (self.origin is not None):
            raise InvariantViolation("a retry origin exists exactly for RECOVERY_RETRY")
