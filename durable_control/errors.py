"""Typed failures raised by the durable control plane.

Every command failure is one of these. Callers must be able to tell an
idempotent-replay conflict apart from a lost CAS race and from a stale fence,
because the three have different recovery duties: a conflict is a caller bug, a
failed precondition means "re-read and try again next cycle", and a rejected
fence means "this writer no longer owns the execution position and must stop".
"""

from __future__ import annotations


class DurableControlError(Exception):
    """Base class for failures in the durable control plane.

Callers catch this family when a command or projection cannot safely complete; more
specific subclasses distinguish a replay conflict, a stale fence, an integrity fault and
a retryable compare-and-set refusal.

Example:
    P5 catches an isolated DurableControlError from one stale Run candidate, records its
    failure, and continues scanning the remaining chapter Runs.
    """


class IdempotencyConflict(DurableControlError):
    """A previously accepted submission identity was reused with different content.

The owning command raises this before writing when an existing receipt's stored digest
differs from the new canonical request digest.

Args:
    identity: Stable command identity already present, such as the Wait result reference.
    stored_digest: Digest committed by the first accepted submission.
    submitted_digest: Digest of the conflicting retry.

Example:
    Reusing ``wait-ch12:decision-1`` with a different decision body raises this conflict;
    the transaction writes nothing and the original receipt remains authoritative.
    """

    def __init__(self, identity: str, *, stored_digest: str, submitted_digest: str) -> None:
        """Capture the submission identity and the two content digests that disagreed.

Args:
    identity: Stable identity that was already accepted.
    stored_digest: Digest from its committed receipt.
    submitted_digest: Digest calculated for this conflicting submission.

Returns:
    None; the exception message and fields retain the conflict for the caller.

Example:
    A second Wait answer under ``wait-ch12:decision-1`` stores the original digest and
    the new digest on the raised exception, allowing the caller to diagnose the replay.
        """
        super().__init__(
            f"idempotency conflict for {identity!r}: "
            f"stored {stored_digest!r} != submitted {submitted_digest!r}"
        )
        self.identity = identity
        self.stored_digest = stored_digest
        self.submitted_digest = submitted_digest


class ReceiptCorrupted(DurableControlError):
    """A persisted submission receipt cannot faithfully answer a replay.

Raised when its payload fails digest verification or cannot be decoded into the command's
closed result shape. The command fails loudly rather than returning a plausible result.

Example:
    Replaying a chapter-12 result ref whose stored JSON no longer matches its digest raises
    ReceiptCorrupted and leaves the already committed Run state unchanged.
    """


class PreconditionFailed(DurableControlError):
    """A transactional state gate or compare-and-set no longer holds.

Ordinary precondition failures roll back the owning transaction; the caller should re-read
authoritative rows and let a later cycle reconsider the candidate rather than trusting its
stale projection. ``ReconciliationConflictRecorded`` is the explicit exception: its conflict
record commits before the refusal is raised.

Example:
    If another tick claims ``run-novel7-ch12`` after this tick scanned it READY,
    ``open_claim_run`` raises this failure and commits no second Attempt.
    """


class RunIsCancelling(PreconditionFailed):
    """A seal tried to apply a follow-up incompatible with accepted cancellation.

Cancellation remains authoritative: the Worker must submit ``EnterCancelling`` rather
than replace it with a retry, verdict or return to admission.

Example:
    A late chapter Worker failure after the Run entered CANCELLING cannot schedule retry;
    its ordinary seal raises RunIsCancelling and the cancellation cleanup continues.
    """


class FenceRejected(DurableControlError):
    """A writer's persisted fence no longer owns the target execution position.

Raised for stale Attempt, Worker, lease, Run execution or Reaper epochs. The rejection
leaves the current owner and its physical evidence untouched.

Example:
    After ``run-novel7-ch12`` has a replacement Attempt, a late heartbeat from its prior
    Attempt is rejected and cannot renew the replacement's lease.
    """


class InvariantViolation(DurableControlError):
    """A closed durable model was constructed with a forbidden field combination.

This signals a package programming error rather than a stale candidate that can be retried.

Example:
    Constructing a sealed Attempt without its required seal reason raises this during
    model validation before any command can persist it.
    """


class SessionAuthorityMissing(DurableControlError):
    """The shared database lacks usable Session authority required by durable foreign keys.

Schema installation refuses to create or repair the Session table because another package
owns that schema.

Example:
    Installing durable control beside a database without a compatible ``sessions`` table
    raises this error and leaves the database unchanged.
    """


class SchemaVersionMismatch(DurableControlError):
    """The durable schema version or shape is not the one this code supports.

There is no in-place migration path in normal bootstrap; the caller must provide a database
installed at the current version.

Args:
    expected: Schema version required by the running durable-control code.
    found: Version actually read from metadata, or None when metadata is absent.

Example:
    Opening a version-5 durable database with code requiring version 8 raises this mismatch;
    bootstrap does not silently upgrade it.
    """

    def __init__(self, *, expected: int, found: int | None) -> None:
        """Record the supported version and the metadata version found.

Args:
    expected: Schema version this code requires.
    found: Version read from the metadata row, or None when it is absent.

Returns:
    None; the exception retains both version values for the bootstrap diagnostic.

Example:
    Bootstrap requiring version 8 after reading version 5 raises an exception whose
    ``expected`` is 8 and ``found`` is 5.
        """
        super().__init__(f"schema version mismatch: expected {expected}, found {found}")
        self.expected = expected
        self.found = found


class DecisionIntegrityFault(DurableControlError):
    """Persisted human-decision disposition disagrees with its named event or authority.

This is an integrity fault, not a new answer opportunity: retrying the person's submission
cannot repair records written outside the command protocol.

Example:
    If an approval disposition names a different principal from its
    ``EffectDecisionSubmitted`` event, reading the decision raises this fault rather than
    accepting the stored approval.
    """


class ReconciliationConflictRecorded(PreconditionFailed):
    """An authorized reconciliation submission lost and its conflict record committed.

The command raises this only after its transaction commits, so the caller sees refusal while
the durable conflict history remains available for later review.

Args:
    reconciliation_id: Open obligation whose competing submissions conflicted.
    kind: Closed conflict outcome, such as ``CONFLICT`` or ``SUPERSEDED``.

Example:
    If a chapter-12 export adapter submits after a later user decision already won,
    ``submit_evidence`` commits the SUPERSEDED record then raises this exception.
    """

    def __init__(self, reconciliation_id: str, kind: str) -> None:
        """Name the obligation and the committed losing-submission outcome.

Args:
    reconciliation_id: Open obligation whose submissions conflicted.
    kind: Closed outcome, ``CONFLICT`` or ``SUPERSEDED``.

Returns:
    None; the exception is raised after its conflict record commits.

Example:
    A late chapter export evidence submission that loses to a later user turn raises an
    exception retaining that reconciliation id and kind ``SUPERSEDED``.
        """
        super().__init__(
            f"reconciliation {reconciliation_id!r}: submission recorded as {kind}"
        )
        self.reconciliation_id = reconciliation_id
        self.kind = kind
