"""The Reconciliation: one occurrence of an uncertain external effect."""

from __future__ import annotations

import enum

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    ReconciliationReason,
    ReconciliationState,
    ReconciliationTargetKind,
)
from durable_control.model.evidence import ResolutionEvidence


@dataclass(frozen=True, slots=True)
class ReconciliationResolution:
    """Accepted finding about the exact outside target named by an open obligation.

        A resolved obligation records a fact; it does not revive the old Run, create an Attempt or grant retry.

        Args:
            evidence: Typed target-specific finding whose observed target is checked by the command.
            resolution_json: Canonical serialized form of that finding.
            submitted_by: Authorized human or execution identity chosen by the authority gate.
            resolved_at_us: Positive acceptance instant in the injected clock domain.

        Example:
            The chapter export Adapter reads back job ``export-ch12`` and confirms completion; its
            target-specific finding is stored with the authorized submitter and acceptance time.
    """

    evidence: ResolutionEvidence
    resolution_json: str
    submitted_by: str
    resolved_at_us: int

    def __post_init__(self) -> None:
        """Validate that an accepted resolution has an authority identity and positive time.

            Raises:
                InvariantViolation: ``submitted_by`` is empty or ``resolved_at_us`` is non-positive.

            Returns:
                None when the resolution can be stored as a completed obligation finding.

            Example:
                A provider-confirmed chapter job finding with a named Adapter submitter and positive
                timestamp passes; timestamp 0 is refused.
        """
        if not self.submitted_by:
            raise InvariantViolation("a resolution needs its submitter")
        if self.resolved_at_us <= 0:
            raise InvariantViolation("a resolution needs the instant it was accepted")


@dataclass(frozen=True, slots=True)
class Reconciliation:
    """One unresolved external-effect occurrence, tied to the Attempt that may have caused it.

        OPEN has no resolution and RESOLVED has exactly one. A durable uniqueness rule allows one
        row for each effect-intent/source-Attempt pair; investigation of another target cannot
        substitute for the recorded target.

        Args:
            reconciliation_id: Stable obligation id used by callers and receipts.
            effect_intent_id: Identity of the outside write or operation whose outcome is uncertain.
            run_id: Run that owned the effect.
            source_attempt_id: Attempt that may have executed the effect.
            target_kind: Typed category of affected system/resource.
            target_identity_json: Canonical identity queried by reconciliation.
            target_identity_digest: Digest binding that target identity.
            opened_at_session_revision: Session event-stream revision at creation.
            state: OPEN or RESOLVED lifecycle.
            reason: Why the effect cannot be concluded from the Attempt outcome.
            reason_ref: Source event/fact reference explaining the uncertainty.
            evidence_json: Canonical evidence captured when opened.
            evidence_digest: Digest of the opening evidence.
            created_at_us: Opening instant in the injected clock domain.
            resolution: Typed accepted finding only when state is RESOLVED.
            version: Positive optimistic concurrency version.

        Example:
            When chapter export job ``export-ch12`` times out after the request was sent, the
            lost Attempt opens an obligation containing that exact provider/job identity. Readback
            for another job cannot resolve it.
    """

    reconciliation_id: str
    effect_intent_id: str
    run_id: str
    source_attempt_id: str
    target_kind: ReconciliationTargetKind
    target_identity_json: str
    target_identity_digest: str
    #: Session stream revision when the obligation opened (rework D4).
    opened_at_session_revision: int
    state: ReconciliationState
    reason: ReconciliationReason
    reason_ref: str
    evidence_json: str
    evidence_digest: str
    created_at_us: int
    resolution: ReconciliationResolution | None
    version: int

    def __post_init__(self) -> None:
        """Validate that an accepted resolution has an authority identity and positive time.

            Raises:
                InvariantViolation: ``submitted_by`` is empty or ``resolved_at_us`` is non-positive.

            Returns:
                None when the resolution can be stored as a completed obligation finding.

            Example:
                A provider-confirmed chapter job finding with a named Adapter submitter and positive
                timestamp passes; timestamp 0 is refused.
        """
        if not self.reconciliation_id or not self.effect_intent_id:
            raise InvariantViolation("a reconciliation needs its identity and effect intent")
        if not self.run_id or not self.source_attempt_id:
            raise InvariantViolation("a reconciliation needs its source run and attempt")
        if not self.target_identity_digest:
            raise InvariantViolation("a reconciliation needs a target identity digest")
        if self.version <= 0:
            raise InvariantViolation("a reconciliation version starts at 1")
        is_resolved = self.state is ReconciliationState.RESOLVED
        if is_resolved != (self.resolution is not None):
            raise InvariantViolation("a resolution exists exactly in RESOLVED")


class ReconciliationCloser(enum.StrEnum):
    """Projected authority state showing who may next close an OPEN obligation.

        This is read-side guidance; the command rechecks authority under the transaction fence
        before accepting a submission. ARCHIVED_SESSION is an integrity fault, while
        WAIVED_UNKNOWN means no caller is awaited and the effect is still unknown.

        Example:
            While the owning chapter Run has a live Attempt, the projection is OWNER_ACTIVE; after
            that Run terminates, a later authenticated user turn may become the closer.
    """

    #: The owner is RUNNING with a live execution.
    OWNER_ACTIVE = "OWNER_ACTIVE"
    #: The owner may run again (READY, WAITING, or RUNNING without a live execution).
    AWAITING_OWNER_EXECUTION = "AWAITING_OWNER_EXECUTION"
    #: The owner is CANCELLING or FINALIZING: it will never close this; the
    #: obligation passes to a later user turn once it terminates.
    AWAITING_OWNER_TERMINATION = "AWAITING_OWNER_TERMINATION"
    #: A later user turn's Agent has a live execution.
    SESSION_AGENT_ACTIVE = "SESSION_AGENT_ACTIVE"
    #: Only a future user turn can close it.
    AWAITING_SESSION_TURN = "AWAITING_SESSION_TURN"
    #: The session is archived: nobody can close it. The archive gate makes this
    #: unreachable; observing it is an integrity fault, not something to wait for.
    ARCHIVED_SESSION = "ARCHIVED_SESSION"
    #: A person waived it (Q23 W2): nobody is waited for, and its effect is still
    #: unknown. It may yet be resolved by a person or an authorized execution.
    WAIVED_UNKNOWN = "WAIVED_UNKNOWN"
