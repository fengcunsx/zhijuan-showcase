"""The Execution Group: one Attempt's containment, stop intent and evidence."""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    BackendKind,
    DesiredStop,
    GroupStage,
    Observation,
    StopReason,
)
from durable_control.model.evidence import ObservationEvidence

_STOP_STRENGTH = {DesiredStop.NONE: 0, DesiredStop.GRACEFUL: 1, DesiredStop.FORCE: 2}


def stop_strengthens(current: DesiredStop, proposed: DesiredStop) -> bool:
    """Report whether a proposed stop intent is at least as strong as the current one.

    Args:
        current: Stop intent on the persisted Group.
        proposed: Intent a command is attempting to persist.

    Returns:
        ``True`` when the proposal does not weaken the persisted intent.

    Example:
        ``stop_strengthens(DesiredStop.GRACEFUL, DesiredStop.FORCE)`` is
        ``True``; the reversed pair is ``False`` so a later request cannot
        weaken a persisted stop.
    """
    return _STOP_STRENGTH[proposed] >= _STOP_STRENGTH[current]


@dataclass(frozen=True, slots=True)
class GroupObservation:
    """One recorded physical observation of a containment.

        Invariants:
        ``EMPTY`` requires evidence that covers the whole containment and
        excludes a late join. A vanished root process, a successful kill call and
        an unreachable host are diagnostic and cannot carry ``EMPTY``.

    Attributes:
        observation: Physical state seen for the entire named containment.
        evidence: Typed finding supporting the observation. ``EMPTY`` requires
            evidence whose kind proves the whole containment empty.
        observed_at_us: Positive UTC instant in Unix microseconds when the
            backend made this observation.

    Example:
        After the test's ``empty_evidence("containment-run-novel7-ch12-export-group-1")``
        proves the whole Worker containment empty, it can be paired with
        ``Observation.EMPTY`` at a positive observation instant. A root-process
        exit finding cannot be used for that pairing.
    """

    observation: Observation
    evidence: ObservationEvidence
    observed_at_us: int

    def __post_init__(self) -> None:
        """Reject an EMPTY observation that is not backed by covering evidence.

        Raises:
            InvariantViolation: If ``EMPTY`` is claimed on diagnostic evidence, or
            the observation instant is not positive.

        Returns:
            ``None`` after the timestamp and observation/evidence pair validate.

        Example:
            An ``EMPTY`` finding with whole-containment ``empty_evidence`` passes;
            using ``ObservationEvidenceKind.ROOT_PROCESS_EXITED`` for the same
            claim raises ``InvariantViolation``.
        """
        if self.observed_at_us <= 0:
            raise InvariantViolation("an observation needs the instant it was taken")
        if self.observation is Observation.EMPTY and not self.evidence.proves_empty:
            raise InvariantViolation(
                f"{self.evidence.kind} cannot prove an EMPTY containment"
            )


@dataclass(frozen=True, slots=True)
class ReaperFence:
    """The authorisation a Reaper must present to write about a Group.

        The three columns are one value because half a fence is meaningless: an
        epoch without an owner authorises nobody, and an owner without a lease never
        lapses.

        Invariants (ADR-0029): the epoch only increases and is never reset, and the
        owner is only taken over, never cleared. A lapsed lease is therefore always
        *re-acquisition* with a higher epoch, even when the new owner string equals
        the old one — otherwise a Reaper that crashed and restarted under the same
        identity could reuse its previous epoch and its in-flight writes would still
        be accepted.

    Attributes:
        owner: Reaper identity that currently owns this fencing epoch.
        epoch: Positive monotonically increasing generation; a restarted Reaper
            must reacquire with a larger value even if it keeps the same owner id.
        lease_expires_at_us: Absolute expiry instant in the persisted clock's
            Unix-microsecond domain.

    Example:
        ``ReaperFence(owner="reaper-host-a", epoch=3,
        lease_expires_at_us=2_000_000)`` represents the third lease acquisition;
        a write at or after ``2_000_000`` is expired.
    """

    owner: str
    epoch: int
    lease_expires_at_us: int

    def __post_init__(self) -> None:
        """Reject a fence without an owner or with a non-positive epoch.

        Raises:
            InvariantViolation: If the owner is empty or the epoch is not
            positive. Epoch 0 means "never claimed", which is represented by
            the absence of a fence rather than by a fence value.

        Returns:
            ``None`` after validating the owner and positive epoch.

        Example:
            Reusing owner ``"reaper-host-a"`` with epoch 3 is valid; an empty
            owner or epoch 0 raises ``InvariantViolation``.
        """
        if not self.owner:
            raise InvariantViolation("a reaper fence must name its owner")
        if self.epoch <= 0:
            raise InvariantViolation("a held reaper fence has an epoch of 1 or more")

    def is_expired_at(self, now_us: int) -> bool:
        """Report whether this fence has lapsed.

        Args:
            now_us: Current instant in the same Unix-microsecond domain as the
                persisted lease expiry.

        Returns:
            ``True`` when ``now >= lease_expires_at_us``, matching the package's
            boundary convention that a deadline reached is a deadline passed.

        Example:
            For a fence expiring at ``2_000_000``,
            ``fence.is_expired_at(2_000_000)`` is ``True`` and
            ``fence.is_expired_at(1_999_999)`` is ``False``.
        """
        return now_us >= self.lease_expires_at_us


@dataclass(frozen=True, slots=True)
class ExecutionGroup:
    """The physical isolation and cleanup boundary of exactly one Attempt.

        Invariants enforced here are row-local only:
        * REAPED requires an ``EMPTY`` observation with covering evidence and a
        reaped instant; every other stage has no reaped instant.
        * ``desired_stop`` only strengthens and ``grace_deadline_at_us`` only
        moves earlier; both are enforced by the commands' compare-and-set,
        since one value cannot see its predecessor.
        * ``reaper`` is whole or absent; ``None`` means the fence has never been
        claimed, which is the only state in which it is absent.

        The cross-row rule that REAPED implies a FINALIZED Attempt is formed only by
        ``reap_and_finalize`` inside one transaction.

    Attributes:
        execution_group_id: Stable id of this physical containment record.
        attempt_id: The single Attempt whose process tree this Group contains.
        run_id: Logical Run that owns the Attempt.
        host_instance_id: Host instance responsible for launch and observation.
        backend_kind: OS containment backend used for this Group.
        containment_ref: Stable backend-specific handle used by stop/observe calls.
        slot_id: Optional host capacity slot assigned at launch.
        slot_generation: Generation of that slot, preventing stale occupancy reuse.
        stage: Allocation, active tracking or completed reap lifecycle.
        created_at_us: Persisted instant the Group allocation intent was created.
        tracking_at_us: Instant the backend confirmed tracking began, if reached.
        reaped_at_us: Instant the whole containment was proven empty, if reaped.
        desired_stop: Persisted stop intent, which may only strengthen.
        grace_deadline_at_us: Optional deadline after which graceful stop may be
            escalated; it only moves earlier.
        stop_reason: Reason paired with a non-``NONE`` stop intent.
        observation: Latest typed physical observation, if one has been recorded.
        reaper: Current owner/epoch/lease fence, absent only before first claim.
        root_exit_code: Exit code of the root process, if it exited.
        root_exited_at_us: Persisted time the root process exited, if observed.
        last_error_json: Structured diagnostic from the latest backend failure.
        retry_at_us: Earliest next physical action when a transient backend error
            is subject to retry backoff.
        updated_at_us: Persisted instant of the latest Group-state change.

    Example:
        After a test claims ``run-1`` as ``attempt-1`` in ``group-1``,
        ``scenario.group("group-1")`` returns the persisted Group with
        ``stage=TRACKING``, its host/backend containment reference, and no reap
        evidence yet. The Group becomes ``REAPED`` only after an EMPTY observation
        with whole-containment proof is committed together with Attempt finalization.
    """

    execution_group_id: str
    attempt_id: str
    run_id: str
    host_instance_id: str
    backend_kind: BackendKind
    containment_ref: str
    slot_id: str | None
    slot_generation: int
    stage: GroupStage
    created_at_us: int
    tracking_at_us: int | None
    reaped_at_us: int | None
    desired_stop: DesiredStop
    grace_deadline_at_us: int | None
    stop_reason: StopReason | None
    observation: GroupObservation | None
    reaper: ReaperFence | None
    root_exit_code: int | None
    root_exited_at_us: int | None
    last_error_json: str
    retry_at_us: int | None
    updated_at_us: int

    def __post_init__(self) -> None:
        """Enforce every row-local Execution Group invariant.

        Raises:
            InvariantViolation: If identity, stop intent, or reap evidence fields
            are inconsistent.

        Returns:
            ``None`` after validating row-local identity, stop and reap invariants.

        Example:
            A ``TRACKING`` group with no reap timestamp is valid; marking it
            ``REAPED`` without an EMPTY whole-containment observation raises
            ``InvariantViolation``.
        """
        self._check_identity()
        self._check_stop_intent()
        self._check_reap_evidence()

    def _check_identity(self) -> None:
        """Reject empty identities and an unusable containment reference.

        Raises:
            InvariantViolation: Any Group, Attempt, Run, host or containment identity is empty.

        Returns:
            ``None`` after the group, attempt and run ids and backend handle are
            all present.

        Example:
            A persisted ``group-1`` tied to ``attempt-1`` and ``run-1`` passes;
            an empty containment reference raises ``InvariantViolation``.
        """
        if not self.execution_group_id or not self.attempt_id or not self.run_id:
            raise InvariantViolation("a group needs group, attempt and run identities")
        if not self.host_instance_id or not self.containment_ref:
            raise InvariantViolation("a group needs a host and a stable containment_ref")


    def _check_stop_intent(self) -> None:
        """Reject a stop reason without an intent and an intent without a reason.

        Raises:
            InvariantViolation: ``desired_stop`` is ``NONE`` exactly when ``stop_reason`` is ``None``; mismatched presence is rejected.

        Returns:
            ``None`` when the desired-stop/reason pair is consistent.

        Example:
            ``desired_stop=GRACEFUL`` with ``stop_reason=CANCELLATION`` passes;
            a persisted stop intent with no reason raises ``InvariantViolation``.
        """
        has_intent = self.desired_stop is not DesiredStop.NONE
        if has_intent != (self.stop_reason is not None):
            raise InvariantViolation("a stop intent and its reason exist together")

    def _check_reap_evidence(self) -> None:
        """Reject a REAPED group without EMPTY evidence, or a reaped instant elsewhere.

        Raises:
            InvariantViolation: A non-REAPED Group has ``reaped_at_us``, or a REAPED Group lacks its reap instant or EMPTY observation.

        Returns:
            ``None`` when the reap stage and proof fields agree.

        Example:
            A ``REAPED`` group carrying an EMPTY whole-containment observation
            and ``reaped_at_us`` passes; a missing proof is rejected.
        """
        if self.stage is not GroupStage.REAPED:
            if self.reaped_at_us is not None:
                raise InvariantViolation("only a REAPED group has a reaped instant")
            return
        if self.reaped_at_us is None:
            raise InvariantViolation("a REAPED group needs the instant it was reaped")
        if self.observation is None or self.observation.observation is not Observation.EMPTY:
            raise InvariantViolation("a REAPED group needs an EMPTY observation")
