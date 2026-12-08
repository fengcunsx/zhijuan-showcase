"""``reap_and_finalize``: the only place an authoritative ``EMPTY`` is written.

Write set: the EMPTY evidence and the Group's REAPED stage, an optional system
seal for an Attempt whose Worker never reported, the Attempt's FINALIZED stage,
the release of the Run's execution position and the stage that follows from what
the seal already recorded, two events, an optional folded ``terminalize_run``
participant, and the activity version.

The normal path never commits a consumable authoritative ``EMPTY`` on its own. If
it did, another transaction could read that EMPTY as permission to start a
replacement before this Attempt was finalized, so the proof and its consequences
are one commit.

The same command also serves the defensive repair of core model section 14.10.
An abnormal residue — a Group already REAPED whose Attempt never reached
FINALIZED — cannot arise from this package's own commands, which form the two
stages together, but can survive from elsewhere. Re-submitting the Group's
*recorded* EMPTY evidence closes it; evidence that does not match what was
persisted is refused. See ``doc/durable-runtime-v2-open-design-questions.md`` Q3.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import FenceRejected, PreconditionFailed, ReceiptCorrupted
from durable_control.model.enums import (
    AttemptStage,
    EventType,
    GroupStage,
    Observation,
    RunStage,
    WaitConclusion,
)
from durable_control.model.evidence import ObservationEvidence
from durable_control.persistence import canonical, internals
from durable_control.persistence.commands import seal_attempt as seal_command
from durable_control.persistence.commands import terminalize_run as terminal_command
from durable_control.persistence.commands.base import (
    CommandOutcome,
    record_submission,
    replayed_envelope,
)
from durable_control.persistence.submission import (
    ContentDigest,
    Replay,
    SubmissionIdentity,
    classify_submission,
    require_bool,
    require_enum,
    require_exact_keys,
    require_int,
    require_str,
)
from durable_control.ports import FaultPoints

COMMAND = "reap_and_finalize"

_SEALABLE_STAGES = frozenset({AttemptStage.CLAIMED, AttemptStage.RUNNING})


@dataclass(frozen=True, slots=True)
class SystemSeal:
    """Typed Engine outcome used when a Worker never submitted its own seal.

    Attributes:
        facts: Outcome kind, seal reason, result/checkpoint facts, and cited reconciliation ID.
        follow_up: Explicit verdict, retry, cancellation, or other next duty; the command revalidates it against persisted Run policy.
        reconciliation: Optional primary uncertain-effect obligation, required when the recovery decision says the lost execution may have effects.
        additional_reconciliations: Other obligations included in the same system seal.

    Example:
        When run-novel7-ch12 loses its Worker after T2, the Engine supplies a worker-loss SealFacts value, an explicit failure/cancellation follow-up, and the cited lost-effect reconciliation."""

    facts: seal_command.SealFacts
    follow_up: seal_command.SealFollowUp
    reconciliation: seal_command.ReconciliationSpec | None = None
    additional_reconciliations: tuple[seal_command.ReconciliationSpec, ...] = ()

    def __post_init__(self) -> None:
        """Validate that the primary and additional obligations form the canonical reconciliation set.

        Raises:
            ValueError or the canonicalization error from seal_command.canonical_reconciliations: The same obligation is supplied twice or identities conflict.

        Returns:
            None. Invalid requests are rejected before their submission content digest is calculated.

        Example:
            Constructing a SystemSeal with run-1-lost-effect as both reconciliation and an additional reconciliation fails instead of recording it twice."""
        seal_command.canonical_reconciliations(
            self.reconciliation, self.additional_reconciliations
        )


@dataclass(frozen=True, slots=True)
class ReapRequest:
    """Request one fenced reap after the physical containment has been proven empty.

    Attributes:
        execution_group_id: Persisted execution group being closed.
        reaper_owner: Reaper identity holding the current fence.
        reaper_epoch: Current fence epoch; part of idempotency identity.
        empty_evidence: Typed observation whose proves_empty flag must be true.
        system_seal: Optional explicit Engine seal for an Attempt whose Worker outcome was never received.
        publish_terminal: Whether this transaction may fold in terminal publication when cleanup removes the last blocker.
        event_id_prefix: Optional stable prefix for audit event identifiers; excluded from business content.

    Example:
        P4 reaps run-novel7-ch12's group with its current reaper owner/epoch and EMPTY evidence; it leaves system_seal absent when the Worker already submitted an outcome."""

    execution_group_id: str
    reaper_owner: str
    reaper_epoch: int
    empty_evidence: ObservationEvidence
    system_seal: SystemSeal | None = None
    publish_terminal: bool = True
    event_id_prefix: str | None = None


@dataclass(frozen=True, slots=True)
class ReapResult:
    """Result of closing one execution group and advancing the owning Run.

    Attributes:
        execution_group_id: Group whose fence and EMPTY proof were accepted.
        attempt_id: Attempt finalized by this reap.
        run_id: Owning durable Run.
        released_execution_position: Whether the Run's current-attempt pointer still named this Attempt and was cleared.
        run_stage: Post-reap stage, including TERMINAL when terminal publication was folded in.
        terminal: Full terminalization result when published in this transaction, otherwise None.
        outcome: Applied or replayed command envelope with activity version.

    Example:
        Reaping the last attempt of run-novel7-ch12 may return run_stage TERMINAL and a terminal result; reaping while a reconciliation is still OPEN returns no terminal result."""

    execution_group_id: str
    attempt_id: str
    run_id: str
    released_execution_position: bool
    run_stage: RunStage
    terminal: terminal_command.TerminalizeResult | None
    outcome: CommandOutcome


def open_reap_and_finalize(
    database: ControlDatabase,
    request: ReapRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ReapResult:
    """Commit one proven-empty reap in a short transaction owned by the command wrapper.

    Args:
        database: Durable control database containing the fenced execution group.
        request: ``ReapRequest`` with the current Reaper epoch and typed EMPTY evidence.
        now_us: Caller-supplied timestamp for finalization and events.
        faults: Optional named persistence fault injector.

    Returns:
        ``ReapResult`` describing the finalized Attempt, released execution position, resulting Run stage, and any folded terminal publication.

    Raises:
        FenceRejected: Reaper owner or epoch no longer owns the Group.
        PreconditionFailed: Evidence does not prove empty, or an unsealed Attempt lacks an explicit system seal.
        IdempotencyConflict: The same Group/epoch submission is retried with different business content.
        ReceiptCorrupted: An exact retry's stored reap result is malformed.
        Persistence or validation errors: Propagate after the wrapper transaction rolls back.

    Example:
        P4 calls this after its containment backend proves the chapter Worker group empty; a successful call commits the group reap, Attempt finalization, and any eligible terminal event together."""
    return internals.commit(
        database,
        lambda connection: reap_and_finalize_participant(
            connection, request, now_us=now_us, faults=faults
        ),
    )


def reap_and_finalize_participant(
    connection: sqlite3.Connection,
    request: ReapRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ReapResult:
    """Apply the complete reap write set inside the transaction supplied by the caller.

    Args:
        connection: Caller-owned write transaction; this participant does not commit or roll it back.
        request: Fenced reap request carrying proof of empty and any required Engine system seal.
        now_us: Timestamp used for seal, reap, finalization, terminal, and activity writes.
        faults: Optional injector for named write boundaries.

    Returns:
        ``ReapResult``; an exact submission replay returns its first result with a replay envelope and performs no new writes.

    Raises:
        FenceRejected: Group owner/epoch differs or a REAPED repair attempt uses different EMPTY evidence.
        PreconditionFailed: Proof is not empty, Group is absent, or an unsealed Attempt has no typed system seal.
        IdempotencyConflict: The same Group/epoch identity is submitted with different EMPTY evidence, system seal, or publication policy.
        ReceiptCorrupted: The stored replay result is inconsistent.

    Example:
        In one caller-owned transaction, P4 can reap ``run-novel7-ch12``'s proven-empty group; the participant finalizes its Attempt and publishes terminal only if this cleanup removed the last duty."""
    if not request.empty_evidence.proves_empty:
        raise PreconditionFailed(
            f"{request.empty_evidence.kind} cannot prove a containment is empty"
        )
    identity = _identity(request)
    content = ContentDigest.of(_content(request))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    group_row = _require_reap_fence(connection, request)
    attempt_row = internals.load_attempt_row(connection, str(group_row["attempt_id"]))
    run_row = internals.load_run_row(connection, str(group_row["run_id"]))
    run_row = _seal_if_unsealed(
        connection, faults, request, attempt_row=attempt_row, run_row=run_row, now_us=now_us
    )
    _mark_group_reaped(connection, faults, request, group_row=group_row, now_us=now_us)
    _mark_attempt_finalized(
        connection, faults, attempt_id=str(attempt_row["attempt_id"]), now_us=now_us
    )
    released, stage, version = _release_execution_position(
        connection, faults, run_row=run_row, attempt_id=str(attempt_row["attempt_id"]),
        now_us=now_us,
    )
    _append_reap_events(
        connection,
        faults,
        request,
        run_id=str(run_row["run_id"]),
        attempt_id=str(attempt_row["attempt_id"]),
        version=version,
        now_us=now_us,
    )
    terminal = _publish_terminal_if_ready(
        connection, faults, request, run_id=str(run_row["run_id"]), now_us=now_us
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = ReapResult(
        execution_group_id=request.execution_group_id,
        attempt_id=str(attempt_row["attempt_id"]),
        run_id=str(run_row["run_id"]),
        released_execution_position=released,
        run_stage=RunStage.TERMINAL if terminal is not None else stage,
        terminal=terminal,
        outcome=CommandOutcome.applied(activity),
    )
    record_submission(
        connection,
        faults,
        identity=identity,
        content=content,
        result_payload=_encode_result(result),
        outcome=result.outcome,
        now_us=now_us,
    )
    return result


CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=ReapRequest,
    identity_paths=("execution_group_id", "reaper_epoch"),
    exclusions={"event_id_prefix": "audit identifiers; name the records, not the facts"},
)


def _identity(request: ReapRequest) -> SubmissionIdentity:
    """Build the stable submission key from the Group and current Reaper fence epoch.

    Args:
        request: ReapRequest whose execution_group_id and reaper_epoch identify this physical proof.

    Returns:
        SubmissionIdentity for command kind reap_and_finalize, keyed by the Group and epoch.

    Example:
        Repeating the same reap for group run-novel7-ch12-g1 at epoch 3 resolves to the same submission identity and replays the stored result."""
    return SubmissionIdentity.of(COMMAND, *CONTRACT.identity_components(request))


def _content(request: ReapRequest) -> dict[str, object]:
    """Return every business field that can affect this reap's persisted result.

    Args:
        request: ReapRequest submitted to the command.

    Returns:
        Mapping of declared content leaves, including EMPTY evidence, the full system seal and its obligations, and publish_terminal; event_id_prefix is excluded as an audit identifier.

    Example:
        Reusing the same Group/epoch with a different system-seal verdict changes content and is rejected as an idempotency conflict instead of replaying the earlier reap."""
    return CONTRACT.content(request)


def _encode_result(result: ReapResult) -> dict[str, object]:
    """Serialize the complete business result for the idempotency receipt.

    Args:
        result: ReapResult from the first accepted participant call.

    Returns:
        JSON-compatible mapping of group, attempt, Run stage, released-position flag, command envelope, and the full folded terminal publication when present.

    Example:
        When the first reap terminalizes run-novel7-ch12, the encoded receipt retains its terminal verdict and result reference so a retry can return the same publication."""
    return {
        "execution_group_id": result.execution_group_id,
        "attempt_id": result.attempt_id,
        "run_id": result.run_id,
        "released_execution_position": result.released_execution_position,
        "run_stage": str(result.run_stage),
        "terminal": terminal_command.encode_folded_terminal(result.terminal),
    }


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> ReapResult:
    """Reconstruct a ReapResult from its stored idempotency receipt.

    Args:
        payload: Decoded JSON mapping previously written by _encode_result.
        outcome: Current replay envelope, marked as replayed by the receipt classifier.

    Returns:
        Original group, attempt, Run stage, release flag, and full optional terminal publication, paired with the replay envelope.

    Raises:
        ReceiptCorrupted: Required fields or nested terminal result do not match the expected reap result shape.

    Example:
        Repeating an accepted reap for the same group and Reaper epoch returns the recorded terminal publication instead of terminalizing the Run again."""
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset(
            {
                "execution_group_id",
                "attempt_id",
                "run_id",
                "released_execution_position",
                "run_stage",
                "terminal",
            }
        ),
        context=context,
    )
    return ReapResult(
        execution_group_id=require_str(payload, "execution_group_id", context=context),
        attempt_id=require_str(payload, "attempt_id", context=context),
        run_id=require_str(payload, "run_id", context=context),
        released_execution_position=require_bool(
            payload, "released_execution_position", context=context
        ),
        run_stage=require_enum(
            payload, "run_stage", enum_type=RunStage, context=context
        ),
        terminal=terminal_command.decode_folded_terminal(
            payload["terminal"],
            current_version=outcome.activity_version,
            context=context,
        ),
        outcome=outcome,
    )


def _require_reap_fence(
    connection: sqlite3.Connection, request: ReapRequest
) -> sqlite3.Row:
    """Load the Group only when the request still owns its Reaper fence, including the narrow repair case.

    Args:
        connection: Caller-owned transaction used to inspect the Group.
        request: ReapRequest containing owner, epoch, group, and EMPTY evidence.

    Returns:
        Verified Group sqlite3.Row for the attempt/run selected by this fence.

    Raises:
        PreconditionFailed: Group does not exist.
        FenceRejected: Owner/epoch is stale, or a REAPED Group carries a different EMPTY proof.

    Example:
        A repair reaper may finish a REAPED group whose Attempt was not finalized only when the stored EMPTY evidence digest equals the retry request's evidence and its owner/epoch still match."""
    row = internals.load_group_row(connection, request.execution_group_id)
    owns = (
        row["reaper_owner"] == request.reaper_owner
        and int(row["reaper_epoch"]) == request.reaper_epoch
    )
    if not owns:
        raise FenceRejected(
            f"reaper fence of {request.execution_group_id!r} has been taken over"
        )
    if GroupStage(str(row["stage"])) is not GroupStage.REAPED:
        return row
    repairable = (
        Observation(str(row["observation"])) is Observation.EMPTY
        and row["observation_digest"] == request.empty_evidence.digest()
    )
    if not repairable:
        raise FenceRejected(
            f"execution group {request.execution_group_id!r} is already reaped"
        )
    return row


def _seal_if_unsealed(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: ReapRequest,
    *,
    attempt_row: sqlite3.Row,
    run_row: sqlite3.Row,
    now_us: int,
) -> sqlite3.Row:
    """Apply the explicit Engine seal when the Worker exited without submitting an outcome.

    Args:
        connection: Caller-owned transaction.
        faults: Fault injector passed to seal mechanics.
        request: Reap request whose system_seal declares the outcome and next duty.
        attempt_row: Fenced Attempt being finalized.
        run_row: Owning Run row before applying the system seal.
        now_us: Timestamp for the system seal writes.

    Returns:
        Current Run row after applying a system seal, or the original row when the Attempt is already sealed by the Worker.

    Raises:
        PreconditionFailed: Attempt is unsealed and request.system_seal is absent, or its named reconciliation disagrees with its seal facts.

    Example:
        If run-novel7-ch12's Worker disappears after T2, P4 must carry an explicit lost-execution seal; the reap command does not infer a successful chapter result."""
    if AttemptStage(str(attempt_row["stage"])) not in _SEALABLE_STAGES:
        return run_row
    if request.system_seal is None:
        raise PreconditionFailed(
            f"attempt {attempt_row['attempt_id']!r} is unsealed; a system seal is required"
        )
    seal = request.system_seal
    _check_reconciliation_named(seal)
    for spec in seal_command.canonical_reconciliations(
        seal.reconciliation, seal.additional_reconciliations
    ):
        seal_command.insert_reconciliation(
            connection,
            faults,
            command=COMMAND,
            spec=spec,
            run_id=str(run_row["run_id"]),
            attempt_id=str(attempt_row["attempt_id"]),
            now_us=now_us,
        )
    seal_command.apply_attempt_seal(
        connection,
        faults,
        command=COMMAND,
        attempt_id=str(attempt_row["attempt_id"]),
        facts=seal.facts,
        now_us=now_us,
    )
    seal_command.apply_seal_follow_up(
        connection,
        faults,
        seal.follow_up,
        run_row=run_row,
        attempt_row=attempt_row,
        facts=seal.facts,
        # A system seal reports a lost execution, never a Handler's report; any
        # obligation it records was built from this decision (Q23 design R23).
        handler_reported_uncertain_effect=False,
        reconciliations=seal_command.canonical_reconciliations(
            seal.reconciliation, seal.additional_reconciliations
        ),
        now_us=now_us,
    )
    return internals.load_run_row(connection, str(run_row["run_id"]))


def _check_reconciliation_named(seal: SystemSeal) -> None:
    """Require a supplied system reconciliation to match the reconciliation ID cited by seal facts.

    Args:
        seal: SystemSeal whose facts and optional primary reconciliation are being compared.

    Raises:
        PreconditionFailed: A supplied obligation is not the one named by facts, or facts omit the ID while an obligation is supplied.

    Returns:
        None when the obligation/facts relationship is canonical; an already persisted reconciliation may be cited without resupplying it.

    Example:
        A system seal that carries lost-effect reconciliation run-1-effect must cite that exact ID in its SealFacts; substituting another ID is refused."""
    if seal.reconciliation is None:
        return
    if seal.facts.reconciliation_id != seal.reconciliation.reconciliation_id:
        raise PreconditionFailed("system seal facts must cite the reconciliation it supplies")


def _mark_group_reaped(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: ReapRequest,
    *,
    group_row: sqlite3.Row,
    now_us: int,
) -> None:
    """Persist the accepted EMPTY proof and transition the fenced Group to REAPED.

    Args:
        connection: Caller-owned transaction.
        faults: Fault injector for the group update write point.
        request: ReapRequest carrying the exact proof.
        group_row: Group row already loaded and checked against the Reaper fence.
        now_us: Timestamp recorded for the reap.

    Raises:
        FenceRejected: Compare-and-set loses the fence or an already-REAPED Group has different proof.

    Returns:
        None. A repeated identical group/epoch submission is handled by the receipt before this write path.

    Example:
        The repair path records the same EMPTY observation digest already stored on a REAPED group, allowing its unfinished Attempt finalization to complete."""
    faults.check(f"{COMMAND}.mark_group_reaped")
    cursor = connection.execute(
        """
        UPDATE durable_execution_groups
           SET candidacy_version = ?, stage = ?, reaped_at_us = ?, observation = ?,
               observation_evidence_json = ?, observation_digest = ?, observed_at_us = ?,
               updated_at_us = ?, retry_at_us = NULL
         WHERE execution_group_id = ?
           AND (stage <> ? OR (observation = ? AND observation_digest = ?))
           AND reaper_owner = ? AND reaper_epoch = ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(GroupStage.REAPED),
            now_us,
            str(Observation.EMPTY),
            request.empty_evidence.canonical(),
            request.empty_evidence.digest(),
            now_us,
            now_us,
            request.execution_group_id,
            str(GroupStage.REAPED),
            str(Observation.EMPTY),
            request.empty_evidence.digest(),
            request.reaper_owner,
            request.reaper_epoch,
        ),
    )
    if cursor.rowcount != 1:
        raise FenceRejected("reaper fence changed before the reap committed")


def _mark_attempt_finalized(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    attempt_id: str,
    now_us: int,
) -> None:
    """Transition a sealed Attempt to FINALIZED with a version-checked update.

    Args:
        connection: Caller-owned transaction.
        faults: Fault injector for the finalization update.
        attempt_id: Sealed Attempt being reaped.
        now_us: Finalization timestamp.

    Raises:
        PreconditionFailed: Persisted Attempt is not SEALED or its expected row state changed.

    Returns:
        None after the Attempt finalization update succeeds.

    Example:
        After the Worker outcome or explicit system seal is committed in this reap transaction, P4 marks run-novel7-ch12-a1 FINALIZED."""
    faults.check(f"{COMMAND}.finalize_attempt")
    cursor = connection.execute(
        """
        UPDATE durable_attempts
           SET candidacy_version = ?, stage = ?, finalized_at_us = ?
         WHERE attempt_id = ? AND stage = ?
        """,
        (internals.candidacy_stamp(connection), str(AttemptStage.FINALIZED), now_us, attempt_id, str(AttemptStage.SEALED)),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed(f"attempt {attempt_id!r} is not sealed")


def _release_execution_position(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    attempt_id: str,
    now_us: int,
) -> tuple[bool, RunStage, int]:
    """Clear the Run's execution pointer if it still names this finalized Attempt.

    Args:
        connection: Caller-owned transaction.
        faults: Fault injector for the Run update.
        run_row: Owning Run snapshot used for version/fence checks.
        attempt_id: Attempt whose physical position was just reaped.
        now_us: Timestamp for the Run version update.

    Returns:
        Tuple (released, stage, version): released is false for a superseded Attempt; stage is selected from the persisted seal outcome and version is the resulting Run version.

    Raises:
        PreconditionFailed: Run version or execution pointer changed incompatibly.

    Example:
        If run-novel7-ch12 still points to its finalized attempt, the helper clears that pointer and leaves the Run FINALIZING, CANCELLING, WAITING, or READY according to the sealed duty."""
    if run_row["current_attempt_id"] != attempt_id:
        return False, RunStage(str(run_row["stage"])), int(run_row["version"])
    stage = _stage_after_release(run_row)
    faults.check(f"{COMMAND}.release_position")
    version = int(run_row["version"]) + 1
    cursor = connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, current_attempt_id = NULL, stage = ?, version = ?, updated_at_us = ?
         WHERE run_id = ? AND version = ? AND current_attempt_id = ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(stage),
            version,
            now_us,
            str(run_row["run_id"]),
            int(run_row["version"]),
            attempt_id,
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("run changed before its execution position was released")
    return True, stage, version


def _stage_after_release(run_row: sqlite3.Row) -> RunStage:
    """Choose the Run stage implied by its persisted seal and remaining work after releasing an Attempt.

    Args:
        run_row: Current Run row after any Worker or system seal.

    Returns:
        RunStage: FINALIZING for an accepted verdict, CANCELLING for accepted cancellation, READY for a pending retry, or WAITING while a suspension round remains open.

    Example:
        A lost Worker with an accepted failure verdict remains FINALIZING until the terminal command publishes the verdict after all blockers are cleared."""
    if run_row["verdict"] is not None:
        return RunStage.FINALIZING
    if RunStage(str(run_row["stage"])) is RunStage.CANCELLING:
        return RunStage.CANCELLING
    if run_row["retry_source_attempt_id"] is not None:
        return RunStage.READY
    if int(run_row["wait_generation"]) > 0:
        conclusion = WaitConclusion(str(run_row["wait_conclusion"]))
        return RunStage.READY if conclusion is not WaitConclusion.PENDING else RunStage.WAITING
    return RunStage.READY


def _append_reap_events(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: ReapRequest,
    *,
    run_id: str,
    attempt_id: str,
    version: int,
    now_us: int,
) -> None:
    """Append GroupReaped and AttemptFinalized audit events in the caller transaction.

    Args:
        connection: Caller-owned transaction.
        faults: Fault injector shared by both event append write points.
        request: Reap metadata including evidence and optional event ID prefix.
        run_id: Owning Run identity.
        attempt_id: Finalized Attempt identity.
        version: Run version produced by execution-position release.
        now_us: Event timestamp.

    Returns:
        None. Both events commit or roll back with the reap write set.

    Example:
        P4 records the EMPTY proof for run-novel7-ch12-g1 and finalization of run-novel7-ch12-a1 under the resulting Run version."""
    prefix = request.event_id_prefix or attempt_id
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{prefix}:group_reaped",
        event_type=EventType.GROUP_REAPED,
        run_id=run_id,
        attempt_id=attempt_id,
        execution_group_id=request.execution_group_id,
        aggregate_version=version,
        occurred_at_us=now_us,
        payload={"evidence_kind": str(request.empty_evidence.kind)},
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{prefix}:attempt_finalized",
        event_type=EventType.ATTEMPT_FINALIZED,
        run_id=run_id,
        attempt_id=attempt_id,
        execution_group_id=request.execution_group_id,
        aggregate_version=version,
        occurred_at_us=now_us,
    )


def _publish_terminal_if_ready(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: ReapRequest,
    *,
    run_id: str,
    now_us: int,
) -> terminal_command.TerminalizeResult | None:
    """Publish terminal state in this reap transaction only when cleanup removed the last blocker.

    Args:
        connection: Caller-owned transaction.
        faults: Fault injector passed to terminalize_run.
        request: ReapRequest controlling whether terminal publication is folded into this command.
        run_id: Run whose remaining duties are rechecked.
        now_us: Terminal publication timestamp.

    Returns:
        TerminalizeResult when the request allows publication and no blockers remain; otherwise None, leaving later settlement to finish the Run.

    Example:
        Reaping a successful chapter Worker can fold in its terminal verdict when no reconciliation or other open duty remains; an OPEN effect reconciliation keeps terminal as None."""
    if not request.publish_terminal:
        return None
    run_row = internals.load_run_row(connection, run_id)
    if RunStage(str(run_row["stage"])) is RunStage.TERMINAL:
        return None
    if terminal_command.terminal_blockers(connection, run_row):
        return None
    return terminal_command.terminalize_run_participant(
        connection,
        terminal_command.TerminalizeRequest(run_id=run_id),
        now_us=now_us,
        faults=faults,
    )
