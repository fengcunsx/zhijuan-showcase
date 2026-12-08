"""Single-object reads the Engine needs between a candidate and a command.

A candidate query answers *which* objects are due; it deliberately does not carry
every field a decision needs, because widening it would make one phase's scan pay
for another phase's judgement. These lookups fill that gap, and they exist here
rather than in the Engine for one reason: the Engine layer contains no SQL at
all, so every read it performs is a named projection that the architecture scan
can see.

Each read returns a closed model value built through :mod:`durable_control.
persistence.rows`, which re-runs the row-local invariants. A read that fails to
find its object raises rather than returning ``None``, except where absence is a
legitimate answer the caller must branch on.

Nothing in this module writes.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from durable_control.errors import PreconditionFailed
from durable_control.model.attempt import Attempt
from durable_control.model.cancellation import CancellationMember
from durable_control.model.enums import (
    CancellationState,
    GroupStage,
    OutcomeKind,
    ReconciliationReason,
    ReconciliationState,
    RunStage,
    SealReason,
    WaitKind,
    WaitState,
)
from durable_control.model.evidence import canonical_json
from durable_control.model.execution_group import ExecutionGroup
from durable_control.model.reconciliation import Reconciliation
from durable_control.model.run import Run
from durable_control.model.wait import Wait
from durable_control.model.notification import Notification
from durable_control.model.reconciliation import ReconciliationCloser
from durable_control.persistence import (
    internals,
    reconciliation_authority,
    rows,
    session_authority,
)


def remote_stop_grace_deadline(connection: sqlite3.Connection, run_id: str) -> int | None:
    """Return the earliest grace deadline for an active cancellation member of a Run.

    Args:
        connection: Read connection for the durable cancellation-member rows.
        run_id: Run whose physical stop grace is being checked.

    Returns:
        Minimum effective grace deadline in Unix microseconds, or None when the Run
        has no active cancellation member with a deadline.

    Example:
        During cancellation of a chapter extraction Run, the Engine uses the
        earliest member deadline to decide when to escalate from graceful stop."""
    row = connection.execute(
        """
        SELECT MIN(effective_grace_deadline_at_us) AS deadline
          FROM durable_cancellation_members
         WHERE run_id = ? AND state = 'ACTIVE'
        """,
        (run_id,),
    ).fetchone()
    return None if row is None or row["deadline"] is None else int(row["deadline"])


def open_remote_stop_run_ids(connection: sqlite3.Connection) -> tuple[str, ...]:
    """Return Runs with an unresolved remote-stop effect in a non-archived session.

    Args:
        connection: Read connection for reconciliation, Run, and session-event rows.

    Returns:
        Distinct Run ids in lexical order; archived-session rows are excluded because
        they are handled as integrity faults by a separate projection.

    Example:
        If a remote worker stop was submitted but not confirmed for a live chapter
        Run, its id is returned so P6 can verify that the trusted Adapter is available."""
    rows = connection.execute(
        f"""
        SELECT DISTINCT r.run_id FROM durable_reconciliations AS r
          JOIN durable_runs AS u ON u.run_id = r.run_id
         WHERE r.state = 'OPEN' AND r.reason_code = 'REMOTE_UNCONFIRMED'
           AND NOT EXISTS (
               SELECT 1 FROM {session_authority.EVENTS_TABLE} AS e
                WHERE e.session_id = u.session_id AND e.event_type = ?
           )
         ORDER BY r.run_id
        """,
        (session_authority.SESSION_ARCHIVED,),
    ).fetchall()
    return tuple(str(row["run_id"]) for row in rows)


def read_run(connection: sqlite3.Connection, run_id: str) -> Run:
    """Read and validate one durable Run in the caller's database snapshot.

    Args:
        connection: Open connection; when already in a transaction this reads that
            transaction's view, allowing an Engine decision to be rechecked by its
            command against the same state.
        run_id: Stable durable Run identity.

    Returns:
        Closed Run model reconstructed from the authoritative row and checked against
        row-local lifecycle invariants.

    Raises:
        PreconditionFailed: If no row exists for ``run_id``.

    Example:
        P5 loads ``run-novel7-ch12`` as READY, then claim_run checks the same row in
        its write transaction before setting its current Attempt."""
    return rows.to_run(internals.load_run_row(connection, run_id))


def read_attempt(connection: sqlite3.Connection, attempt_id: str) -> Attempt:
    """Read and validate one durable Attempt.

    Args:
        connection: Open connection, preferably the caller's transaction when the
            Attempt is part of a multi-row decision.
        attempt_id: Stable Attempt identity.

    Returns:
        Closed Attempt model reconstructed through the row converter, including its
        execution basis, fence, seal and lease facts.

    Raises:
        PreconditionFailed: If no row exists for ``attempt_id``.

    Example:
        Recovery claim validation reads the sealed source Attempt to repeat the
        original retry-safety decision before creating the next chapter attempt."""
    return rows.to_attempt(internals.load_attempt_row(connection, attempt_id))


def read_result_payload(connection: sqlite3.Connection, result_ref: str) -> str:
    """Read the canonical inline body stored under an immutable result reference.

    Args:
        connection: Open connection in the reader's transaction, if any.
        result_ref: Immutable result identity referenced by a Run, Attempt or Wait.

    Returns:
        Canonical JSON text for an inline result. An external body is represented by
        JSON naming its external reference; this query does not fetch external bytes.

    Raises:
        PreconditionFailed: If the result reference is unknown.

    Example:
        The resumed chapter Agent loads its inline extraction-result JSON from the
        Wait's result reference; an external reference remains a pointer for its owner."""
    row = connection.execute(
        "SELECT storage_kind, payload_json, external_ref FROM durable_results "
        "WHERE result_ref = ?",
        (result_ref,),
    ).fetchone()
    if row is None:
        raise PreconditionFailed(f"result {result_ref!r} does not exist")
    if row["payload_json"] is not None:
        return str(row["payload_json"])
    return canonical_json({"external_ref": str(row["external_ref"])})


def read_notification(
    connection: sqlite3.Connection, *, source_run_id: str, recipient_run_id: str
) -> Notification | None:
    """Read the newest completion notification for an exact source/recipient pair.

    Args:
        connection: Open read connection used for the caller's snapshot.
        source_run_id: Terminal Run whose completion is being queried.
        recipient_run_id: Direct recipient Run authorized to read the completion.

    Returns:
        The newest durable notification for the exact pair, including its lifecycle
        state and context commit reference, or ``None`` when no row exists. This
        projection never consumes or mutates the inbox row.

    Example:
        A parent Run can verify that its background Tool child delivered to its own
        inbox by calling this projection with the child and parent Run ids; a
        notification addressed to a different parent is not returned.
    """
    row = connection.execute(
        """
        SELECT *
          FROM durable_notifications
         WHERE source_run_id = ? AND recipient_run_id = ?
         ORDER BY created_order DESC, notification_id DESC
         LIMIT 1
        """,
        (source_run_id, recipient_run_id),
    ).fetchone()
    return None if row is None else rows.to_notification(row)


def read_reconciliation(connection: sqlite3.Connection, reconciliation_id: str) -> Reconciliation:
    """Read one uncertain-effect occurrence by its reconciliation identity.

    Args:
        connection: Open connection used by the resolving command or projection.
        reconciliation_id: Stable id of the occurrence being investigated.

    Returns:
        Closed Reconciliation model including its source Attempt, affected Run,
        reason, state and closure authority.

    Raises:
        PreconditionFailed: If no occurrence has that identity.

    Example:
        The author resolving a possibly committed alias write loads its occurrence
        before a decision command checks whether the current user may close it."""
    row = connection.execute(
        "SELECT * FROM durable_reconciliations WHERE reconciliation_id = ?", (reconciliation_id,)
    ).fetchone()
    if row is None:
        raise PreconditionFailed(f"no reconciliation {reconciliation_id!r}")
    return rows.to_reconciliation(row)


def reconciliations_of_session(
    connection: sqlite3.Connection, session_id: str,
) -> tuple[Reconciliation, ...]:
    """Read reconciliation records owned by Runs in one session.

    Args:
        connection: Open read connection owned by the caller.
        session_id: Durable session whose Run tree should be inspected.

    Returns:
        All persisted reconciliation records for the session, ordered by opening
        time and identity. The query is read-only and includes resolved records
        so a presentation layer can distinguish known conclusions from OPEN
        effects; callers that only need blockers may filter ``state``.

    Example:
        A host recovery panel calls this with ``"session-novel-17"`` and can
        show both an unresolved chapter export and its later human resolution
        without reading another session's effects.
    """
    found = connection.execute(
        """
        SELECT r.*
          FROM durable_reconciliations AS r
          JOIN durable_runs AS run ON run.run_id = r.run_id
         WHERE run.session_id = ?
         ORDER BY r.created_at_us, r.reconciliation_id
        """,
        (session_id,),
    ).fetchall()
    return tuple(rows.to_reconciliation(row) for row in found)


def open_child_reconciliations(
    connection: sqlite3.Connection, parent_run_id: str, child_run_id: str,
) -> tuple[Reconciliation, ...]:
    """Read up to eight actionable obligations for a terminal direct child.

    The caller owns the read transaction. A foreign, unrelated, or SERVICE Run
    yields an empty tuple. Waived obligations remain in the ledger.
    """
    found = connection.execute(
        """
        SELECT r.* FROM durable_reconciliations r
          JOIN durable_runs c ON c.run_id = r.run_id
          JOIN durable_runs p ON p.run_id = c.created_by_run_id
         WHERE p.run_id = ? AND c.run_id = ? AND c.session_id = p.session_id
           AND c.kind IN ('TOOL', 'SUBAGENT') AND c.stage = 'TERMINAL'
           AND r.state = 'OPEN'
           AND NOT EXISTS (
               SELECT 1 FROM durable_reconciliation_waivers w
                WHERE w.reconciliation_id = r.reconciliation_id
           )
         ORDER BY r.created_at_us, r.reconciliation_id
         LIMIT 8
        """,
        (parent_run_id, child_run_id),
    )
    return tuple(rows.to_reconciliation(row) for row in found)


def read_reconciliation_occurrence(
    connection: sqlite3.Connection, effect_intent_id: str, source_attempt_id: str
) -> Reconciliation:
    """Read an uncertain effect by its source occurrence identity.

    Args:
        connection: Open connection used by the caller's transaction.
        effect_intent_id: Stable intended effect named by the submitted report.
        source_attempt_id: Attempt whose execution reported that effect as uncertain.

    Returns:
        The matching closed Reconciliation model.

    Raises:
        PreconditionFailed: If that effect/source pair has no occurrence.

    Example:
        A duplicate Handler report for the same alias-write intent and source Attempt
        resolves to the original occurrence rather than inventing a second obligation."""
    row = connection.execute(
        """
        SELECT * FROM durable_reconciliations
         WHERE effect_intent_id = ? AND source_attempt_id = ?
        """,
        (effect_intent_id, source_attempt_id),
    ).fetchone()
    if row is None:
        raise PreconditionFailed(
            f"no reconciliation for effect {effect_intent_id!r} from attempt {source_attempt_id!r}"
        )
    return rows.to_reconciliation(row)


def read_group(connection: sqlite3.Connection, group_id: str) -> ExecutionGroup:
    """Read and validate one physical Execution Group.

    Args:
        connection: Open connection used for the current Engine/command snapshot.
        group_id: Stable identity of the containment group.

    Returns:
        Closed ExecutionGroup model with stop intent, observation, deadlines and
        durable reaper ownership.

    Raises:
        PreconditionFailed: If no group row exists.

    Example:
        After restart, P3 reloads the chapter worker's group by its saved containment
        identity before asking the backend to stop or observe it."""
    return rows.to_execution_group(internals.load_group_row(connection, group_id))


def read_group_of_attempt(
    connection: sqlite3.Connection, attempt_id: str
) -> ExecutionGroup:
    """Read the Execution Group bound to an Attempt.

    Args:
        connection: Open connection in the same transaction as the Attempt command.
        attempt_id: Attempt whose stop/reap state must be updated.

    Returns:
        Closed ExecutionGroup that owns this Attempt's containment reference.

    Raises:
        PreconditionFailed: If the Attempt has no associated group.

    Example:
        P2 sealing an expired chapter Attempt loads its group so the Attempt seal and
        the Group's stop intent can be committed together."""
    return rows.to_execution_group(
        internals.load_group_row_for_attempt(connection, attempt_id)
    )


def read_unreaped_groups_of_run(
    connection: sqlite3.Connection, run_id: str
) -> tuple[ExecutionGroup, ...]:
    """Read every group of a Run whose containment is not proven empty.

    Args:
        connection: Open connection for authoritative Execution Group rows.
        run_id: Run whose previous and current executions must be checked.

    Returns:
        Closed groups ordered by group id, excluding only REAPED groups.

    Example:
        Before claiming a replacement chapter Attempt, the claim gate refuses while
        any superseded Attempt's group is still live or unobserved."""
    result = connection.execute(
        """
        SELECT * FROM durable_execution_groups
         WHERE run_id = ? AND stage <> ?
         ORDER BY execution_group_id
        """,
        (run_id, str(GroupStage.REAPED)),
    ).fetchall()
    return tuple(rows.to_execution_group(row) for row in result)


def read_wait(connection: sqlite3.Connection, wait_id: str) -> Wait:
    """Read and validate one durable Wait member.

    P4 needs the Wait kind to choose its typed deadline answer: TIMER means its
    condition was met, while other kinds interpret the same deadline as a timeout.

    Args:
        connection: Open connection used by the settlement transaction.
        wait_id: Stable identity of the Wait member.

    Returns:
        Closed Wait model including current generation, state and any answer.

    Raises:
        PreconditionFailed: If no row exists for the Wait id.

    Example:
        At deadline, P4 reads a chapter's author-approval Wait and submits the
        timeout outcome; a TIMER Wait at that instant submits its due outcome instead."""
    row = connection.execute(
        "SELECT * FROM durable_waits WHERE wait_id = ?", (wait_id,)
    ).fetchone()
    if row is None:
        raise PreconditionFailed(f"wait {wait_id!r} does not exist")
    return rows.to_wait(row)


def read_active_member(
    connection: sqlite3.Connection, run_id: str
) -> CancellationMember | None:
    """Read a Run's active cancellation membership when one exists.

    At most one ACTIVE membership per Run is enforced by the schema; absence is a
    normal result for Runs outside cancellation.

    Args:
        connection: Open connection for the cancellation lookup.
        run_id: Run whose cancellation membership is being checked.

    Returns:
        Closed CancellationMember, or None when the Run is not in an ACTIVE
        cancellation.

    Example:
        A chapter Run without a cancellation request returns None; after cancellation
        begins, its member supplies the current retry and intervention state."""
    row = connection.execute(
        """
        SELECT * FROM durable_cancellation_members
         WHERE run_id = ? AND state = ?
        """,
        (run_id, str(CancellationState.ACTIVE)),
    ).fetchone()
    return None if row is None else rows.to_cancellation_member(row)


def reaper_fences_held_by(
    connection: sqlite3.Connection, reaper_owner: str
) -> tuple[str, ...]:
    """Return non-REAPED groups whose durable reaper lease belongs to this owner.

    This is one half of the evidence required before a host can declare CLOSED;
    absence of an in-memory signal is not proof that no fence remains.

    Args:
        connection: Open connection used for the host-close projection.
        reaper_owner: Exact Engine identity that owns the reaper lease.

    Returns:
        Ordered Execution Group ids still fenced by this reaper owner.

    Example:
        Before closing, ``engine-host-7`` checks that its returned tuple is empty; an
        unreaped chapter group keeps shutdown from claiming a clean close."""
    result = connection.execute(
        """
        SELECT execution_group_id FROM durable_execution_groups
         WHERE reaper_owner = ? AND stage <> ?
         ORDER BY execution_group_id
        """,
        (reaper_owner, str(GroupStage.REAPED)),
    ).fetchall()
    return tuple(str(row["execution_group_id"]) for row in result)


@dataclass(frozen=True, slots=True)
class BlockedSubject:
    """One object that can only be advanced from outside the system.

    Args:
        subject: Stable identifier shown to the caller, such as a Wait id or
            ``cancellation_id/run_id`` pair.
        detail: Human-readable reason progress requires an outside actor or repair.
        closer: Reconciliation authority that may resolve the effect, or None for
            non-reconciliation blockers.
        waived: Whether a person explicitly waived an OPEN uncertain effect.
        still_blocks: Whether the occurrence still blocks its Run's gate.
        human_may_decide: Whether the currently authorized person may decide it.

    Example:
        An unanswered chapter alias-review Wait uses its Wait id and tells the
        caller it awaits an author decision; a waived reconciliation is still
        visible with ``waived=True`` while ``still_blocks=False``.
    """

    subject: str
    detail: str
    closer: ReconciliationCloser | None = None
    #: A person waived it (Q23 W2); its effect is still unknown.
    waived: bool = False
    #: It still blocks something — its Run's recovery claim or terminal
    #: publication. Both gates act only on a Run that is not TERMINAL, so this is
    #: "its Run is not TERMINAL"; a waiver's eligibility makes that unreachable
    #: for a waived obligation, and P6 reports it BLOCKED if it happens anyway.
    still_blocks: bool = True
    #: A person may decide it now: the same predicate ``decide_reconciliation``
    #: enforces (``human_decision_refusal``, Q23 §4.1).
    human_may_decide: bool = False


def open_reconciliation_subjects(
    connection: sqlite3.Connection, *, now_us: int
) -> tuple[BlockedSubject, ...]:
    """Read OPEN uncertain effects and classify who can close each one.

    The same closer and liveness rules used by the decision command are applied
    here, so an Engine report cannot claim a person or Run may decide an occurrence
    when submission would reject that decision.

    Args:
        connection: Projection connection for Reconciliation, Run and authority rows.
        now_us: Persisted-clock instant used to evaluate live closers.

    Returns:
        Subjects ordered by reconciliation id, each carrying closer, waiver,
        still-blocks and human-decision eligibility facts.

    Example:
        An alias-write occurrence still owned by a live chapter Agent identifies that
        Run as its closer; one requiring the next author turn remains BLOCKED rather
        than becoming idle."""
    result = connection.execute(
        """
        SELECT r.*, u.stage AS run_stage,
               EXISTS (SELECT 1 FROM durable_reconciliation_waivers AS w
                        WHERE w.reconciliation_id = r.reconciliation_id) AS waived
          FROM durable_reconciliations AS r
          JOIN durable_runs AS u ON u.run_id = r.run_id
         WHERE r.state = ? ORDER BY r.reconciliation_id
        """,
        (str(ReconciliationState.OPEN),),
    ).fetchall()
    subjects: list[BlockedSubject] = []
    for row in result:
        closer = reconciliation_authority.closer_of(connection, row, now_us=now_us)
        waived = bool(row["waived"])
        still_blocks = RunStage(str(row["run_stage"])) is not RunStage.TERMINAL
        detail = f"run {row['run_id']} has an unresolved effect; {_CLOSER_DETAIL[closer]}"
        if str(row["reason_code"]) == "REMOTE_UNCONFIRMED":
            deadline = row["remote_stop_deadline_at_us"]
            detail = (
                f"run {row['run_id']} has an unconfirmed remote stop; "
                f"trusted adapter probe required; deadline_at_us={deadline}"
            )
        if waived and still_blocks:
            detail = (
                f"run {row['run_id']}: waived, but its effect is still unknown and it "
                "still blocks the run's recovery or terminal publication (integrity fault)"
            )
        subjects.append(
            BlockedSubject(
                subject=str(row["reconciliation_id"]),
                detail=detail,
                closer=closer,
                waived=waived,
                still_blocks=still_blocks or not waived,
                human_may_decide=(
                    reconciliation_authority.human_decision_refusal(connection, row) is None
                ),
            )
        )
    return tuple(subjects)


#: What each closer means to a reader. A projection is a snapshot: a lease can
#: expire right after it; the submission re-checks inside its own transaction.
_CLOSER_DETAIL = {
    ReconciliationCloser.OWNER_ACTIVE: "its owner has a live execution that may close it",
    ReconciliationCloser.AWAITING_OWNER_EXECUTION: "waiting for its owner to execute again",
    ReconciliationCloser.AWAITING_OWNER_TERMINATION: (
        "its owner is cancelling or finalizing and has no recoverable execution; "
        "the obligation passes to a later user turn once the owner terminates"
    ),
    ReconciliationCloser.SESSION_AGENT_ACTIVE: (
        "a later user turn has a live execution that may close it"
    ),
    ReconciliationCloser.AWAITING_SESSION_TURN: "only a future user turn can close it",
    ReconciliationCloser.ARCHIVED_SESSION: "its session is archived: integrity fault",
    ReconciliationCloser.WAIVED_UNKNOWN: (
        "a person waived it; its effect is still unknown and nobody is waited for "
        "(once its session is archived, no decision is accepted any more)"
    ),
}


def reported_effect_retry_arrangements(
    connection: sqlite3.Connection,
) -> tuple[BlockedSubject, ...]:
    """Find legacy retry arrangements whose Handler source reported an uncertain effect.

    Current recovery rules refuse to create these arrangements. If found, the
    inconsistent READY Run would otherwise remain unclaimable, so P6 reports an
    integrity fault and the offline upgrade gate refuses to proceed.

    Args:
        connection: Read connection for Run, Attempt and reconciliation rows.

    Returns:
        One blocked integrity subject per affected Run, ordered by Run id.

    Example:
        A pre-R16 database containing a retry arrangement sourced from a Handler
        failure with an unsafe-effect reconciliation is reported for repair, not retried."""
    result = connection.execute(
        """
        SELECT DISTINCT r.run_id, r.retry_source_attempt_id
          FROM durable_runs AS r
          JOIN durable_attempts AS a ON a.attempt_id = r.retry_source_attempt_id
          JOIN durable_reconciliations AS c ON c.source_attempt_id = a.attempt_id
         WHERE r.retry_source_attempt_id IS NOT NULL
           AND a.outcome_kind = ? AND a.seal_reason = ?
           AND c.reason_code = ?
         ORDER BY r.run_id
        """,
        (
            str(OutcomeKind.FAILURE),
            str(SealReason.HANDLER_RETURNED),
            str(ReconciliationReason.UNSAFE_EFFECT_UNKNOWN),
        ),
    ).fetchall()
    return tuple(
        BlockedSubject(
            subject=str(row["run_id"]),
            detail=(
                f"run {row['run_id']} holds a retry arrangement from attempt "
                f"{row['retry_source_attempt_id']}, whose Handler reported an uncertain "
                "effect: its recovery claim is always refused (integrity fault, Q23 R16)"
            ),
        )
        for row in result
    )


def archived_session_live_runs(connection: sqlite3.Connection) -> tuple[BlockedSubject, ...]:
    """Find non-terminal Runs in sessions already marked archived.

    The archive gate forbids this state; finding it means a write bypassed the gate.
    Such a Run could still create an obligation that no future session can close.

    Args:
        connection: Read connection for Run rows and authoritative session events.

    Returns:
        Integrity-fault subjects ordered by Run id.

    Example:
        A chapter Run still WAITING after its session has an archive event appears as
        an integrity fault rather than a caller boundary that can wait for an answer."""
    result = connection.execute(
        f"""
        SELECT r.run_id, r.session_id, r.stage FROM durable_runs AS r
         WHERE r.stage <> ?
           AND EXISTS (
               SELECT 1 FROM {session_authority.EVENTS_TABLE} AS e
                WHERE e.session_id = r.session_id AND e.event_type = ?
           )
         ORDER BY r.run_id
        """,
        (str(RunStage.TERMINAL), session_authority.SESSION_ARCHIVED),
    ).fetchall()
    return tuple(
        BlockedSubject(
            subject=str(row["run_id"]),
            detail=(
                f"run {row['run_id']} is {row['stage']} in archived session "
                f"{row['session_id']}: integrity fault"
            ),
        )
        for row in result
    )


def open_human_waits(connection: sqlite3.Connection) -> tuple[BlockedSubject, ...]:
    """Return OPEN human-source Waits that require an outside answer.

    Args:
        connection: Read connection for current Wait state.

    Returns:
        HUMAN_WAIT subjects ordered by Wait id; child and timer Waits are not included.

    Example:
        An unanswered author approval for a chapter alias is reported as a blocker so
        the Driver does not label a system holding that Wait IDLE."""
    result = connection.execute(
        """
        SELECT wait_id, waiter_run_id FROM durable_waits
         WHERE state = ? AND kind = ? ORDER BY wait_id
        """,
        (str(WaitState.OPEN), str(WaitKind.HUMAN)),
    ).fetchall()
    return tuple(
        BlockedSubject(
            subject=str(row["wait_id"]),
            detail=f"run {row['waiter_run_id']} is awaiting a human decision",
        )
        for row in result
    )


def members_needing_intervention(
    connection: sqlite3.Connection,
) -> tuple[BlockedSubject, ...]:
    """Return ACTIVE cancellation members that require a person to proceed.

    Args:
        connection: Read connection for cancellation member state.

    Returns:
        Subjects formatted ``cancellation_id/run_id``, ordered by cancellation then Run.

    Example:
        A chapter worker whose remote stop cannot be confirmed without operator input
        remains an intervention blocker until that member is resolved."""
    result = connection.execute(
        """
        SELECT cancellation_id, run_id FROM durable_cancellation_members
         WHERE state = ? AND intervention_required = 1
         ORDER BY cancellation_id, run_id
        """,
        (str(CancellationState.ACTIVE),),
    ).fetchall()
    return tuple(
        BlockedSubject(
            subject=f"{row['cancellation_id']}/{row['run_id']}",
            detail="cancellation member cannot drain without intervention",
        )
        for row in result
    )


def current_activity_version(connection: sqlite3.Connection) -> int:
    """Read the durable activity version directly from SQLite.

    The Driver reads this after waiting instead of trusting its in-memory copy, so an
    unannounced commit from another process still closes the lost-wakeup window.

    Args:
        connection: Open connection participating in the Driver's wait check.

    Returns:
        Current committed activity version.

    Raises:
        PreconditionFailed: If the singleton metadata row is missing.

    Example:
        The Driver observed version 12 before sleeping; a chapter Wait settlement
        commits version 13 without a local notification, and the post-wait read sees 13."""
    return internals.read_activity_version(connection)
