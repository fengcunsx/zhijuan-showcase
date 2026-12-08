"""One consistent read of everything that decides whether a Run is at a caller boundary.

A caller waiting on a Run — a turn waiting for its MainAgent Run, a SubAgent
``wait`` — needs to know whether the Run has reached a point only the outside
world can move: terminal, waiting for a person or an external answer, waiting
only for time, or blocked on an obligation. That judgement must be made from
persisted facts read at one instant (phase-6 pre-check C.2), so this module
reads the Run's *wait closure* — the Run and, recursively, every Run an OPEN
child-run member of its current round points at — together with the obligations
that concern them, and the activity version, inside a single read transaction.

The judgement itself is a pure function in ``durable_control.caller.boundary``.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from durable_control.model.attempt import Attempt
from durable_control.model.enums import (
    CancellationState,
    ReconciliationState,
    RunKind,
    WaitKind,
    WaitState,
)
from durable_control.model.run import Run
from durable_control.model.wait import Wait
from durable_control.persistence.queries import lookups
from durable_control.persistence.queries.snapshot import consistent_read


@dataclass(frozen=True, slots=True)
class ClosureMember:
    """One Run of the closure with its current round's open members.

    Args:
        run: A Run reached from the requested target by following OPEN
            CHILD_RUN Waits in its current generation.
        open_waits: That Run's OPEN members in its current generation, ordered by
            Wait id; historical and already-settled Waits are excluded.
        unreaped_groups: Number of its Execution Groups whose containment is not
            yet proven empty, and therefore still requires Engine cleanup.

    Example:
        A chapter Run waiting for ``run-chapter-12-extract`` has a closure member
        for each Run. The child member can have no open Waits but still report
        ``unreaped_groups=1`` while its process group awaits reaping.
    """

    run: Run
    open_waits: tuple[Wait, ...]
    unreaped_groups: int = 0


@dataclass(frozen=True, slots=True)
class RunClosure:
    """A Run's wait closure as of one activity version.

    Args:
        activity_version: Activity version observed in the same read snapshot as
            every Run and obligation in this closure.
        target: Requested Run, always the first member.
        members: Each reachable Run exactly once, breadth-first from target;
            each member carries current OPEN Waits and its unreaped-group count.
        open_reconciliations: OPEN uncertain effects in the closure that remain
            unwaived and must block the caller boundary.
        interventions: Active cancellation member subjects, formatted as
            ``cancellation_id/run_id``, which need a person to drain.
        waived_reconciliations: OPEN effects explicitly waived by a person;
            they remain reportable but no longer block their Run.

    Example:
        If ``run-chapter-12`` waits for child Run ``run-extract-12`` and that
        child has one unresolved uncertain write, the closure contains both Runs
        and places that reconciliation id in ``open_reconciliations``.
    """

    activity_version: int
    target: Run
    members: tuple[ClosureMember, ...]
    open_reconciliations: tuple[str, ...]
    interventions: tuple[str, ...]
    waived_reconciliations: tuple[str, ...] = ()


def read_run_closure(connection: sqlite3.Connection, run_id: str) -> RunClosure:
    """Read a Run's wait closure in one read transaction.

    Args:
        connection: Open SQLite connection; this function joins any caller-owned
            read transaction and does not commit it.
        run_id: Durable Run identity whose current Wait closure is requested.

    Returns:
        RunClosure containing the target and recursively awaited child Runs,
        relevant open obligations, intervention subjects, and the activity
        version from one consistent read snapshot.

    Raises:
        PreconditionFailed: If the Run does not exist.

    Example:
        When a chapter Run's current round has an OPEN CHILD_RUN Wait for its
        extraction child, the returned ``members`` includes the chapter first
        and then that child; the child is omitted after its parent Wait settles.
    """
    with consistent_read(connection):
        version = lookups.current_activity_version(connection)
        members: list[ClosureMember] = []
        seen: set[str] = set()
        pending = [run_id]
        while pending:
            current = pending.pop(0)
            if current in seen:
                continue
            seen.add(current)
            run = lookups.read_run(connection, current)
            waits = _open_waits(connection, run)
            unreaped = len(lookups.read_unreaped_groups_of_run(connection, run.run_id))
            members.append(ClosureMember(run, waits, unreaped))
            pending.extend(
                wait.target_run_id
                for wait in waits
                if wait.kind is WaitKind.CHILD_RUN and wait.target_run_id is not None
            )
        ids = tuple(member.run.run_id for member in members)
        return RunClosure(
            activity_version=version,
            target=members[0].run,
            members=tuple(members),
            open_reconciliations=_open_reconciliations(connection, ids, waived=False),
            interventions=_interventions(connection, ids),
            waived_reconciliations=_open_reconciliations(connection, ids, waived=True),
        )


def _open_waits(connection: sqlite3.Connection, run: Run) -> tuple[Wait, ...]:
    """Return the OPEN members of a Run's current round.

    Args:
        connection: Connection inside the consistent closure read.
        run: Run projection whose ``wait.generation`` selects the one current
            generation whose OPEN members are returned.

    Returns:
        Current-generation OPEN Wait records ordered by Wait id; empty when the
        Run has no round or its current round has no OPEN members.

    Example:
        After one of two CHILD_RUN members settles in an ALL generation, this
        query returns only the remaining OPEN child member.
    """
    if run.wait is None:
        return ()
    rows = connection.execute(
        """
        SELECT wait_id FROM durable_waits
         WHERE waiter_run_id = ? AND generation = ? AND state = ?
         ORDER BY wait_id
        """,
        (run.run_id, run.wait.generation, str(WaitState.OPEN)),
    ).fetchall()
    return tuple(lookups.read_wait(connection, str(row["wait_id"])) for row in rows)


def _open_reconciliations(
    connection: sqlite3.Connection, run_ids: tuple[str, ...], *, waived: bool
) -> tuple[str, ...]:
    """Return the OPEN obligations on the given Runs, waived or not.

    Args:
        connection: Connection inside the closure's consistent read transaction.
        run_ids: Run ids collected from the target's recursive child-Wait closure.
        waived: True selects OPEN reconciliation ids with waiver rows; False
            selects OPEN ids without a waiver row.

    Returns:
        Matching reconciliation ids sorted lexically; empty for an empty closure.

    Example:
        For the chapter and its extraction child, ``waived=False`` returns the
        unresolved alias-write obligation while ``waived=True`` returns a
        separate obligation whose author explicitly waived follow-up.
    """
    marks = ",".join("?" for _ in run_ids)
    membership = "IN" if waived else "NOT IN"
    rows = connection.execute(
        f"""
        SELECT reconciliation_id FROM durable_reconciliations
         WHERE state = ? AND run_id IN ({marks})
           AND reconciliation_id {membership}
               (SELECT reconciliation_id FROM durable_reconciliation_waivers)
         ORDER BY reconciliation_id
        """,
        (str(ReconciliationState.OPEN), *run_ids),
    ).fetchall()
    return tuple(str(row["reconciliation_id"]) for row in rows)


def _interventions(connection: sqlite3.Connection, run_ids: tuple[str, ...]) -> tuple[str, ...]:
    """Return the closure's active cancellation members that need a person.

    Args:
        connection: Connection inside the closure's consistent read transaction.
        run_ids: Run ids reached from the requested target through OPEN child
            Waits.

    Returns:
        Active member subjects formatted ``cancellation_id/run_id``, ordered
        by cancellation id and then Run id.

    Example:
        An active cancellation for ``run-extract-12`` that needs operator input
        is returned as its ``cancellation_id/run-extract-12`` subject.
    """
    marks = ",".join("?" for _ in run_ids)
    rows = connection.execute(
        f"""
        SELECT cancellation_id, run_id FROM durable_cancellation_members
         WHERE state = ? AND intervention_required = 1 AND run_id IN ({marks})
         ORDER BY cancellation_id, run_id
        """,
        (str(CancellationState.ACTIVE), *run_ids),
    ).fetchall()
    return tuple(f"{row['cancellation_id']}/{row['run_id']}" for row in rows)


def open_waits_of(connection: sqlite3.Connection, run_id: str) -> tuple[Wait, ...]:
    """Return the OPEN members of a Run's current round.

    Args:
        connection: Open connection used to read the Run and its current Wait
            rows; no transaction is committed here.
        run_id: Run whose current-generation OPEN Wait members are requested.

    Returns:
        OPEN Wait members in stable Wait-id order, or an empty tuple when there
        is no open member in the current generation.

    Raises:
        PreconditionFailed: If the Run does not exist.

    Example:
        Once the first extraction child answers in an ALL round, this returns
        the sibling still awaiting its result and excludes the resolved member.
    """
    return _open_waits(connection, lookups.read_run(connection, run_id))


def runs_of_session(
    connection: sqlite3.Connection, session_id: str, kind: RunKind | None = None
) -> tuple[Run, ...]:
    """Return a session's Runs, optionally of one kind, in creation order.

    Args:
        connection: Open database connection used for the Run row reads.
        session_id: Session that owns the Runs, such as ``session-novel7``.
        kind: Optional Run kind filter, e.g. MAIN_AGENT to list turn Agent Runs;
            None returns every kind.

    Returns:
        Reconstructed Runs ordered by ``created_at_us`` and then Run id.

    Example:
        Filtering ``session-novel7`` by MAIN_AGENT returns its conversational
        turn Runs in creation order while omitting child extraction Runs.
    """
    rows = connection.execute(
        """
        SELECT run_id FROM durable_runs
         WHERE session_id = ? AND (? IS NULL OR kind = ?)
         ORDER BY created_at_us, run_id
        """,
        (session_id, None if kind is None else str(kind), None if kind is None else str(kind)),
    ).fetchall()
    return tuple(lookups.read_run(connection, str(row["run_id"])) for row in rows)


def attempts_of(connection: sqlite3.Connection, run_id: str) -> tuple[Attempt, ...]:
    """Return a Run's Attempts in attempt-number order.

    Args:
        connection: Open database connection used for the Attempt row reads.
        run_id: Durable Run identity whose full attempt history is requested.

    Returns:
        Reconstructed Attempt records ordered by their monotonic attempt number.

    Example:
        For a chapter Run retried twice, the tuple contains attempt numbers
        1, 2, and 3 in that order, including attempts already sealed and reaped.
    """
    rows = connection.execute(
        "SELECT attempt_id FROM durable_attempts WHERE run_id = ? ORDER BY attempt_number",
        (run_id,),
    ).fetchall()
    return tuple(lookups.read_attempt(connection, str(row["attempt_id"])) for row in rows)


__all__ = [
    "ClosureMember",
    "RunClosure",
    "attempts_of",
    "open_waits_of",
    "read_run_closure",
    "runs_of_session",
]
