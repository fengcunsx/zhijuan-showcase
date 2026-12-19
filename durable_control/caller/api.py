"""What application code may do with the durable control plane from outside a Worker.

Application code — the turn coordinator, the SubAgent control port, the service
executor — needs to create root Runs, answer a waiting Run on a person's behalf,
request cancellation, and read what happened. It does not get the command
modules or the persistence layer for that: it gets this narrow facade, which
calls exactly the unit-of-work commands those actions correspond to
(``create_run``, ``settle_wait``, ``request_cancel``) and a handful of reads. A
Run is created only with a binding produced by the trusted registry (AD16).

Everything a Handler does happens through its Adapter ports inside a Worker, not
here.
"""

from __future__ import annotations

from dataclasses import dataclass
from sqlite3 import Connection

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed
from durable_control.model.attempt import Attempt
from durable_control.model.enums import RunKind
from durable_control.model.notification import Notification
from durable_control.model.reconciliation import Reconciliation
from durable_control.model.run import Run
from durable_control.model.wait import Wait
from durable_control.persistence import commands
from durable_control.persistence.commands.create_run import CreateRunRequest, CreateRunResult, CreationParticipant, open_attached_run
from durable_control.persistence.commands.request_cancel import (
    CancelRequest,
    CancelRequestResult,
)
from durable_control.persistence.commands.settle_wait import SettleWaitResult
from durable_control.persistence.internals import ResultBody
from durable_control.persistence.queries import boundary as boundary_queries
from durable_control.persistence.queries import lookups
from durable_control.persistence.wait_mechanics import WaitSubmission


def read_open_child_reconciliations(
    connection: Connection, parent_run_id: str, child_run_id: str,
) -> tuple[Reconciliation, ...]:
    """Project child obligations in an existing caller-owned read snapshot."""
    return lookups.open_child_reconciliations(connection, parent_run_id, child_run_id)


@dataclass(frozen=True, slots=True)
class CallerCommands:
    """The three writes application code makes, each one unit-of-work command.

    Attributes:
        database: Control database that owns Run receipts and lifecycle rows;
            a chapter-writing caller supplies its application control database.

    Example:
        A turn coordinator creates ``CallerCommands(database=control_db)``
        once, then uses it to open or cancel Runs for the current session.
    """

    database: ControlDatabase

    def create_run(self, request: CreateRunRequest, *, now_us: int,
                   participant: CreationParticipant | None = None, limit: int = 0) -> CreateRunResult:
        """Create a Run, or replay the creation of an identical one.

        Args:
            request: Complete immutable Run request, including the exact binding
                produced by the trusted Adapter registry, session and Run ids,
                and recovery policy. For example, a chapter-12 extraction Run
                carries ``run_id="run-chapter-12"`` and its registered binding.
            now_us: Creation time in Unix microseconds; callers pass their
                injected clock reading, such as ``1_800_000_000_000_000``.

        Returns:
            ``CreateRunResult`` with ``run_id``, ``root_run_id``, nullable
            ``owner_run_id``, and the applied/replayed command outcome. Repeating
            the same request returns the original Run identity with replayed
            outcome metadata.

        Example:
            After resolving the chapter extractor binding, the caller submits
            a root request for ``run-chapter-12`` at
            ``now_us=1_800_000_000_000_000``; the result uses that id for both
            ``run_id`` and ``root_run_id`` and has ``owner_run_id=None``.
        """
        if participant is not None:
            return open_attached_run(self.database, request, now_us=now_us, participant=participant, limit=limit)
        return commands.open_create_run(self.database, request, now_us=now_us)

    def answer_wait(self, submission: WaitSubmission, *, now_us: int) -> SettleWaitResult:
        """Answer one OPEN member of a Run's current round (a person or an outside party).

        Args:
            submission: Answer for one OPEN member of the Run's current Wait
                round, addressed by its persisted Wait identity and carrying
                the answer digest. A chapter orchestrator might submit the
                result of one extraction child for its parent round.
            now_us: Settlement time in Unix microseconds, supplied by the
                caller's clock (for example ``1_800_000_000_000_000``).

        Returns:
            ``SettleWaitResult`` containing the round's new conclusion and
            whether this was the first accepted answer or an idempotent replay.
            A pending ALL round stays pending after its first child answer; the
            final required answer settles it.

        Example:
            When a parent chapter Run waits for two extraction children with
            ``JoinMode.ALL``, answering the first child's OPEN Wait records the
            answer while the round remains ``PENDING``.
        """
        return commands.open_settle_wait(self.database, submission, now_us=now_us)

    def request_cancel(self, request: CancelRequest, *, now_us: int) -> CancelRequestResult:
        """Request cancellation of a Run and the scope it owns.

        Args:
            request: Idempotent cancellation submission identifying the Run
                and cancellation request. Reusing its identity returns the
                original receipt; a different request cannot overwrite it.
            now_us: Request time in Unix microseconds from the caller's clock.

        Returns:
            ``CancelRequestResult`` with the cancellation receipt and command
            outcome; the request records intent and does not itself claim that
            Worker containment has already stopped.

        Example:
            If the user cancels ``run-chapter-12``, the caller records that
            request at ``now_us=1_800_000_000_000_000`` and later Engine cycles
            advance the Worker and owned child Runs toward termination.
        """
        return commands.open_request_cancel(self.database, request, now_us=now_us)


@dataclass(frozen=True, slots=True)
class RunReader:
    """Read-only views application code uses to present durable state.

    Attributes:
        database: Control database read by short-lived, read-only connections.

    Example:
        A chapter progress view constructs ``RunReader(database=control_db)``
        and reads ``run-chapter-12`` without receiving a write capability.
    """

    database: ControlDatabase

    def open_child_reconciliations(self, parent_run_id: str, child_run_id: str) -> tuple[Reconciliation, ...]:
        """Read actionable obligations visible through a direct child's result."""
        with self._connection() as connection:
            return read_open_child_reconciliations(connection, parent_run_id, child_run_id)

    def run(self, run_id: str) -> Run:
        """Return one Run.

        Args:
            run_id: Persisted Run identity, such as ``"run-chapter-12"``.

        Returns:
            The persisted ``Run`` projection, including stage, ownership,
            current attempt and terminal verdict fields.

        Raises:
            PreconditionFailed: If it does not exist.

        Example:
            ``reader.run("run-chapter-12")`` returns the Run projection whose
            ``run_id`` is ``"run-chapter-12"``; an unknown id raises
            ``PreconditionFailed``.
        """
        with self._connection() as connection:
            return lookups.read_run(connection, run_id)

    def find(self, run_id: str) -> Run | None:
        """Return one Run, or ``None`` when it does not exist.

        Args:
            run_id: Persisted Run identity, such as ``"run-chapter-12"``.

        Returns:
            The ``Run`` projection when the id exists, otherwise ``None``.

        Example:
            ``reader.find("run-chapter-12")`` returns the chapter Run when it
            exists and ``None`` after it is absent or has not been created.
        """
        try:
            return self.run(run_id)
        except PreconditionFailed:
            return None

    def runs_of_session(self, session_id: str, kind: RunKind | None = None) -> tuple[Run, ...]:
        """Return a session's Runs in creation order.

        Args:
            session_id: Owning application session, for example
                ``"session-novel-ada"``.
            kind: Optional Run kind filter; ``None`` includes both root and
                child Runs in that session.

        Returns:
            Tuple of matching Run projections ordered by creation time; an
            empty session returns ``()``.

        Example:
            ``reader.runs_of_session("session-novel-ada")`` can return the
            chapter-12 parent Run followed by its extraction child Runs.
        """
        with self._connection() as connection:
            return boundary_queries.runs_of_session(connection, session_id, kind)

    def reconciliations_of_session(self, session_id: str) -> tuple[Reconciliation, ...]:
        """Return persisted effect obligations owned by one session's Runs.

        Args:
            session_id: Session whose Run tree is being inspected, such as
                ``"session-novel-17"``.

        Returns:
            Read-only reconciliation records in opening order. Both OPEN and
            RESOLVED records are returned so a caller can report what is known
            and what still needs a human check without opening a write port.

        Example:
            ``reader.reconciliations_of_session("session-novel-17")`` supplies
            the facts used by the author-facing recovery status panel.
        """
        with self._connection() as connection:
            return lookups.reconciliations_of_session(connection, session_id)

    def open_waits(self, run_id: str) -> tuple[Wait, ...]:
        """Return the OPEN members of a Run's current round.

        Args:
            run_id: Persisted Run identity, such as ``"run-chapter-12"``.

        Returns:
            Tuple of OPEN Wait members from the current round, in stable
            member order; a settled or not-yet-suspended Run returns ``()``.

        Example:
            ``reader.open_waits("run-chapter-12")`` returns the child members
            still awaiting completion in that Run's current round.
        """
        with self._connection() as connection:
            return boundary_queries.open_waits_of(connection, run_id)

    def attempts(self, run_id: str) -> tuple[Attempt, ...]:
        """Return a Run's Attempts in attempt-number order.

        Args:
            run_id: Persisted Run identity, such as ``"run-chapter-12"``.

        Returns:
            Tuple of Attempt projections ordered by attempt number; a new Run
            with no claimed execution returns ``()``.

        Example:
            ``reader.attempts("run-chapter-12")`` might return the initial
            extraction Attempt followed by a recovery retry Attempt.
        """
        with self._connection() as connection:
            return boundary_queries.attempts_of(connection, run_id)

    def unreaped_groups(self, run_id: str) -> int:
        """Return how many of a Run's Execution Groups are not REAPED yet.

        Args:
            run_id: Persisted Run identity, such as ``"run-chapter-12"``.

        Returns:
            Number of the Run's Execution Groups that have not reached REAPED;
            ``0`` means the host has no unreaped containment to report.

        Example:
            After the chapter extraction Worker is reaped,
            ``reader.unreaped_groups("run-chapter-12")`` returns ``0``.
        """
        with self._connection() as connection:
            return len(lookups.read_unreaped_groups_of_run(connection, run_id))

    def result_payload(self, result_ref: str) -> str:
        """Return the canonical JSON representation of an immutable result body.

        Args:
            result_ref: Immutable result identity referenced by a Run, Attempt or Wait,
                such as ``"result-run-chapter-12"``.

        Returns:
            Canonical JSON text for the inline result body. If the body is external, the
            text is a JSON pointer such as ``{"external_ref":"blob://chapter-12"}``;
            this reader does not fetch the external bytes.

        Raises:
            PreconditionFailed: If ``result_ref`` is not present in the control database.

        Example:
            A resumed chapter Agent reads the result reference saved on its Wait and
            receives the serialized extraction result or checkpoint body. For an
            external result, it receives the stored external-reference pointer.
        """
        with self._connection() as connection:
            return lookups.read_result_payload(connection, result_ref)

    def notification(self, *, source_run_id: str, recipient_run_id: str) -> Notification | None:
        """Read one completion notification addressed to an exact recipient.

        Args:
            source_run_id: Terminal child Run whose completion is being queried.
            recipient_run_id: Direct recipient Run that is authorized to read it.

        Returns:
            The matching notification, including its state and context commit
            reference, or ``None`` when no notification was committed for that
            source/recipient pair. The query does not consume or mutate the row.

        Example:
            ``reader.notification(source_run_id="tool-1", recipient_run_id="main-1")``
            returns the pending or consumed completion only when the durable
            delivery was addressed to ``main-1``.
        """
        with self._connection() as connection:
            return lookups.read_notification(
                connection,
                source_run_id=source_run_id,
                recipient_run_id=recipient_run_id,
            )

    def _connection(self) -> "_Connection":
        """Create the short-lived connection manager used for a read.

        Returns:
            A context manager that opens one database connection on entry and
            closes it on exit.

        Example:
            ``RunReader(database=control_db)._connection()`` supplies the
            manager used by ``with reader._connection()``.
        """
        return _Connection(self.database)


class _Connection:
    """A connection opened for one read and always closed.

    ``RunReader`` uses this private context manager for each read so the
    connection lifetime never escapes the query.

    Example:
        ``with _Connection(database=control_db) as connection:`` opens one
        read connection and closes it when the block exits.
    """

    def __init__(self, database: ControlDatabase) -> None:
        """Bind the manager to the control database it will read.

        Args:
            database: Control database whose connection this manager opens for each read.

        Returns:
            ``None``; initialization stores the database and opens no connection.

        Example:
            ``manager = _Connection(database=control_db)`` prepares the manager; ``with manager`` opens and later closes the read connection.
        """
        self._database = database

    def __enter__(self):
        """Open and return the read connection for the ``with`` block.

        Returns:
            The ``sqlite3.Connection`` returned by ``ControlDatabase.connect``.

        Example:
            ``with _Connection(database=control_db) as connection:`` binds the
            returned connection to ``connection`` for the block.
        """
        self._connection = self._database.connect()
        return self._connection

    def __exit__(self, *exc: object) -> None:
        """Close the connection opened by ``__enter__``.

        Args:
            exc: The context-manager exception tuple ``(exc_type, exc_value, traceback)``;
                this method ignores it and closes the connection regardless.

        Returns:
            ``None``; the ``with`` statement therefore propagates any exception raised
            by the read body.

        Example:
            If reading ``run-chapter-12`` raises inside ``with reader._connection()``,
            this method still closes the SQLite connection and lets that exception
            propagate.
        """
        self._connection.close()


__all__ = [
    "CallerCommands",
    "CancelRequest",
    "CancelRequestResult",
    "CreateRunRequest",
    "CreateRunResult",
    "Notification",
    "ResultBody",
    "RunReader",
    "SettleWaitResult",
    "WaitSubmission",
]
