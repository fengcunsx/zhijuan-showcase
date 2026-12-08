"""The read-only SQL contract ``durable_control`` holds with the Session event stream.

The Session schema (``sessions`` / ``session_events``) belongs to the
application; this package never imports it and never writes it. It does read a
few facts from it, inside its own command transactions, because the question
"did this Run come from a real user turn" can only be answered there (rework
D4, ADR-0029 §19):

* ``SessionCreated`` is always revision 1 of a session and its payload names
  the session's principal (``$.principal_id``);
* the turn coordinator appends ``UserMessageReceived`` (actor
  ``principal:<principal_id>``) and then ``TurnStarted`` for every user turn,
  and ``TurnFinished`` when the turn ends;
* ``SessionArchived`` ends the session; no further turn can start.

Everything this package relies on — columns, event type names, the payload
path — is declared here and nowhere else; ``main_agent`` pins the literals to
its ``EventType`` in an architecture test.

Trust level: this is a guardrail for trusted code, not authentication. Code
that can open the database could append a forged event. What it does exclude is
a Run that cites a turn id nobody started, a message another principal wrote, a
turn that already finished, or a session that was archived.
"""

from __future__ import annotations

import sqlite3

from durable_control.errors import PreconditionFailed

#: Event types this package reads, as the application writes them.
SESSION_CREATED = "SessionCreated"
USER_MESSAGE_RECEIVED = "UserMessageReceived"
TURN_STARTED = "TurnStarted"
TURN_FINISHED = "TurnFinished"
SESSION_ARCHIVED = "SessionArchived"
AGENT_RUN_STARTED = "AgentRunStarted"
AGENT_RUN_FINISHED = "AgentRunFinished"
#: A person's decision about a reconciliation obligation, appended by the trusted
#: entry in the same transaction that closes or waives it (Q23 design §2.4).
EFFECT_DECISION_SUBMITTED = "EffectDecisionSubmitted"
#: The control database's disposition of that decision, beside it.
EFFECT_DECISION_OUTCOME = "EffectDecisionOutcome"

#: Every literal above, for the pin against the application's enum.
EVENT_TYPES = (
    SESSION_CREATED,
    USER_MESSAGE_RECEIVED,
    TURN_STARTED,
    TURN_FINISHED,
    SESSION_ARCHIVED,
    AGENT_RUN_STARTED,
    AGENT_RUN_FINISHED,
    EFFECT_DECISION_SUBMITTED,
    EFFECT_DECISION_OUTCOME,
)

#: The event stream table and the columns read from it.
EVENTS_TABLE = "session_events"
EVENTS_COLUMNS = frozenset(
    {
        "event_id",
        "session_id",
        "revision",
        "event_type",
        "actor",
        "turn_id",
        "agent_run_id",
        "payload_json",
    }
)

#: Where ``SessionCreated`` names the principal.
PRINCIPAL_PATH = "$.principal_id"

#: The actor prefix the turn coordinator writes a user message under.
PRINCIPAL_ACTOR_PREFIX = "principal:"

#: The actor the turn coordinator records its own events under.
TURN_COORDINATOR_ACTOR = "turn-coordinator"


def principal_actor(connection: sqlite3.Connection, session_id: str) -> str | None:
    """Look up the actor name that the session principal's messages must use.

    The principal id comes from the session's revision-1 SessionCreated event. A
    missing event, missing principal_id, or empty principal id has no usable actor.

    Args:
        connection: SQLite connection in the caller's command transaction; this
            module reads but never writes the application-owned session stream.
        session_id: Session whose principal is checked, e.g. ``"session-novel7"``.

    Returns:
        ``"principal:<principal_id>"`` for a valid principal, such as
        ``"principal:user-novel7"``, or None when the creation event cannot name one.

    Example:
        A SessionCreated event for ``session-novel7`` with principal_id
        ``user-novel7`` makes this return ``principal:user-novel7``, which is then
        compared with the actor on ``turn-novel7-12``'s UserMessageReceived event."""
    row = connection.execute(
        f"""
        SELECT json_extract(payload_json, '{PRINCIPAL_PATH}') AS principal
          FROM {EVENTS_TABLE}
         WHERE session_id = ? AND revision = 1 AND event_type = ?
        """,
        (session_id, SESSION_CREATED),
    ).fetchone()
    if row is None or row["principal"] is None or str(row["principal"]) == "":
        return None
    return PRINCIPAL_ACTOR_PREFIX + str(row["principal"])


def read_event(connection: sqlite3.Connection, event_id: str) -> sqlite3.Row | None:
    """Read one event's authority fields by its globally unique event id.

    Args:
        connection: SQLite connection in the caller's command transaction.
        event_id: Event id to locate, such as the turn coordinator's
            ``"session-novel7:turn-novel7-12:started"`` record.

    Returns:
        The matching sqlite3.Row containing event_id, session_id, revision,
        event_type, actor and payload_json, or None if that id is absent.

    Example:
        Reading the coordinator's ``AgentRunStarted`` event for
        ``run-novel7-ch12-agent`` returns its session, turn revision and actor row;
        an unknown id returns None."""
    return connection.execute(
        f"""
        SELECT event_id, session_id, revision, event_type, actor, payload_json
          FROM {EVENTS_TABLE}
         WHERE event_id = ?
        """,
        (event_id,),
    ).fetchone()


def session_archived(connection: sqlite3.Connection, session_id: str) -> bool:
    """Check whether the session stream contains a SessionArchived event.

    Args:
        connection: SQLite connection in the caller's transaction.
        session_id: Session to check, such as ``"session-novel7"``.

    Returns:
        True if any SessionArchived event exists for the session; otherwise False.
        This is an event-existence check, not a write to the session stream.

    Example:
        Once the application appends SessionArchived for ``session-novel7``,
        attempts to start another turn observe True and reject the new work."""
    return (
        connection.execute(
            f"SELECT 1 FROM {EVENTS_TABLE} WHERE session_id = ? AND event_type = ? LIMIT 1",
            (session_id, SESSION_ARCHIVED),
        ).fetchone()
        is not None
    )


def current_session_revision(connection: sqlite3.Connection, session_id: str) -> int:
    """Read the application-owned session's current event revision.

    Args:
        connection: SQLite connection in the caller's command transaction.
        session_id: Existing session id, such as ``"session-novel7"``.

    Returns:
        Integer from ``sessions.current_revision``; for a session whose latest
        appended event is revision 8, returns 8.

    Raises:
        PreconditionFailed: If no sessions row exists for the requested id.

    Example:
        After the coordinator appends the chapter-12 turn start to
        ``session-novel7`` at revision 8, this returns 8 for the command's revision
        check."""
    row = connection.execute(
        "SELECT current_revision FROM sessions WHERE session_id = ?", (session_id,)
    ).fetchone()
    if row is None:
        raise PreconditionFailed(f"session {session_id!r} does not exist")
    return int(row["current_revision"])


def require_open_session(connection: sqlite3.Connection, session_id: str) -> None:
    """Require that the application has not archived the session.

    Args:
        connection: SQLite connection in the caller's command transaction.
        session_id: Session whose turn or Run is being authorized, e.g.
            ``"session-novel7"``.

    Returns:
        None while the event stream has no SessionArchived event for this session.

    Raises:
        PreconditionFailed: If SessionArchived is present.

    Example:
        Before creating a chapter-12 agent Run, the command checks
        ``session-novel7``; if the user already archived it, this guard rejects
        creation before the Run's first write."""
    if session_archived(connection, session_id):
        raise PreconditionFailed(f"session {session_id!r} is archived")


def verify_turn_origin(connection: sqlite3.Connection, session_id: str, turn_id: str) -> int:
    """Verify that a user turn belongs to the session principal and remains open.

    It checks the revision-1 SessionCreated principal, the turn's principal-authored
    UserMessageReceived event, a later TurnStarted event, and then that neither
    TurnFinished nor SessionArchived has occurred. This is a consistency guard for
    trusted application code, not an authentication boundary.

    Args:
        connection: SQLite connection in the caller's Run-creation transaction.
        session_id: Application session, such as ``"session-novel7"``.
        turn_id: User turn the new Run claims to serve, such as
            ``"turn-novel7-12"``.

    Returns:
        Revision of the matching UserMessageReceived event; for the chapter-12
        turn it might be 6. The caller stores that revision on the Run so later
        commands can revalidate the same origin.

    Raises:
        PreconditionFailed: If there is no principal, no message, the message actor
        is not that principal, TurnStarted is absent, TurnFinished exists, or the
        session is archived.

    Example:
        The turn coordinator's event order for ``turn-novel7-12`` is principal
        message at revision 6 followed by TurnStarted at revision 7. This returns 6;
        if the message was written by another actor or the turn already finished,
        Run creation is refused."""
    actor = principal_actor(connection, session_id)
    if actor is None:
        raise PreconditionFailed(f"session {session_id!r} names no principal")
    message = connection.execute(
        f"""
        SELECT revision, actor FROM {EVENTS_TABLE}
         WHERE session_id = ? AND turn_id = ? AND event_type = ?
         ORDER BY revision LIMIT 1
        """,
        (session_id, turn_id, USER_MESSAGE_RECEIVED),
    ).fetchone()
    if message is None:
        raise PreconditionFailed(f"turn {turn_id!r} has no user message in session {session_id!r}")
    if str(message["actor"]) != actor:
        raise PreconditionFailed(f"turn {turn_id!r} was not started by the session's principal")
    revision = int(message["revision"])
    started = connection.execute(
        f"""
        SELECT 1 FROM {EVENTS_TABLE}
         WHERE session_id = ? AND turn_id = ? AND event_type = ? AND revision > ?
         LIMIT 1
        """,
        (session_id, turn_id, TURN_STARTED, revision),
    ).fetchone()
    if started is None:
        raise PreconditionFailed(f"turn {turn_id!r} never started")
    _require_turn_open(connection, session_id, turn_id)
    return revision


def verify_run_started_record(
    connection: sqlite3.Connection,
    session_id: str,
    turn_id: str,
    run_id: str,
    *,
    message_revision: int,
) -> None:
    """Require the coordinator's AgentRunStarted event for a root user-turn Run.

    The event must identify this exact run id and turn, use the turn-coordinator
    actor, and occur after TurnStarted. An AgentRunFinished event means that Run id
    has already been closed and cannot be created again. This guards trusted code;
    it does not authenticate a writer able to append directly to the database.

    Args:
        connection: SQLite connection in the Run-creation transaction.
        session_id: Session containing the user turn, e.g. ``"session-novel7"``.
        turn_id: Open user turn, e.g. ``"turn-novel7-12"``.
        run_id: Root MAIN_AGENT Run being admitted, e.g.
            ``"run-novel7-ch12-agent"``.
        message_revision: UserMessageReceived revision already returned by
            ``verify_turn_origin``; for this turn, ``6``.

    Returns:
        None when the start and run-record events establish the required order and
        no finish event exists.

    Raises:
        PreconditionFailed: If the turn has no later TurnStarted, the coordinator
        did not record this exact Run after start, or the Run was already finished.

    Example:
        For message revision 6 and TurnStarted revision 7, a coordinator
        AgentRunStarted event at revision 8 for ``run-novel7-ch12-agent`` passes;
        an event naming a different Run id does not authorize this creation."""
    started = connection.execute(
        f"""
        SELECT MIN(revision) AS revision FROM {EVENTS_TABLE}
         WHERE session_id = ? AND turn_id = ? AND event_type = ? AND revision > ?
        """,
        (session_id, turn_id, TURN_STARTED, message_revision),
    ).fetchone()
    if started is None or started["revision"] is None:
        raise PreconditionFailed(f"turn {turn_id!r} never started")
    record = connection.execute(
        f"""
        SELECT 1 FROM {EVENTS_TABLE}
         WHERE session_id = ? AND turn_id = ? AND event_type = ? AND actor = ?
           AND agent_run_id = ? AND revision > ?
         LIMIT 1
        """,
        (session_id, turn_id, AGENT_RUN_STARTED, TURN_COORDINATOR_ACTOR, run_id, int(started["revision"])),
    ).fetchone()
    if record is None:
        raise PreconditionFailed(
            f"run {run_id!r} has no AgentRunStarted record of the turn coordinator in turn {turn_id!r}"
        )
    finished = connection.execute(
        f"""
        SELECT 1 FROM {EVENTS_TABLE}
         WHERE session_id = ? AND event_type = ? AND agent_run_id = ? LIMIT 1
        """,
        (session_id, AGENT_RUN_FINISHED, run_id),
    ).fetchone()
    if finished is not None:
        raise PreconditionFailed(f"run {run_id!r} was already recorded as finished")


def verify_recorded_origin(
    connection: sqlite3.Connection, session_id: str, turn_id: str, revision: int
) -> None:
    """Revalidate the user-message origin previously stored on a Run.

    This is used when a later command relies on the Run's turn association. It
    confirms the same revision is still a UserMessageReceived by the session
    principal and that the turn and session remain open.

    Args:
        connection: SQLite connection in the command transaction performing the
            authority-sensitive action.
        session_id: Session from the persisted Run, such as
            ``"session-novel7"``.
        turn_id: Persisted user turn, such as ``"turn-novel7-12"``.
        revision: Stored UserMessageReceived revision, such as ``6``.

    Returns:
        None when that exact event is still the principal's message and the turn is
        unfinished in an unarchived session.

    Raises:
        PreconditionFailed: If the revision does not resolve to this turn's message
        from its principal, or the turn/session has ended.

    Example:
        Before accepting a chapter-12 AgentRun result, the command rechecks message
        revision 6 for ``turn-novel7-12``. If the session has since been archived,
        the result is rejected even though the original message still exists."""
    actor = principal_actor(connection, session_id)
    row = connection.execute(
        f"""
        SELECT actor FROM {EVENTS_TABLE}
         WHERE session_id = ? AND revision = ? AND turn_id = ? AND event_type = ?
        """,
        (session_id, revision, turn_id, USER_MESSAGE_RECEIVED),
    ).fetchone()
    if actor is None or row is None or str(row["actor"]) != actor:
        raise PreconditionFailed("the Run's recorded turn origin does not hold")
    _require_turn_open(connection, session_id, turn_id)


def _require_turn_open(connection: sqlite3.Connection, session_id: str, turn_id: str) -> None:
    """Require that the turn is unfinished and its session is not archived.

    Args:
        connection: SQLite connection in the caller's command transaction.
        session_id: Session containing the turn, such as ``"session-novel7"``.
        turn_id: Turn being checked, such as ``"turn-novel7-12"``.

    Returns:
        None if no TurnFinished event exists for this turn and the session has no
        SessionArchived event.

    Raises:
        PreconditionFailed: If TurnFinished or SessionArchived is present.

    Example:
        The chapter-12 Run can rely on an open turn while neither finish nor archive
        event exists. A committed TurnFinished event causes this check to reject the
        next Run command."""
    finished = connection.execute(
        f"""
        SELECT 1 FROM {EVENTS_TABLE}
         WHERE session_id = ? AND turn_id = ? AND event_type = ? LIMIT 1
        """,
        (session_id, turn_id, TURN_FINISHED),
    ).fetchone()
    if finished is not None:
        raise PreconditionFailed(f"turn {turn_id!r} has finished")
    require_open_session(connection, session_id)
