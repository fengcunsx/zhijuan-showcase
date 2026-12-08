"""Deterministic test infrastructure for the durable control plane.

Three seams exist so that the DB01-DB26 acceptance tests never need a sleep, a
retry loop or a tolerance window:

* :class:`FixedClock` can stop exactly on ``now == not_before``,
  ``now == recovery_deadline`` and ``now == wait deadline``.
* :class:`ScriptedFaultPoints` fails one *named* write point of one command, so
  a test can prove the whole write set rolled back rather than asserting on a
  single column.
* :class:`Scenario` reaches every state through the same eighteen commands
  production uses, so a test can never set up a shape the real system could not
  produce. It holds no statements of its own.
"""

from __future__ import annotations

import dataclasses

import json

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from control_plane.database import ControlDatabase
from main_agent.persistence.schema import SESSION_SCHEMA_SQL
from durable_control.model.attempt import Attempt
from durable_control.model.enums import (
    BackendKind,
    BackoffKind,
    CancellationCapability,
    CheckpointCapability,
    CompletionDelivery,
    EffectKind,
    ExecutionReason,
    FailureAction,
    ObservationEvidenceKind,
    OrphanAction,
    OutcomeKind,
    ReconciliationCapability,
    ResultKind,
    RetrySafety,
    RunKind,
    SealReason,
    StorageKind,
    TerminalReason,
    Verdict,
)
from durable_control.model.evidence import ObservationEvidence
from durable_control.model.execution_group import ExecutionGroup
from durable_control.model.recovery import DEFAULT_REMOTE_STOP_WINDOW_US, remote_stop_window_for
from durable_control.model.run import RecoveryPolicy, Run
from durable_control.model.safety import AdapterBinding, SafetyContract, capability_digest
from durable_control.model.wait import Wait
from durable_control.engine import backends as engine_backends
from durable_control.engine import context as engine_context
from durable_control.engine import driver as engine_driver
from durable_control.engine import engine as engine_engine
from durable_control.engine import handshake as engine_handshake
from durable_control.engine import report as engine_report
from durable_control.engine import signals as engine_signals
from durable_control.engine import wake as engine_wake
from durable_control.persistence import commands, internals, rows, snapshots
from durable_control.persistence.internals import ResultBody, WorkerFence
from durable_control.persistence.notifying import NotifyingDatabase
from durable_control.ports import FaultPoints
from durable_control.schema.bootstrap import (
    install_durable_control_schema,
    open_database,
)


class InjectedFault(sqlite3.OperationalError):
    """Raised by :class:`ScriptedFaultPoints` at the armed write point.

        It derives from :class:`sqlite3.OperationalError` because that is what it
        stands in for: the write it replaces would have failed as a database error,
        and a caller that treats the two differently would be testing a failure mode
        the real system does not have.

    Example:
        Arm ``faults.arm("claim_run.insert_group")`` and pass ``faults`` to
        ``scenario.claim("run-novel7-ch12-export", faults=faults)``. The
        injected ``sqlite3.OperationalError`` exercises the same rollback path
        as a failed SQLite write.
    """


class FlakyDatabase(NotifyingDatabase):
    """A control database whose connections can be made to fail on demand.

        Every connection the Engine, a command or a wake source opens goes through
        :meth:`connect`, so flipping :attr:`failing` makes the whole database
        unreadable at once — the shape of a lost disk or a locked file, not of one
        failing statement.

    Attributes:
        failing: While ``True``, every new connection raises. Shape: ``bool``; example value shape: ``True``.

    Example:
        In a degraded-cycle test, set ``database.failing = True`` before the
        Driver ticks; the Engine's connection attempt then raises
        ``sqlite3.OperationalError`` and the cycle reports its bounded backoff.
    """

    failing: bool = False

    def connect(self) -> sqlite3.Connection:
        """Open a connection, unless the database is failing.

        Returns:
            Shape: open ``sqlite3.Connection`` for scenario commands/snapshots.

        Raises:
            sqlite3.OperationalError: While :attr:`failing` is set.

        Example:
            With ``failing=False``, ``database.connect()`` opens a connection the test closes; with ``failing=True`` it raises ``OperationalError`` before connecting.
"""
        if self.failing:
            raise sqlite3.OperationalError("database is unavailable")
        return super().connect()


@dataclass(slots=True)
class FixedClock:
    """A clock that moves only when a test moves it.

    Attributes:
        now: Current test instant in microseconds. Shape: ``int``; e.g.
            ``1_000_000`` at the start of a deterministic lease test.

    Example:
        A test that needs the claim lease to expire at ``31_000_000`` can start
        ``FixedClock(now=1_000_000)`` and advance it to that exact deadline.

    Args:
        now: Initial test instant in microseconds; e.g. ``now=1_000_000``.
    """

    now: int = 1_000_000

    def now_us(self) -> int:
        """Return the instant this clock is currently stopped at.

        Returns:
            Current fixed-clock instant as integer microseconds; e.g.
            ``1_000_000`` before advancing the test.

            The stored instant, unchanged by reading it.

        Example:
            After ``clock = FixedClock(now=1_000_000)``, ``clock.now_us()`` returns ``1_000_000`` and leaves ``clock.now`` unchanged.
        """
        return self.now

    def advance(self, microseconds: int) -> int:
        """Add a microsecond offset and return the resulting instant.

        Args:
            microseconds: Integer offset to add to the current test instant;
                tests normally pass a positive value such as ``10_000_000`` to
                cross a ten-second startup deadline. This helper does not reject
                zero or negative offsets.

        Returns:
            New fixed-clock instant in microseconds.

            The new instant.

        Example:
            Advancing a clock at ``1_000_000`` by ``10_000_000`` returns and stores ``11_000_000``; passing ``-1`` would move it back to ``999_999``.
        """
        self.now += microseconds
        return self.now

    def set(self, instant: int) -> int:
        """Stop the clock exactly on an instant and return it.

        Args:
            instant: Persisted deadline the test must hit exactly. Shape:
                integer microseconds; e.g. ``31_000_000`` for a lease-expiry
                boundary.

        Returns:
            The assigned test instant in microseconds.

            The new instant.

        Example:
            ``clock.set(31_000_000)`` returns ``31_000_000`` and makes the next ``now_us()`` return that exact lease deadline.
        """
        self.now = instant
        return self.now


class TickingClock:
    """A clock that applies its configured step on every single read.

        Nothing in production should read the time twice where one instant is
        required, so a test that hands this clock to an Engine turns "read it twice"
        into an observable difference instead of an invisible one.

    Attributes:
        now: The instant the next read will return.
        step: Integer microsecond offset applied after each read; test fixtures
            use a positive step to expose accidental double reads.
        reads: How many times it has been read.

    Args:
        now: First instant returned by the test clock. Shape: integer
            microseconds; e.g. ``1_000_000``.
        step: Increment applied after each read. Shape: positive integer
            microseconds; e.g. ``100`` to expose accidental double reads.

    Example:
        ``TickingClock(now=1_000_000, step=100)`` returns ``1_000_000`` on its
        first read and ``1_000_100`` on its second, exposing code that reads
        time twice for one decision.
    """

    def __init__(self, now: int = 1_000_000, step: int = 1_000_000) -> None:
        """Create a deterministic clock that advances after each read.

        Args:
            now: First instant returned, in Unix microseconds; for example ``1_000_000``.
        step: Integer microsecond offset applied after each read; for example ``100`` to expose accidental double reads. The constructor does not validate its sign.

        Returns:
            ``None``; construction initializes the next instant and read counter without reading the clock.

        Example:
            ``clock = TickingClock(now=1_000_000, step=100)`` constructs the clock; ``clock.now_us()`` then returns ``1_000_000`` and the next read returns ``1_000_100``.
        """
        self.now = now
        self.step = step
        self.reads = 0

    def now_us(self) -> int:
        """Return the next instant and advance the clock by its configured step.

        Returns:
            Current instant in Unix microseconds, before the increment.

        Example:
            With ``clock = TickingClock(now=1_000_000, step=100)``, the first ``clock.now_us()`` returns ``1_000_000`` and the second returns ``1_000_100``.
        """
        instant = self.now
        self.now += self.step
        self.reads += 1
        return instant


@dataclass
class ScriptedFaultPoints:
    """Fails exactly one named write point, once or every time.

    Attributes:
        armed: Dotted write point that will fail, or ``None``. Shape:
            ``str | None``; e.g. ``"claim_run.insert_group"``.
        remaining: Number of failures left at the armed point. Shape:
            non-negative ``int``; e.g. ``1`` for a one-shot failure.
        seen: Ordered write-point names checked so far. Shape: ``list[str]``;
            e.g. ``["claim_run.insert_group"]`` after that point is checked.

    Example:
        A command rollback test can use ``ScriptedFaultPoints(armed="claim_run.insert_group", remaining=1)``; the first check of that write point raises ``InjectedFault`` and the next check passes.

    Args:
        armed: Write point to fail; e.g. ``"claim_run.insert_group"``.
        remaining: Number of failures; e.g. ``1`` for the first matching write.
        seen: Initially empty ordered trace, e.g. ``[]``.
    """

    armed: str | None = None
    remaining: int = 1
    seen: list[str] = field(default_factory=list)

    def arm(self, name: str, *, times: int = 1) -> None:
        """Arm a named command write point for injected failures.

        Args:
            name: Dotted write point checked by a persistence command, such as ``"claim_run.insert_group"``.
            times: Number of matching checks that should raise; ``1`` injects one rollback-triggering failure.

        Returns:
            ``None`` after storing the selected write point and failure count.

        Example:
            ``faults.arm("claim_run.insert_group")`` makes the next check of that point raise ``InjectedFault``; after that one failure the point is disarmed.
        """
        self.armed = name
        self.remaining = times

    def check(self, name: str) -> None:
        """Record a reached write point and raise if it is armed.

        Args:
            name: Dotted write point reached by a command, such as ``"claim_run.insert_group"``.

        Raises:
            InjectedFault: When ``name`` is armed and at least one failure remains; the command transaction can then roll back at that write boundary.

        Returns:
            ``None`` when the named point is not armed or its failure count is exhausted.

        Example:
            After ``faults.arm("claim_run.insert_group")``, the first ``faults.check("claim_run.insert_group")`` raises ``InjectedFault``; a later check returns ``None``.
        """
        self.seen.append(name)
        if name == self.armed and self.remaining > 0:
            self.remaining -= 1
            raise InjectedFault(name)


@dataclass(slots=True)
class SequentialIdFactory:
    """Predictable identities of the form ``"<prefix>-1"``, ``"<prefix>-2"``.

    Attributes:
        counters: Per-prefix next-ID counters. Shape: ``dict[str, int]``; e.g.
            ``{"run": 2}`` means the next run ID is ``"run-3"``.

    Example:
        In a scenario that creates a Run and Attempt, ``ids.new_id("run")``
        returns ``"run-1"`` and ``ids.new_id("attempt")`` independently
        returns ``"attempt-1"``.

    Args:
        counters: Previously issued count per prefix; e.g. ``{"run": 2}`` when
            two Run IDs have already been generated.
    """

    counters: dict[str, int] = field(default_factory=dict)

    def new_id(self, prefix: str) -> str:
        """Return the next identifier for a prefix.

        Args:
            prefix: Durable identity kind tag. Shape: ``str``; e.g.
                ``"run"`` or ``"attempt"``.

        Returns:
            Next stable ID for that prefix; e.g. ``"run-3"`` after two prior
            Run IDs.

            A readable, stable identifier.

        Example:
            If ``counters["run"] == 2``, ``ids.new_id("run")`` returns ``"run-3"`` and stores the updated count ``3``.
        """
        nxt = self.counters.get(prefix, 0) + 1
        self.counters[prefix] = nxt
        return f"{prefix}-{nxt}"


#: The session every scenario's Runs belong to unless a test seeds another.
DEFAULT_SESSION_ID = "session-1"


def new_control_database(
    directory: Path,
    *,
    now_us: int = 1_000_000,
    session_ids: Sequence[str] = (DEFAULT_SESSION_ID,),
) -> ControlDatabase:
    """Build a shared control database the way production composes one.

        The Session schema is installed first and a session row is seeded, then the
        durable schema is installed beside it — the same ordering the composition
        root uses. Reusing the *real* ``SESSION_SCHEMA_SQL`` means the foreign key is
        proven against the genuine Session authority rather than a stand-in.

        This test-tier import of ``main_agent`` is deliberate and is the only one:
        an architecture test asserts no production module of this package imports it.

    Args:
        directory: Test directory for the SQLite file. Shape: ``Path``; e.g.
            ``Path("tests/tmp/novel7")``.
        now_us: Initial instant recorded when installing the schema. Shape:
            integer microseconds; e.g. ``1_000_000``.
        session_ids: Session rows to seed before installing durable tables.
            Shape: ``Sequence[str]``; e.g. ``("session-novel7",)``.

    Returns:
        Shape: initialized ``ControlDatabase`` with the Session and durable
        control schemas installed.

        A handle where ``session-novel7`` exists and durable commands can
        create the chapter Run.

    Example:
        ``database = new_control_database(Path("tests/tmp/novel7"), now_us=1_000_000, session_ids=("session-novel7",))`` creates the shared test database and seeds that session before durable schema installation.
    """
    database = open_database(Path(directory) / "control.sqlite")
    database.initialize(SESSION_SCHEMA_SQL, write_ahead_log=True)
    for session_id in session_ids:
        seed_session(database, session_id, now_us=now_us)
    install_durable_control_schema(database, now_us=now_us)
    return database


def new_scenario(directory: Path, name: str, *, now_us: int = 1_000_000) -> "Scenario":
    """Build an independent scenario on its own database.

        A test that has to try several legal baselines of the same command needs a
        clean database for each attempt: the first attempt's Run would otherwise be
        in the way of the second.

    Args:
        directory: Parent test directory. Shape: ``Path``; e.g.
            ``Path("tests/tmp")``.
        name: Name for this independent command baseline. Shape: ``str``; e.g.
            ``"lease-expiry"``.
        now_us: Initial injected-clock instant. Shape: integer microseconds;
            e.g. ``1_000_000``.

    Returns:
        Shape: ``Scenario`` with a newly initialized database and a
        ``FixedClock`` stopped at ``now_us``.

        A scenario on a brand-new database, with its own clock.

    Example:
        ``scenario = new_scenario(Path("tests/tmp"), "lease-expiry", now_us=1_000_000)`` gives the lease-boundary test its own database so its Run cannot collide with another baseline.
    """
    room = Path(directory) / name
    room.mkdir(parents=True, exist_ok=True)
    clock = FixedClock(now_us)
    return Scenario(new_control_database(room, now_us=now_us), clock)


def seed_session(
    database: ControlDatabase, session_id: str, *, now_us: int = 1_000_000
) -> str:
    """Insert one Session row for Runs to reference.

    Args:
        database: Control database containing the Session schema. Shape:
            ``ControlDatabase``; e.g. a fixture from ``new_control_database``.
        session_id: Session identity to insert. Shape: ``str``; e.g.
            ``"session-novel7"``.
        now_us: Creation/update instant stored as text in the Session row.
            Shape: integer microseconds; e.g. ``1_000_000``.

    Returns:
        The inserted Session identity; e.g. ``"session-novel7"``.

        The session id, so callers can inline the call.

    Example:
        ``seed_session(database, "session-novel7", now_us=1_000_000)`` returns ``"session-novel7"``; repeating the call leaves the existing Session row unchanged because insertion is ``OR IGNORE``.
    """
    stamp = str(now_us)
    with database.transaction() as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO sessions(
                session_id, current_revision, created_at, updated_at
            ) VALUES (?, 0, ?, ?)
            """,
            (session_id, stamp, stamp),
        )
    return session_id


def seed_session_event(
    database: ControlDatabase,
    session_id: str,
    event_type: str,
    *,
    actor: str,
    turn_id: str | None = None,
    payload: dict[str, object] | None = None,
    now_us: int = 1_000_000,
    agent_run_id: str | None = None,
) -> int:
    """Append one raw event to the Session stream, standing in for the application.

        Test only: ``durable_control`` never writes the Session stream. The row has
        the application's shape and takes the next revision, which it also records
        on ``sessions.current_revision``, as the application's event log does.

    Args:
        database: Shared database containing the Session event tables. Shape:
            ``ControlDatabase``; e.g. the database for ``session-novel7``.
        session_id: Owning Session identity. Shape: ``str``; e.g.
            ``"session-novel7"``.
        event_type: Application event name. Shape: ``str``; e.g.
            ``"UserMessageReceived"``.
        actor: Application principal/coordinator that emitted the event. Shape:
            ``str``; e.g. ``"principal:user-7"``.
        turn_id: Owning turn when the event is turn-scoped. Shape:
            ``str | None``; e.g. ``"turn-novel7-12"``.
        payload: Application event payload. Shape: ``dict[str, object] | None``;
            e.g. ``{"turn_id": "turn-novel7-12", "content": "Summarize ch.00012."}``.
        now_us: Event instant stored as text in the Session schema. Shape:
            integer microseconds; e.g. ``1_000_000``.
        agent_run_id: Agent Run named by the event, when applicable. Shape:
            ``str | None``; e.g. ``"run-novel7-ch12"`` for AgentRunStarted.

    Returns:
        The new one-based Session event revision; e.g. ``2`` after a prior
        SessionCreated event at revision 1.

        The revision it was given.

    Example:
        After seeding SessionCreated at revision 1, appending a UserMessageReceived event for ``turn-novel7-12`` returns revision ``2`` and updates ``sessions.current_revision`` to ``2`` in the same transaction.
    """
    with database.transaction() as connection:
        revision = int(
            connection.execute(
                "SELECT current_revision FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
        ) + 1
        connection.execute(
            """
            INSERT INTO session_events(
                event_id, session_id, revision, event_type, occurred_at, actor,
                turn_id, agent_run_id, schema_version, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                f"{session_id}:{revision}",
                session_id,
                revision,
                event_type,
                str(now_us),
                actor,
                turn_id,
                agent_run_id,
                json.dumps(payload or {}, sort_keys=True, separators=(",", ":")),
            ),
        )
        connection.execute(
            "UPDATE sessions SET current_revision = ? WHERE session_id = ?",
            (revision, session_id),
        )
    return revision


def seed_session_principal(
    database: ControlDatabase, session_id: str, principal_id: str = "user-1"
) -> int:
    """Record the first session event naming its principal.

    Args:
        database: Initialized ControlDatabase containing the session tables, such as the temporary database for the novel7 chapter scenario.
        session_id: ID of the new session, for example ``"session-novel7"``.
        principal_id: Principal ID named by the first event, for example ``"user-7"``.

    Returns:
        Revision ``1`` after inserting the ``SessionCreated`` event.

    Example:
        On a new ``session-novel7``, calling ``seed_session_principal(database, "session-novel7", "user-7")`` returns ``1`` and makes ``user-7`` the persisted principal.
    """
    revision = seed_session_event(
        database, session_id, "SessionCreated", actor="system",
        payload={"principal_id": principal_id},
    )
    assert revision == 1, "SessionCreated must be the session's first event"
    return revision


def seed_user_turn(
    database: ControlDatabase,
    session_id: str,
    turn_id: str,
    *,
    principal_id: str = "user-1",
    actor: str | None = None,
    started: bool = True,
) -> int:
    """Append a user turn the way the turn coordinator does.

    Args:
        database: Shared Session/control database. Shape: ``ControlDatabase``;
            e.g. the database containing ``session-novel7``.
        session_id: Session receiving the user turn. Shape: ``str``; e.g.
            ``"session-novel7"``.
        turn_id: User-turn identity. Shape: ``str``; e.g.
            ``"turn-novel7-12"``.
        principal_id: User who authored the turn. Shape: ``str``; e.g.
            ``"user-7"``.
        actor: Optional explicit actor override for forged-actor tests. Shape:
            ``str | None``; e.g. ``None`` for the normal principal actor.
        started: Whether the helper also appends TurnStarted. Shape: ``bool``;
            ``True`` for a normal started turn.

    Returns:
        Revision assigned to the UserMessageReceived event; for a fresh Session
        with SessionCreated at revision 1, it is ``2``.

        The ``UserMessageReceived`` revision.

    Example:
        ``seed_user_turn(database, "session-novel7", "turn-novel7-12", principal_id="user-7")`` appends UserMessageReceived at revision ``2`` and then TurnStarted at revision ``3``; it returns ``2``.
    """
    revision = seed_session_event(
        database, session_id, "UserMessageReceived", turn_id=turn_id,
        actor=actor or f"principal:{principal_id}",
        payload={"turn_id": turn_id, "message_id": f"message-{turn_id}", "content": "hi"},
    )
    if started:
        seed_session_event(
            database, session_id, "TurnStarted", turn_id=turn_id, actor="turn-coordinator"
        )
    return revision


#: The contract a scenario Run gets unless a test says otherwise: pure
#: computation, safe to replay, so every recovery path the phase 1-4 tests drive
#: stays permitted by the upper bound and only policy, budget and window decide.
DEFAULT_CONTRACT = SafetyContract(
    retry_safety=RetrySafety.SAFE_REPLAY,
    effect_kind=EffectKind.NONE,
    cancellation=CancellationCapability.LOCAL_FORCE,
    reconciliation=ReconciliationCapability.NONE,
    checkpoint=CheckpointCapability.NONE,
)


def seed_agent_run_started(
    database: ControlDatabase, session_id: str, turn_id: str, run_id: str
) -> int:
    """Record, as the turn coordinator does, that a turn's Agent Run is starting (ruling D5).

    Args:
        database: Session/control database containing the started turn. Shape:
            ``ControlDatabase``; e.g. the scenario database for novel 7.
        session_id: Started Session identity. Shape: ``str``; e.g.
            ``"session-novel7"``.
        turn_id: Existing turn identity. Shape: ``str``; e.g.
            ``"turn-novel7-12"``.
        run_id: Agent Run being admitted for that turn. Shape: ``str``; e.g.
            ``"run-novel7-ch12"``.

    Returns:
        Revision assigned to AgentRunStarted; e.g. ``4`` after the Session
        creation and turn-start events.

        The revision of the ``AgentRunStarted`` event.

    Example:
        After UserMessageReceived and TurnStarted, ``seed_agent_run_started(database, "session-novel7", "turn-novel7-12", "run-novel7-ch12")`` appends AgentRunStarted with that run ID and returns the event's Session revision.
    """
    return seed_session_event(
        database,
        session_id,
        "AgentRunStarted",
        actor="turn-coordinator",
        turn_id=turn_id,
        agent_run_id=run_id,
        payload={"agent_run_id": run_id, "agent_id": "main-agent"},
    )


def test_binding(
    kind: RunKind,
    contract: SafetyContract | None = None,
    *,
    adapter_id: str = "adapter",
    adapter_version: str = "1.0",
) -> AdapterBinding:
    """Return a consistent adapter binding for a scenario Run.

        Tests are the one place outside the trusted registry allowed to build a
        binding directly; the architecture test for AD05 names this module.

    Args:
        kind: Run category executed by the binding. Shape: ``RunKind``; e.g.
            ``RunKind.TOOL`` for a chapter-search Tool run.
        contract: Safety boundary for that work. Shape:
            ``SafetyContract | None``; omit it to use ``DEFAULT_CONTRACT`` for
            deterministic scenario commands.
        adapter_id: Registered handler identity. Shape: ``str``; e.g.
            ``"agent.chapter-search"``.
        adapter_version: Handler contract version. Shape: ``str``; e.g.
            ``"1.0"``.

    Returns:
        Shape: ``AdapterBinding`` carrying the kind, adapter identity/version,
        chosen contract, and its computed capability digest.

        A binding whose digest describes it.

    Example:
        ``test_binding(RunKind.TOOL, adapter_id="agent.chapter-search", adapter_version="1.0")`` returns a binding whose digest is computed from that identity and ``DEFAULT_CONTRACT``.
    """
    chosen = DEFAULT_CONTRACT if contract is None else contract
    return AdapterBinding(
        kind=kind,
        adapter_id=adapter_id,
        adapter_version=adapter_version,
        contract=chosen,
        digest=capability_digest(kind, adapter_id, adapter_version, chosen),
    )


test_binding.__test__ = False  # type: ignore[attr-defined]


@dataclass(frozen=True, slots=True)
class RunPlan:
    """The few Run inputs a test usually wants to vary.

    Attributes:
        run_id: Stable logical task identity. Shape: ``str``; e.g.
            ``"run-novel7-ch12"``.
        kind: Handler category. Shape: ``RunKind``; defaults to ``TOOL`` for
            chapter-search work.
        input_json: Adapter input serialized as JSON. Shape: ``str``; e.g.
            ``{"novel_id":"novel-7","chapter_id":"ch.00012"}``.
        priority: Scheduler ordering value. Shape: ``int``; e.g. ``10`` for a
            user-requested extraction.
        max_retries: Recovery retry budget after the initial execution. Shape:
            non-negative ``int``; defaults to ``2``.
        failure_action: Policy after handler failure. Shape: ``FailureAction``;
            defaults to ``RETRY``.
        orphan_action: Policy after lost execution ownership. Shape:
            ``OrphanAction``; defaults to ``RETRY``.
        backoff_kind: Retry delay strategy. Shape: ``BackoffKind``; defaults to
            ``FIXED``.
        backoff_base_us: First retry delay in microseconds; e.g. ``1_000_000``.
        backoff_max_us: Retry-delay ceiling; e.g. ``8_000_000``.
        recovery_deadline_at_us: Latest retry-claim instant, or ``None`` for no
            deadline.
        idempotency_key: Caller retry-safe request key; e.g.
            ``"extract:ch.00012:v1"``.
        owner_run_id: Parent Run for child work, or ``None`` for a root.
        completion_delivery: Delivery mode for terminal notification; defaults
            to ``CompletionDelivery.NONE`` for a root.
        completion_recipient_run_id: Recipient Run for NOTIFY, otherwise
            ``None``.
        session_id: Owning Session. Shape: ``str``; e.g.
            ``"session-novel7"``.
        contract: Captured safety contract; defaults to the scenario's
            replay-safe ``DEFAULT_CONTRACT``.
        remote_stop_window_us: Positive confirmation window for a
            REMOTE_CONFIRMABLE contract; defaults to the configured standard.

    Example:
        A retryable Tool run for novel 7 chapter 12 can use
        ``run_id="run-novel7-ch12"``, input JSON naming ``novel-7`` and
        ``ch.00012``, idempotency key ``"extract:ch.00012:v1"``, and session
        ``"session-novel7"``. The remaining recovery settings default to a
        replay-safe two-retry policy.

    Args:
        run_id: Durable task ID; e.g. ``"run-novel7-ch12"``.
        kind: Tool/Agent/Service work category; e.g. ``RunKind.TOOL``.
        input_json: Serialized novel/chapter input; e.g.
            ``{"novel_id":"novel-7","chapter_id":"ch.00012"}``.
        priority: Scheduling priority; e.g. ``10``.
        max_retries: Retry budget; e.g. ``2``.
        failure_action: Explicit-failure policy; e.g. ``FailureAction.RETRY``.
        orphan_action: Lost-worker policy; e.g. ``OrphanAction.RETRY``.
        backoff_kind: Retry timing rule; e.g. ``BackoffKind.FIXED``.
        backoff_base_us: Initial delay; e.g. ``1_000_000`` microseconds.
        backoff_max_us: Delay cap; e.g. ``8_000_000`` microseconds.
        recovery_deadline_at_us: Latest retry claim or ``None``.
        idempotency_key: Stable request retry key; e.g.
            ``"extract:ch.00012:v1"``.
        owner_run_id: Parent Run or ``None`` for a root extraction.
        completion_delivery: Terminal delivery mode; e.g.
            ``CompletionDelivery.NONE`` for a root.
        completion_recipient_run_id: Recipient for NOTIFY or ``None``.
        session_id: Owning novel session; e.g. ``"session-novel7"``.
        contract: Safety/replay policy; e.g. ``DEFAULT_CONTRACT``.
        remote_stop_window_us: Confirmation window for remote-stop contracts;
            defaulted for ordinary local Tool work.
    """

    run_id: str
    kind: RunKind = RunKind.TOOL
    input_json: str = "{}"
    priority: int = 0
    max_retries: int = 2
    failure_action: FailureAction = FailureAction.RETRY
    orphan_action: OrphanAction = OrphanAction.RETRY
    backoff_kind: BackoffKind = BackoffKind.FIXED
    backoff_base_us: int = 0
    backoff_max_us: int = 0
    recovery_deadline_at_us: int | None = None
    idempotency_key: str | None = None
    owner_run_id: str | None = None
    completion_delivery: CompletionDelivery = CompletionDelivery.NONE
    completion_recipient_run_id: str | None = None
    session_id: str = DEFAULT_SESSION_ID
    contract: SafetyContract = field(default_factory=lambda: DEFAULT_CONTRACT)
    #: Used only for a REMOTE_CONFIRMABLE contract, which must carry one (Q24 S5).
    remote_stop_window_us: int = DEFAULT_REMOTE_STOP_WINDOW_US


class Scenario:
    """Drives the narrow commands to build the states the DB tests assert on.

    Args:
        database: Disposable control database used by the scenario's commands.
            Shape: ``ControlDatabase``; e.g. the temporary test database fixture.
        clock: Stoppable test clock shared by command calls. Shape:
            ``FixedClock``; e.g. a clock initialized at ``1_000_000``.

    Example:
        ``scenario = Scenario(database, clock)`` binds command helpers to the
        test database and lets the test advance time across lease/deadline
        boundaries deterministically.
    """

    def __init__(self, database: ControlDatabase, clock: FixedClock) -> None:
        """Bind one command-test scenario to its database and clock.

        Args:
            database: Initialized ControlDatabase used for the scenario's Runs, Attempts, events, and receipts.
            clock: Clock supplying persisted command instants, such as a FixedClock initialized to ``1_000_000`` microseconds.

        Returns:
            ``None``; initialization stores the supplied dependencies and does not itself create a Run or append an event.

        Example:
            After ``database = new_control_database(Path("tests/tmp/novel7"), session_ids=("session-novel7",))``, ``Scenario(database, FixedClock(now=1_000_000))`` binds the seeded session database; creating the chapter Run then returns an applied receipt.
        """
        self.database = database
        self.clock = clock

    # -- reads ------------------------------------------------------------- #

    def connect(self) -> sqlite3.Connection:
        """Open a second connection, for concurrency and snapshot assertions.

        Returns:
            Shape: open ``sqlite3.Connection`` to the scenario database; the
            caller must close it.

        Example:
            ``connection = scenario.connect()`` opens an independent connection for checking persisted state while a command uses the primary database handle.
"""
        return self.database.connect()

    def snapshot(self) -> Mapping[str, tuple[Mapping[str, Any], ...]]:
        """Return every row of every authoritative table.

        Returns:
            Mapping from authoritative table names to tuples of ordinary row
            dictionaries, including empty tuples. The dictionaries are snapshots
            detached from SQLite, but they are mutable Python values.

            The complete state, for all-or-nothing comparisons.

        Example:
            After creating ``run-novel7-ch12-export``, the snapshot contains its
            row and ``snapshot["durable_runs"][0]["run_id"]`` is
            ``"run-novel7-ch12-export"``; the temporary connection is closed
            before return.
        """
        connection = self.connect()
        try:
            return snapshots.full_snapshot(connection)
        finally:
            connection.close()

    def run(self, run_id: str) -> Run:
        """Return one Run, revalidated through its row-local invariants.

        Args:
            run_id: Durable run identity to load. Shape: ``str``; e.g.
                ``"run-novel7-ch12"``.

        Returns:
            Shape: validated ``Run`` value with policy, retry, wait, and verdict
            fields reconstructed from its row.

            The persisted logical task for ``run-novel7-ch12``, including its
            current stage and version.

        Example:
            ``scenario.run("run-novel7-ch12")`` reloads the run created for that chapter task and revalidates its row-local invariants.
        """
        connection = self.connect()
        try:
            return internals.snapshot_run(connection, run_id)
        finally:
            connection.close()

    def attempt(self, attempt_id: str) -> Attempt:
        """Return one Attempt.

        Args:
            attempt_id: Durable execution-attempt identity. Shape: ``str``;
                e.g. ``"attempt-run-novel7-ch12-1"``.

        Returns:
            Shape: ``Attempt`` reconstructed from the persisted attempt row.

            The first execution attempt for ``run-novel7-ch12``, including its
            lease/state fields.

        Example:
            ``scenario.attempt("attempt-run-novel7-ch12-1")`` returns the stored attempt without leaving its read connection open.
        """
        connection = self.connect()
        try:
            return rows.to_attempt(internals.load_attempt_row(connection, attempt_id))
        finally:
            connection.close()

    def group(self, group_id: str) -> ExecutionGroup:
        """Return one Execution Group.

        Args:
            group_id: Execution-group identity to read. Shape: ``str``; e.g.
                ``"group-run-novel7-ch12-1"``.

        Returns:
            Shape: validated ``ExecutionGroup`` reconstructed from its row.

        Example:
            ``scenario.group("group-run-novel7-ch12-1")`` returns the persisted group whose members are drained before the Run becomes terminal.
"""
        connection = self.connect()
        try:
            return rows.to_execution_group(internals.load_group_row(connection, group_id))
        finally:
            connection.close()

    def group_of(self, attempt_id: str) -> ExecutionGroup:
        """Return the Execution Group bound to an Attempt.

        Args:
            attempt_id: Attempt identity whose owning group is requested. Shape:
                ``str``; e.g. ``"attempt-run-novel7-ch12-1"``.

        Returns:
            Shape: the attempt's persisted ``ExecutionGroup``.

        Example:
            ``scenario.group_of("attempt-run-novel7-ch12-1")`` resolves the group bound to that attempt.
"""
        connection = self.connect()
        try:
            return rows.to_execution_group(
                internals.load_group_row_for_attempt(connection, attempt_id)
            )
        finally:
            connection.close()

    def waits_of(self, run_id: str, generation: int) -> tuple[Wait, ...]:
        """Return every member of one Wait round.

        Args:
            run_id: Run that owns the wait round. Shape: ``str``; e.g.
                ``"run-novel7-ch12"``.
            generation: One-based round number for that Run. Shape: ``int``;
                e.g. ``1`` for its first Wait round.

        Returns:
            Shape: tuple of ``Wait`` members ordered by wait ID; empty when that
            generation has no members.

            The first round's Wait records for the child tasks spawned by the
            chapter workflow.

        Example:
            ``scenario.waits_of("run-novel7-ch12", generation=1)`` reads the first published wait round and returns its members in stable wait-ID order.
        """
        connection = self.connect()
        try:
            return tuple(
                rows.to_wait(row)
                for row in internals.load_round_waits(connection, run_id, generation)
            )
        finally:
            connection.close()

    def activity_version(self) -> int:
        """Read the persisted version used by Driver lost-wakeup checks.

        Returns:
            Current activity counter from the durable database. A chapter export
            commit that wakes the host advances this value; a Driver passes the
            observed value to its wake-source double check. Shape: integer; for
            example, ``42`` after prior durable writes.

        Example:
            ``before_wait = scenario.activity_version()`` captures the value
            that the chapter export test supplies to ``WakeSource.wait`` before
            checking whether a notification was lost.
        """
        connection = self.connect()
        try:
            return internals.read_activity_version(connection)
        finally:
            connection.close()

    # -- writes ------------------------------------------------------------ #

    def create_request(self, plan: RunPlan) -> commands.CreateRunRequest:
        """Add this Scenario's trusted binding and recovery policy to a Run plan.

        Args:
            plan: Logical task inputs to vary; for example, a Tool Run named
                ``run-novel7-ch12-export`` with input JSON naming novel 7 and
                chapter 12. Shape: ``RunPlan``.

        Returns:
            Complete ``CreateRunRequest`` with the selected kind/input and the
            Scenario's test adapter binding, authorization reference, idempotency
            scope, and recovery policy. For the chapter export Run, the request's
            identity remains ``run-novel7-ch12-export`` and its binding is the
            registered Tool binding. Shape: ``commands.CreateRunRequest``.

        Example:
            ``request = scenario.create_request(RunPlan(run_id="run-novel7-ch12-export", session_id="session-novel7", input_json='{"novel_id":"novel-7","chapter_id":"ch.00012"}'))``
        """
        return commands.CreateRunRequest(
            run_id=plan.run_id,
            session_id=plan.session_id,
            kind=plan.kind,
            input_json=plan.input_json,
            idempotency_scope="scenario",
            binding=test_binding(plan.kind, plan.contract),
            authorization_ref="authorization-1",
            policy=RecoveryPolicy(
                version=1,
                failure_action=plan.failure_action,
                orphan_action=plan.orphan_action,
                max_retries=plan.max_retries,
                backoff_kind=plan.backoff_kind,
                backoff_base_us=plan.backoff_base_us,
                backoff_max_us=plan.backoff_max_us,
                recovery_deadline_at_us=plan.recovery_deadline_at_us,
                remote_stop_window_us=remote_stop_window_for(
                    plan.contract, plan.remote_stop_window_us
                ),
            ),
            priority=plan.priority,
            idempotency_key=plan.idempotency_key,
            owner_run_id=plan.owner_run_id,
            completion_delivery=plan.completion_delivery,
            completion_recipient_run_id=plan.completion_recipient_run_id,
        )

    def create_run(
        self, plan: RunPlan, *, faults: FaultPoints = internals.NO_FAULTS
    ) -> commands.CreateRunResult:
        """Persist a Run from its plan through the create-run command.

        Args:
            plan: Logical task definition to admit; for example, the chapter
                export Tool Run in ``session-novel7``. Shape: ``RunPlan``.
            faults: Optional named fault injector for the create-run transaction;
                arm ``create_run.insert_run`` to exercise rollback. Shape:
                ``FaultPoints``.

        Returns:
            Creation receipt identifying the admitted Run and whether this call
            applied or replayed its idempotent submission. For the example, its
            ``run_id`` is ``"run-novel7-ch12-export"``. Shape:
            ``commands.CreateRunResult``.

        Example:
            ``created = scenario.create_run(RunPlan(run_id="run-novel7-ch12-export", session_id="session-novel7", idempotency_key="export:ch.00012:v1"))``
        """
        return commands.open_create_run(
            self.database,
            self.create_request(plan),
            now_us=self.clock.now_us(),
            faults=faults,
        )

    def claim_request(
        self,
        run_id: str,
        *,
        attempt_id: str,
        group_id: str,
        reason: ExecutionReason = ExecutionReason.INITIAL,
        lease_for_us: int = 10_000_000,
        startup_within_us: int = 5_000_000,
        host_instance_id: str = "host-1",
    ) -> commands.ClaimRunRequest:
        """Build a claim request against this scenario's clock.

        Args:
            run_id: Admitted Run to claim, such as
                ``"run-novel7-ch12-export"``. Shape: string.
            attempt_id: Identity assigned to this execution, such as
                ``"run-novel7-ch12-export-attempt-1"``. Shape: string.
            group_id: Containment Group identity assigned to the Attempt, such as
                ``"run-novel7-ch12-export-group-1"``. Shape: string.
            reason: Why this execution is being created; the first claim uses
                ``ExecutionReason.INITIAL``. Shape: ``ExecutionReason``.
            lease_for_us: Worker lease duration from the current test instant;
                for example, ``10_000_000`` for a ten-second lease. Shape:
                integer microseconds.
            startup_within_us: T2 handshake budget from the current instant;
                for example, ``5_000_000`` for five seconds. Shape: integer
                microseconds.
            host_instance_id: Host that owns/reconciles the Group, such as
                ``"host-novel7-test"``. Shape: string.

        Returns:
            Fully fenced claim request, including the incremented lease and
            startup deadlines and a containment reference derived from the Group
            ID. For the chapter export example, its Run/Attempt/Group IDs are the
            supplied IDs. Shape: ``commands.ClaimRunRequest``.

        Example:
            ``request = scenario.claim_request("run-novel7-ch12-export", attempt_id="run-novel7-ch12-export-attempt-1", group_id="run-novel7-ch12-export-group-1", lease_for_us=10_000_000, startup_within_us=5_000_000, host_instance_id="host-novel7-test")``
        """
        now = self.clock.now_us()
        return commands.ClaimRunRequest(
            run_id=run_id,
            attempt_id=attempt_id,
            execution_group_id=group_id,
            execution_reason=reason,
            execution_basis_json='{"basis": "' + attempt_id + '"}',
            worker_id="worker-" + attempt_id,
            lease_expires_at_us=now + lease_for_us,
            startup_deadline_at_us=now + startup_within_us,
            host_instance_id=host_instance_id,
            backend_kind=BackendKind.IN_PROCESS,
            containment_ref="containment-" + group_id,
        )

    def claim(
        self,
        run_id: str,
        *,
        attempt_id: str = "attempt-1",
        group_id: str = "group-1",
        reason: ExecutionReason = ExecutionReason.INITIAL,
        faults: FaultPoints = internals.NO_FAULTS,
        **kwargs: Any,
    ) -> commands.ClaimRunResult:
        """Claim one execution for a Run.

        Args:
            run_id: Admitted Run to claim, such as
                ``"run-novel7-ch12-export"``. Shape: string.
            attempt_id: Identity for the new chapter export Attempt; for example,
                ``"run-novel7-ch12-export-attempt-1"``. Shape: string.
            group_id: Identity for its execution Group; for example,
                ``"run-novel7-ch12-export-group-1"``. Shape: string.
            reason: Initial admission or recovery/retry reason; the first launch
                uses ``ExecutionReason.INITIAL``. Shape: ``ExecutionReason``.
            faults: Optional fault injector for atomic claim writes; for example,
                arm ``claim_run.insert_group`` to assert that no partial Attempt
                or Group survives. Shape: ``FaultPoints``.
            **kwargs: Additional keyword options forwarded to
                :meth:`claim_request`, such as the chapter host and startup
                timeout. Shape: keyword mapping accepted by ``claim_request``.

        Returns:
            Claim receipt with the allocated Attempt and Group IDs, execution
            epoch, attempt number, retry ordinal, and command outcome. In the
            example, the receipt identifies the chapter export Attempt and its
            first execution epoch. Shape: ``commands.ClaimRunResult``.

        Example:
            ``claim = scenario.claim("run-novel7-ch12-export", attempt_id="run-novel7-ch12-export-attempt-1", group_id="run-novel7-ch12-export-group-1", host_instance_id="host-novel7-test")``

            This writes the Attempt and Group atomically; the Worker must still
            complete its handshake before it can report an outcome.
        """
        request = self.claim_request(
            run_id, attempt_id=attempt_id, group_id=group_id, reason=reason, **kwargs
        )
        return commands.open_claim_run(
            self.database, request, now_us=self.clock.now_us(), faults=faults
        )

    def later_turn_agent(
        self, run_id: str, turn_id: str, *, session_id: str = DEFAULT_SESSION_ID
    ) -> WorkerFence:
        """Start a user turn now and give its Agent Run a live execution.

            The session's principal is recorded first if it is not yet, then a user
            message and ``TurnStarted`` are appended (so the turn is later than any
            obligation already open), a root MAIN_AGENT Run is created for the turn
            — ``create_run`` verifies the origin — and it is claimed and made ready.

        Args:
            run_id: New root conversational Agent Run, such as
                ``"run-novel7-turn-18"``. Shape: string.
            turn_id: User turn whose origin is appended before Run creation, such
                as ``"turn-novel7-18"``. Shape: string.
            session_id: Session receiving the user message and owning the Agent
                Run, such as ``"session-novel7"``. Shape: string.

        Returns:
            The live Agent Worker fence: Run ID, Attempt ID, execution epoch,
            Worker ID, and lease epoch. This exact tuple is required on later
            Worker submissions. Shape: ``WorkerFence``.

        Example:
            ``worker_fence = scenario.later_turn_agent("run-novel7-turn-18", "turn-novel7-18", session_id="session-novel7")``

            The helper records the turn's origin, creates and claims the MAIN_AGENT
            Run, marks it ready, then returns the fence its Worker must present.
        """
        with self.database.transaction() as connection:
            has_principal = connection.execute(
                "SELECT 1 FROM session_events WHERE session_id = ? AND revision = 1",
                (session_id,),
            ).fetchone() is not None
        if not has_principal:
            seed_session_principal(self.database, session_id)
        seed_user_turn(self.database, session_id, turn_id)
        seed_agent_run_started(self.database, session_id, turn_id, run_id)
        request = self.create_request(
            RunPlan(run_id=run_id, kind=RunKind.MAIN_AGENT, session_id=session_id)
        )
        commands.open_create_run(
            self.database,
            dataclasses.replace(request, turn_id=turn_id),
            now_us=self.clock.now_us(),
        )
        self.claim(run_id, attempt_id=f"{run_id}-attempt", group_id=f"{run_id}-group")
        self.ready(run_id)
        return self.fence(run_id)

    def fence(self, run_id: str) -> WorkerFence:
        """Return the fence the Run's current Worker would present.

        Args:
            run_id: Run whose current Worker identity is needed, such as
                ``"run-novel7-ch12-export"``. Shape: string.

        Returns:
            Fence containing the current Attempt ID, Run execution epoch, Worker
            ID and lease epoch. For the first chapter export execution, it names
            ``run-novel7-ch12-export-attempt-1`` and epoch 1. Shape:
            ``WorkerFence``.

        Example:
            ``worker_fence = scenario.fence("run-novel7-ch12-export")``

            Pass this value to Worker commands such as heartbeat and seal so a
            stale Attempt cannot submit on behalf of the current execution.
        """
        run = self.run(run_id)
        assert run.current_attempt_id is not None
        attempt = self.attempt(run.current_attempt_id)
        return WorkerFence(
            run_id=run_id,
            attempt_id=attempt.attempt_id,
            run_execution_epoch=run.execution_epoch,
            worker_id=attempt.worker_id,
            lease_epoch=attempt.lease_epoch,
        )

    def ready(
        self, run_id: str, *, faults: FaultPoints = internals.NO_FAULTS
    ) -> commands.WorkerReadyResult:
        """Complete the startup handshake for a Run's current execution.

        Args:
            run_id: Run whose current Worker completed T2, such as
                ``"run-novel7-ch12-export"``. Shape: string.
            faults: Optional named fault injector for the atomic Worker-ready
                transaction that follows the helper's separate heartbeat
                command; for example, arm ``worker_ready.update_attempt`` to
                verify the T2 receipt and Attempt transition roll back together.
                The heartbeat remains committed if this later transaction fails.
                Shape:
                ``FaultPoints``.

        Returns:
            T2 receipt identifying the Attempt and Group and recording its
            ``started_at_us`` instant. For the chapter export fixture, the Group
            is the one allocated by the preceding claim. Shape:
            ``commands.WorkerReadyResult``.

        Example:
            ``ready = scenario.ready("run-novel7-ch12-export")``

            This records the Worker's readiness with LIVE containment evidence;
            it first persists a Worker heartbeat, then records readiness in a
            separate command transaction. It does not seal the chapter export
            outcome.
        """
        fence = self.fence(run_id)
        group = self.group_of(fence.attempt_id)
        commands.open_heartbeat_attempt(
            self.database,
            fence,
            now_us=self.clock.now_us(),
            lease_expires_at_us=self.clock.now_us() + 10_000_000,
        )
        return commands.open_worker_ready(
            self.database,
            fence,
            live_evidence(group.containment_ref),
            now_us=self.clock.now_us(),
            lease_expires_at_us=self.clock.now_us() + 10_000_000,
            faults=faults,
        )

    def seal(
        self,
        run_id: str,
        *,
        outcome_kind: OutcomeKind,
        seal_reason: SealReason,
        follow_up: commands.AcceptVerdict
        | commands.ArrangeRetry
        | commands.EnterCancelling
        | commands.ReturnToAdmission,
        result_body: ResultBody | None = None,
        reconciliation: commands.ReconciliationSpec | None = None,
        faults: FaultPoints = internals.NO_FAULTS,
    ) -> commands.SealAttemptResult:
        """Seal a Run's current execution with a stated outcome and follow-up.

        Args:
            run_id: Run whose current execution is stopping, such as
                ``"run-novel7-ch12-export"``. Shape: string.
            outcome_kind: Reported execution result; successful export uses
                ``OutcomeKind.SUCCESS``. Shape: ``OutcomeKind``.
            seal_reason: Why Worker submissions close; a normal export return
                uses ``SealReason.HANDLER_RETURNED``. Shape: ``SealReason``.
            follow_up: Durable transition after the report; a successful export
                uses ``AcceptVerdict(Verdict.SUCCESS, HANDLER_SUCCESS)``. Shape:
                one of ``AcceptVerdict | ArrangeRetry | EnterCancelling | ReturnToAdmission``.
            result_body: Optional immutable output. For an inline export receipt,
                use ``inline_body("result:run-novel7-ch12-export", '{"chapter_id":"ch.00012"}')``.
                Shape: ``ResultBody | None``.
            reconciliation: Optional uncertain external-effect obligation; use a
                ``ReconciliationSpec`` only if export completion is uncertain.
                Shape: ``ReconciliationSpec | None``.
            faults: Optional fault injector for atomic seal writes; for example,
                arm ``seal_attempt.publish_result`` to verify the receipt and
                verdict do not partially commit. Shape: ``FaultPoints``.

        Returns:
            Accepted seal receipt with Attempt ID, reported outcome/reason,
            bound result reference, resulting Run stage, and command outcome.
            For the successful export, ``result_ref`` is
            ``"result:run-novel7-ch12-export"`` and its inline payload is
            ``{"run": "run-novel7-ch12-export"}``. Shape:
            ``commands.SealAttemptResult``.

        Example:
            ``sealed = scenario.seal("run-novel7-ch12-export", outcome_kind=OutcomeKind.SUCCESS, seal_reason=SealReason.HANDLER_RETURNED, follow_up=commands.AcceptVerdict(Verdict.SUCCESS, TerminalReason.HANDLER_SUCCESS), result_body=inline_body("result:run-novel7-ch12-export", '{"chapter_id":"ch.00012","uri":"exports/ch.00012.md"}'))``
        """
        return commands.open_seal_attempt(
            self.database,
            commands.SealAttemptRequest(
                authority=commands.WorkerAuthority(self.fence(run_id)),
                outcome_kind=outcome_kind,
                seal_reason=seal_reason,
                follow_up=follow_up,
                result_body=result_body,
                reconciliation=reconciliation,
            ),
            now_us=self.clock.now_us(),
            faults=faults,
        )

    def seal_success(
        self, run_id: str, *, faults: FaultPoints = internals.NO_FAULTS
    ) -> commands.SealAttemptResult:
        """Seal the current execution as a handler success.

        Args:
            run_id: Run whose handler returned successfully, such as
                ``"run-novel7-ch12-export"``. Shape: string.
            faults: Optional named fault injector for the seal transaction; for
                example, arm ``seal_attempt.publish_result`` to verify the result
                body and verdict commit atomically. Shape: ``FaultPoints``.

        Returns:
            Accepted SUCCESS seal receipt. For the example, its ``attempt_id``
            identifies the current chapter export execution and ``result_ref`` is
            ``"result:run-novel7-ch12-export"`` and its inline payload is
            ``{"run": "run-novel7-ch12-export"}``. Shape:
            ``commands.SealAttemptResult``.

        Example:
            ``sealed = scenario.seal_success("run-novel7-ch12-export")``

            The helper records the successful Worker report and an inline result;
            it does not claim the containment has become empty.
        """
        return self.seal(
            run_id,
            outcome_kind=OutcomeKind.SUCCESS,
            seal_reason=SealReason.HANDLER_RETURNED,
            follow_up=commands.AcceptVerdict(
                Verdict.SUCCESS, TerminalReason.HANDLER_SUCCESS
            ),
            result_body=inline_body(
                "result:" + run_id, payload_json='{"run": "' + run_id + '"}'
            ),
            faults=faults,
        )

    def take_reaper(self, group_id: str, owner: str = "reaper-1") -> commands.ReaperLease:
        """Acquire the Reaper fence for a Group.

        Args:
            group_id: Execution Group whose containment must be proven empty,
                such as ``"run-novel7-ch12-export-group-1"``. Shape: string.
            owner: Stable Reaper identity for this cleanup attempt, such as
                ``"reaper-novel7-test"``. Shape: string.

        Returns:
            Reaper lease fence carrying the Group ID, owner, monotonically
            increasing reaper epoch, lease expiry, and command outcome. The
            returned epoch must accompany the subsequent reap. Shape:
            ``commands.ReaperLease``.

        Example:
            ``lease = scenario.take_reaper("run-novel7-ch12-export-group-1", owner="reaper-novel7-test")``
        """
        return commands.open_claim_reaper(
            self.database,
            execution_group_id=group_id,
            reaper_owner=owner,
            now_us=self.clock.now_us(),
            lease_expires_at_us=self.clock.now_us() + 10_000_000,
        )

    def reap(
        self,
        group_id: str,
        *,
        owner: str = "reaper-1",
        reaper_epoch: int | None = None,
        system_seal: commands.SystemSeal | None = None,
        publish_terminal: bool = True,
        faults: FaultPoints = internals.NO_FAULTS,
    ) -> commands.ReapResult:
        """Prove a containment empty and close its execution.

        Args:
            group_id: Execution Group whose full containment was observed empty,
                such as ``"run-novel7-ch12-export-group-1"``. Shape: string.
            owner: Reaper identity that owns the fence; if no epoch is supplied,
                this owner first acquires a fresh fence. Shape: string.
            reaper_epoch: Existing lease epoch to present, or ``None`` to acquire
                one now. For a newly acquired lease, pass its ``reaper_epoch``.
                Shape: integer or ``None``.
            system_seal: Optional system-generated seal for an Attempt that never
                submitted its own outcome; normal successful export cleanup uses
                ``None``. Shape: ``SystemSeal | None``.
            publish_terminal: Whether to include terminal publication when the
                Run is ready to close; use ``True`` for the completed export.
                Shape: bool.
            faults: Optional fault injector for reap/finalize write points; for
                example, arm the relevant ``reap_and_finalize`` write point to
                verify the write set rolls back. Shape: ``FaultPoints``.

        Returns:
            Reap receipt with Group, Attempt and Run identities, whether the
            execution position was released, the resulting Run stage, optional
            terminalization result, and command outcome. After a successful
            chapter export has a SUCCESS seal and empty evidence, this records
            cleanup; it does not manufacture the Worker report. Shape:
            ``commands.ReapResult``.

        Example:
            ``lease = scenario.take_reaper("run-novel7-ch12-export-group-1", owner="reaper-novel7-test")``
            ``reaped = scenario.reap("run-novel7-ch12-export-group-1", owner="reaper-novel7-test", reaper_epoch=lease.reaper_epoch)``

            Call only after the backend has been observed empty; this helper
            constructs ``empty_evidence`` for the Group's exact containment.
        """
        epoch = reaper_epoch
        if epoch is None:
            epoch = self.take_reaper(group_id, owner).reaper_epoch
        group = self.group(group_id)
        return commands.open_reap_and_finalize(
            self.database,
            commands.ReapRequest(
                execution_group_id=group_id,
                reaper_owner=owner,
                reaper_epoch=epoch,
                empty_evidence=empty_evidence(group.containment_ref),
                system_seal=system_seal,
                publish_terminal=publish_terminal,
            ),
            now_us=self.clock.now_us(),
            faults=faults,
        )

    def run_to_success(self, run_id: str, *, attempt_id: str, group_id: str) -> None:
        """Take a READY Run all the way to TERMINAL with a SUCCESS verdict.

        Args:
            run_id: Admitted Run to drive, such as
                ``"run-novel7-ch12-export"``. Shape: string.
            attempt_id: Attempt identity for its initial execution, such as
                ``"run-novel7-ch12-export-attempt-1"``. Shape: string.
            group_id: Execution Group identity for that Attempt, such as
                ``"run-novel7-ch12-export-group-1"``. Shape: string.

        Returns:
            ``None`` after the Scenario submits READY, SUCCESS, and empty
            containment evidence through the normal command path. Shape: ``None``.

        Example:
            ``scenario.run_to_success("run-novel7-ch12-export", attempt_id="run-novel7-ch12-export-attempt-1", group_id="run-novel7-ch12-export-group-1")``

            This is a compact command-fixture helper; Engine-level tests should
            use ``EngineHarness.finish_worker`` when physical containment state
            also needs to be controlled.
        """
        self.claim(run_id, attempt_id=attempt_id, group_id=group_id)
        self.ready(run_id)
        self.seal_success(run_id)
        self.reap(group_id)


def inline_body(result_ref: str, payload_json: str = '{"ok": true}') -> ResultBody:
    """Build the inline result body used when a Worker seals a Run.

    Args:
        result_ref: Stable result ID published by the chapter Run, such as ``"result:run-novel7-ch12-export"``.
        payload_json: Canonical JSON text describing the exported chapter, for example ``'{"chapter_id":"ch.00012","uri":"exports/ch.00012.md"}'``.

    Returns:
        ``ResultBody`` with ``result_kind=RUN_OUTPUT``, ``storage_kind=INLINE``, and the supplied reference and JSON text.

    Example:
        Calling ``inline_body("result:run-novel7-ch12-export", '{"chapter_id":"ch.00012","uri":"exports/ch.00012.md"}')`` returns an inline body the terminal record can use to publish the chapter ID and workspace URI; the Markdown bytes stay outside the control database.
    """
    return ResultBody(
        result_ref=result_ref,
        result_kind=ResultKind.RUN_OUTPUT,
        storage_kind=StorageKind.INLINE,
        payload_json=payload_json,
    )


def external_body(result_ref: str, external_ref: str = "s3://bucket/key") -> ResultBody:
    """Build a result body whose chapter bytes are stored outside the control database.

    Args:
        result_ref: Stable result ID published by the chapter Run, such as ``"result:run-novel7-ch12-export"``.
        external_ref: URI where the exported chapter is stored, for example ``"s3://novel-exports/novel7/ch.00012.md"``.

    Returns:
        ``ResultBody`` with ``result_kind=RUN_OUTPUT``, ``storage_kind=EXTERNAL``, and ``external_ref`` set to the supplied URI.

    Example:
        Calling ``external_body("result:run-novel7-ch12-export", "s3://novel-exports/novel7/ch.00012.md")`` returns a result that stores the URI in the terminal record without copying chapter bytes into SQLite.
    """
    return ResultBody(
        result_ref=result_ref,
        result_kind=ResultKind.RUN_OUTPUT,
        storage_kind=StorageKind.EXTERNAL,
        external_ref=external_ref,
    )


def live_evidence(containment_ref: str) -> ObservationEvidence:
    """Build evidence that a launched Worker is still present in its containment.

    Args:
        containment_ref: Stable containment handle assigned to the chapter export Attempt, such as ``"containment-run-novel7-ch12-export-group-1"``.

    Returns:
        ``ObservationEvidence`` with ``kind=CONTAINMENT_ENUMERATED``, whole-containment scope, and detail ``"worker present"``. It supports LIVE but does not prove the Run outcome.

    Example:
        ``live_evidence("containment-run-novel7-ch12-export-group-1")`` supplies the Engine's LIVE observation while that chapter export Worker is still present.
    """
    return ObservationEvidence(
        kind=ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
        containment_ref=containment_ref,
        scope="whole containment",
        detail="worker present",
    )


def empty_evidence(containment_ref: str) -> ObservationEvidence:
    """Build evidence that the entire Worker containment is empty.

    Args:
        containment_ref: Stable containment handle for the chapter export Attempt, such as ``"containment-run-novel7-ch12-export-group-1"``.

    Returns:
        ``ObservationEvidence`` with ``kind=CONTAINMENT_ENUMERATED``, scope excluding late joins, and detail ``"no members"``. It can support reaping but does not establish Worker success.

    Example:
        After the chapter export process group is empty, ``empty_evidence("containment-run-novel7-ch12-export-group-1")`` provides the whole-containment evidence required before the Engine reaps that Group.
    """
    return ObservationEvidence(
        kind=ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
        containment_ref=containment_ref,
        scope="whole containment, late joins excluded",
        detail="no members",
    )


def unreachable_evidence(containment_ref: str) -> ObservationEvidence:
    """Build UNKNOWN evidence when the Worker host cannot be contacted.

    Args:
        containment_ref: Stable identity of the chapter export containment whose
            host could not be reached, e.g.
            ``"containment-run-novel7-ch12-export-group-1"``.

    Returns:
        UNKNOWN evidence, concretely
        ``ObservationEvidence(kind=ObservationEvidenceKind.HOST_UNREACHABLE, containment_ref="containment-run-novel7-ch12-export-group-1", scope="host", detail="no response")``.
        This does not prove the containment is empty and cannot authorize reaping.

    Example:
        ``evidence = unreachable_evidence("containment-run-novel7-ch12-export-group-1")``
        gives the Engine an UNKNOWN sighting for the chapter export Group, so P3
        must retain its execution position until a whole-containment proof arrives.
    """
    return ObservationEvidence(
        kind=ObservationEvidenceKind.HOST_UNREACHABLE,
        containment_ref=containment_ref,
        scope="host",
        detail="no response",
    )


def diagnostic_evidence(containment_ref: str) -> ObservationEvidence:
    """Build root-process exit evidence that cannot prove the full containment is empty.

    Args:
        containment_ref: Stable containment handle for the chapter export Attempt, such as ``"containment-run-novel7-ch12-export-group-1"``.

    Returns:
        ``ObservationEvidence`` with ``kind=ROOT_PROCESS_EXITED`` and root-process-only scope. Even detail ``"exit code 0"`` cannot authorize reaping because descendants may remain.

    Example:
        ``diagnostic_evidence("containment-run-novel7-ch12-export-group-1")`` records the root's exit while leaving the Engine unable to conclude that the chapter export's child processes have stopped.
    """
    return ObservationEvidence(
        kind=ObservationEvidenceKind.ROOT_PROCESS_EXITED,
        containment_ref=containment_ref,
        scope="root process only",
        detail="exit code 0",
    )


# --------------------------------------------------------------------------- #
# Engine harness
# --------------------------------------------------------------------------- #


@dataclass
class EngineHarness:
    """One Engine wired to deterministic fakes, plus the Scenario beside it.

        The CY acceptance cases need two things at once: an Engine that orchestrates
        exactly as production does, and a way to play the parts production does not
        contain yet — the Worker that submits its own READY, heartbeats and outcome,
        and the containment that either holds a process or does not.

        The Worker's part is played through the *same eighteen commands*, via
        :attr:`scenario`. That is not a convenience: core model section 16.4 states
        that those submissions are persisted by their own source's narrow
        transaction and are not forwarded through the tick, so a harness that
        delivered them to the Engine in memory would be testing a system that does
        not exist.

    Attributes:
        database: Notifying control database shared by the Engine and Scenario;
            for the chapter export fixture it contains the seeded
            ``session-novel7`` session. Shape: ``NotifyingDatabase``.
        clock: Single deterministic clock used by commands and Engine phases;
            the example starts at ``1_000_000`` microseconds. Shape: ``FixedClock``.
        scenario: Executes persisted Worker-side commands for
            ``run-novel7-ch12-export``. Shape: ``Scenario``.
        backend: In-memory physical containment state; the test can mark the
            chapter export process live or vacate its containment. Shape:
            ``InMemoryContainment``.
        handshake: Scripted T2 handshake over the same database; withholding its
            response lets the startup deadline path run. Shape:
            ``ScriptedWorkerHandshake``.
        signals: Host-local signal source used to model loss or delivery of
            volatile signals. Shape: ``ScriptedSignalSource``.
        wake: Driver wait source used to model notifications and lost-wakeup
            rechecks. Shape: ``ScriptedWakeSource``.
        faults: Named persistence write points that can fail once, for example
            ``claim_run.insert_group``. Shape: ``ScriptedFaultPoints``.
        ids: Predictable ID source for Attempt, Group, Worker, and containment
            records. Shape: ``SequentialIdFactory``.
        engine: Durable control-plane state machine under test. Shape:
            ``DurableEngine``.
        driver: Driver that combines Engine cycles with the harness wake source.
            Shape: ``Driver``.
        host_instance_id: Host identity used when reconciling execution Groups;
            is set to ``"host-novel7-test"`` in the example. Shape: string.

    Example:
        Build the complete harness through its factory, then create a chapter
        export Run through the Scenario's command path before ticking the Engine:

            harness = new_engine_harness(
                Path(".tmp/novel7"),
                host_instance_id="host-novel7-test",
                session_ids=("session-novel7",),
            )
            harness.scenario.create_run(
                RunPlan(run_id="run-novel7-ch12-export", session_id="session-novel7")
            )
            report = harness.tick()

        The returned report is the Engine's persisted-cycle projection; the
        Worker's later READY and outcome submissions still go through
        ``harness.scenario``.

    Args:
        database: Shared notifying control database, seeded for the session;
            shape: ``NotifyingDatabase``.
        clock: Shared deterministic microsecond clock; shape: ``FixedClock``.
        scenario: Worker-side persisted command facade; shape: ``Scenario``.
        backend: Scriptable containment implementation; shape:
            ``InMemoryContainment``.
        handshake: Scripted Worker handshake; shape: ``ScriptedWorkerHandshake``.
        signals: Host signal fake; shape: ``ScriptedSignalSource``.
        wake: Driver wake fake; shape: ``ScriptedWakeSource``.
        faults: Named persistence fault injector; shape: ``ScriptedFaultPoints``.
        ids: Deterministic identity factory; shape: ``SequentialIdFactory``.
        engine: Durable control Engine wired to the preceding ports; shape:
            ``DurableEngine``.
        driver: Driver wired to this Engine and wake port; shape: ``Driver``.
        host_instance_id: Host identity used by Group reconciliation; shape:
            string.
    """

    database: NotifyingDatabase
    clock: FixedClock
    scenario: Scenario
    backend: engine_backends.InMemoryContainment
    handshake: engine_handshake.ScriptedWorkerHandshake
    signals: engine_signals.ScriptedSignalSource
    wake: engine_wake.ScriptedWakeSource
    faults: ScriptedFaultPoints
    ids: SequentialIdFactory
    engine: engine_engine.DurableEngine
    driver: engine_driver.Driver
    host_instance_id: str = "host-1"

    def tick(self) -> engine_report.CycleReport:
        """Run one bounded Engine cycle against the current persisted state.

        Returns:
            Cycle projection containing the cycle instant, trust/disposition,
            phase outcomes, and persisted progress snapshot. For example, after
            admitting the chapter export Run, a report may have
            ``cycle_now_us=1_000_000`` and disposition ``NOW`` while its claim is
            still eligible. Shape: ``CycleReport``.

        Example:
            With ``harness`` built for ``session-novel7`` and the chapter export
            Run admitted, ``report = harness.tick()`` advances its control-plane
            phases once; ``report.cycle_now_us`` is the single instant used by
            those phases.
        """
        return self.engine.tick()

    def tick_until(
        self,
        predicate,
        *,
        limit: int = 12,
    ) -> tuple[engine_report.CycleReport, ...]:
        """Run cycles until a condition holds, or fail loudly.

            The bound is deliberate and small. A test that needs many cycles to reach
            its state is usually asserting on something other than what it names, and
            an unbounded loop would turn a regression into a hang.

        Args:
            predicate: Function that inspects each cycle report and returns
                ``True`` once the chapter export test observes its desired cycle
                disposition; for example,
                ``lambda report: report.disposition is Disposition.BLOCKED``
                while waiting for an external approval. Shape:
                ``Callable[[CycleReport], bool]``.
            limit: Maximum number of cycles before failing; use ``6`` when
                waiting for the fixture's bounded claim/startup progression.
                Shape: integer.

        Returns:
            Tuple of every report produced, including the one that satisfies the
            predicate. For example, a two-cycle wait returns the P0/P6 projections
            from both attempts in order. Shape: ``tuple[CycleReport, ...]``; for
            that case: ``(first_report, second_report)``.

        Raises:
            AssertionError: If the condition did not hold within the limit.

        Example:
            ``reports = harness.tick_until(lambda report: report.disposition is Disposition.BLOCKED, limit=6)``

            In a chapter export test this stops when an external approval or
            other blocker prevents immediate progress, and ``reports[-1]`` is
            the cycle that exposed the blocker.
        """
        reports: list[engine_report.CycleReport] = []
        for _ in range(limit):
            report = self.tick()
            reports.append(report)
            if predicate(report):
                return tuple(reports)
        raise AssertionError(
            f"condition did not hold within {limit} cycles; "
            f"dispositions were {[str(r.disposition) for r in reports]}"
        )

    def containment_of(self, run_id: str) -> str:
        """Return the containment reference of a Run's current execution.

        Args:
            run_id: Admitted Run whose launched execution is being inspected;
                for example, ``"run-novel7-ch12-export"``. Shape: string.

        Returns:
            Stable containment identity allocated for the Run's current Attempt,
            such as ``"containment-1"`` from the default sequential ID factory.
            Shape: string.

        Example:
            After ``harness.tick()`` claims and launches
            ``run-novel7-ch12-export``, ``ref = harness.containment_of("run-novel7-ch12-export")``
            returns the containment that ``harness.backend`` tracks for that
            Attempt.
        """
        run = self.scenario.run(run_id)
        assert run.current_attempt_id is not None, f"run {run_id!r} holds no execution"
        return self.scenario.group_of(run.current_attempt_id).containment_ref

    def group_id_of(self, run_id: str) -> str:
        """Return the Execution Group id of a Run's current execution.

        Args:
            run_id: Admitted Run with a current execution; for example,
                ``"run-novel7-ch12-export"``. Shape: string.

        Returns:
            Execution Group identity allocated for that Attempt, such as
            ``"group-1"`` with the default sequential ID factory. Shape: string.

        Example:
            After the Engine claims ``run-novel7-ch12-export``,
            ``group_id = harness.group_id_of("run-novel7-ch12-export")``
            identifies the Group whose containment is reconciled by this host.
        """
        run = self.scenario.run(run_id)
        assert run.current_attempt_id is not None, f"run {run_id!r} holds no execution"
        return self.scenario.group_of(run.current_attempt_id).execution_group_id

    def finish_worker(self, run_id: str) -> None:
        """Play a Worker that succeeded and whose containment then emptied.

            Both halves are needed and they are different facts: the seal is the
            business outcome, submitted by the Worker through its own command, and
            the empty containment is a physical fact the Engine has to observe for
            itself before it may release anything.

        Args:
            run_id: Run whose Worker returned successfully, such as
                ``"run-novel7-ch12-export"``. Shape: string.

        Returns:
            ``None``. The Scenario persists the successful seal, then the fake
            backend records the containment as empty; a later Engine cycle must
            still observe/reconcile that physical fact before releasing the Group.
            Shape: ``None``.

        Example:
            After the fixture has driven the chapter export Run to READY,
            ``harness.finish_worker("run-novel7-ch12-export")`` records the
            Worker's success and vacates its containment. The next ``tick`` can
            then perform physical cleanup.
        """
        containment_ref = self.containment_of(run_id)
        self.scenario.seal_success(run_id)
        self.backend.vacate(containment_ref, at_us=self.clock.now_us())


def new_engine_harness(
    directory: Path,
    *,
    now_us: int = 1_000_000,
    limits: "engine_context.EngineLimits | None" = None,
    host_instance_id: str = "host-1",
    session_ids: Sequence[str] = (DEFAULT_SESSION_ID,),
    backend: "engine_backends.InMemoryContainment | None" = None,
    adapters: Any = None,
    effect_targets: Any = None,
) -> EngineHarness:
    """Build an Engine and its deterministic surroundings on a fresh database.

    Args:
        directory: Test-only directory that will contain ``control.sqlite``;
            for the chapter export scenario, use ``Path("tests/tmp/novel7")``.
            Shape: ``Path``.
        now_us: Initial instant shared by command setup and Engine cycles; use
            ``1_000_000`` microseconds for the chapter export fixture. Shape:
            integer microseconds.
        limits: Optional Engine budgets/timeouts; pass ``None`` to use the
            production defaults when asserting the normal claim/cleanup path.
            Shape: ``EngineLimits | None``.
        host_instance_id: Host identity that owns Group reconciliation; use
            ``"host-novel7-test"`` to make the fixture's ownership explicit.
            Shape: string.
        session_ids: Session IDs inserted into the fresh DB so admitted Runs
            have a persisted owner; for the example use
            ``("session-novel7",)``. Shape: ``Sequence[str]``.
        backend: Optional containment fake; pass ``None`` for a fresh honest
            in-memory backend, or provide one when the test needs to script
            containment observations. Shape: ``InMemoryContainment | None``.
        adapters: Optional exact-binding availability port; pass ``None`` to use
            the Engine's default availability behavior, or inject a test port
            when the chapter export binding must be refused. Shape:
            ``AdapterAvailability | None``.
        effect_targets: Optional mapping from Run identity to business-effect
            targets; pass ``None`` when the Run identity is the intended target,
            or inject a fixture mapping for reconciliation tests. Shape:
            ``EffectTargets | None``.

    Returns:
        Fully wired ``EngineHarness`` containing the fresh notifying database,
        fixed clock, Scenario command facade, Engine, Driver, and deterministic
        backend/handshake/signal/wake/fault/ID fakes. In the chapter export
        fixture, ``harness.scenario`` is seeded with ``session-novel7`` and the
        first cycle time is ``1_000_000``. Shape: ``EngineHarness``.

    Example:
        ``harness = new_engine_harness(Path("tests/tmp/novel7"), now_us=1_000_000, host_instance_id="host-novel7-test", session_ids=("session-novel7",))``

        Then admit ``RunPlan(run_id="run-novel7-ch12-export", session_id="session-novel7")`` through ``harness.scenario.create_run(RunPlan(run_id="run-novel7-ch12-export", session_id="session-novel7", input_json='{"novel_id":"novel-7","chapter_id":"ch.00012"}'))`` and drive the control plane with ``harness.tick()``. The factory creates a separate DB under the supplied test directory for this fixture.
    """
    clock = FixedClock(now_us)
    # The harness always announces commits. Nothing in the Engine depends on it
    # — the persisted double check and the bounded recheck do not — but the
    # wake-up acceptance cases need a database that behaves as production's.
    database = NotifyingDatabase(
        new_control_database(directory, now_us=now_us, session_ids=session_ids).path
    )
    scenario = Scenario(database, clock)
    backend = backend or engine_backends.InMemoryContainment()
    handshake = engine_handshake.ScriptedWorkerHandshake(
        engine_handshake.CommandWorkerHandshake(database)
    )
    signals = engine_signals.ScriptedSignalSource()
    wake = engine_wake.ScriptedWakeSource()
    faults = ScriptedFaultPoints()
    ids = SequentialIdFactory()
    durable_engine = engine_engine.DurableEngine(
        database,
        clock=clock,
        ids=ids,
        backend=backend,
        handshake=handshake,
        signals=signals,
        faults=faults,
        limits=limits,
        host_instance_id=host_instance_id,
        adapters=adapters,
        effect_targets=effect_targets,
    )
    return EngineHarness(
        database=database,
        clock=clock,
        scenario=scenario,
        backend=backend,
        handshake=handshake,
        signals=signals,
        wake=wake,
        faults=faults,
        ids=ids,
        engine=durable_engine,
        driver=engine_driver.Driver(durable_engine, wake),
        host_instance_id=host_instance_id,
    )
