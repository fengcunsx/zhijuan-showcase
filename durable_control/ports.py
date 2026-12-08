"""Injected boundaries of the durable control plane.

The commands in this package take no ambient dependencies. Time arrives as an
explicit ``now_us`` argument supplied by the caller (the Engine passes one
``cycle_now_us`` per cycle, so every persisted deadline decision in a cycle
compares against the same instant); identity, fault injection and Agent context
publication arrive as the protocols below.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Sequence, runtime_checkable

from durable_control.model.enums import ReconciliationTargetKind, RunKind
from durable_control.model.evidence import canonical_json
from durable_control.model.run import Run

if TYPE_CHECKING:
    # Annotations only: Adapters import this package, and their import closure
    # must stay free of SQLite (core model AD08).
    import sqlite3


class MailboxWaitAnswer(Protocol):
    """Answer one application-selected EXTERNAL wait on the caller transaction."""

    def __call__(self, wait_id: str, answer_id: str, answer_json: str) -> None: ...


class LifecycleWaitAnswer(Protocol):
    """Answer a lifecycle condition with the originating fact's persisted time."""

    def __call__(self, wait_id: str, answer_id: str, answer_json: str, now_us: int) -> None: ...


@runtime_checkable
class ApplicationLifecycle(Protocol):
    """Optional application writes joined before a durable transaction commits."""

    def complete_transaction(self, connection: sqlite3.Connection, answer: LifecycleWaitAnswer) -> None: ...


class CheckpointPublicationDeferred(Exception):
    """A checked internal checkpoint is obsolete; roll back and continue the Agent."""


@runtime_checkable
class InternalCheckpointPublisher(Protocol):
    """Explicit opt-in for a checked, internally initiated Worker suspension."""

    def check_internal_suspension(self, checkpoint_json: str) -> None: ...


@runtime_checkable
class WorkerCheckpointPublisher(Protocol):
    """Optional fenced continuation participant, including an uncommitted batch."""

    def publish_worker_checkpoint(self, connection: sqlite3.Connection, *, fence_json: str,
        now_us: int, session_id: str, run_id: str, root_run_id: str,
        parent_run_id: str | None, checkpoint_ref: str, checkpoint_json: str) -> None: ...


@runtime_checkable
class ApplicationMailbox(Protocol):
    """Application participant; never owns commit, connection or Worker identity."""

    def mailbox_command(self, connection: sqlite3.Connection, *, run_id: str,
                        command_json: str, now_us: int, answer: MailboxWaitAnswer) -> str: ...


@runtime_checkable
class JournalMailboxReader(Protocol):
    """Optional application inbox projection on the Worker's fenced snapshot."""
    def read_mailbox(self, connection: sqlite3.Connection, run_id: str) -> str: ...


@runtime_checkable
class Clock(Protocol):
    """Source of persisted UTC time in Unix microseconds.

        Only callers hold a clock. Commands never read it: they accept the instant
        as a parameter so that one Engine cycle can judge every deadline against a
        single value and so that tests can stop exactly on a boundary.

    Example:
        ``Scenario.clock`` supplies a fixed instant to a command so tests can
        place a chapter Run exactly on its persisted retry deadline.
    """

    def now_us(self) -> int:
        """Return the current UTC instant as Unix microseconds.

        Returns:
            Current UTC instant as integer Unix microseconds. The Engine reads it
            once per cycle and passes that same value to every persistence command.

        Example:
            ``scenario.clock.now_us()`` returns the fixture's current instant;
            advancing that clock changes later reads without sleeping.
        """
        ...


@runtime_checkable
class MonotonicClock(Protocol):
    """Source of local elapsed time, for bounding how long a cycle runs.

        This is deliberately not :class:`Clock`. Persisted deadlines are judged
        against one wall-clock instant per cycle; how long the cycle itself has been
        running is a local question that must not move backwards when the wall clock
        is adjusted.

    Example:
        The Engine uses a monotonic clock to stop starting new chapter Runs when
        the current cycle reaches its soft time budget; wall-clock corrections
        do not extend that budget.
    """

    def monotonic_ns(self) -> int:
        """Return a monotonically non-decreasing reading in nanoseconds.

        Returns:
            Process-local monotonic nanoseconds for measuring elapsed time.

        Example:
            ``SystemMonotonicClock().monotonic_ns()`` returns a process-local
            reading; it is not a persisted deadline timestamp.
        """
        ...


class SystemMonotonicClock:
    """Production :class:`MonotonicClock` backed by :func:`time.monotonic_ns`.

    Example:
        The production Engine injects ``SystemMonotonicClock`` as its elapsed-time
        source while using ``SystemClock`` separately for persisted deadlines.
    """

    def monotonic_ns(self) -> int:
        """Return the process's monotonic clock reading.

        Returns:
            Process-local monotonic nanoseconds; values are non-decreasing but have
            no UTC interpretation.

        Example:
            ``SystemMonotonicClock().monotonic_ns()`` supplies the cycle budget
            measurement used between phases.
        """
        import time

        return time.monotonic_ns()


@runtime_checkable
class IdFactory(Protocol):
    """Source of opaque, stable identifiers for newly created rows.

    Example:
        Commands request identifiers through the injected factory, for example
        ``new_id("attempt")`` when a chapter Run is claimed.
    """

    def new_id(self, prefix: str) -> str:
        """Return a fresh identifier.

        Args:
            prefix: Short row-kind tag, such as ``"run"`` for a newly accepted
                chapter Run or ``"attempt"`` for its execution record.

        Returns:
            Fresh identifier carrying the requested prefix; uniqueness is
            practical rather than a database-level guarantee from this port.

        Example:
            ``UuidIdFactory().new_id("attempt")`` returns an id beginning
            ``"attempt-"`` followed by 32 lowercase UUID hex digits.
        """
        ...


@runtime_checkable
class FaultPoints(Protocol):
    """Named write points at which a test can inject a failure.

        Every command calls :meth:`check` immediately before each distinct write in
        its write set, using a stable ``"<command>.<write>"`` name. Production passes
        :class:`NullFaultPoints`; a test passes an implementation that raises at one
        named point to prove the whole write set rolls back together.

    Example:
        A command checks ``"claim_run.insert_group"`` immediately before its
        Group write; tests can arm that exact point to prove its transaction rolls
        back the Run, Attempt, Group and event together.
    """

    def check(self, name: str) -> None:
        """Raise if this write point is currently armed to fail.

        Args:
            name: Stable ``"<command>.<write>"`` point, such as
                ``"claim_run.insert_group"`` for a chapter Run claim.

        Raises:
            Exception: Whatever the test armed for this point. Commands never
            catch it, so the enclosing transaction rolls back.

        Returns:
            ``None`` when no fault is armed; an armed test point raises its
            configured exception so the caller's transaction rolls back.

        Example:
            ``NullFaultPoints().check("claim_run.insert_group")`` returns
            normally; an armed test implementation raises at that exact write.
        """
        ...


@runtime_checkable
class ContextAppender(Protocol):
    """Publishes recoverable Agent context inside the caller's transaction.

        Notification consumption and checkpoint publication must commit with the
        state change that records them, so this port receives the caller's live
        connection and must not commit, roll back, or open a nested transaction.

    Example:
        The background-completion command calls this port using the same open
        connection that consumes a completed chapter Run's notification, so both
        changes commit or roll back together.
    """

    def append_background_completions(
        self,
        connection: sqlite3.Connection,
        *,
        session_id: str,
        recipient_run_id: str,
        attempt_id: str,
        expected_context_version: int,
        events: Sequence[str],
    ) -> str:
        """Append context events and return the commit reference binding them.

        Args:
            connection: Caller-owned transaction; the implementation writes
                through it and must not commit, roll back or open a nested one.
            session_id: Session whose context receives the notification for the
                background chapter Run.
            recipient_run_id: Recipient Run whose context version is checked.
            attempt_id: Current attempt of the recipient Run.
            expected_context_version: Version observed before notification
                consumption; a raced append is rejected rather than interleaved.
            events: Canonical JSON bodies of ``BackgroundRunCompleted`` events,
                appended in stable notification order.

        Returns:
            ``context_commit_ref`` tying the appended events to the same commit
            that consumed their notifications.

        Raises:
            PreconditionFailed: If the expected context version does not match.

        Example:
            When ``session-tcjbf`` is at revision 40 and the recipient consumes
            two completed chapter notifications, the appender writes revisions
            41 and 42 and returns ``"session:session-tcjbf:revision:42"``. The
            notification-consumption receipt stores that reference in the same
            transaction as both context events.
        """
        ...

    def current_context_version(self, connection: sqlite3.Connection, *, session_id: str) -> int:
        """Return the context version a consumer must present next.

            A read only; the version is re-checked when events are appended, so a
            consumer that raced another append is refused rather than interleaved.

        Args:
            connection: Open read connection used to inspect Session context.
            session_id: Session belonging to the recipient Run.

        Returns:
            Context version the next append must present; append re-checks it
            under the caller's transaction.

        Raises:
            PreconditionFailed: If the session does not exist.

        Example:
            If the recipient's context has seven committed versions,
            ``current_context_version(connection, session_id="session-novel7")``
            returns ``7`` and the next append presents that expected version.
        """
        ...


class JournalPublisher(Protocol):
    """Application journal storage participating in the Worker's transaction."""

    def journal_head(self, connection: sqlite3.Connection, run_id: str) -> int:
        """Return the last accepted sequence, or zero for a new Run."""
        ...

    def read_journal_checkpoint(self, connection: sqlite3.Connection, run_id: str, reference_json: str) -> str:
        """Materialize a Run-owned suspension reference without effects or writes."""
        ...

    def publish_journal_batch(
        self, connection: sqlite3.Connection, *, session_id: str, run_id: str,
        seq: int, attempt_id: str, fence_json: str, batch_json: str, now_us: int,
    ) -> None:
        """Validate continuity and insert records, layout, state and anchor.

        The caller owns commit/rollback. Implementations must never open a second
        transaction; failures roll back the command receipt and all its writes.
        """
        ...


@runtime_checkable
class CheckpointPublisher(Protocol):
    """Publishes an Agent checkpoint inside a suspension's transaction.

        Schema design section 13: a SUSPEND and the checkpoint it cites must commit
        together, including in the application's own continuation store. This port
        receives the caller's live connection and must not commit, roll back or
        open a nested transaction.

    Example:
        Suspending a chapter-extraction Run publishes its checkpoint on the same
        transaction that writes the SUSPEND verdict and names the checkpoint
        result reference.
    """

    def publish_checkpoint(
        self,
        connection: sqlite3.Connection,
        *,
        session_id: str,
        run_id: str,
        root_run_id: str,
        parent_run_id: str | None,
        checkpoint_ref: str,
        checkpoint_json: str,
    ) -> None:
        """Record the checkpoint a suspension cites.

        Args:
            connection: Caller-owned transaction; this publisher must not commit
                independently of the suspension.
            session_id: Session that owns the suspended chapter Run.
            run_id: Run whose exact continuation state is being checkpointed.
            root_run_id: Top-level Run that owns the nested work tree.
            parent_run_id: Direct creator Run, or ``None`` for the root.
            checkpoint_ref: Immutable body reference cited by the suspension.
            checkpoint_json: Canonical checkpoint payload validated against that
                Run and its ancestry.

        Raises:
            PreconditionFailed: If the body is not a checkpoint of this Run.

        Returns:
            ``None`` after writing the checkpoint through the existing transaction.

        Example:
            Suspending ``run-chapter-12-extract`` writes its checkpoint body and
            reference before commit; if validation fails, the caller rolls back
            both checkpoint and suspension.
        """
        ...


@dataclass(frozen=True, slots=True)
class EffectTarget:
    """The business target an uncertain effect must be reconciled against.

    Attributes:
        target_kind: Closed business category that selects how the affected
            entity is investigated.
        identity_json: Canonical JSON containing the stable business identity
            persisted in the reconciliation obligation.

    Example:
        A lost chapter-export Tool Run is represented as
        ``EffectTarget(TOOL_EFFECT, '{"chapter_id":"ch.00012"}')``; the exact
        JSON is persisted so a later investigation addresses the same chapter.
    """

    target_kind: ReconciliationTargetKind
    identity_json: str


@runtime_checkable
class EffectTargets(Protocol):
    """Names the affected target of a Run whose execution was lost unsafely.

        When an execution is lost after T2 and its Adapter may have had an outside
        effect it cannot safely replay, the system seal must record a
        reconciliation obligation — but the Engine does not understand business
        input. The trusted registry does: each registered Adapter with outside
        effects supplies a pure function from its Run input to the target identity
        (ruling Q12). This port is how the Engine reaches it without importing the
        registry's Adapters.

    Example:
        A registered chapter-export Adapter supplies pure target-resolution
        functions; the Engine calls this port after a post-T2 loss without
        importing the concrete Adapter implementation.
    """

    def target_of(self, run: Run) -> EffectTarget:
        """Return the target a lost execution of this Run may have affected.

        Args:
            run: Persisted Run whose execution was lost after its Handler gate.

        Returns:
            The target. Must be a pure function of the Run's immutable fields.

        Example:
            For a chapter export Run, the Adapter returns a TOOL_EFFECT target
            containing its chapter resource key; the same Run input always maps
            to the same identity JSON after a restart.
        """
        ...

    def remote_stop_target_of(self, run: Run) -> EffectTarget:
        """Name the stable remote work whose stop is in doubt.

        Args:
            run: Persisted Run whose remote cancellation could not be confirmed.

        Returns:
            Stable remote-work identity used by the Adapter stop query.

        Example:
            After the host stops its local chapter Worker but cannot confirm the
            remote job, this target names that same job for the later Adapter
            query.
        """
        ...


class RunIdentityEffectTargets:
    """Fallback :class:`EffectTargets` naming the Run itself as the target.

        Used when no registry is wired, or when the Run's exact Adapter is no longer
        registered on this host. The identity is the Run's immutable definition —
        kind, input digest and idempotency key — which is enough for a person to
        find the affected work, though not for an Adapter to query it.

    Example:
        When the registry no longer has the chapter Adapter after restart,
        ``RunIdentityEffectTargets`` records the Run's immutable identity as a
        human-findable fallback reconciliation target.
    """

    def target_of(self, run: Run) -> EffectTarget:
        """Name the Run's own definition as the affected target.

        Args:
            run: Persisted Run whose lost execution may have left an effect.

        Returns:
            ``TOOL_EFFECT`` for a Tool Run, ``SERVICE_EFFECT`` for a Service Run,
            ``EXTERNAL_RESOURCE`` otherwise, identified by the Run definition.

        Example:
            Given the persisted chapter export Run from a scenario,
            ``RunIdentityEffectTargets().target_of(run)`` returns
            ``target_kind=TOOL_EFFECT`` and canonical JSON containing the Run id,
            kind, input digest and idempotency identity.
        """
        kind = {
            RunKind.TOOL: ReconciliationTargetKind.TOOL_EFFECT,
            RunKind.SERVICE: ReconciliationTargetKind.SERVICE_EFFECT,
        }.get(run.kind, ReconciliationTargetKind.EXTERNAL_RESOURCE)
        return EffectTarget(
            target_kind=kind,
            identity_json=canonical_json(
                {
                    "run_id": run.run_id,
                    "kind": str(run.kind),
                    "input_digest": run.input_digest,
                    "idempotency_scope": run.idempotency_scope,
                    "idempotency_key": run.idempotency_key,
                }
            ),
        )

    def remote_stop_target_of(self, run: Run) -> EffectTarget:
        """Fallback to the persisted Run identity when no Adapter is available.

        Args:
            run: Persisted Run whose remote work could not be confirmed stopped.

        Returns:
            Fallback target derived from the same immutable Run identity.

        Example:
            If no Adapter is available during restart, this returns the Run
            identity fallback; it does not claim that remote work has stopped.
        """
        return self.target_of(run)


class SystemClock:
    """Wall-clock implementation of :class:`Clock`.

    Example:
        Production composition injects ``SystemClock`` for persisted UTC
        deadlines; Engine phases pass each returned instant to their commands.
    """

    def now_us(self) -> int:
        """Return the current UTC instant as Unix microseconds.

        Returns:
            Current UTC time in Unix microseconds for durable deadline decisions.

        Example:
            ``SystemClock().now_us()`` returns UTC epoch microseconds; use
            ``MonotonicClock`` instead when measuring elapsed phase time.
        """
        import time

        return time.time_ns() // 1000


class UuidIdFactory:
    """Random implementation of :class:`IdFactory` backed by UUID4.

    Example:
        The composition root injects ``UuidIdFactory`` so independently created
        Run, Attempt and event ids remain practically unique across process restarts.
    """

    def new_id(self, prefix: str) -> str:
        """Return ``"<prefix>-<uuid4 hex>"``.

        Args:
            prefix: Short persisted-row kind tag, for example ``"run"`` when
                creating a new logical chapter Run.

        Returns:
            Identifier starting with the requested kind prefix and followed by
            a UUID4 hexadecimal suffix.

        Example:
            For a newly accepted chapter Run, ``UuidIdFactory().new_id("run")``
            can return ``run-550e8400e29b41d4a716446655440000``. The suffix is
            generated afresh, so retries reuse the command receipt identity rather
            than asking this factory to recreate the same ID.
        """
        return f"{prefix}-{uuid.uuid4().hex}"


class NullFaultPoints:
    """Production implementation of :class:`FaultPoints` that never fails.

    Example:
        Production commands use ``NullFaultPoints`` so each named write boundary
        proceeds without injecting a failure.
    """

    def check(self, name: str) -> None:
        """Do nothing.

        Args:
            name: Stable command/write name supplied by the command; ignored by
                this production no-op implementation.

        Returns:
            ``None``; this implementation never raises for a write point.

        Example:
            ``NullFaultPoints().check("claim_run.insert_group")`` returns
            normally immediately before the chapter Run's Group row is inserted.
        """
        return None
