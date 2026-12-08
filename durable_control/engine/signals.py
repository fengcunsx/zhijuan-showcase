"""Local volatile signals, and the identity every one of them must survive.

A host learns things about its own processes that the database does not know yet:
a child exited, a pipe closed, a slot was released. None of that is a fact about
a Run. P1's whole job is to turn such a signal into an observation that carries
an identity — and to throw away the ones that cannot.

The rejection rule is the load-bearing part. A report from a superseded Attempt,
a stale slot generation, a Worker whose lease epoch has moved on, or a process
that belonged to a containment that has since been replaced must not be allowed
to touch the *current* execution. Equally, a process that disappeared is not an
outcome: P1 never concludes that an Attempt failed. Only a deadline (P2) or a
proven-empty containment (P4) may seal one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class LocalSignal:
    """One volatile thing this host noticed about one of its own executions.

        Every field except the diagnostic ones exists to be checked against the
        database. A signal that names an execution which is no longer current is not
        "stale news to apply carefully" — it is refused outright.

    Attributes:
        execution_group_id: Group identity the local process observer watched.
        attempt_id: Attempt identity held by that observer when it subscribed.
        run_id: Owning Run identity captured with the subscription.
        worker_id: Worker credential identity captured at launch.
        lease_epoch: Lease fence value held by the reporting Worker.
        slot_generation: Capacity-slot generation associated with the process.
        containment_ref: Backend handle observed by the local process watcher.
        root_exited: Whether the root process was observed to exit; this is not a
            business outcome and does not authorize sealing the Attempt.
        root_exit_code: Exit status, when the OS provided one.
        root_exited_at_us: Persisted-clock time of the local exit observation.

    Example:
        P1 accepts a signal only when all captured ids, epochs, slot generation
        and containment reference still match the current database rows. A root
        exit for a stale ``attempt-1`` is rejected after ``attempt-2`` has taken
        over; it can never seal the new attempt.
    """

    execution_group_id: str
    attempt_id: str
    run_id: str
    worker_id: str
    lease_epoch: int
    slot_generation: int
    containment_ref: str
    root_exited: bool = False
    root_exit_code: int | None = None
    root_exited_at_us: int | None = None


@dataclass(frozen=True, slots=True)
class VerifiedFact:
    """A local signal that survived every identity check.

        It is still not a business fact. A verified root exit makes the Group due for
        an *observation* in P3 — the Worker may have died without an outcome — but
        only a proven-empty containment lets P4 seal anything (precheck C.5).

    Attributes:
        execution_group_id: Current Group whose observation P3 should prioritize.
        attempt_id: Current Attempt bound to that Group.
        root_exited: Verified local observation of root exit.
        root_exit_code: Root exit status, if the observer supplied one.
        root_exited_at_us: Observation instant, if the observer supplied one.

    Example:
        A current ``run-1`` / ``attempt-1`` signal can yield a VerifiedFact for
        its Group. P3 then performs an observation; this fact alone is not a
        failure verdict and cannot release the execution position.
    """

    execution_group_id: str
    attempt_id: str
    root_exited: bool = False
    root_exit_code: int | None = None
    root_exited_at_us: int | None = None


@dataclass(frozen=True, slots=True)
class RejectedSignal:
    """A local signal that failed an identity check, and which one.

    Attributes:
        signal: Original local report retained for diagnostics.
        reason: First failed identity check, e.g. stale Attempt, Worker lease or
            slot generation.

    Example:
        A report for a superseded Attempt is retained with a stale-attempt reason
        and excluded from P3's verified facts.
    """

    signal: LocalSignal
    reason: str


@dataclass(frozen=True, slots=True)
class VerifiedLocalFacts:
    """What P1 produced this cycle.

        Nothing in here was written to the database. It is handed to P3 in memory and
        discarded at the end of the cycle, because a crash must never leave the
        system relying on a signal that was never persisted with its identity.

    Attributes:
        facts: Identity-checked facts in signal arrival order; :meth:`fact_for`
            finds the one for a Group.
        rejected: Reports whose persisted Run/Attempt/Worker/slot identity did not
            match at collection time, with the first failed check.

    Example:
        P1 may return one verified exit signal for ``group-1`` and a rejected
        signal for an older generation in the same batch; only the verified tuple
        reaches P3.
    """

    facts: tuple[VerifiedFact, ...] = ()
    rejected: tuple[RejectedSignal, ...] = ()

    def fact_for(self, execution_group_id: str) -> VerifiedFact | None:
        """Return the verified fact about one containment, if there is one.

        Args:
            execution_group_id: Current Group id from the persisted execution
                position.

        Returns:
            The fact, or ``None``.

        Example:
            ``facts.fact_for("group-1")`` returns its verified root-exit fact or
            ``None`` when P1 discarded every signal for that Group.
        """
        for fact in self.facts:
            if fact.execution_group_id == execution_group_id:
                return fact
        return None

    def exited_groups(self) -> tuple[str, ...]:
        """Return the Groups whose root process was verified to have ended.

        Returns:
            Their ids, in the order the signals arrived, without repeats.

        Example:
            If accepted exit signals arrived for ``group-1`` and ``group-2``,
            ``facts.exited_groups()`` returns ``("group-1", "group-2")`` once
            each, in first-arrival order.
        """
        return tuple(
            dict.fromkeys(fact.execution_group_id for fact in self.facts if fact.root_exited)
        )


@runtime_checkable
class LocalSignalSource(Protocol):
    """Where a host's volatile signals come from. Read-only; never writes.

    Example:
        P1 asks the host-local source for reports, then checks each report against
        persisted execution identities before producing facts.
    """

    def signals_for(self, host_instance_id: str) -> tuple[LocalSignal, ...]:
        """Return everything this host has noticed since it was last asked.

        Args:
            host_instance_id: Host identity whose local Worker/containment events
                are being requested.

        Returns:
            The signals. Consuming them is the caller's business; a source may
            legitimately return the same signal twice, because P1 verifies rather
            than trusts.

        Example:
            P1 requests the current host's signals; it may receive a report twice
            and still verifies it rather than trusting the notification.
        """
        ...


class NoLocalSignals:
    """A source that reports nothing. The default in this round.

    Example:
        The in-memory Engine harness injects ``NoLocalSignals`` when no local
        process watcher is under test; P1 then produces no volatile facts.
    """

    def signals_for(self, host_instance_id: str) -> tuple[LocalSignal, ...]:
        """Return no signals.

        Args:
            host_instance_id: Host id is ignored because this source is always empty.

        Returns:
            Empty tuple, meaning this cycle has no local process observations.

        Example:
            ``NoLocalSignals().signals_for("host-a")`` returns ``()``.
        """
        return ()


@dataclass
class ScriptedSignalSource:
    """A source a test loads with exactly the signals it wants to see refused.

    Attributes:
        queued: Pending signals grouped by the host id that P1 will query.
        asked: Number of ``signals_for`` requests made by each host.

    Example:
        An identity-validation test can deliver one ``LocalSignal`` for
        ``host-a`` and then call ``signals_for("host-a")``; that read returns the
        queued tuple and clears only that host's queue.
    """

    queued: dict[str, list[LocalSignal]] = field(default_factory=dict)
    asked: dict[str, int] = field(default_factory=dict)

    def deliver(self, host_instance_id: str, *signals: LocalSignal) -> None:
        """Queue signals for one host's next cycle.

        Args:
            host_instance_id: Host whose next P1 collection receives these reports.
            signals: Local observations to append, in the order P1 should see them.

        Returns:
            ``None`` after appending the reports to that host's queue.

        Example:
            ``source.deliver("host-a", signal)`` queues that exact report for the
            next ``source.signals_for("host-a")`` request.
        """
        self.queued.setdefault(host_instance_id, []).extend(signals)

    def signals_for(self, host_instance_id: str) -> tuple[LocalSignal, ...]:
        """Hand over and clear the queued signals.

        Args:
            host_instance_id: Host whose pending signal list P1 is collecting.

        Returns:
            The queued signals, which are consumed.

        Example:
            After ``source.deliver("host-a", signal)``,
            ``source.signals_for("host-a")`` returns ``(signal,)`` and clears
            that queue; the next read returns ``()``.
        """
        self.asked[host_instance_id] = self.asked.get(host_instance_id, 0) + 1
        pending = self.queued.pop(host_instance_id, [])
        return tuple(pending)
