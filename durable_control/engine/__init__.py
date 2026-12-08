"""The Engine: the only orchestrator of the durable control plane's lifecycle.

Phase 1-2 built eighteen narrow commands that can each change control state
correctly, and a set of read-only queries that can each say what is due. Nothing
called them. This package is the caller.

Its public surface is deliberately small:

* :class:`DurableEngine` runs one serial, bounded, replayable cycle per
  ``tick()``, and owns the host's NEW / RUNNING / DRAINING / CLOSED lifecycle.
* :class:`Driver` calls ``tick()`` repeatedly and waits exactly as the report
  says, under a contract that makes a lost wakeup impossible.
* :class:`CycleReport` is what one cycle found, in enough detail to assert on.
* :class:`ContainmentBackend` is the physical boundary. This round ships only
  :class:`InMemoryContainment`; real containment is the next unit.

Nothing in this package contains SQL. Every state change goes through a
unit-of-work command that re-proves its own preconditions inside its own
transaction, and every physical call happens outside every transaction.
"""

from durable_control.engine.backends import (
    BackendTimeout,
    BackendUnavailable,
    ContainmentBackend,
    InMemoryContainment,
    Sighting,
)
from durable_control.engine.context import (
    ClaimGate,
    CursorStore,
    CycleContext,
    EngineLimits,
    PhaseBudget,
)
from durable_control.engine.driver import Driver, ServeSummary
from durable_control.engine.engine import DurableEngine, EngineClosed
from durable_control.engine.handshake import (
    CommandWorkerHandshake,
    ScriptedWorkerHandshake,
    WorkerHandshake,
)
from durable_control.engine.report import (
    Blocker,
    BlockerKind,
    CandidateFailure,
    CycleReport,
    Disposition,
    HostState,
    Phase,
    PhaseOutcome,
)
from durable_control.engine.signals import (
    LocalSignal,
    LocalSignalSource,
    NoLocalSignals,
    ScriptedSignalSource,
    VerifiedLocalFacts,
)
from durable_control.engine.wake import (
    ActivityWakeSource,
    CountingStopSignal,
    ScriptedWakeSource,
    StopSignal,
    ThreadStopSignal,
    WakeReason,
    WakeSource,
)

__all__ = [
    "ActivityWakeSource",
    "BackendTimeout",
    "BackendUnavailable",
    "Blocker",
    "BlockerKind",
    "CandidateFailure",
    "ClaimGate",
    "CommandWorkerHandshake",
    "ContainmentBackend",
    "CountingStopSignal",
    "CursorStore",
    "CycleContext",
    "CycleReport",
    "Disposition",
    "Driver",
    "DurableEngine",
    "EngineClosed",
    "EngineLimits",
    "HostState",
    "InMemoryContainment",
    "LocalSignal",
    "LocalSignalSource",
    "NoLocalSignals",
    "Phase",
    "PhaseBudget",
    "PhaseOutcome",
    "ScriptedSignalSource",
    "ScriptedWakeSource",
    "ScriptedWorkerHandshake",
    "ServeSummary",
    "Sighting",
    "StopSignal",
    "ThreadStopSignal",
    "VerifiedLocalFacts",
    "WakeReason",
    "WakeSource",
    "WorkerHandshake",
]
