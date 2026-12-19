"""Test support for the v2 Adapters: fakes for business collaborators, an in-process Worker.

The Adapters and the Worker code they run through are production code; what is
faked here is what they call *into* — the Agent run coordinator, the Tool
runtime, the service router — so a test states the native result it wants. The
Worker is hosted in-process: the real ``bootstrap``, ``call_handler`` and
``submit_outcome`` run against the real Engine over the in-memory containment,
so every write goes through the same commands a Worker process would call.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.agent_types import AgentResult
from agent.run_state import RunCheckpoint, RuntimeSuspension, SuspensionDecision
from agent.tools import ToolResult
from durable_control.model.recovery import DEFAULT_REMOTE_STOP_WINDOW_US, remote_stop_window_for
from durable_control.adapters.contract import NormalizedOutcome, RemoteCancelResult, RemoteStopState
from durable_control.adapters.registry import AdapterRegistration, TrustedRegistry
from durable_control.errors import FenceRejected
from durable_control.launch import WorkerLaunchSpec
from durable_control.model.enums import AttemptStage, FailureAction, RunKind
from durable_control.persistence import commands
from durable_control.testing import EngineHarness, RunPlan, new_engine_harness
from durable_control.worker.runtime import (
    Bootstrapped,
    HandlerRaised,
    adapter_ports,
    bootstrap,
    call_handler,
    submit_outcome,
)
from main_agent.durable_v2.contracts import MAIN_AGENT_ID, adapter_version_for, agent_authorization_ref
from main_agent.events import EventType
from main_agent.durable_v2.persistence.context import (
    ContinuationCheckpointPublisher,
    SessionContextAppender,
)
from main_agent.durable_v2.registry import V2Dependencies, build_v2_registry
from main_agent.persistence.continuations import AgentContinuationStore
from main_agent.session_store import SessionStore

SESSION = "session-1"
#: The session's principal, as its ``SessionCreated`` names it.
PRINCIPAL = "user-1"


def checkpoint(run_id: str, kind: str, *, suspension_id: str = "suspension-1",
               payload: Mapping[str, Any] | None = None, version: int = 1) -> RunCheckpoint:
    """Build a minimal, valid Agent checkpoint.

    Args:
        run_id: Owning durable Agent Run, e.g. ``"run-novel17-turn50"``.
        kind: Suspension kind accepted by ``RuntimeSuspension``, normally
            ``"tool_permission"`` for a chapter-write approval.
        suspension_id: Stable identity of the pending suspension, e.g.
            ``"susp-ch12-write-4"``.
        payload: Optional suspension-specific data; the default empty mapping
            is enough for the fixture's write-note Tool call.
        version: Checkpoint version used to distinguish a resumed Agent state.

    Returns:
        ``RunCheckpoint`` owned by ``run_id``, with a matching suspension and
        a pending ``write_note`` Tool call; the checkpoint ID embeds the version.

    Example:
        ``checkpoint("run-novel17-turn50", "tool_permission", suspension_id="susp-ch12-write-4")``
        builds a version-1 checkpoint for that pending chapter-write approval.
    """
    decisions = {
        "tool_execution": ("respond", "cancel"),
        "tool_permission": ("approve", "reject", "edit", "cancel"),
    }.get(kind, ("approve", "reject", "cancel"))
    return RunCheckpoint(
        run_id=run_id,
        root_run_id=run_id,
        agent_id="main-agent",
        invocation={
            "invocation_id": f"{run_id}:invocation",
            "session_id": SESSION,
            "message": {"role": "user", "content": "start"},
            "mode": "run",
            "metadata": {"host_session_id": SESSION},
        },
        iteration=version,
        phase="suspended",
        tool_view_id="view-1",
        current_tool_call={"id": "call-1", "name": "write_note", "arguments": {}},
        remaining_tool_calls=(),
        conversation=({"message": {"role": "user", "content": "start"}, "kind": "user"},),
        context={},
        domain_state={},
        usage={},
        model_calls=1,
        model_turns=(),
        tool_calls=(),
        suspension=RuntimeSuspension(
            suspension_id=suspension_id,
            kind=kind,  # type: ignore[arg-type]
            owner_run_id=run_id,
            root_run_id=run_id,
            subject_digest=f"subject-{suspension_id}",
            reason="waiting",
            allowed_decisions=decisions,  # type: ignore[arg-type]
            payload=dict(payload or {}),
        ),
        checkpoint_id=f"{run_id}:checkpoint:{version}",
        version=version,
    )


def suspended(point: RunCheckpoint) -> AgentResult:
    """Return an Agent result suspended at a checkpoint.

    Args:
        point: Checkpoint to expose as the suspended Agent result, e.g. the
            permission checkpoint for ``"run-novel17-turn50"``.

    Returns:
        ``AgentResult`` with status ``"suspended"`` and the checkpoint's
        serialized mapping under ``output["checkpoint"]``.

    Example:
        ``suspended(checkpoint("run-novel17-turn50", "tool_permission"))``
        produces the Agent result a durable Adapter maps to a Worker suspension.
    """
    return AgentResult("suspended", output={"checkpoint": point.to_dict()})


@dataclass
class FakeRunner:
    """An Agent run coordinator that returns scripted results.

    Attributes:
        starts: Agent results yielded by successive initial Run attempts; e.g.
            one completed result after a chapter outline is accepted.
        resumes: Agent results yielded by successive checkpoint resumes; e.g.
            a completed result after a chapter-write approval.
        calls: Ordered records of ``("start", invocation)`` and
            ``("resume", decision)`` calls made by the Adapter.

    Example:
        ``FakeRunner(starts=[AgentResult("completed", output={"text": "提纲已保存"})])``
        lets a test assert that a new Run executes the Agent once and returns
        the scripted completion.
    """

    starts: list[AgentResult] = field(default_factory=list)
    resumes: list[AgentResult] = field(default_factory=list)
    calls: list[tuple[str, Any]] = field(default_factory=list)

    async def recover(self, agent: Any, run_id: str, *, verbose: bool,
                      persist_suspension: bool) -> AgentResult:
        """Require a dedicated scripted runner for tests that recover a journal."""
        raise AssertionError("configure an explicit journal recovery runner")

    async def start(self, agent: Any, invocation: Any, *, verbose: bool,
                    persist_suspension: bool) -> AgentResult:
        """Return the next scripted start result.

        Args:
            agent: Agent instance supplied by the Adapter; this fake does not
                inspect it.
            invocation: Invocation passed to the Agent; appended to ``calls``.
            verbose: Runner logging flag; ignored by this fixture.
            persist_suspension: Must be ``False`` because the durable host owns
                checkpoint persistence; the fake asserts this invariant.

        Returns:
            First scripted ``AgentResult`` from ``starts``, removed from the
            queue; an empty queue raises ``IndexError``.

        Example:
            The Adapter's initial chapter-12 attempt calls this with
            ``persist_suspension=False`` and receives the next scripted result.
        """
        assert persist_suspension is False
        self.calls.append(("start", invocation))
        return self.starts.pop(0)

    async def resume(self, agent: Any, run_id: str, decision: SuspensionDecision, *,
                     verbose: bool, persist_suspension: bool) -> AgentResult:
        """Return the next scripted resume result.

        Args:
            agent: Reconstructed Agent instance; ignored by this fake.
            run_id: Durable Run being resumed, e.g. ``"run-novel17-turn50"``;
                this fake records the decision rather than the ID.
            decision: Accepted suspension decision applied to the saved
                checkpoint; appended to ``calls``.
            verbose: Runner logging flag; ignored by this fixture.
            persist_suspension: Must be ``False`` so only the durable host owns
                checkpoint writes; asserted by this fake.

        Returns:
            First scripted ``AgentResult`` from ``resumes``, removed from the
            queue; an empty queue raises ``IndexError``.

        Example:
            Resuming the chapter-12 write checkpoint records its approved
            ``SuspensionDecision`` and returns the next configured Agent result.
        """
        assert persist_suspension is False
        self.calls.append(("resume", decision))
        return self.resumes.pop(0)


class FakeAgentFactory:
    """Build a lightweight Agent/invocation pair and record each Run context.

    Example:
        When ``MainAgentAdapter`` reconstructs ``run-novel17-turn50``, this
        factory records that ``ExecutionContext`` and returns an invocation ID
        derived from the Run ID.
    """

    def __init__(self) -> None:
        """
        Start with no builds.

        Returns:
            ``None``; the factory starts with an empty list of built contexts.

        Example:
            ``factory.contexts`` is empty until an Adapter calls ``build``.
        """
        self.contexts: list[Any] = []

    def build(self, context: Any) -> tuple[Any, Any]:
        """Return a placeholder Agent and invocation.

        Args:
            context: Claimed Run execution basis; its ``run_id`` is used to form
                the returned invocation identity.

        Returns:
            Pair ``("agent", "invocation:<run-id>")`` used by fake adapter
            tests as the process-local Agent and invocation.

        Example:
            Building context for ``run-novel17-turn50`` returns
            ``("agent", "invocation:run-novel17-turn50")`` and records that
            same context in ``factory.contexts``.
        """
        self.contexts.append(context)
        return "agent", f"invocation:{context.run_id}"


@dataclass
class FakeToolRuntime:
    """A Tool runtime that returns one scripted result, or raises.

    Attributes:
        result: Scripted ToolResult returned by execution when no error is set.
        error: Optional exception re-raised by execution instead of returning
            ``result``.
        executions: Number of times ``execute_prepared`` was called.

    Example:
        A chapter Tool test supplies its expected ``ToolResult`` and checks
        ``executions == 1`` after the durable Tool Adapter invokes it once.
    """

    result: ToolResult | None = None
    error: Exception | None = None
    executions: int = 0

    def restore_prepared(self, view: Any, receipt: Mapping[str, Any]) -> Any:
        """Return a prepared call bound to the receipt.

        Args:
            view: Tool view originally used to prepare the call; ignored by the
                fake because it does not validate production receipts.
            receipt: Prepared receipt mapping; its ``approval_id`` is copied
                onto the lightweight object returned by this fake.

        Returns:
            Small object with an ``approval_id`` attribute copied from the
            receipt, defaulting to ``"approval"`` when absent.

        Example:
            Restoring a receipt with ``approval_id="approval-ch12-4"`` returns
            a prepared object carrying that same ID for the Adapter test.
        """
        del view
        return type("Prepared", (), {"approval_id": receipt.get("approval_id", "approval")})()

    async def execute_prepared(self, prepared: Any, *, offload_sync: bool,
                               handler_errors: str = "capture") -> ToolResult:
        """Execute once.

            Only for "what the Tool returns" tests: a test about how handler
            exceptions are handled must use the real ``ToolRuntime``
            (``testing_processes``), never this fake.

        Args:
            prepared: Prepared Tool call returned by ``restore_prepared``;
                ignored by this result-only fake.
            offload_sync: Production scheduling option; ignored because this
                fake does not invoke a handler.
            handler_errors: Production handler-error policy; ignored because a
                configured ``error`` is raised directly.

        Returns:
            Configured ``ToolResult`` and increments ``executions`` once.

        Raises:
            Exception: The scripted error.

        Example:
            With a configured successful result, one call returns that exact
            result and changes ``executions`` from 0 to 1.
        """
        self.executions += 1
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


class FakeToolAgent:
    """An Agent that owns one fake Tool runtime.

    Args:
        runtime: Fake runtime the durable Tool Adapter will use for receipt
            restoration and result delivery.

    Example:
        A Tool child resolver can return this wrapper for the parent chapter
        Run while the test inspects the fake runtime's execution count.
    """

    def __init__(self, runtime: FakeToolRuntime) -> None:
        """
        Wrap a runtime.

        Args:
            runtime: Runtime fake retained and exposed to Adapter code.

        Returns:
            ``None``; the instance exposes the supplied runtime as
            ``tool_runtime``.

        Example:
            A resolver-created wrapper uses the exact fake configured by its
            test fixture.
        """
        self.tool_runtime = runtime

    def runner_tool_view(self) -> str:
        """Return the fixed ToolView ID used by adapter fixtures.

        Returns:
            Fixed fixture Tool view ID, ``"view-1"``.

        Example:
            A ToolAdapter fixture receives ``"view"`` when it asks this Agent
            for its runner Tool view.
        """
        return "view"


class FakeToolResolver:
    """Resolves every parent Run to the same fake Agent.

    Args:
        runtime: Fake runtime whose ``ToolResult`` and execution count the test
            observes.

    Example:
        A test resolver returns the same fake Agent for each parent Run so the
        effect-journal assertions can focus on the selected Tool call.
    """

    def __init__(self, runtime: FakeToolRuntime) -> None:
        """
        Wrap a runtime.

        Args:
            runtime: Fake runtime supplied to the single ``FakeToolAgent`` this
            resolver owns.

        Returns:
            ``None``; the resolver now exposes ``self.agent``.

        Example:
            ``resolver.agent.tool_runtime`` is the runtime passed to the
            constructor.
        """
        self.agent = FakeToolAgent(runtime)

    def resolve(self, parent_run_id: str) -> Any:
        """Return the fake Agent.

        Args:
            parent_run_id: Parent Agent Run ID requested by the Tool Adapter;
                ignored because this fake resolver deliberately returns one
                Agent for every parent.

        Returns:
            The wrapped ``FakeToolAgent`` instance.

        Example:
            Resolving ``"run-novel17-turn50"`` and a Tool child of a SubAgent
            both return ``resolver.agent`` in this fixture.
        """
        del parent_run_id
        return self.agent


@dataclass
class FakeRouter:
    """A canonical service router that records calls.

    Attributes:
        calls: Idempotency keys received by ``execute`` in call order.
        error: Optional exception raised instead of returning the service result.

    Example:
        A chapter-export adapter test can assert that a given idempotency key
        was passed to the canonical service exactly once.
    """

    calls: list[str] = field(default_factory=list)
    error: Exception | None = None

    async def execute(self, service_id: str, request: dict[str, Any], *, request_digest: str,
                      idempotency_key: str) -> Any:
        """Apply the request.

        Args:
            service_id: Canonical Service selected for the accepted Run, e.g.
                ``"chapter-export"``.
            request: Accepted service request mapping, such as the chapter ID
                and destination path for ``ch.00012``.
            request_digest: Digest revalidated against the accepted Task.
            idempotency_key: Stable request key used to deduplicate service
                execution and later effect lookup.

        Returns:
            Lightweight result object with ``service_id``, ``request_digest``,
            ``idempotency_key``, and ``result`` attributes. ``result`` contains
            ``{"applied": True}`` merged with the request mapping.

        Raises:
            Exception: The scripted error.

        Example:
            A successful chapter export appends its request key to ``calls`` and
            returns a result whose ``result`` mapping includes
            ``{"applied": True, "chapter_id": "ch.00012"}`` when supplied in
            the request.
        """
        self.calls.append(idempotency_key)
        if self.error is not None:
            raise self.error
        return type("Result", (), {
            "service_id": service_id, "request_digest": request_digest,
            "idempotency_key": idempotency_key, "result": {"applied": True, **request},
        })()


@dataclass
class FakeEffects:
    """A service effect lookup keyed by idempotency key.

    Attributes:
        applied: Effect lookup results keyed by accepted idempotency key.
        unreachable: When true, every lookup raises ``ConnectionError``.

    Example:
        Configure ``applied`` with a chapter-export key and its stored response
        to exercise the service recovery query path.
    """

    applied: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    unreachable: bool = False

    def lookup(self, service_id: str, idempotency_key: str) -> Mapping[str, Any] | None:
        """Return the applied result, ``None``, or fail.

        Args:
            service_id: Service associated with the recovery lookup; ignored by
                this fake because keys identify results in its map.
            idempotency_key: Accepted service request key to find in ``applied``.

        Returns:
            Stored result mapping for the key, or ``None`` when the service has
            no recorded effect.

        Raises:
            ConnectionError: When unreachable.

        Example:
            Looking up ``"export:session-novel-17:ch.00012"`` returns its stored
            chapter destination mapping, or ``None`` when it is absent.
        """
        if self.unreachable:
            raise ConnectionError("service unreachable")
        return self.applied.get(idempotency_key)


@dataclass
class FakeCanceller:
    """A remote stop channel with a scripted answer.

    Attributes:
        answer: Result returned from each remote cancel request.
        stopped: Whether the simulated remote service reports stopped when queried.
        cancel_calls: Number of cancel requests received.
        query_calls: Number of state queries received.

    Example:
        Set ``stopped=True`` to have a subsequent service stop probe observe
        ``RemoteStopState.STOPPED``.
    """

    answer: RemoteCancelResult = RemoteCancelResult.CONFIRMED
    stopped: bool = False
    cancel_calls: int = 0
    query_calls: int = 0

    def cancel(self, service_id: str, idempotency_key: str) -> RemoteCancelResult:
        """Return the scripted answer.

        Args:
            service_id: Remote service identifier; ignored by this scripted fake.
            idempotency_key: Request key being stopped; ignored by this fake.

        Returns:
            Configured ``RemoteCancelResult`` and increments ``cancel_calls``.

        Example:
            A service stop probe increments ``cancel_calls`` and receives the
            configured confirmation result.
        """
        self.cancel_calls += 1
        return self.answer

    def query(self, service_id: str, idempotency_key: str) -> RemoteStopState:
        """Return the scripted remote state without changing it.

        Args:
            service_id: Remote service identifier, ignored by this fake.
            idempotency_key: Idempotency key being queried, ignored by this fake.

        Returns:
            ``RemoteStopState.STOPPED`` when ``stopped`` is true, otherwise
            ``RemoteStopState.UNKNOWN``; increments ``query_calls``.

        Example:
            With ``stopped=False``, a probe query returns ``UNKNOWN`` and records
            one query call.
        """
        del service_id, idempotency_key
        self.query_calls += 1
        return RemoteStopState.STOPPED if self.stopped else RemoteStopState.UNKNOWN


@dataclass
class AcceptedState:
    """A session state in which one Task is VERIFYING and exactly accepted.

    Attributes:
        tasks: Task records keyed by task ID.
        acceptances: Acceptance records keyed by acceptance ID.

    Example:
        ``accepted_state("task-outline-50")`` provides a VERIFYING task and
        matching accepted candidate record for service Adapter revalidation.
    """

    tasks: dict[str, Any]
    acceptances: dict[str, Any]


def accepted_state(task_id: str, *, candidate: str = "cand-1", verifying: bool = True) -> AcceptedState:
    """Build a session state whose Task is (or is not) exactly accepted.

    Args:
        task_id: Task identity used by the service acceptance check, e.g.
            ``"task-outline-50"``.
        candidate: Candidate digest copied to both the Task and acceptance.
        verifying: If true, set status to ``VERIFYING``; false sets
            ``COMPLETED`` to exercise stale-acceptance refusal.

    Returns:
        ``AcceptedState`` containing one task and one accepted record. Both carry
        the same candidate/spec/report digests so exact revalidation can pass.

    Example:
        ``accepted_state("task-outline-50", candidate="candidate-outline-50")``
        yields matching Task and acceptance records for that outline candidate.
    """
    from main_agent.models import TaskStatus

    task = type("Task", (), {
        "task_id": task_id,
        "has_candidate": verifying,
        "status": TaskStatus.OPEN if verifying else TaskStatus.COMPLETED,
        "candidate_digest": candidate, "acceptance_spec_digest": "spec",
        "acceptance_report_digest": "report",
    })()
    record = type("Acceptance", (), {
        "task_id": task_id, "decision": type("D", (), {"value": "accepted"})(),
        "acceptance_spec_digest": "spec", "candidate_digest": candidate,
        "harness_report_digest": "report",
    })()
    return AcceptedState(tasks={task_id: task}, acceptances={"a": record})


@dataclass
class FakeSessions:
    """A session state reader over one fixed state.

    Attributes:
        state: Fixed reduced Session state returned for every session ID.

    Example:
        A service Adapter test uses ``FakeSessions(accepted_state("task-1"))``
        to revalidate the same accepted Task during preparation.
    """

    state: Any

    def load_state(self, session_id: str) -> Any:
        """Return the fixed state.

        Args:
            session_id: Session requested by the Service Adapter; ignored by
                this single-state fake.

        Returns:
            The exact object supplied as ``state``.

        Example:
            Loading ``"session-1"`` returns the same AcceptedState instance
            supplied to the fake.
        """
        del session_id
        return self.state


@dataclass
class V2World:
    """The fakes a v2 host is built from.

    Attributes:
        runner: Scripted Agent-run coordinator used by both Agent Adapters.
        agents: Factory recording each claimed Run execution context.
        tool_runtime: Scripted Tool result/error and invocation counter.
        router: Canonical service fake recording request idempotency keys.
        effects: Service effect lookup used for recovery queries.
        sessions: Fixed accepted Session state used by service acceptance checks.

    Example:
        ``V2World()`` creates independent default fakes; tests replace only the
        collaborator whose result they need to script.
    """

    runner: FakeRunner = field(default_factory=FakeRunner)
    agents: FakeAgentFactory = field(default_factory=FakeAgentFactory)
    tool_runtime: FakeToolRuntime = field(default_factory=FakeToolRuntime)
    router: FakeRouter = field(default_factory=FakeRouter)
    effects: FakeEffects = field(default_factory=FakeEffects)
    sessions: FakeSessions = field(default_factory=lambda: FakeSessions(accepted_state("task-1")))


class _NoSubAgents:
    """A SubAgent factory for hosts whose tests use none.

    Example:
        ``V2World`` uses this factory in tests where no delegated Run should be
        constructed; an unexpected build fails the test immediately.
    """

    def build(self, context: Any) -> Any:
        """Refuse.

        Args:
            context: Claimed child Run context; this fake does not inspect it.

        Raises:
            AssertionError: Always.

        Returns:
            Never returns; raises ``AssertionError`` because the fixture has no
            expected SubAgent attempt.

        Example:
            If an Adapter unexpectedly asks for a delegated chapter agent, the
            fixture fails with ``AssertionError("no SubAgent attempt expected")``.
        """
        raise AssertionError("no SubAgent attempt expected")


@dataclass
class V2Host:
    """An Engine, a v2 registry, and an in-process Worker for one database.

    Attributes:
        harness: Real durable Engine harness, usually with in-memory database
            and process backend.
        registry: Trusted registry containing the v2 Adapter registrations.
        world: Scripted business collaborators injected into those Adapters.
        continuations: Agent continuation and effect journal store using the
            harness database.
        sessions: Session event/state store using that same database.

    Example:
        ``new_v2_host(tmp_path, world=V2World())`` assembles these pieces for an
        adapter test; both Session events and durable Runs share one harness DB.
    """

    harness: EngineHarness
    registry: TrustedRegistry
    world: V2World
    continuations: AgentContinuationStore
    sessions: SessionStore

    def user_turn(self, turn_id: str, *, content: str = "hi", session_id: str = SESSION) -> None:
        """Start a user turn through the application's real Session event log.

            The events are the ones ``TurnCoordinator.submit`` appends: the
            principal's ``UserMessageReceived`` and then ``TurnStarted``. A turn that
            already exists is left as it is.

        Args:
            turn_id: User turn identity to start, e.g. ``"turn-1"``.
            content: User's actual message text, such as ``"Continue chapter 12"``.
            session_id: Session already created in this host, defaulting to
                ``SESSION`` (``"session-1"``).

        Returns:
            ``None``. If that turn ID already has a user message, the method
            leaves the existing event stream unchanged.

        Example:
            ``host.user_turn("turn-1", content="Continue chapter 12")`` appends
            the principal message and ``TURN_STARTED`` for the default session.
        """
        state = self.sessions.load_state(session_id)
        if turn_id not in state.turns:
            self.sessions.append(
                session_id, EventType.USER_MESSAGE_RECEIVED,
                {"message_id": f"message-{turn_id}", "turn_id": turn_id, "content": content},
                actor=f"principal:{PRINCIPAL}", turn_id=turn_id,
            )
            self.sessions.append(
                session_id, EventType.TURN_STARTED, {}, actor="turn-coordinator", turn_id=turn_id
            )

    def finish_turn(self, turn_id: str) -> None:
        """End a user turn (``TurnFinished``, failed) so the next one may start.

        Args:
            turn_id: Existing user turn to close, e.g. ``"turn-1"``.

        Returns:
            ``None`` after appending a failed ``TURN_FINISHED`` event for
            ``SESSION``.

        Example:
            ``host.finish_turn("turn-1")`` permits the next test turn to start.
        """
        self.sessions.append(
            SESSION, EventType.TURN_FINISHED, {"status": "failed"},
            actor="turn-coordinator", turn_id=turn_id,
        )

    def create(self, run_id: str, kind: RunKind, adapter_id: str, value: Mapping[str, Any],
               authorization_ref: str, *, task_id: str | None = None,
               turn_id: str | None = None, adapter_version: str | None = None,
               session_id: str = SESSION, **plan: Any) -> None:
        """Create a Run bound through the trusted registry.

        Args:
            run_id: Deterministic durable Run ID, e.g. ``"v2r_ch12_outline"``.
            kind: Registered Run kind, e.g. ``RunKind.MAIN_AGENT``.
            adapter_id: Trusted registry Adapter ID for that kind, such as
                ``MAIN_AGENT_ID``.
            value: JSON-compatible immutable Run input; for a MainAgent turn it
                includes the prompt, sequence, and invocation ID.
            authorization_ref: Reference recomputed by the bound Adapter at T2.
            task_id: Optional owning Task ID for a Task-scoped Run.
            turn_id: Optional user turn whose Agent Run is being started.
            adapter_version: Trusted registered Adapter version, defaulting to
                the current version for its Run kind.
            session_id: Owning session ID, defaulting to the fixture ``SESSION``.
            **plan: Additional ``RunPlan`` fields such as retry policy or
                parent Run ownership.

        Returns:
            ``None`` after creating the registry-bound Run in the Engine
            harness; the Session ``AGENT_RUN_STARTED`` event is appended first
            for MainAgent turn Runs.

        Example:
            ``host.turn_agent("run-1", "turn-1")`` exercises this creation path
            with the bound MainAgent Adapter and derives the authorization ref
            from the test session and turn.
        """
        scenario = self.harness.scenario
        if kind is RunKind.MAIN_AGENT and turn_id is not None and plan.get("owner_run_id") is None:
            # The turn coordinator records every Agent Run of a turn before it
            # is created; create_run checks that record (ruling D5).
            self.sessions.append(
                session_id,
                EventType.AGENT_RUN_STARTED,
                {"agent_run_id": run_id, "agent_id": "main-agent"},
                actor="turn-coordinator",
                turn_id=turn_id,
                agent_run_id=run_id,
            )
        request = scenario.create_request(
            RunPlan(run_id=run_id, kind=kind, input_json=json.dumps(dict(value), sort_keys=True),
                    session_id=session_id, **plan)
        )
        binding = self.registry.bind(kind, adapter_id, adapter_version or adapter_version_for(kind))
        commands.open_create_run(
            scenario.database,
            dataclasses.replace(
                request,
                binding=binding,
                # The window follows the bound contract (Q24 S5), not the plan's.
                policy=dataclasses.replace(
                    request.policy,
                    remote_stop_window_us=remote_stop_window_for(
                        binding.contract, DEFAULT_REMOTE_STOP_WINDOW_US
                    ),
                ),
                authorization_ref=authorization_ref,
                task_id=task_id,
                turn_id=turn_id,
            ),
            now_us=scenario.clock.now_us(),
        )

    def launch_of(self, run_id: str) -> WorkerLaunchSpec:
        """Return the launch spec of the Run's current execution.

        Args:
            run_id: Durable Run ID whose current attempt was launched by the
                Engine harness, e.g. ``"run-1"``.

        Returns:
            That attempt's ``WorkerLaunchSpec``, including its fence, Adapter
            binding, application context, and containment reference.

        Example:
            ``host.launch_of("run-1").fence.attempt_id`` identifies the
            attempt whose in-process Worker ``host.work("run-1")`` will run.
        """
        attempt = self.harness.scenario.run(run_id).current_attempt_id
        (spec,) = [s for s in self.harness.backend.launches if s.fence.attempt_id == attempt]
        return spec

    def work(self, run_id: str, *, stop: bool = False) -> NormalizedOutcome | str:
        """Play the Worker for the Run's current execution, in-process.

        Args:
            run_id: Run with a current launch whose Worker passed bootstrap and
                T2, e.g. ``"run-1"``.
            stop: If true, set the Worker cancellation flag before invoking the
                handler.

        Returns:
            The ``NormalizedOutcome`` submitted to the Engine on success;
            ``"rejected"`` if bootstrap refused and rejection was sealed,
            ``"raised"`` if the Handler raised before submit, or
            ``"fence-rejected"`` if submission lost its fence.

        Example:
            ``host.work("run-1")`` runs the claimed Worker handler and returns
            its normalized result; ``host.work("run-1", stop=True)`` presents
            cancellation before handler execution.
        """
        spec = self.launch_of(run_id)
        booted = bootstrap(spec, clock=self.harness.clock, registry=self.registry)
        if not isinstance(booted, Bootstrapped):
            booted.port.seal_rejected(booted.reason, booted.detail)
            self.registry.note_rejection(spec.binding, booted.reason)
            return "rejected"
        flag = threading.Event()
        if stop:
            flag.set()
        try:
            outcome = call_handler(booted, adapter_ports(booted, flag))
        except HandlerRaised:
            return "raised"
        try:
            submit_outcome(booted, outcome)
        except FenceRejected:
            return "fence-rejected"
        return outcome

    def ports_of(self, run_id: str) -> Any:
        """Bootstrap the Run's current execution in-process and return its Adapter ports.

            Used to act *as* that execution — e.g. a user turn's Agent closing an
            obligation through its ``ReconciliationPort`` — with its real fence.

        Args:
            run_id: Claimed Run whose handler ports are being exercised, e.g.
                ``"run-1"``.

        Returns:
            Restricted adapter ports built from the Worker launch's real
            execution fence and a fresh, unset cancellation event.

        Example:
            A test that submits a reconciliation decision as the running Agent
            obtains its ``ReconciliationPort`` through
            ``host.ports_of("run-1")``.
        """
        booted = bootstrap(self.launch_of(run_id), clock=self.harness.clock, registry=self.registry)
        assert isinstance(booted, Bootstrapped), "the execution was refused before the gate"
        return adapter_ports(booted, threading.Event())

    def turn_agent(self, run_id: str, turn_id: str | None, *, session_id: str = SESSION) -> None:
        """Start a user turn and let the Engine run its MainAgent Run (T2 done).

        Args:
            run_id: Durable Run ID to create for the Agent turn, e.g.
                ``"run-1"``.
            turn_id: User turn to start, or ``None`` for a root Agent Run not
                associated with a user turn.
            session_id: Existing session in this host, defaulting to
                ``"session-1"``.

        Returns:
            ``None`` after creating the Run, advancing it through T2, and
            ticking until its current attempt is running.

        Example:
            ``host.turn_agent("run-1", "turn-1")`` appends the user-turn events,
            creates the MainAgent Run, and settles the harness at the Worker
            handler boundary.
        """
        if turn_id is not None:
            self.user_turn(turn_id, session_id=session_id)
        self.create(
            run_id,
            RunKind.MAIN_AGENT,
            MAIN_AGENT_ID,
            {"prompt": "follow up", "sequence": 1, "invocation_id": f"{run_id}:inv"},
            agent_authorization_ref(session_id, turn_id),
            turn_id=turn_id,
            failure_action=FailureAction.END,
            session_id=session_id,
        )

        def running() -> bool:
            """Run ``running`` for the surrounding workflow.

            Returns:
                Whether the current attempt exists and is in ``RUNNING`` stage.

            Example:
                The wait predicate becomes true after the Engine claims the Run
                and advances its attempt to ``RUNNING``.
            """
            run = self.harness.scenario.run(run_id)
            if run.current_attempt_id is None:
                return False
            return self.harness.scenario.attempt(run.current_attempt_id).stage is AttemptStage.RUNNING

        self.settle(running)

    def exit_worker(self, run_id: str) -> None:
        """Make the Run's current containment empty, as a finished Worker does.

        Args:
            run_id: Run whose current in-process containment is to be emptied,
                e.g. ``"run-1"``.

        Returns:
            ``None`` after the fake process backend records the containment as
            vacant at the harness clock's current instant.

        Example:
            After simulating Worker exit, ``host.exit_worker("run-1")`` lets the
            Engine observe empty containment and finalize the attempt.
        """
        spec = self.launch_of(run_id)
        self.harness.backend.vacate(spec.containment_ref, at_us=self.harness.clock.now_us())

    def settle(self, predicate: Any, *, limit: int = 12) -> None:
        """Tick until a condition holds.

        Args:
            predicate: Zero-argument condition checked after each Engine cycle,
                such as a predicate that the Run's current attempt is running.
            limit: Maximum cycle count before the harness reports that progress
                did not reach the requested boundary.

        Returns:
            ``None`` once the condition becomes true within the cycle limit.

        Example:
            ``host.settle(lambda: host.harness.scenario.run("run-1").current_attempt_id is not None)``
            returns after the harness has observed an attempt for that Run.
        """
        self.harness.tick_until(lambda _: predicate(), limit=limit)


class _RegistryForward:
    """Admission and effect targets that forward to a registry bound later.

        The Engine harness creates the database; the registry's checkpoint
        publisher needs that database. This breaks the ordering knot explicitly
        instead of reaching into the Engine.

    Example:
        ``new_v2_host`` creates this forwarding port before it constructs the
        registry, then binds the finished registry before any Engine tick.
    """

    def __init__(self) -> None:
        """
        Start unbound.

        Returns:
            ``None``; the registry field starts unbound.

        Example:
            Calling ``is_available`` before the host assigns the registry fails
            its explicit bound-registry assertion.
        """
        self.registry: TrustedRegistry | None = None

    def is_available(self, run: Any) -> bool:
        """Forward to the registry.

        Args:
            run: READY durable Run whose Adapter registration is being queried.

        Returns:
            The same registration-availability result the bound
            ``TrustedRegistry`` would return for that Run.

        Example:
            A READY chapter Run returns true only if its registered Adapter is
            available in the registry this host later binds.
        """
        assert self.registry is not None
        return self.registry.is_available(run)

    def target_of(self, run: Any) -> Any:
        """Forward to the registry.

        Args:
            run: Durable Run passed by the Engine admission port.

        Returns:
            The same effect-target object registered for the Run's Adapter.

        Example:
            A Tool Run is forwarded to the Tool effect target from the registry
            built for this host.
        """
        assert self.registry is not None
        return self.registry.target_of(run)

    def remote_stop_target_of(self, run: Any) -> Any:
        """Forward a remote-stop target lookup to the trusted registry.

        Args:
            run: Durable Run whose registered remote-stop target is requested.

        Returns:
            The same remote-stop target object (or absence) returned by the
            bound ``TrustedRegistry`` for this Run.

        Example:
            A confirmable Service Run forwards its remote-stop target lookup to
            the trusted registry after that registry is bound.
        """
        assert self.registry is not None
        return self.registry.remote_stop_target_of(run)


def new_v2_host(directory: Path, *extra: AdapterRegistration, world: V2World | None = None,
                tool_resolver: Any = None) -> V2Host:
    """Build a v2 host on a fresh database holding both control and session tables.

    Args:
        directory: Temporary directory for the fresh SQLite control database,
            usually ``tmp_path`` from a test fixture.
        *extra: Optional additional trusted Adapter registrations for a focused
            registry test.
        world: Business fakes injected into the Adapters; omitted to create a
            default ``V2World`` with its own scripted collaborators.
        tool_resolver: Optional resolver used by the Tool Adapter; omitted to
            resolve every parent through ``world.tool_runtime``. Real-Tool tests
            pass a resolver wrapping the production ToolRuntime.

    Returns:
        ``V2Host`` with a fresh Engine harness, shared Session/continuation
        database, trusted v2 registry, and in-process Worker backend.

    Example:
        ``host = new_v2_host(tmp_path)`` creates the real control plane with
        scripted Agents and Tools; a test then uses ``host.turn_agent`` and
        ``host.work`` to cross the same Worker gates as production.
    """
    fakes = world or V2World()
    forward = _RegistryForward()
    harness = new_engine_harness(
        directory, session_ids=(), adapters=forward, effect_targets=forward
    )
    sessions = SessionStore(harness.database.path)
    sessions.create_session(
        session_id=SESSION, principal_id=PRINCIPAL, project_id="project", workspace_id="workspace"
    )
    continuations = AgentContinuationStore(sessions)
    forward.registry = build_v2_registry(
        V2Dependencies(
            agent_factory=fakes.agents,
            subagent_factory=_NoSubAgents(),
            runner=fakes.runner,
            tool_resolver=tool_resolver or FakeToolResolver(fakes.tool_runtime),
            sessions=fakes.sessions,
            router=fakes.router,
            service_effects=fakes.effects,
            context_appender=SessionContextAppender(),
            checkpoint_publisher=ContinuationCheckpointPublisher(continuations),
        ),
        *extra,
    )
    return V2Host(
        harness=harness, registry=forward.registry, world=fakes, continuations=continuations,
        sessions=sessions,
    )
