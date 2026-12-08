"""Manual, step-by-step TurnCoordinator walkthrough.

Run directly from the repository root:

    python main_agent/test_runtime_debug.py

Set a breakpoint in ``main()``, ``run_resume_demo()``,
``run_approval_demo()``, or ``run_service_demo()`` and inspect the store after
each call.
"""

import asyncio
import sys
import tempfile
from pathlib import Path

# When this file is launched directly, Python puts ``main_agent/`` first on
# sys.path. That would resolve ``import agent`` to ``main_agent/agent.py``
# instead of the repository-level ``agent/`` package. Pin the repository root
# first so direct execution and PyCharm debugging use normal package imports.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT_TEXT = str(REPOSITORY_ROOT)
if REPOSITORY_ROOT_TEXT in sys.path:
    sys.path.remove(REPOSITORY_ROOT_TEXT)
sys.path.insert(0, REPOSITORY_ROOT_TEXT)

from agent.agent_types import AgentInvocation, AgentResult, AgentStatus
from agent.model import Message
from main_agent.acceptance import AcceptanceSpec, CandidateEnvelope, content_digest
from main_agent.builtin_tools.control import ControlContext, SessionControlBackend
from main_agent.domain_services import CanonicalServiceRouter
from main_agent.durable_v2.testing_inprocess import close_in_process_runtimes, in_process_turn_coordinator
from main_agent.events import EventType
from main_agent.session_store import SessionStore


class DebugAgent:
    """Deterministic Agent stand-in for stepping through durable MainAgent runtime flows.

    The object implements the small invocation surface used by the coordinator. It prints calls for breakpoints and returns a configured AgentResult without contacting a model provider.

    Args:
        status: Status placed on the returned AgentResult; defaults to ``"completed"``.
        answer: Fixed result answer; defaults to ``"done"``.

    Example:
        ``agent = DebugAgent(status="completed", answer="chapter scan finished")`` makes later ``invoke`` calls return that answer.
    """

    def __init__(self, *, status: AgentStatus = "completed", answer="done"):
        """Store the fixed status and answer for this debug Agent.

        Args:
            status: Status returned by ``invoke``, normally ``"completed"`` or ``"failed"``.
            answer: Answer text returned by ``invoke``; e.g. ``"chapter scan finished"``.

        Returns:
            ``None``; initializes an empty state mapping and no error value.

        Example:
            ``agent = DebugAgent(status="completed", answer="chapter scan finished")`` sets the result used by the coordinator walkthrough.
        """
        self.status: AgentStatus = status
        self.answer = answer
        self.error = None
        self.state = {}

    def load_projection(self, projection, **kwargs):
        """Print the number of host-projected history messages for a breakpoint.

        Args:
            projection: Context projection exposing ``history_messages``; it can be the chapter/session projection prepared by the host.
            **kwargs: Compatibility fields from the Agent interface; ignored by this debug implementation.

        Returns:
            ``None`` after writing one ``agent.load_projection(history=N)`` diagnostic line to stdout.

        Example:
            If the chapter-12 projection contains three history messages, ``agent.load_projection(projection)`` prints ``agent.load_projection(history=3)``.
        """
        print(f"  agent.load_projection(history={len(projection.history_messages)})")

    def create_invocation(self, prompt, **kwargs):
        """Build a fixed-session user invocation and print the prompt for a breakpoint.

        Args:
            prompt: User message text, such as ``"继续处理第12章"``.
            **kwargs: Optional ``invocation_id``, ``mode``, and ``metadata``; defaults are ``"debug-invocation"``, ``"run"``, and an empty mapping.

        Returns:
            ``AgentInvocation`` for session ``S1`` whose message is ``Message("user", prompt)`` and whose mode/metadata come from the supplied options.

        Example:
            ``invocation = agent.create_invocation("继续处理第12章", invocation_id="debug-ch12")`` returns an invocation with ID ``debug-ch12`` and prints the prompt.
        """
        print(f"  agent.create_invocation(prompt={prompt!r})")
        return AgentInvocation(
            invocation_id=kwargs.get("invocation_id") or "debug-invocation",
            session_id="S1",
            message=Message("user", prompt),
            mode=kwargs.get("mode", "run"),
            metadata=kwargs.get("metadata") or {},
        )

    async def invoke(self, invocation, verbose=False):
        """Return the configured AgentResult without calling a model.

        Args:
            invocation: Coordinator-created AgentInvocation; this deterministic stand-in does not inspect it.
            verbose: Compatibility flag accepted by the Agent surface and ignored here.

        Returns:
            ``AgentResult`` with ``status`` and ``answer`` copied from this DebugAgent's configuration.

        Example:
            ``await DebugAgent(answer="chapter scan finished").invoke(invocation)`` returns an AgentResult with status ``"completed"`` and that answer.
        """
        print(f"  agent.invoke(status={self.status!r})")
        return AgentResult(status=self.status, answer=self.answer)


def make_store(root: Path) -> SessionStore:
    """Create a SQLite SessionStore and seed the debug session used by the walkthrough.

    Args:
        root: Directory in which ``sessions.sqlite3`` is created; use an isolated temporary directory per demo.

    Returns:
        Initialized ``SessionStore`` with session ``S1`` owned by principal ``P1``, project ``project``, and workspace ``workspace``.

    Example:
        ``store = make_store(Path(temp_directory) / "submit")`` creates the session that ``run_submit_demo`` submits a turn against.
    """
    store = SessionStore(root / "sessions.sqlite3")
    store.create_session(
        session_id="S1",
        principal_id="P1",
        project_id="project",
        workspace_id="workspace",
    )
    return store


def make_runtime(store, agent_factory, *, service_router=None):
    """Compose an in-process TurnCoordinator over a debug SessionStore.

    The in-process host keeps the supplied closure-built Agent factory runnable on
    threads; production Worker reconstruction by importable identity is not needed
    for this interactive debugger.

    Args:
        store: SessionStore already containing the ``S1`` debug session.
        agent_factory: Callable used by each turn to create its Agent; ``lambda *_: DebugAgent(answer="completed answer")`` supplies a deterministic result.
        service_router: Optional canonical service router for service-mode tasks, such as a router registering ``chapter.commit``.

    Returns:
        In-process turn coordinator exposing ``submit``, approval, and canonical-service operations over the supplied store.

    Example:
        ``runtime = make_runtime(make_store(root), lambda *_: DebugAgent(answer="completed answer"))`` creates a coordinator whose submitted turn completes with that answer.
    """
    return in_process_turn_coordinator(
        store, agent_factory=agent_factory, service_router=service_router
    )


def print_events(store, title):
    """Print the count and ordered IDs/types of session S1 events for a walkthrough breakpoint.

    Args:
        store: SessionStore whose ``events("S1")`` returns the persisted event sequence.
        title: Human-readable heading printed before the rows, e.g. ``"after submit"``.

    Returns:
        ``None``; writes the event count and each event's revision, type, turn ID, and Task ID to stdout.

    Example:
        After a submitted turn creates ``TURN_STARTED`` and ``TURN_COMPLETED``, ``print_events(store, "after submit")`` prints the event count and those durable event labels in revision order.
    """
    print(f"\n{title}; revision={len(store.events('S1'))}")
    for event in store.events("S1"):
        print(
            f"  [{event.revision:02}] {event.event_type.value} "
            f"turn={event.turn_id} task={event.task_id}"
        )


def run_submit_demo(root: Path) -> None:
    """Interactively submit a durable MainAgent turn and inspect its events.

    Args:
        root: Temporary parent directory; the demo creates its isolated store under ``root / "submit"``.

    Returns:
        ``None`` after prompting for Enter, submitting ``"继续处理"`` to session ``S1`` as turn ``T1``, printing the completion result, and listing persisted events.

    Example:
        ``run_submit_demo(Path(temp_directory))`` pauses for input, then prints the completed answer from its ``DebugAgent`` and the turn event sequence.
    """
    print("\n=== 1. submit: durable MainAgent Run -> completed Turn ===")
    store = make_store(root / "submit")
    runtime = make_runtime(store, lambda *_: DebugAgent(answer="completed answer"))

    input("Press Enter to submit a Turn...")
    result = asyncio.run(runtime.submit("S1", "继续处理", turn_id="T1"))
    print(f"submit result: {result}")
    print_events(store, "after submit")


def run_approval_demo(root: Path) -> None:
    """Interactively request approval for a submitted candidate and record the host decision.

    Args:
        root: Temporary parent directory; approval data is isolated under ``root / "approval"``.

    Returns:
        ``None`` after persisting the candidate/approval events, prompting for approval, calling ``decide_approval`` as principal ``P1``, and printing the result, Task status, and event history.

    Example:
        ``run_approval_demo(Path(temp_directory))`` creates candidate answer ``"candidate answer"`` for Task ``approval-task`` and demonstrates the exact approval ID and subsequent grant-backed decision.
    """
    print("\n=== 2. decide_approval: candidate -> approval -> grant ===")
    store = make_store(root / "approval")
    turn_id = "T-approval"
    task_id = "approval-task"

    store.append(
        "S1", EventType.USER_MESSAGE_RECEIVED,
        {"message_id": "M1", "content": "检查候选结果"},
        actor="P1", turn_id=turn_id,
    )
    store.append("S1", EventType.TURN_STARTED, {}, actor="host", turn_id=turn_id)
    store.append(
        "S1", EventType.TASK_CREATED,
        {
            "task_id": task_id, "created_turn_id": turn_id,
            "goal": "检查候选结果", "mode": "read",
            "acceptance_spec": {
                "required_outputs": ["answer"],
                "user_approval_required": True,
            },
        }, actor="host", turn_id=turn_id, task_id=task_id,
    )
    for kind, payload in (
        (EventType.TASK_READY, {}),
        (EventType.TASK_CLAIMED, {"assignee": "reader"}),
        (EventType.TASK_STARTED, {}),
    ):
        store.append("S1", kind, payload, actor="host", turn_id=turn_id, task_id=task_id)

    spec = AcceptanceSpec.from_dict(store.load_state("S1").tasks[task_id].acceptance_spec)
    candidate = CandidateEnvelope(
        task_id=task_id,
        task_brief_digest="brief-digest",
        acceptance_spec_digest=spec.digest,
        result={"answer": "candidate answer"},
    )
    store.append(
        "S1", EventType.TASK_CANDIDATE_SUBMITTED,
        {"candidate": candidate.to_dict(), "candidate_digest": candidate.digest},
        actor="host", turn_id=turn_id, task_id=task_id,
    )
    control = SessionControlBackend(store, ControlContext("S1", turn_id))

    input("Press Enter to request approval for the exact candidate...")
    approval = control.task_request_approval(task_id)
    approval_id = approval["approval_id"]
    print(f"candidate digest: {candidate.digest}")
    print(f"approval id: {approval_id}")
    print_events(store, "after approval request")

    input("Press Enter to approve and create a grant...")
    runtime = make_runtime(store, lambda *_: DebugAgent())
    result = asyncio.run(runtime.decide_approval(
        "S1", approval_id, approved=True, decided_by="P1",
    ))
    print(f"decision result: {result}")
    print(f"task status: {store.load_state('S1').tasks[task_id].status.value}")
    print_events(store, "after approval decision")


def run_service_demo(root: Path) -> None:
    """Interactively prepare, accept, and execute a canonical chapter-commit service Task.

    Args:
        root: Temporary parent directory; service data is isolated under ``root / "service"``.

    Returns:
        ``None`` after the demo records the chapter request as a Task candidate, verifies and accepts it, executes ``chapter.commit``, and prints the service result, Task status, and durable events.

    Example:
        The demo sends ``{"chapter": 1, "draft_digest": "draft-1"}``; its registered service returns ``{"status": "finalized", "chapter": 1}`` after acceptance.
    """
    print("\n=== 3. execute_service: ready Task -> service -> candidate ===")
    store = make_store(root / "service")
    turn_id = "T-service"
    task_id = "service-task"

    store.append(
        "S1", EventType.USER_MESSAGE_RECEIVED,
        {"message_id": "M2", "content": "提交章节"},
        actor="P1", turn_id=turn_id,
    )
    store.append("S1", EventType.TURN_STARTED, {}, actor="host", turn_id=turn_id)
    store.append(
        "S1", EventType.TASK_CREATED,
        {
            "task_id": task_id, "created_turn_id": turn_id,
            "goal": "提交章节", "mode": "service",
            "idempotency_key": "chapter:S1:1",
        }, actor="host", turn_id=turn_id, task_id=task_id,
    )
    store.append("S1", EventType.TASK_READY, {}, actor="host", turn_id=turn_id, task_id=task_id)

    def chapter_commit(request, *, idempotency_key):
        """Debug canonical service handler that echoes the chapter number as a finalized result.

        Args:
            request: Service payload containing integer ``chapter`` and its draft digest; this walkthrough uses ``{"chapter": 1, "draft_digest": "draft-1"}``.
            idempotency_key: Stable key supplied by the canonical service runtime, such as ``"chapter:S1:1"``.

        Returns:
            Mapping ``{"status": "finalized", "chapter": request["chapter"]}``; the walkthrough request yields chapter 1.

        Example:
            ``chapter_commit({"chapter": 12, "draft_digest": "draft-12"}, idempotency_key="chapter:S1:12")`` returns ``{"status": "finalized", "chapter": 12}`` and prints the request/key.
        """
        print(f"  canonical service called: request={request}")
        print(f"  canonical service idempotency_key={idempotency_key}")
        return {"status": "finalized", "chapter": request["chapter"]}

    runtime = make_runtime(
        store,
        lambda *_: DebugAgent(),
        service_router=CanonicalServiceRouter({"chapter.commit": chapter_commit}),
    )
    request = {"chapter": 1, "draft_digest": "draft-1"}

    input("Press Enter to prepare the canonical service request candidate...")
    prepared = asyncio.run(runtime.prepare_service(
        "S1", task_id, "chapter.commit", request,
        request_digest=content_digest(request),
    ))
    print(f"service request candidate: {prepared}")
    control = SessionControlBackend(store, ControlContext("S1", turn_id))
    task = store.load_state("S1").tasks[task_id]
    report = control.task_verify(task_id)
    control.task_decide(
        task_id, "accept", "debug request accepted",
        task.acceptance_spec_digest, str(task.candidate_digest),
        report["harness_report_digest"],
    )
    input("Press Enter to execute the accepted canonical request...")
    result = asyncio.run(runtime.execute_service("S1", task_id))
    print(f"service result: {result}")
    print(f"task status: {store.load_state('S1').tasks[task_id].status.value}")
    print_events(store, "after service")


def main() -> None:
    """Run the three interactive runtime walkthroughs using separate temporary stores.

    Returns:
        ``None`` after submit, approval, and service demos finish and in-process runtimes are closed in ``finally``; temporary SQLite files are cleaned up with Windows cleanup failures ignored.

    Example:
        Running ``python -m main_agent.runtime_debug`` calls ``main()`` and prompts before each submit, approval, and service transition.
    """
    print("TurnCoordinator manual debug walkthrough")
    print("Each scenario uses a separate temporary SQLite SessionStore.")
    # SQLite/WAL files can remain briefly locked by Windows after the last
    # operation; cleanup failure should not hide the walkthrough result.
    with tempfile.TemporaryDirectory(
        prefix="main-agent-runtime-debug-",
        ignore_cleanup_errors=True,
    ) as directory:
        root = Path(directory)
        try:
            run_submit_demo(root)
            run_approval_demo(root)
            run_service_demo(root)
        finally:
            close_in_process_runtimes()
    print("\nDone.")


if __name__ == "__main__":
    main()
