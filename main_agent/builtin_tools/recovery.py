"""Registration-owned verification adapters for built-in tools."""

from dataclasses import asdict, dataclass
from typing import Any, Callable
from typing import Protocol
from agent.run_state import content_digest
from agent.tool_effects import EffectVerification, VerificationState
from main_agent.models import record_to_dict
from agent.tools import ToolResult
from main_agent.tool_effect_results import verified_tool_result
from main_agent.session_mutation_receipts import (
    SessionMutationReceipt, mutation_receipt_arguments, verify_mutation_receipt,
)


def task_call_arguments(arguments, context):
    """Assign a stable Task ID at the trusted dispatch boundary, not in the model."""
    return {**arguments, "task_id": arguments.get("task_id") or
            "task-call-" + content_digest({"run_id": context.run_id, "tool_call_id": context.tool_call_id})[:32]}


class SessionEffectReads(Protocol):
    """Read-only application evidence; verification never invokes a mutation."""
    def load_state(self, session_id: str) -> Any: ...
    def events(self, session_id: str, *, after_revision: int = 0, turn_id: str | None = None,
               task_id: str | None = None) -> Any: ...


@dataclass(frozen=True)
class SessionOperationVerifier:
    """Observe fixed Task/Agent operations through their existing event journal.

    Only a matching durable completion marker proves DONE. Intermediate progress
    is UNKNOWN; an unchanged relevant event suffix proves NOT_DONE. Read-only
    evidence does not re-run acceptance, spawn or chapter preparation.
    """
    operation: str
    reader: SessionEffectReads
    session_id: str
    decision_planner: Callable | None = None
    human_review: bool = False

    def prepare(self, arguments, context):
        if self.operation in {'task.update', 'task.cancel'}:
            receipt = mutation_receipt_arguments(arguments, context)['_receipt']
            return {'receipt': asdict(receipt), 'task_id': arguments['task_id']}
        args = task_call_arguments(arguments, context) if self.operation == "task.create" else dict(arguments)
        state = self.reader.load_state(self.session_id)
        snapshot = {"operation": self.operation, "session_id": self.session_id, "arguments": args,
                "before_revision": state.session.event_revision,
                "before_tasks": list(state.tasks), "run_id": context.run_id,
                "before": record_to_dict(state.tasks[args["task_id"]]) if args.get("task_id") in state.tasks else None,
                "expected": {"task_id": args.get("task_id"), "candidate_digest": args.get("candidate_digest"),
                             "definition_id": args.get("definition_id"), "decision": args.get("decision")}}
        if self.operation == "task.decide":
            if self.decision_planner is None:
                raise ValueError("Task decision verification requires its atomic write planner")
            plan = self.decision_planner(**args)
            snapshot["expected_events"] = [{"event_id": draft.event_id, "payload": dict(draft.payload),
                                           "event_type": draft.event_type.value} for draft in plan.drafts]
            snapshot["response"] = dict(plan.response)
        return snapshot

    def verify(self, snapshot):
        if self.operation in {'task.update', 'task.cancel'}:
            return verify_mutation_receipt(
                self.reader, self.session_id,
                SessionMutationReceipt(**snapshot['receipt']), snapshot['task_id'],
            )
        state = self.reader.load_state(self.session_id)
        args = snapshot["arguments"]
        events = tuple(self.reader.events(self.session_id, after_revision=snapshot["before_revision"]))
        target = args.get("task_id")
        relevant = [event for event in events if (target is not None and event.task_id == target)
                    or event.agent_run_id == snapshot["run_id"]]
        if self.operation.startswith("chapter."):
            relevant = list(events)
        if self.operation == "task.create":
            task = state.tasks.get(target)
            matches = [event for event in events if event.event_type.value == "TaskCreated" and event.task_id == target
                       and event.agent_run_id == snapshot["run_id"]]
            if task is not None and matches and task.goal == args["goal"] and task.mode.value == args.get("mode", "read"):
                return EffectVerification(VerificationState.DONE, {"task": record_to_dict(task), "revision": matches[0].revision})
        elif self.operation == "task.request_approval":
            task = state.tasks.get(target)
            approvals = [approval for approval in state.approvals.values() if approval.task_id == target
                         and task is not None and approval.identity.subject_digest == task.candidate_digest]
            if approvals and task is not None:
                approval = approvals[-1]
                response = {"approval_id": approval.approval_id,
                    "status": approval.status.value, "candidate_digest": task.candidate_digest}
                if self.human_review and approval.status.value == 'pending':
                    return EffectVerification(VerificationState.DONE, verified_tool_result(ToolResult(status='paused',
                        data={'human_review': {'approval_id': approval.approval_id,
                            'candidate_digest': task.candidate_digest, 'task_id': target}})))
                return EffectVerification(VerificationState.DONE, response)
        elif self.operation == "task.decide":
            by_id = {event.event_id: event for event in events}
            expected = snapshot["expected_events"]
            if all(item["event_id"] in by_id and by_id[item["event_id"]].event_type.value == item["event_type"]
                   and content_digest(dict(by_id[item["event_id"]].payload)) == content_digest(item["payload"]) for item in expected):
                return EffectVerification(VerificationState.DONE, {**snapshot["response"], "task": record_to_dict(state.tasks[target])})
        elif self.operation in {"agent.spawn", "chapter.draft.start"}:
            runs = [run for run in state.agent_runs.values() if run.task_id == target] if target else []
            # New chapter Tasks have host-owned origin/progress records. A Task
            # creation alone never proves its producer was started.
            if self.operation == "chapter.draft.start":
                created = {event.task_id for event in events if event.event_type.value == "TaskCreated"
                           and event.agent_run_id == snapshot["run_id"]}
                runs = [run for run in state.agent_runs.values() if run.task_id in created]
            started = {event.agent_run_id for event in events if event.event_type.value == "AgentRunStarted"}
            completed = [run for run in runs if run.agent_run_id in started
                         and run.agent_id == args.get("definition_id", "executor")]
            if len(completed) == 1:
                run = completed[0]
                return EffectVerification(VerificationState.DONE, {"agent_run_id": run.agent_run_id,
                    "task_id": run.task_id, "status": run.status})
        # Chapter commit has several persisted preparation phases. A partial
        # phase, or unrelated/mismatched metadata, must be adjudicated as UNKNOWN.
        return EffectVerification(VerificationState.UNKNOWN if relevant else VerificationState.NOT_DONE)


@dataclass(frozen=True)
class BackendEffectVerifier:
    """Delegate to a backend's read-only intent/observation ports."""
    operation: str
    prepare_effect: Callable
    verify_effect: Callable

    def prepare(self, arguments, context):
        return self.prepare_effect(self.operation, arguments)

    def verify(self, snapshot):
        return self.verify_effect(snapshot)
