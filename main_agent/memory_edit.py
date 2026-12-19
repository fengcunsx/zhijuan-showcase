"""Host dispatch and worker composition for the memory-edit SubAgent."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256

from agent.mailbox_tools import mailbox_bindings
from agent.memory_edit_agent import MemoryEditAgent
from agent.subagents.factory import IsolatedAgent
from agent.subagents.errors import SubAgentError
from agent.subagents.models import StructuredSubAgentResult, SubAgentDefinition, SubAgentMode
from agent.tools import ToolBinding, ToolDefinition, ToolPolicy
from graphMemory.models.correction_records import MemoryEditRequest
from main_agent.builtin_tools.control import SessionControlBackend
from main_agent.events import EventType

DEFINITION_ID = "memory-edit"
HOST = "memory-edit-host"
REQUEST_ARTIFACT = "memory_edit_request"
WORLD_DIRECTORY = "read_world_directory"


def memory_edit_definition() -> SubAgentDefinition:
    """Register the resumable, domain-specific child understood by the worker factory."""
    return SubAgentDefinition(
        id=DEFINITION_ID, version="1.0.0", mode=SubAgentMode.EXECUTE,
        role="memory-editor", model="default", resumable=True, max_turns=20,
        default_capabilities=frozenset(),
        description="Investigate and repair committed novel Graph and Wiki memory within a user-authorized scope.",
        system_prompt="Use the trusted memory-edit request and report changes and unresolved issues.",
    )


def edit_brief_input(store, session_id: str, task_id: str) -> tuple[dict, ...]:
    """Load request evidence only from a Task created by the narrow edit host."""
    records = store.events(session_id, task_id=task_id)
    origin = next((event for event in records if event.event_type == EventType.TASK_CREATED), None)
    if origin is None or origin.actor != HOST:
        return ()
    return tuple(
        {key: item[key] for key in (REQUEST_ARTIFACT, "repair", WORLD_DIRECTORY) if key in item}
        for item in origin.payload["read_set"] if REQUEST_ARTIFACT in item
    )


class MemoryEditDispatch:
    """Bind current user intent and the host novel before creating a child task."""

    def __init__(self, store, context, child, novel_id: str,
                 list_worlds: Callable[[], Sequence[Mapping]]):
        self.store, self.context, self.child, self.novel_id = store, context, child, novel_id
        self.list_worlds = list_worlds

    def binding(self) -> ToolBinding:
        """Expose the sole entry point that creates trusted memory-edit requests."""
        return ToolBinding(
            capability_id="memory.edit.start",
            definition=ToolDefinition(name="memory_edit_start", description=(
                "Dispatch the registered memory-edit SubAgent to investigate or repair committed Graph/Wiki memory. "
                "Set repair=true only when the user explicitly asked to change memory. "
                "Quote that user's wording exactly. Set the relevant read chapters, authorized write chapters, UIDs, "
                "and Wiki item IDs. active_world_ids identifies the worlds involved in the task. "
                "The host supplies the novel's readable worlds. A repair defaults to writing only the primary world; "
                "for a multi-world repair explicitly list write_world_ids among the involved worlds. "
                "Canonical entity names, summaries and aliases belong to the novel-wide identity. "
                "For an explicitly requested correction to those fields, set allow_novel_writes=true "
                "and still keep the authorized UIDs and chapters narrow. "
                "An entity merge is novel-wide and all affected worlds require write scope. "
                "The child can ask via mailbox and reports what could not be resolved. "
                "Use agent.result to read its report."
            ), input_schema=self._schema()),
            handler=self.start,
            handler_arguments=dispatch_arguments,
            policy=ToolPolicy(
                possible_effects=frozenset({"metadata"}), resource_domains=frozenset({"session"}),
                default_risk="low", reversibility="not_applicable", idempotency="conditional",
            ),
            provider="memory_edit_host",
        )

    @staticmethod
    def _schema() -> dict:
        strings = {"type": "array", "uniqueItems": True, "maxItems": 32,
                   "items": {"type": "string", "minLength": 1}}
        chapters = {"type": "array", "uniqueItems": True, "maxItems": 8,
                    "items": {"type": "integer", "minimum": 1}}
        return {"type": "object", "additionalProperties": False, "properties": {
            "goal": {"type": "string", "minLength": 1, "maxLength": 4000},
            "user_quote": {"type": "string", "minLength": 1, "maxLength": 6000},
            "repair": {"type": "boolean"},
            "correction_type": {"enum": ["extraction_error", "later_reveal", "narrative_change",
                                         "prose_revision", "reveal_sync"]},
            "primary_world_id": {"type": "string", "minLength": 1},
            **{key: strings for key in ("active_world_ids", "write_world_ids", "allowed_uids", "allowed_wiki_items")},
            **{key: chapters for key in ("read_chapters", "allowed_chapters")},
            "allow_creates": {"type": "boolean"},
            "allow_novel_writes": {"type": "boolean", "description":
                "Authorize the requested novel-wide entity identity fields, including summary, name, and aliases."},
        }, "required": ["goal", "user_quote", "repair"]}

    async def start(self, goal, user_quote, repair, *, correction_type="extraction_error",
                    primary_world_id=None, active_world_ids=None, write_world_ids=None,
                    allowed_uids=(), read_chapters=None, allowed_chapters=(), allowed_wiki_items=(),
                    allow_creates=False, allow_novel_writes=False, _call_id="", _run_id="") -> dict:
        """Create or replay the user-bound Task, then use the standard SubAgent spawn."""
        state = self.store.load_state(self.context.session_id)
        turn = state.turns.get(self.context.turn_id)
        source = state.messages.get(turn.user_message_id) if turn and turn.user_message_id else None
        if not source or source.role != "user" or not user_quote.strip() or user_quote not in source.content:
            raise ValueError("memory-edit dispatch requires an exact quote from this turn's user request")
        if state.session.novel_id and state.session.novel_id != self.novel_id:
            raise ValueError("the current session belongs to a different novel")
        if not _call_id or not _run_id:
            raise ValueError("memory-edit dispatch requires the authenticated run and tool call")
        primary = primary_world_id or state.session.primary_world_id or "W0"
        worlds = tuple(active_world_ids) if active_world_ids is not None else (primary,)
        write_worlds = tuple(write_world_ids) if write_world_ids is not None else (primary,)
        identity = f"{_run_id}:{_call_id}"
        task_id = "memory-edit-" + sha256(identity.encode()).hexdigest()[:24]
        saved = edit_brief_input(self.store, self.context.session_id, task_id)
        if saved:
            directory = saved[0].get(WORLD_DIRECTORY, ())
            readable = saved[0][REQUEST_ARTIFACT].get("read_world_ids")
            if readable is None and write_world_ids is None:
                write_worlds = worlds
        else:
            directory = await self._read_world_directory()
            readable = tuple(item["world_id"] for item in directory)
        request = MemoryEditRequest(
            self.novel_id, goal + "\n用户原话：" + user_quote, correction_type,
            primary_world_id=primary, active_world_ids=worlds,
            target_uids=tuple(allowed_uids), allowed_uids=tuple(allowed_uids),
            allowed_chapters=tuple(allowed_chapters) if repair else (),
            read_chapters=tuple(read_chapters) if read_chapters is not None else tuple(allowed_chapters),
            read_world_ids=readable,
            write_world_ids=write_worlds if repair else (),
            allow_creates=repair and allow_creates, allow_novel_writes=repair and allow_novel_writes,
            affected_layers=("graph", "wiki") if repair else (),
            allowed_wiki_items=tuple(allowed_wiki_items) if repair else (),
        )
        if not saved:
            SessionControlBackend(self.store, replace(self.context, actor=HOST)).task_create(
                goal, mode="execute", task_id=task_id, idempotency_key=identity,
                read_set=[{"resource": "domain:memory_edit", REQUEST_ARTIFACT: request.to_dict(),
                           "repair": repair, WORLD_DIRECTORY: directory}],
                write_set=[{"resource": "domain:memory_edit"}] if repair else [],
            )
        elif MemoryEditRequest.from_dict(saved[0][REQUEST_ARTIFACT]) != request or saved[0]["repair"] != repair:
            raise ValueError("a replayed memory edit task changed its request")
        else:
            state = self.store.load_state(self.context.session_id)
            task = state.tasks[task_id]
            if task.current_run_id:
                return await self.child.agent_result(task.current_run_id)
            if not task.unassigned:
                return {"task_id": task_id, "status": task.status.value, "candidate_digest": task.candidate_digest}
        return await self.child.agent_spawn(task_id, DEFINITION_ID)

    async def _read_world_directory(self) -> tuple[dict[str, str], ...]:
        """Capture the host Graph's readable world IDs and labels for the whole Run."""
        worlds = await asyncio.to_thread(self.list_worlds)
        labels = {row["world_id"]: str(row.get("label") or "") for row in worlds}
        if not labels:
            labels["W0"] = ""
        return tuple({"world_id": world_id, "label": label} for world_id, label in sorted(labels.items()))


def dispatch_arguments(arguments, context) -> dict:
    """Inject the call identity from the host rather than the model's input."""
    return {**arguments, "_call_id": context.tool_call_id, "_run_id": context.run_id}


@dataclass
class MemoryEditResult:
    """Project trusted repair receipts into the existing durable child result."""

    agent: MemoryEditAgent

    @property
    def result(self) -> StructuredSubAgentResult:
        report = self.agent.edit_report()
        return StructuredSubAgentResult("memory_edit", report["summary"], report)


def create_memory_edit(provider, gateway, permission_mode, definition, brief, run_id) -> IsolatedAgent:
    """Rebuild the private runtime from the immutable host artifact in the brief."""
    artifacts = [item for item in brief.input_artifacts if REQUEST_ARTIFACT in item]
    if len(artifacts) != 1 or brief.mode != SubAgentMode.EXECUTE:
        raise SubAgentError("memory_edit_context_missing", "use memory_edit_start to dispatch memory-edit")
    artifact = artifacts[0]
    request = MemoryEditRequest.from_dict(artifact[REQUEST_ARTIFACT])
    reader, workspace, executor = provider(request)
    agent = MemoryEditAgent(
        reader, workspace, request,
        repair_executor=executor if artifact["repair"] else None,
        task_authorized=bool(artifact["repair"]), permission_mode=permission_mode,
        model_gateway=gateway(definition, brief, run_id), session_id=f"{brief.session_id}:{run_id}",
        max_iterations=min(definition.max_turns, brief.max_iterations), delegated=True,
        world_directory=tuple(artifact.get(WORLD_DIRECTORY, ())),
    )
    bindings = mailbox_bindings(child=True)
    for binding in bindings:
        agent.tool_runtime.registry.register(binding)
    profile = replace(
        agent.profile,
        default_capabilities=agent.profile.default_capabilities | frozenset(
            binding.capability_id for binding in bindings),
    )
    agent.profile = agent.tool_runtime.profile = profile
    return IsolatedAgent(agent, MemoryEditResult(agent), brief, definition)
