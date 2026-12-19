"""Chapter draft control phases over injected task, producer and storage ports."""

from __future__ import annotations

from agent.tool_effects import ToolEffectKind
from main_agent.builtin_tools.recovery import BackendEffectVerifier
from agent.tool_effects import EffectVerification, VerificationState

from dataclasses import replace
import json
from typing import Any, Callable, Mapping, Protocol

from agent.mailbox import MailboxControl
from agent.mailbox_tools import MailboxTools
from main_agent.chapter_restart import RestartCallArguments
from agent.execution import ExecutionPolicyError
from agent.subagents import TaskBrief
from agent.subagents.output_policy import OutputRetryPolicy
from agent.subagents.review import ReviewAuthority
from agent.tools import ActionAssessment, ToolBinding, ToolCallContext, ToolDefinition, ToolPolicy
from main_agent.acceptance import CandidateEnvelope, content_digest
from main_agent.chapter_draft import ChapterBrief, chapter_heading, chapter_payload, draft_spec, require_registered_worlds
from main_agent.chapter_draft_io import DraftWorkspace
from main_agent.chapter_review import ChapterReviewer
from main_agent.chapter_review_events import host_records, rejected_user_words, revision_input, soft_evidence
from main_agent.chapter_producer import CHAPTER_OUTPUT_RETRY
from main_agent.events import EventType


HOST = "chapter-draft-host"
CAPABILITY = "chapter.draft.start"
USER_TURNS = 6
USER_CHARS = 12000


class DraftEvents(Protocol):
    """Session event boundary; the store owns validation, CAS and transactions."""

    def load_state(self, session_id: str) -> Any: ...
    def events(self, session_id: str, *, after_revision: int = 0,
               turn_id: str | None = None, task_id: str | None = None) -> tuple[Any, ...]: ...
    def append(self, session_id: str, event_type: EventType | str, payload: Mapping[str, Any], *,
               actor: str, event_id: str | None = None, occurred_at: str | None = None,
               expected_revision: int | None = None, turn_id: str | None = None,
               task_id: str | None = None, agent_run_id: str | None = None,
               tool_call_id: str | None = None, correlation_id: str | None = None) -> Any: ...
    def append_many(self, session_id: str, drafts: Any, *, expected_revision: int | None = None) -> Any: ...


class DraftTasks(Protocol):
    """Existing task verification; its host-owned spec cannot be replaced here."""

    context: Any
    def task_verify(self, task_id: str) -> dict: ...


class DraftProducer(Protocol):
    """Swappable candidate producer behind the existing executor lifecycle."""

    async def agent_spawn(self, task_id: str, definition_id: str, *, _call_id: str = "") -> dict: ...
    async def agent_wait(self, agent_run_id: str, *, timeout_ms: int) -> dict: ...


class DraftReports(Protocol):
    """Content-addressed report publisher; storage and events share one owner."""

    def publish(self, content: str, *, kind: str, mime_type: str = "text/plain",
                summary: str = "", artifact_id: str | None = None,
                producer_task_id: str | None = None, scope: list[str] | None = None,
                supersedes: str | None = None) -> dict: ...


def draft_origin(store: DraftEvents, session: str, task_id: str) -> Mapping[str, Any] | None:
    """Recognize only host-created TaskCreated data, never model task goals or IDs."""
    return next((event.payload.get("chapter_draft") for event in store.events(session, task_id=task_id)
                 if event.event_type == EventType.TASK_CREATED and event.actor == HOST), None)


def apply_draft_brief(brief: TaskBrief, origin: Mapping[str, Any], revision: Mapping[str, Any] | None = None) -> TaskBrief:
    """Enforce the original host contract at every executor reconstruction.

    Args:
        brief: Scoped task projection being reconstructed for an executor.
        origin: Original host TaskCreated chapter input, including optional
            immutable recovery/review declarations.
        revision: Host-recorded interpretation for a later user revision.

    Returns:
        Immutable brief carrying the original declarations. Absent declarations
        remain absent so legacy identity digests do not change.

    Raises:
        ExecutionPolicyError: Persisted Task policy or capability fields differ
            from the host-origin record. Model-created Tasks have no such record.

        ValueError: An original declaration is malformed.

    Transactions:
        Pure projection; caller owns event reads and Run creation.
    """
    if (brief.acceptance_spec != origin["acceptance_spec"]
            or brief.required_capabilities != frozenset(origin["capabilities"])):
        raise ExecutionPolicyError("draft_contract_changed", "Chapter Tasks must retain the confirmed host template; start a new brief with chapter.draft.start")
    artifacts = tuple(origin["input_artifacts"])
    feedback = dict(brief.revision_feedback)
    if revision:
        artifacts += ({"kind": "chapter_revision", **revision},)
        feedback.update(user_words=revision["user_words"], main_agent_interpretation=revision["main_agent_interpretation"],
                        previous_candidate=revision["previous_candidate"], findings=revision["findings"])
    return replace(brief, input_artifacts=artifacts, revision_feedback=feedback,
                   capability_ceiling=frozenset(origin["capabilities"]),
                   input_revisions=origin["input_revisions"], write_resources=(),
                   output_retry_policy=(OutputRetryPolicy(**origin["output_retry_policy"])
                                        if "output_retry_policy" in origin else None),
                   review_authority=ReviewAuthority(origin['review_authority']) if 'review_authority' in origin else None)


class ChapterDraftBackend:
    """Validate → snapshot → create a fixed Task → start the injected producer.

    The binding runs after exact-argument tool approval. Its analyzer rejects
    bypass mode, so text claiming confirmation cannot authorize a draft. Human
    rejection feedback flows through the existing tool suspension mechanism.
    """

    def __init__(self, store: DraftEvents, tasks: DraftTasks, producer: DraftProducer,
                 workspace: DraftWorkspace, capabilities: frozenset[str],
                 sanitize: Callable[[str], str], permission_mode: str, reports: DraftReports,
                 reviewer: ChapterReviewer | None = None,
                 list_memory_worlds: Callable[[], Mapping[str, Any]] | None = None) -> None:
        self.store, self.tasks, self.producer = store, tasks, producer
        self.workspace, self.capabilities = workspace, capabilities
        self.sanitize, self.permission_mode = sanitize, permission_mode
        self.reports = reports
        self.reviewer = reviewer
        self.list_memory_worlds = list_memory_worlds

    def _require_no_active(self, chapter: int) -> None:
        state = self.store.load_state(self.tasks.context.session_id)
        for event in self.store.events(self.tasks.context.session_id):
            origin = event.payload.get("chapter_draft")
            if event.actor != HOST or event.event_type != EventType.TASK_CREATED or not origin:
                continue
            task = state.tasks[event.task_id]
            if origin["brief"]["chapter"] == chapter and task.status.value not in {"completed", "failed", "cancelled"}:
                running = "若 executor 仍在运行，先 agent.stop 并用 agent.wait/result 确认终态；task.cancel 不负责停止进程。" if task.current_run_id else ""
                raise ExecutionPolicyError("draft_already_active",
                    f"第 {chapter} 章已有进行中的草稿任务 {task.task_id}（修改 {task.revision_count}/3）。拒绝后请用 agent.reply(revise) 转述；大改换新用 chapter.draft.restart。如需放弃该任务改写新简报，请先用 task.cancel(task_id='{task.task_id}', reason='放弃旧简报') 取消它，再确认新简报。task.cancel 是低风险元数据操作，ask 模式不需额外审批。" + running)

    def bind_restart_mailbox(self, port: MailboxControl) -> None:
        """Bind this backend to the current fenced Worker.

        Args:
            port: Attempt-scoped mailbox command port.

        Returns:
            None after binding the restart command authority.

        Raises:
            RuntimeError: A different Attempt was already bound.

        Transactions:
            Binding opens no transaction; each command uses the injected fence.
        """
        mailbox = getattr(self, '_restart_mailbox', None)
        if mailbox is None:
            mailbox = self._restart_mailbox = MailboxTools()
        mailbox.bind(port)

    def restart_binding(self) -> ToolBinding:
        """Expose only the host-controlled replacement of a rejected chapter.

        Args:
            None: The binding uses the backend's injected dependencies.

        Returns:
            Low-risk metadata tool; the original brief approval is retained.

        Raises:
            None: Construction performs no external effects.

        Transactions:
            The verifier observes host records; execution uses event CAS and
            fenced mailbox transactions, never direct durable mutations.
        """
        return ToolBinding('chapter.draft.restart', ToolDefinition('chapter.draft.restart',
            'Replace the executor after a recorded user rejection requesting major changes or an interrupted executor released on Turn recovery. Retain the Task and confirmed brief; attach the previous prose and exact user words. Never use agent.spawn for chapters.',
            {'type': 'object', 'properties': {'task_id': {'type': 'string'},
                'reason': {'type': 'string', 'minLength': 1, 'maxLength': 1000}},
             'required': ['task_id', 'reason'], 'additionalProperties': False}),
            self.restart, ToolPolicy(possible_effects=frozenset({'metadata', 'execute'}), default_risk='low'),
            provider=HOST, handler_arguments=RestartCallArguments(self),
            effect_kind=ToolEffectKind.QUERYABLE,
            effect_verifier=BackendEffectVerifier('chapter.draft.restart', self.prepare_restart, self.verify_restart))

    def prepare_restart(self, operation, arguments):
        """Validate restart preconditions before recording a possible effect.

        Args:
            operation: Fixed restart capability name.
            arguments: Task ID and interpretation from the model.

        Returns:
            Read-only snapshot of the Task, revision and event boundary.

        Raises:
            ExecutionPolicyError: No recorded user rejection authorizes restart.

        Transactions:
            Read only; the caller owns the later effect record.
        """
        task = self._restart_task(arguments['task_id'], arguments['reason'])
        return {'task_id': task.task_id, 'revision': task.revision_count,
                'before_revision': self.store.load_state(self.tasks.context.session_id).session.event_revision}

    def verify_restart(self, snapshot):
        """Observe replacement evidence without closing or spawning anything.

        Args:
            snapshot: Exact pre-execution Task and revision binding.

        Returns:
            DONE only with a distinct started executor; partial writes remain
            UNKNOWN, and an unchanged event suffix is NOT_DONE.

        Raises:
            Exception: Read failures propagate without fabricating certainty.

        Transactions:
            Read only; effect recovery owns the enclosing decision.
        """
        session = self.tasks.context.session_id
        data = revision_input(self.store, session, snapshot['task_id'], snapshot['revision'])
        state = self.store.load_state(session)
        runs = [run for run in state.agent_runs.values() if run.task_id == snapshot['task_id'] and run.agent_id == 'executor']
        events = self.store.events(session, after_revision=snapshot['before_revision'], task_id=snapshot['task_id'])
        dispatched = any(e.event_type == EventType.TASK_DISPATCHED and e.agent_run_id == runs[-1].agent_run_id
                         for e in events if runs)
        if dispatched or (data and runs and runs[-1].agent_run_id != data.get('previous_run_id')):
            return EffectVerification(VerificationState.DONE, {'task_id': snapshot['task_id'],
                'agent_run_id': runs[-1].agent_run_id, 'revision_count': snapshot['revision'],
                'brief_confirmation_reused': True})
        return EffectVerification(VerificationState.UNKNOWN if events else VerificationState.NOT_DONE)

    def _interrupted(self, task):
        """Only an explicit host release permits restart without user rejection."""
        if not task.unassigned:
            return False
        events = self.store.events(self.tasks.context.session_id, task_id=task.task_id)
        last = next((event for event in reversed(events) if event.event_type in {
            EventType.TASK_EXECUTION_RELEASED, EventType.TASK_DISPATCHED}), None)
        return last is not None and last.payload.get("reason") == "owner_failed"

    def _restart_task(self, task_id, reason):
        session = self.tasks.context.session_id
        task = self.store.load_state(session).tasks.get(task_id)
        if (task and self._interrupted(task) and task.created_turn_id == self.tasks.context.turn_id
                and draft_origin(self.store, session, task_id) and reason.strip() and self.sanitize(reason) == reason):
            return task
        if (task is None or draft_origin(self.store, session, task_id) is None
                or not task.revision_count or task.revision_feedback.get('classification') != 'user_rejected'
                or task.status.value != 'open' or task.has_candidate):
            raise ExecutionPolicyError('draft_restart_requires_rejection',
                'Use chapter.draft.restart only after the user rejects the current candidate with major-change feedback; first request review with task.request_approval. Do not bypass the revision limit.')
        if not reason.strip() or self.sanitize(reason) != reason:
            raise ExecutionPolicyError('draft_restart_reason', 'Provide a nonempty, credential-free interpretation of the recorded user feedback.')
        if task.current_run_id and revision_input(self.store, session, task_id, task.revision_count):
            record = revision_input(self.store, session, task_id, task.revision_count)
            latest = next((run for run in reversed(tuple(self.store.load_state(session).agent_runs.values())) if run.task_id == task_id and run.agent_id == 'executor'), None)
            if not record or latest is None or record.get('previous_run_id') == latest.agent_run_id:
                raise ExecutionPolicyError('draft_restart_already_revising',
                    'The original executor is already revising. Wait for its next review request; do not replace an active revision or reset its budget.')
        rejected_user_words(self.store, session, task_id, task.revision_feedback)
        return task

    async def restart(self, task_id: str, reason: str, *, _call_id: str = '') -> dict:
        """Close the old executor and replace it on the same user revision.

        Args:
            task_id: Host-created draft with a recorded user rejection.
            reason: MainAgent's interpretation; user words are attached by host.
            _call_id: Trusted tool identity injected by the binding.

        Returns:
            New executor identity, or its replay, retaining the original brief.

        Raises:
            ExecutionPolicyError: Preconditions fail, closing is refused, or the
                old executor has not reached a terminal boundary within the wait.
            Exception: Storage or producer failures propagate with durable evidence.

        Transactions:
            Each host event owns its CAS; mailbox close answers its wait atomically.
            The engine alone advances the old Run through P5. New creation occurs
            only after the terminal boundary. Persisted input makes replay stable.
        """
        task = self._restart_task(task_id, reason)
        session = self.tasks.context.session_id
        state = self.store.load_state(session)
        latest = next((run for run in reversed(tuple(state.agent_runs.values())) if run.task_id == task_id and run.agent_id == 'executor'), None)
        data = revision_input(self.store, session, task_id, task.revision_count)
        interrupted = self._interrupted(task)
        if not interrupted and data and latest and latest.agent_run_id != data.get('previous_run_id'):
            return {'task_id': task_id, 'agent_run_id': latest.agent_run_id, 'revision_count': task.revision_count,
                    'brief_confirmation_reused': True}
        if task.revision_count:
            self._record_revision_input(task, reason)
        if not interrupted:
            await self._close_previous_executor(task, latest)
            if task.current_run_id:
                self.store.append(session, EventType.TASK_EXECUTION_RELEASED, {"reason": "replaced"},
                    actor=HOST, turn_id=self.tasks.context.turn_id, task_id=task_id, agent_run_id=task.current_run_id)
        kwargs = {"_call_id": _call_id} if _call_id else {}
        result = await self.producer.agent_spawn(task_id, 'executor', **kwargs)
        return {**result, 'revision_count': task.revision_count, 'brief_confirmation_reused': True}

    async def _close_previous_executor(self, task, latest):
        if latest is None or latest.status in {'candidate_ready', 'completed', 'failed', 'cancelled'}:
            return
        mailbox = getattr(self, '_restart_mailbox', None)
        if mailbox is None:
            raise ExecutionPolicyError('draft_restart_port_missing', 'Restart requires the host Worker mailbox port; resume through the host instead of agent.spawn.')
        closed = mailbox.command('restart_close', 'draft-restart:' + task.task_id + ':' + str(task.revision_count),
            arguments={'task_id': task.task_id, 'agent_run_id': latest.agent_run_id})
        if not closed.get('accepted'):
            raise ExecutionPolicyError('draft_restart_close_refused', closed['message'])
        boundary = await self.producer.agent_wait(latest.agent_run_id, timeout_ms=60000)
        if boundary.get('status') not in {'cancelled', 'completed', 'failed', 'candidate_ready'}:
            raise ExecutionPolicyError('draft_restart_closing', 'The old executor is still closing; inspect its status and retry chapter.draft.restart after it ends. Do not use agent.spawn.')
        self.store.append(self.tasks.context.session_id, EventType.AGENT_RUN_FINISHED,
            {'agent_run_id': latest.agent_run_id, 'status': boundary['status']}, actor=HOST,
            event_id='draft-replaced:' + latest.agent_run_id, turn_id=self.tasks.context.turn_id,
            task_id=task.task_id, agent_run_id=latest.agent_run_id)

    def binding(self) -> ToolBinding:
        """Expose intent only; unknown policy, approval and write fields fail schema validation."""
        string = {"type": "string", "minLength": 1, "maxLength": 240}
        strings = {"type": "array", "items": string, "maxItems": 8}
        fields = {"beats": {**strings, "minItems": 1}, "point_of_view": string, "tone": string,
                  "avoid": strings, "target_chars": {"type": "integer", "minimum": 200, "maximum": 20000},
                  "at_least_chars": {"type": "integer", "minimum": 200, "maximum": 20000,
                                     "description": "Explicit author minimum (至少), never infer from an approximate goal."},
                  "at_most_chars": {"type": "integer", "minimum": 200, "maximum": 20000,
                                    "description": "Explicit author maximum (不超过). For exact counts set both limits."},
                  "consult_chapters": {"type": "array", "items": {"type": "integer", "minimum": 1}, "maxItems": 8},
                  "consult_settings": strings, "consult_characters": strings,
                  "user_requirements": strings, "suggestions": strings,
                  "primary_world_id": {"type": "string", "pattern": r"^[A-Za-z0-9_.-]{1,80}$"},
                  "active_world_ids": {"type": "array", "minItems": 1, "maxItems": 8, "uniqueItems": True,
                                       "items": {"type": "string", "pattern": r"^[A-Za-z0-9_.-]{1,80}$"}},
                  "premises": {"type": "array", "items": {"type": "object", "properties": {"chapter": {"type": "integer"}, "quote": string}, "required": ["chapter", "quote"], "additionalProperties": False}},
                  "draft_references": {"type": "array", "items": {"type": "object", "properties": {"path": string, "user_quote": string}, "required": ["path", "user_quote"], "additionalProperties": False}}}
        return ToolBinding(CAPABILITY, ToolDefinition(
            name=CAPABILITY,
            description="Start the next chapter draft. user_requirements contains EXACT quotes from actual user messages; beats/suggestions are AI proposals. premises must quote committed chapter text; consult_chapters must exist in chapters/, never drafts/. draft_references requires path plus actual user_quote explicitly saying '参考未提交草稿 drafts/...md'. For graph memory, use list_worlds to choose instructions.primary_world_id and optionally active_world_ids including the primary. Omission uses W0. This scope stays with the confirmed brief. The executor waits for review after submission. Use task.request_approval to ask the user, the host relays approval automatically, use agent.reply for revision feedback. For user-requested major changes use chapter.draft.restart; never reconfirm the brief. Never use agent.spawn or task.create for this workflow. No commit.",
            input_schema={"type": "object", "properties": {"chapter": {"type": "integer", "minimum": 1, "maximum": 99999},
                          "revision_interpretation": {"type": "string", "maxLength": 1000},
                          "instructions": {"type": "object", "properties": fields, "required": ["beats", "point_of_view", "tone"], "additionalProperties": False}},
                          "required": ["chapter", "instructions"], "additionalProperties": False}),
            self.start, ToolPolicy(possible_effects=frozenset({"metadata", "execute"}),
                                  default_risk="high", analyzer=self._assess), provider=HOST,
            effect_kind=ToolEffectKind.QUERYABLE,
            effect_verifier=BackendEffectVerifier(CAPABILITY, self.prepare_effect, self.verify_effect))

    def prepare_effect(self, operation, arguments):
        """Bind observation to the exact host Task plan, without starting a child.

        Host-created Tasks do not carry the parent's agent_run_id. Their existing
        deterministic identity and immutable brief/input origin are authoritative.
        """
        brief = self._validated(arguments["chapter"], arguments["instructions"])
        inputs = self._snapshot(brief)
        confirmed = self._confirmed(brief, inputs)
        task_id = confirmed[-1].task_id if confirmed else self._task_payload(brief, inputs)["task_id"]
        state = self.store.load_state(self.tasks.context.session_id)
        return {"task_id": task_id, "brief": brief.to_dict(), "input_revision": inputs.digest,
                "before_revision": state.session.event_revision,
                "before": {"run_ids": [run.agent_run_id for run in state.agent_runs.values() if run.task_id == task_id and run.agent_id == 'executor']},
                "expected": {"task_id": task_id, "definition_id": "executor"}}

    def verify_effect(self, snapshot):
        """Prove a matching child start; partial Task creation remains UNKNOWN."""
        session = self.tasks.context.session_id
        task_id = snapshot["task_id"]
        state = self.store.load_state(session)
        origin = draft_origin(self.store, session, task_id)
        task = state.tasks.get(task_id)
        events = tuple(self.store.events(session, after_revision=snapshot["before_revision"]))
        started = {event.agent_run_id for event in events if event.event_type == EventType.AGENT_RUN_STARTED}
        runs = [run for run in state.agent_runs.values() if run.task_id == task_id
                and run.agent_id == "executor" and run.agent_run_id in started]
        if (origin is not None and task is not None and len(runs) == 1
                and content_digest(origin["brief"]) == content_digest(snapshot["brief"])
                and task.input_revision == snapshot["input_revision"]):
            run = runs[0]
            return EffectVerification(VerificationState.DONE, {"task_id": task_id, "agent_run_id": run.agent_run_id,
                "status": run.status, "brief": snapshot["brief"], "input_revision": snapshot["input_revision"],
                "message": "Existing draft executor recovered; candidate still requires exact user approval. No chapter was committed."})
        return EffectVerification(VerificationState.UNKNOWN if events else VerificationState.NOT_DONE)

    def _validated(self, chapter: int, instructions: Mapping[str, Any]) -> ChapterBrief:
        serialized = json.dumps(instructions, ensure_ascii=False)
        if self.sanitize(serialized) != serialized:
            raise ExecutionPolicyError("draft_secret_input", "Remove credentials from the chapter brief before retrying; secret values cannot be attached to executor inputs")
        instructions = dict(instructions)
        words = self._user_words()
        instructions.setdefault("user_requirements", [word["content"][:240] for word in words[-3:]])
        instructions.setdefault("consult_chapters", [number for number in self.workspace.committed_chapters() if number < chapter][-3:])
        brief = ChapterBrief.parse(chapter, instructions, self.workspace.snapshot().default_chars)
        words = (*words, *self._confirmed_user_words(brief))
        if any(not any(quote in word["content"] for word in words) for quote in brief.user_requirements):
            raise ExecutionPolicyError("draft_user_quote_unverified", "user_requirements must quote actual recent user words exactly; put AI additions in beats/suggestions")
        for reference in brief.draft_references:
            expected = "参考未提交草稿 " + reference.path
            if (expected not in reference.user_quote or any(no in reference.user_quote for no in ("不要", "禁止", "不得", "别参考", "不能"))
                    or not any(reference.user_quote in word["content"] for word in words)):
                raise ExecutionPolicyError("draft_reference_not_requested", "Only reference an uncommitted draft when the user explicitly says '参考未提交草稿 drafts/filename.md'; quote that actual request and label it uncommitted")
        self.workspace.validate_brief(brief)
        if brief.active_world_ids != ("W0",) and self.list_memory_worlds is not None:
            require_registered_worlds(brief.active_world_ids, self.list_memory_worlds()["worlds"])
        return brief

    def _confirmed_user_words(self, brief: ChapterBrief) -> tuple[Mapping[str, Any], ...]:
        """Retain original provenance after its turns leave the recent-message window.

        Only immutable host attachments for this exact brief are trusted. This
        supplies provenance, not permission: current source revisions still decide
        whether starting again reuses confirmation or requests fresh approval.
        """
        words = []
        for event in self.store.events(self.tasks.context.session_id):
            origin = event.payload.get("chapter_draft")
            if (event.event_type == EventType.TASK_CREATED and event.actor == HOST and origin
                    and content_digest(origin["brief"]) == content_digest(brief.to_dict())):
                for artifact in origin["input_artifacts"]:
                    if artifact.get("kind") == "user_words":
                        words.extend(artifact["turns"])
        return tuple(words)

    def _snapshot(self, brief: ChapterBrief):
        snapshot = self.workspace.snapshot(tuple(reference.path for reference in brief.draft_references))
        brief.bounds(snapshot.min_chars, snapshot.max_chars)
        return snapshot

    def _confirmed(self, brief, snapshot):
        state = self.store.load_state(self.tasks.context.session_id)
        matches = []
        for event in self.store.events(self.tasks.context.session_id):
            origin = event.payload.get("chapter_draft")
            if event.event_type == EventType.TASK_CREATED and event.actor == HOST and origin is not None:
                if state.tasks[event.task_id].status.value == "cancelled":
                    continue
                if content_digest(origin["brief"]) == content_digest(brief.to_dict()) and event.payload.get("input_revision") == snapshot.digest:
                    matches.append(state.tasks[event.task_id])
        return matches

    def _assess(self, arguments: dict, context: ToolCallContext) -> ActionAssessment:
        self.workspace.require_next(arguments['chapter'])
        self._require_no_active(arguments["chapter"])
        brief = self._validated(arguments["chapter"], arguments["instructions"])
        snapshot = self._snapshot(brief)
        confirmed = self._confirmed(brief, snapshot)
        if not confirmed and self.permission_mode == "bypass_permissions":
            raise ExecutionPolicyError("draft_confirmation_required", "Chapter drafting requires human brief confirmation; restart with --permission-mode ask")
        if confirmed:
            return ActionAssessment(effects=frozenset({"metadata"}), risk_level="low", reversibility="reversible",
                                    summary="Reuse the exact host-confirmed chapter brief and unchanged inputs; candidate still requires user approval",
                                    assessment_fingerprint=content_digest({"brief": brief.to_dict(), "inputs": snapshot.digest}))
        return ActionAssessment(effects=frozenset({"metadata", "execute"}), risk_level="high",
                                reversibility="reversible", summary=brief.render(snapshot.max_chars, snapshot.min_chars),
                                assessment_fingerprint=content_digest({"brief": brief.to_dict(), "inputs": snapshot.digest}))

    async def start(self, chapter: int, instructions: Mapping[str, Any], revision_interpretation: str = "") -> dict:
        """Start only after ToolRuntime consumes approval for the exact brief.

        Args:
            chapter: Target number validated by the tool analyzer and again here.
            instructions: Confirmed intent; cannot select policy or capabilities.
            revision_interpretation: MainAgent's reading of the user's recorded
                rejection; never a replacement for the original user words.

        Returns:
            Durable executor run identifiers. Candidate production and acceptance
            are separate; this entry never approves, accepts or commits a chapter.

        Raises:
            ExecutionPolicyError: Intent, secret check, or source snapshot fails.
            Exception: Event CAS or producer spawn fails; existing lifecycle owns
                failure recording. No canonical chapter write occurs.
        """
        self.workspace.require_next(chapter)
        self._require_no_active(chapter)
        brief = self._validated(chapter, instructions)
        snapshot = self._snapshot(brief)
        confirmed = self._confirmed(brief, snapshot)
        if confirmed:
            return await self._restart_or_replay(brief, snapshot, confirmed, revision_interpretation)
        payload = self._task_payload(brief, snapshot)
        context = self.tasks.context
        self.store.append(context.session_id, EventType.TASK_CREATED, payload, actor=HOST,
                          turn_id=context.turn_id, task_id=payload["task_id"],
                          event_id=f"draft-created:{context.session_id}:{payload['task_id']}")
        task = self.store.load_state(context.session_id).tasks[payload["task_id"]]
        if not task.unassigned:
            runs = self.store.load_state(context.session_id).agent_runs.values()
            existing = next((run for run in runs if run.task_id == task.task_id and run.agent_id == "executor"), None)
            if existing is not None:
                return {"task_id": task.task_id, "agent_run_id": existing.agent_run_id, "status": existing.status}
            raise ExecutionPolicyError("draft_already_started", "This brief already has a Task; inspect task.get and resume its existing run instead of starting another")
        result = await self.producer.agent_spawn(payload["task_id"], "executor")
        return {**result, "brief": brief.to_dict(), "input_revision": snapshot.digest,
                "message": "Drafting only; poll agent.wait/result for the candidate and host hard checks. User approval of the exact candidate is still required. No chapter was committed."}

    async def _restart_or_replay(self, brief, snapshot, confirmed, interpretation=""):
        context = self.tasks.context
        state = self.store.load_state(context.session_id)
        task = confirmed[-1]
        runs = [run for run in state.agent_runs.values() if run.task_id == task.task_id and run.agent_id == "executor"]
        latest = runs[-1] if runs else None
        if task.revision_count:
            raise ExecutionPolicyError('draft_revision_use_reply',
                'Use agent.reply(revise) to revise in the original executor, or chapter.draft.restart for a recorded user request for major changes; do not call chapter.draft.start again.')
        if latest is not None and latest.status not in {"failed", "cancelled"} and task.status.value != "failed":
            return {"task_id": task.task_id, "agent_run_id": latest.agent_run_id, "status": latest.status}
        raise ExecutionPolicyError('draft_producer_paused',
            '当前草稿执行已失败；请查看 task.get 的宿主原因。子 Run 内重做预算已用尽或执行不可重做；保留任务，由用户决定下一步。')

    def _record_revision_input(self, task, interpretation):
        context = self.tasks.context
        if revision_input(self.store, context.session_id, task.task_id, task.revision_count):
            return
        if not interpretation.strip():
            raise ExecutionPolicyError("draft_revision_reading_required", "请在 chapter.draft.start 的 revision_interpretation 中说明你对用户拒绝意见的理解；用户原话由宿主附上，不要改简报。")
        if self.sanitize(interpretation) != interpretation:
            raise ExecutionPolicyError("draft_secret_revision", "Remove credentials from revision interpretation; no secret value was attached")
        events = self.store.events(context.session_id, task_id=task.task_id)
        previous = [event.payload["candidate"] for event in events if event.event_type == EventType.TASK_CANDIDATE_SUBMITTED][-1]
        reports = host_records(self.store, context.session_id, task.task_id, "chapter-draft-review")
        latest = next((run for run in reversed(tuple(self.store.load_state(context.session_id).agent_runs.values())) if run.task_id == task.task_id and run.agent_id == "executor"), None)
        data = {"previous_run_id": latest.agent_run_id if latest else None, "revision_count": task.revision_count,
                "user_words": rejected_user_words(self.store, context.session_id, task.task_id, task.revision_feedback),
                "revision_reason": task.revision_feedback["reason"],
                "main_agent_interpretation": interpretation, "previous_candidate": previous,
                "findings": reports[-1]["report"]["checks"] if reports else []}
        if self.sanitize(json.dumps(data, ensure_ascii=False)) != json.dumps(data, ensure_ascii=False):
            raise ExecutionPolicyError("draft_secret_revision", "Revision inputs contain credentials; start a clean conversation")
        self._publish_record(task.task_id, "chapter-draft-revision", data, str(task.revision_count))

    def _user_words(self) -> tuple[dict[str, Any], ...]:
        context = self.tasks.context
        turns = [e for e in self.store.events(context.session_id) if e.event_type == EventType.USER_MESSAGE_RECEIVED][-USER_TURNS:]
        result: list[dict[str, Any]] = []
        remaining = USER_CHARS
        for event in reversed(turns):
            original = str(event.payload.get("content", ""))
            if self.sanitize(original) != original:
                raise ExecutionPolicyError("draft_secret_input", "Recent user turns contain credentials; start a clean design conversation without secrets before drafting")
            excerpt = original[:min(4000, remaining)]
            if excerpt:
                result.append({"event_id": event.event_id, "content": excerpt, "truncated": excerpt != original})
                remaining -= len(excerpt)
        return tuple(reversed(result))

    def _task_payload(self, brief, snapshot) -> dict:
        context = self.tasks.context
        spec = draft_spec(brief, snapshot.max_chars, snapshot.min_chars)
        artifacts = ({"kind": "chapter_brief", "content": brief.to_dict()},
                     {"kind": "user_words", "turns": self._user_words(), "max_turns": USER_TURNS, "max_chars": USER_CHARS})
        writing_time = self.reviewer.writing_context(brief.chapter) if self.reviewer else self.workspace.story_anchor(brief.chapter).context("未提供系统日期")
        artifacts += ({"kind": "writing_time", **writing_time},)
        identity = {"review_authority": 'user', "brief": brief.to_dict(), "inputs": snapshot.revisions, "artifacts": artifacts,
                    "turn": context.turn_id}
        task_id = "chapter-draft-" + content_digest(identity)[:24]
        goal = ("Draft the confirmed chapter using source reads; attached brief is intent, not fact. "
                "Read the requested committed chapters first with workspace_read_chapter, batching independent reads; "
                "finish essential source reads in the first two model iterations, then draft and submit. "
                "Do not spend the finite work budget inventorying every directory or memory source. "
                "Only host results count as effects; use only registered read tools. Return a candidate through "
                "subagent.submit_result with payload containing changes:[], checks:[], chapter (integer), title, text (plain prose), "
                "summary and next_plan (strings). Revision feedback overrides earlier intent where the user requests a change; "
                "revise the attached previous candidate, preserve user_words verbatim, and distinguish MainAgent interpretation. "
                "Do not write files, approve, commit, or invent hashes.\n" + brief.render(snapshot.max_chars, snapshot.min_chars)
                + "\n最近揭示的故事日期与系统日期（不可混用）：" + json.dumps(writing_time, ensure_ascii=False))
        return {"task_id": task_id, "created_turn_id": context.turn_id, "goal": goal, "mode": "execute",
                "required_capabilities": sorted(self.capabilities), "read_set": [{"resource": scope} for scope in self.workspace.read_scopes(tuple(reference.path for reference in brief.draft_references))],
                "write_set": [], "input_revision": snapshot.digest, "idempotency_key": task_id,
                "acceptance_spec": spec.to_dict(), "chapter_draft": {
                    "brief": brief.to_dict(), "input_revisions": snapshot.revisions, "input_artifacts": artifacts,
                    "capabilities": sorted(self.capabilities), "acceptance_spec": spec.to_dict(),
                    "output_retry_policy": CHAPTER_OUTPUT_RETRY.to_dict(), "review_authority": 'user'}}

    async def inspect_candidate(self, task_id: str) -> dict:
        """Run a once-per-digest advisory review, then project the checked candidate.

        The durable tool caller owns execution/recovery. A persisted start marker
        without an outcome is reported interrupted on replay, never starts another
        check. A check itself permits the one user-authorized format repair call.
        This entry does not decide or approve the candidate.
        """
        context = self.tasks.context
        origin = draft_origin(self.store, context.session_id, task_id)
        task = self.store.load_state(context.session_id).tasks[task_id]
        if origin is None or not task.candidate or not task.has_candidate:
            return {}
        if self.reviewer and soft_evidence(self.store, context.session_id, task_id, task.candidate_digest) is None:
            await self._evaluate_soft(task, origin)
        return self.materialize(task_id)

    async def _evaluate_soft(self, task, origin):
        context = self.tasks.context
        started = host_records(self.store, context.session_id, task.task_id, "chapter-draft-soft-start")
        if any(record["candidate_digest"] == task.candidate_digest for record in started):
            result = {"candidate_digest": task.candidate_digest, "status": "failed", "passed": False,
                      "error_code": "soft_interrupted", "findings": [], "message": "上次软检查中断，结果未知；未自动重试或当作通过。"}
        else:
            self._publish_record(task.task_id, "chapter-draft-soft-start", {"candidate_digest": task.candidate_digest}, task.candidate_digest)
            candidate = CandidateEnvelope(**dict(task.candidate))
            assert self.reviewer is not None
            words = next((item["turns"] for item in origin.get("input_artifacts", ())
                          if item.get("kind") == "user_words"), ())
            revision = revision_input(self.store, context.session_id, task.task_id, task.revision_count) or {}
            intent = {**origin["brief"], "author_turns": words,
                      "revision_words": revision.get("user_words", ""),
                      "revision_feedback": dict(task.revision_feedback or {})}
            result = await self.reviewer.evaluate(chapter_payload(candidate), intent, candidate.digest)
        self._publish_record(task.task_id, "chapter-draft-soft", result, task.candidate_digest)

    def _publish_record(self, task_id: str, kind: str, data: Mapping[str, Any], identity: str) -> None:
        text = json.dumps(data, ensure_ascii=False)
        identifier = kind + "-" + content_digest({"task": task_id, "id": identity})[:24]
        summary = text
        if len(text) > 1800:
            chunks = [text[index:index + 700] for index in range(0, len(text), 700)]
            for index, chunk in enumerate(chunks):
                part = json.dumps({"text": chunk}, ensure_ascii=False)
                self.reports.publish(part, kind="chapter-record-part", mime_type="application/json", summary=part,
                                     artifact_id=f"{identifier}-part-{index}", producer_task_id=task_id, scope=[task_id])
            summary = json.dumps({"record_format": "chapter-record-v1", "part_count": len(chunks),
                                  "data_digest": content_digest(data)})
        self.reports.publish(text, kind=kind, mime_type="application/json", summary=summary,
                             artifact_id=identifier,
                             producer_task_id=task_id, scope=[task_id])

    def materialize(self, task_id: str) -> dict:
        """Write a readable copy from the persisted candidate and return host checks.

        The copy is a projection, never an approval or canonical source. Malformed
        payloads return findings without writing. Replaying regenerates the same
        path from the exact persisted candidate, not model-supplied filenames.
        """
        context = self.tasks.context
        origin = draft_origin(self.store, context.session_id, task_id)
        if origin is None:
            return {}
        task = self.store.load_state(context.session_id).tasks[task_id]
        if not task.candidate or not task.has_candidate:
            return {}
        candidate = CandidateEnvelope(**dict(task.candidate))
        result = self.tasks.task_verify(task_id)
        payload = chapter_payload(candidate)
        if all(isinstance(payload.get(key), str) and payload[key].strip() for key in ("title", "text")):
            content = chapter_heading(origin['brief']['chapter'], payload['title']) + f"\n\n{payload['text']}\n"
            if self.sanitize(content) != content:
                raise ExecutionPolicyError("draft_secret_output", "Candidate contains credentials; remove secrets before generating a readable copy")
            result["readable_copy"] = self.workspace.write_copy(origin["brief"]["chapter"], content)
        result["review"] = {"title": payload.get("title", ""), "summary": payload.get("summary", ""),
                            "beats": origin["brief"]["beats"], "revision_count": task.revision_count,
                            "writing_time": next((item for item in origin["input_artifacts"] if item["kind"] == "writing_time"), {})}
        result["chapter"] = origin["brief"]["chapter"]
        result["revision_instructions"] = {key: value for key, value in origin["brief"].items() if key != "chapter"}
        self._publish_record(task_id, "chapter-draft-review", result, candidate.digest)
        self._record_projection(task_id, candidate.digest, result)
        return result

    def _record_projection(self, task_id: str, digest: str, result: dict) -> None:
        context = self.tasks.context
        identifier = "draft-check-" + content_digest({"task": task_id, "candidate": digest, "report": result})[:32]
        receipt = result.get("readable_copy", {})
        checks = [check for check in result["report"]["checks"] if check["mandatory"]]
        failures = [finding for item in checks if item.get("hard_passed") is False
                    for finding in item.get("findings", ())]
        summary = (("未通过硬检查：" + "；".join(failures) + "；三轮改正已用尽，交由用户审阅。\n" if failures else "")
                   + "宿主硬检查：" + ("通过" if result["report"]["mandatory_passed"] and not failures else "未通过")
                   + "；候选尚未审批。\n"
                   + "\n".join(f"{item['check_id']}: {'PASS' if item.get('hard_passed', item['passed']) else 'FAIL'} "
                               + "; ".join(item.get("findings", ())) for item in checks)
                   + f"\n可读副本：{receipt.get('path', '未生成（候选正文或标题无效）')}\n完整报告：{identifier}")
        self.reports.publish(json.dumps(result, ensure_ascii=False), kind="chapter-draft-check",
                             mime_type="application/json", artifact_id=identifier, summary=summary,
                             producer_task_id=task_id, scope=[task_id])
