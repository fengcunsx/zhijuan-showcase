"""Host-only construction and authorization of canonical chapter service requests."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from agent.execution import ExecutionPolicyError
from agent.tools import ActionAssessment, ToolBinding, ToolDefinition, ToolPolicy
from main_agent.acceptance import AcceptanceSpec, CandidateEnvelope, content_digest
from main_agent.chapter_draft import chapter_payload
from main_agent.chapter_draft_backend import DraftEvents, DraftTasks, draft_origin
from main_agent.events import EventType, SessionEventDraft

HOST = "chapter-commit-host"
CAPABILITY = "chapter.commit.request"


def commit_execution_key(request_digest: str, attempt: int) -> str:
    """Identify one host execution, leaving the approved business request intact."""
    return f"chapter-commit:{request_digest}:{attempt}"


def _commit_task_id(request_digest: str, attempt: int) -> str:
    """Share the exact intended Task identity between observation and creation."""
    return "chapter-commit-" + request_digest[:24] + f"-{attempt}"


class ServicePreparation(Protocol):
    """Prepare metadata only; the existing service coordinator owns execution."""

    async def prepare_service(self, session_id: str, task_id: str, service_id: str,
                              request: dict[str, Any], *, request_digest: str) -> dict: ...


class ChapterLocation(Protocol):
    """Resolve the containing canonical volume without model-supplied overrides."""

    def commit_volume(self, chapter: int) -> int: ...
    def require_commit(self, data: Mapping[str, Any]) -> None: ...


class CommitTasks(DraftTasks, Protocol):
    """Host acceptance port; callers supply all exact Harness bindings."""

    def task_decide(self, task_id: str, decision: str, reason: str,
                    acceptance_spec_digest: str, candidate_digest: str,
                    harness_report_digest: str) -> dict: ...


@dataclass(frozen=True)
class AcceptedChapter:
    """Exactly approved chapter content and its immutable brief scope.

    ``approved_brief`` is copied from the host's immutable draft origin.  It is
    carried into MemoryAgent context for interpretation only; it does not grant
    the model a new approval or a way to alter the chapter request.
    """

    session_id: str
    task_id: str
    digest: str
    novel_id: str
    chapter: int
    payload: Mapping[str, Any]
    primary_world_id: str = "W0"
    active_world_ids: tuple[str, ...] = ("W0",)
    approved_brief: Mapping[str, Any] = field(default_factory=dict)

    def request(self, volume: int) -> dict[str, Any]:
        """Bind scope and approved derivation; all other derived projections stay empty."""
        return {"session_id": self.session_id, "draft_task_id": self.task_id, "candidate_digest": self.digest,
                "chapter_request": {"novel_id": self.novel_id, "chapter": self.chapter, "volume": volume,
                    "title": self.payload["title"], "text": self.payload["text"], "primary_world_id": self.primary_world_id,
                    "active_world_ids": list(self.active_world_ids), "approved": True,
                    "approved_brief": dict(self.approved_brief),
                    "derivation": {"summary": self.payload["summary"], "next_plan": self.payload["next_plan"],
                        "entities": [], "storylines_touched": [], "storyline_updates": [],
                        "foreshadow_add": [], "foreshadow_pay": [], "foreshadow_abandon": []}}}


def accepted_chapter(store: DraftEvents, session_id: str, task_id: str) -> AcceptedChapter:
    """Re-prove host origin, TaskAccepted, current candidate and exact human approval.

    Raises:
        ExecutionPolicyError: A model-created/unaccepted/stale Task cannot authorize
            canonical writes, even if it claims completion or disables its user gate.
    """
    state = store.load_state(session_id)
    origin = draft_origin(store, session_id, task_id)
    task = state.tasks.get(task_id)
    if origin is None or task is None or task.status.value != "completed" or not task.candidate:
        raise ExecutionPolicyError("chapter_draft_not_accepted", "请先完成章节草稿的硬检查和确切候选审批（TaskAccepted），再调用 chapter.commit.request；不能用通用 task.create 代替。")
    candidate = CandidateEnvelope(**dict(task.candidate))
    if candidate.digest != task.candidate_digest:
        raise ExecutionPolicyError("chapter_candidate_digest_mismatch", "已接受候选的 digest 不一致；停止提交并检查宿主记录，不可从 drafts 副本重建。")
    events = store.events(session_id, task_id=task_id)
    accepted = any(event.event_type == EventType.TASK_ACCEPTED for event in events)
    approved = any(approval.task_id == task_id and approval.kind == "acceptance" and approval.status.value == "approved"
                   and approval.identity.subject_digest == candidate.digest for approval in state.approvals.values())
    if not accepted or not approved:
        raise ExecutionPolicyError("chapter_exact_approval_missing", "没有这份确切候选的用户批准和 TaskAccepted；请走现有 task.request_approval 审阅流程。")
    brief = origin["brief"]
    primary = brief.get("primary_world_id", "W0")
    return AcceptedChapter(session_id, task_id, candidate.digest, str(state.session.novel_id),
                           brief["chapter"], chapter_payload(candidate), primary,
                           tuple(brief.get("active_world_ids", [primary])), dict(brief))


def commit_tasks(store, session_id: str, draft_id: str) -> list[Any]:
    """Return host-created executions in event order, retaining failed predecessors."""
    state = store.load_state(session_id)
    return [state.tasks[event.task_id] for event in store.events(session_id)
            if event.actor == HOST and event.event_type == EventType.TASK_CREATED
            and event.payload.get("chapter_commit", {}).get("draft_task_id") == draft_id]


def commit_origin(store, session_id: str, task_id: str) -> dict:
    """Return immutable host creation data, or an empty mapping for a foreign Task."""
    return next((dict(event.payload["chapter_commit"]) for event in store.events(session_id, task_id=task_id)
                 if event.actor == HOST and event.event_type == EventType.TASK_CREATED), {})


def validate_commit(store: DraftEvents, request: Mapping[str, Any], task_id: str) -> AcceptedChapter:
    """Re-derive the exact accepted request without writing domain state.

    Raises:
        ExecutionPolicyError: Host provenance, exact human acceptance, candidate
            digest, request digest or any derived request field fails to match.
    """
    session_id = str(request.get("session_id", ""))
    origin = commit_origin(store, session_id, task_id)
    if not origin:
        raise ExecutionPolicyError("chapter_commit_origin_missing", "章节提交必须由 chapter.commit.request 创建宿主 service Task。")
    chapter = accepted_chapter(store, session_id, str(request.get("draft_task_id", "")))
    expected = chapter.request(origin["volume"])
    if (content_digest(request) != origin["request_digest"] or dict(request) != expected
            or chapter.digest != origin["candidate_digest"]):
        raise ExecutionPolicyError("chapter_commit_digest_mismatch", "提交请求与被接受候选不一致（正文、标题、summary、next_plan 或范围已改变）；停止提交，不要覆盖请求字段。")
    return chapter


class CommitBindingCheck:
    """Mandatory deterministic Harness check; the effect handler repeats it later."""

    def __init__(self, store: DraftEvents):
        """Bind the event reader; verification never performs a domain effect."""
        self.store = store

    def __call__(self, candidate, definition) -> dict:
        """Return mandatory pass/failure evidence with error codes and no request values."""
        try:
            validate_commit(self.store, candidate.result["request"], candidate.task_id)
            return {"passed": True, "findings": []}
        except Exception as error:
            return {"passed": False, "findings": [getattr(error, "code", "chapter_commit_binding_invalid")]}


class ChapterCommitBackend:
    """Validate accepted source → create service Task → prepare → exact host acceptance.

    This capability mutates metadata only. TurnCompletionService executes the
    accepted canonical service through the existing durable pipeline, not here.
    All external dependencies are injected; no prose/file override is accepted.
    """

    def __init__(self, store: DraftEvents, tasks: CommitTasks, services: ServicePreparation, location: ChapterLocation):
        """Inject event, acceptance, preparation and volume ports without opening clients."""
        self.store, self.tasks, self.services, self.location = store, tasks, services, location

    def binding(self) -> ToolBinding:
        """Expose only a draft ID; prior exact approval authorizes preparation without a second gate."""
        from agent.tool_effects import ToolEffectKind
        from main_agent.builtin_tools.recovery import BackendEffectVerifier
        return ToolBinding(CAPABILITY, ToolDefinition(CAPABILITY,
            "Prepare canonical chapter commit from an exact accepted host draft Task. Pass only draft_task_id. Host fills all content, scope and digests; no second approval. A completed request replays its result. Known failures can be retried with the same ID; unknown effects must be reconciled first.",
            {"type": "object", "properties": {"draft_task_id": {"type": "string", "minLength": 1}},
             "required": ["draft_task_id"], "additionalProperties": False}),
            self.request, ToolPolicy(possible_effects=frozenset({"metadata"}), default_risk="low", analyzer=self._assess), provider=HOST,
            effect_kind=ToolEffectKind.QUERYABLE, effect_verifier=BackendEffectVerifier(CAPABILITY, self.prepare_effect, self.verify_effect))

    def prepare_effect(self, operation, arguments):
        """Capture progress identities; never prepare or execute a commit here."""
        session, draft = self.tasks.context.session_id, arguments["draft_task_id"]
        tasks = commit_tasks(self.store, session, draft)
        chapter = accepted_chapter(self.store, session, draft)
        volume = commit_origin(self.store, session, tasks[0].task_id)["volume"] if tasks else self.location.commit_volume(chapter.chapter)
        digest = content_digest(chapter.request(volume))
        target = (tasks[-1].task_id if tasks and tasks[-1].status.value in {"ready", "verifying", "running", "completed"}
                  else _commit_task_id(digest, len(tasks) + 1))
        return {"draft_task_id": arguments["draft_task_id"], "before": [record.task_id for record in tasks],
                "states": {record.task_id: record.status.value for record in tasks},
                "before_revision": self.store.load_state(session).session.event_revision,
                "expected": {"task_id": target, "request_digest": digest, "candidate_digest": chapter.digest}}

    def verify_effect(self, snapshot):
        """Recognize accepted preparation, or report partial progress as UNKNOWN."""
        from agent.tool_effects import EffectVerification, VerificationState
        session = self.tasks.context.session_id
        tasks = commit_tasks(self.store, session, snapshot["draft_task_id"])
        expected = snapshot["expected"]
        matching = [task for task in tasks if task.task_id == expected["task_id"]]
        if matching:
            task = matching[0]
            if self._accepted(task.task_id):
                origin = commit_origin(self.store, session, task.task_id)
                if (origin["request_digest"] != expected["request_digest"]
                        or origin["candidate_digest"] != expected["candidate_digest"]):
                    return EffectVerification(VerificationState.UNKNOWN)
                return EffectVerification(VerificationState.DONE, {"service_task_id": task.task_id,
                    "status": task.status.value, "request_digest": origin["request_digest"]})
        unchanged = ([task.task_id for task in tasks] == snapshot["before"] and
                     all(snapshot["states"][task.task_id] == task.status.value for task in tasks) and
                     self.store.load_state(session).session.event_revision == snapshot["before_revision"])
        return EffectVerification(VerificationState.NOT_DONE if unchanged else VerificationState.UNKNOWN)

    def _assess(self, arguments, context):
        chapter = accepted_chapter(self.store, self.tasks.context.session_id, arguments["draft_task_id"])
        return ActionAssessment(effects=frozenset({"metadata"}), risk_level="low", reversibility="reversible",
                                summary="Prepare service metadata for the already approved exact chapter; no second user gate",
                                assessment_fingerprint=chapter.digest)

    async def request(self, draft_task_id: str) -> dict:
        """Prepare an exact canonical request or return its completed/retry state.

        Does not write chapters/graph. Retry creates a new execution Task with the
        identical business request/key, cancelling its failed predecessor. Unknown
        outcomes are never blindly resent. At most three execution Tasks are allowed.

        Returns:
            Existing completion/running metadata, or a prepared, exactly accepted
            service identity. Prepared never means the chapter effect completed.

        Raises:
            ExecutionPolicyError: The source lacks exact approval, its binding
                changed, a previous outcome is unknown, or retries are exhausted.
            Exception: Store CAS or metadata preparation fails; retrying this
                same ID resumes persisted ready/verifying preparation phases.
        """
        session = self.tasks.context.session_id
        chapter = accepted_chapter(self.store, session, draft_task_id)
        existing = commit_tasks(self.store, session, draft_task_id)
        if existing:
            previous = existing[-1]
            if previous.status.value in {"completed", "running"}:
                return {"service_task_id": previous.task_id, "status": previous.status.value,
                        "request_digest": commit_origin(self.store, session, previous.task_id)["request_digest"],
                        "message": "提交任务已存在；以宿主服务状态和编排器结果为准，不重复创建。"}
        volume = commit_origin(self.store, session, existing[0].task_id)["volume"] if existing else self.location.commit_volume(chapter.chapter)
        request = chapter.request(volume)
        self.location.require_commit(request['chapter_request'])
        if existing and existing[-1].status.value in {"ready", "verifying"}:
            validate_commit(self.store, request, existing[-1].task_id)
            return await self._prepare(chapter, existing[-1].task_id, request)
        if existing:
            self._allow_retry(existing[-1], existing)
        task_id = self._create(chapter, request, volume, len(existing) + 1)
        return await self._prepare(chapter, task_id, request)

    async def _prepare(self, chapter: AcceptedChapter, task_id: str, request: dict) -> dict:
        """Resume metadata phases after interruption; never execute the canonical effect here."""
        session = chapter.session_id
        if self.store.load_state(session).tasks[task_id].status.value == "ready":
            await self.services.prepare_service(session, task_id, "chapter.commit", request, request_digest=content_digest(request))
        if not self._accepted(task_id):
            self._accept(task_id)
        return {"service_task_id": task_id, "request_digest": content_digest(request), "candidate_digest": chapter.digest,
                "status": "prepared", "message": "规范提交请求已准备并通过宿主验收；由现有服务流程执行。尚不能声称入库完成。"}

    def _accept(self, task_id: str) -> None:
        """Require the exact current Harness acceptance before reporting preparation success."""
        session = self.tasks.context.session_id
        verified = self.tasks.task_verify(task_id)
        task = self.store.load_state(session).tasks[task_id]
        self.tasks.task_decide(task_id, "accept", "Host derived the exact request from the approved chapter; D7 requires no second user gate",
                               task.acceptance_spec_digest, task.candidate_digest, verified["harness_report_digest"])
        if not self._accepted(task_id):
            raise ExecutionPolicyError("chapter_commit_acceptance_failed", "宿主提交绑定检查未通过；查看 task.verify 报告并检查宿主来源，不能覆盖请求或声称已准备成功。")

    def _accepted(self, task_id: str) -> bool:
        """Match the current candidate, spec and report against an accepted host record."""
        state = self.store.load_state(self.tasks.context.session_id)
        task = state.tasks[task_id]
        return any(record.task_id == task_id and record.decision.value == "accepted"
                   and record.candidate_digest == task.candidate_digest and record.acceptance_spec_digest == task.acceptance_spec_digest
                   and record.harness_report_digest == task.acceptance_report_digest for record in state.acceptances.values())

    def _allow_retry(self, previous, existing):
        """Cancel a known failed execution only; refuse unknown or exhausted attempts."""
        from main_agent.chapter_commit_view import latest_commit_progress
        record = latest_commit_progress(self.store, self.tasks.context.session_id, previous.task_id)
        if record.get("status") != "failed":
            raise ExecutionPolicyError("chapter_commit_outcome_unknown", "上次提交结果未知；请检查宿主提交状态和 /effects，完成现有效果核对后再处理，不要直接重发。")
        if len(existing) >= 3:
            raise ExecutionPolicyError("chapter_commit_attempts_exhausted", "同一已批准请求已尝试三次；暂停给用户检查宿主失败原因，不能改请求绕过。")
        if previous.status.value not in {"failed", "cancelled"}:
            self.store.append(self.tasks.context.session_id, EventType.TASK_CANCELLED, {"reason": "retry exact failed chapter request"},
                              actor=HOST, turn_id=self.tasks.context.turn_id, task_id=previous.task_id)

    def _create(self, chapter, request, volume, attempt):
        """Atomically create/ready metadata at the current session revision.

        The store owns the transaction and CAS. No partial CREATED Task is left
        if readiness or the session revision check fails.
        """
        digest = content_digest(request)
        task_id = _commit_task_id(digest, attempt)
        spec = AcceptanceSpec(required_checks=({"check_id": "chapter.commit.binding", "mandatory": True},), max_revisions=0)
        payload = {"task_id": task_id, "created_turn_id": self.tasks.context.turn_id, "goal": "提交已批准章节；仅执行宿主请求",
                   "mode": "service", "dependencies": [chapter.task_id], "required_capabilities": [], "read_set": [], "write_set": [],
                   "idempotency_key": commit_execution_key(digest, attempt), "acceptance_spec": spec.to_dict(),
                   "chapter_commit": {"draft_task_id": chapter.task_id, "candidate_digest": chapter.digest,
                                      "request_digest": digest, "volume": volume, "attempt": attempt}}
        common = {"turn_id": self.tasks.context.turn_id, "task_id": task_id}
        self.store.append_many(chapter.session_id, (
            SessionEventDraft(EventType.TASK_CREATED, payload, HOST, **common),
            SessionEventDraft(EventType.TASK_READY, {}, HOST, **common)),
            expected_revision=self.store.load_state(chapter.session_id).session.event_revision)
        return task_id
