"""Durable contracts for the conversational MainAgent session runtime.

These records describe persisted product state.  ReAct scratch messages and
large artifact bodies deliberately live elsewhere and are referenced by ID.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping, TypeVar

from main_agent.memory_reference import MemoryReference


class StrEnum(str, Enum):
    """Base class for lifecycle enums whose persisted and displayed form is the string value.

    Example:
        ``str(SessionStatus.ACTIVE)`` returns ``"active"`` for session snapshots.
    """

    def __str__(self) -> str:
        """Return the enum's wire-format string value.

        Args:
            self: Enum member, e.g. ``SessionStatus.ACTIVE``.

        Returns:
            The enum value, such as ``"active"`` for ``SessionStatus.ACTIVE``.

            Persisted string value, e.g. ``"active"``.

        Example:
            ``str(SessionStatus.ACTIVE)``
        """
        return self.value


class SessionStatus(StrEnum):
    """Coarse lifecycle state persisted for a MainAgent session.

    Values are ``active``, ``paused``, ``archived``, and ``failed``.

    Example:
        A novel-writing session starts active and is set to paused when the
        chapter-outline turn waits for authorization.
    """
    ACTIVE = "active"
    PAUSED = "paused"
    ARCHIVED = "archived"
    FAILED = "failed"


class TurnStatus(StrEnum):
    """Lifecycle state of one user request and its single reply.

    Values distinguish received, running, user/approval pauses, responded, and
    failed turns.

    Example:
        The chapter-50 outline turn enters ``TurnStatus.PAUSED_USER`` while its
        write approval is pending; after one reply is committed it becomes
        ``TurnStatus.RESPONDED``.
    """
    RECEIVED = "received"
    INTERPRETED = "interpreted"
    DISPATCHING = "dispatching"
    RUNNING = "running"
    ACCEPTING = "accepting"
    PAUSED_PERMISSION = "paused_permission"
    PAUSED_USER = "paused_user"
    RESPONDED = "responded"
    FAILED = "failed"


class TaskMode(StrEnum):
    """Execution boundary that controls what work a supervised task may perform.

    Example:
        A task that only reads chapter files uses ``TaskMode.READ``; a task that
        will edit an outline uses ``TaskMode.EXECUTE`` and needs write acceptance.
    """
    READ = "read"
    PLAN = "plan"
    EXECUTE = "execute"
    SERVICE = "service"


class TaskStatus(StrEnum):
    """Durable lifecycle state for a supervised cross-turn unit of work.

    Example:
        The outline task moves from ``PENDING`` to ``READY`` after its dependency
        is met, then to ``RUNNING`` while the worker drafts a candidate.
    """
    PENDING = "pending"
    READY = "ready"
    CLAIMED = "claimed"
    RUNNING = "running"
    VERIFYING = "verifying"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ApprovalStatus(StrEnum):
    """Lifecycle state of a human authorization request.

    Example:
        A request to write ``outline.md`` starts as ``PENDING`` and becomes
        ``APPROVED`` only after the user authorizes the exact assessed call.
    """
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    INVALIDATED = "invalidated"
    EXPIRED = "expired"


class ApprovalKind(StrEnum):
    """Identify the durable workflow that created an approval request.

    Example:
        Use ``ApprovalKind.TOOL_PERMISSION`` for a request to execute an assessed
        filesystem write; external-effect reconciliation uses its own kind.
    """

    ACCEPTANCE = "acceptance"
    TOOL_PERMISSION = "tool_permission"
    UNCERTAIN_EFFECT = "uncertain_effect"
    EXTERNAL = "external"


class GrantStatus(StrEnum):
    """Lifecycle state of a reusable grant derived from an approval.

    Example:
        An approved one-use grant is ``ACTIVE`` before the matching call and
        ``CONSUMED`` after that call commits.
    """
    ACTIVE = "active"
    CONSUMED = "consumed"
    INVALIDATED = "invalidated"
    EXPIRED = "expired"


class AcceptanceDecision(StrEnum):
    """Review outcome for a task candidate against its declared acceptance evidence.

    Example:
        An outline candidate whose required chapter coverage check passes is
        recorded with ``AcceptanceDecision.ACCEPTED``.
    """
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    NEEDS_REVISION = "needs_revision"


@dataclass(frozen=True)
class ApprovalIdentity:
    """Deterministic boundary for one authorization class.

    A long-lived grant may cover repeated calls only while every non-empty
    identity field and the declared resource scope still match.

Attributes:
    capability_id: Stable capability being authorized; the chapter-10 commit test uses ``"workspace.chapter.commit"``.
    tool_view_id: Exact ToolView snapshot used for that call; the chapter-10 fixture uses ``"view-7"`` so a changed view invalidates its grant.
    arguments_digest: Opaque digest token for the normalized call arguments; the test fixture records ``"args-digest"`` and compares it for exact identity.
    assessment_fingerprint: Opaque policy-assessment identity; the fixture uses ``"assessment-9"`` and changes it when the assessed call changes.
    resource_scope: Canonical resources this identity permits; the chapter-10 fixture scopes the grant to ``"workspace:novel-1/chapter/10#commit"``.
    owner_skill_id: Optional Skill identity that owns the call; the fixture uses ``"draft"`` for its chapter-draft tool.
    owner_skill_digest: Optional digest of the owning Skill package; the fixture persists ``"skill-digest"`` as the Skill revision token.
    subject_digest: Optional digest of the specific subject/candidate covered by the call; the fixture uses ``"draft-digest"``.

Example:
    ``identity = ApprovalIdentity(capability_id="workspace.chapter.commit", tool_view_id="view-7", arguments_digest="args-digest", assessment_fingerprint="assessment-9", resource_scope=("workspace:novel-1/chapter/10#commit",), owner_skill_id="draft", owner_skill_digest="skill-digest", subject_digest="draft-digest")``
    These are the fixture values used by ``test_cross_turn_task_approval_artifact_acceptance_and_recovery``; recovery preserves the grant only while this exact chapter-10 commit identity still matches.

Args:
    capability_id: Capability whose requested operation the human approves; in the test fixture this is ``"workspace.chapter.commit"``.
    tool_view_id: Frozen ToolView identity; the fixture uses ``"view-7"`` and a changed view must fail revalidation.
    arguments_digest: Exact normalized-call identity token; the fixture supplies ``"args-digest"``.
    assessment_fingerprint: Exact risk/policy assessment identity token; the fixture supplies ``"assessment-9"``.
    resource_scope: Tuple of resources covered by the grant; the fixture contains only ``"workspace:novel-1/chapter/10#commit"``.
    owner_skill_id: Skill responsible for the operation, or ``None`` when no Skill owns it; the fixture uses ``"draft"``.
    owner_skill_digest: Owning Skill revision token, paired with ``owner_skill_id``; the fixture stores ``"skill-digest"``.
    subject_digest: Identity of the specific candidate/content under review; the fixture stores ``"draft-digest"``.
    """

    capability_id: str
    tool_view_id: str
    arguments_digest: str
    assessment_fingerprint: str
    resource_scope: tuple[str, ...] = ()
    owner_skill_id: str | None = None
    owner_skill_digest: str | None = None
    subject_digest: str | None = None

    def __post_init__(self) -> None:
        """Validate required authorization identity components before it can be stored.

        Args:
            self: Identity for the assessed outline write, including capability,
                view, argument digest, assessment fingerprint, and resource scope.
                Shape: ``ApprovalIdentity``; e.g., the identity for
                ``workspace://novel-workspace/outline.md#write``.

        Returns:
            ``None`` when all four required identity strings are nonblank.

        Raises:
            ValueError: If capability, view, arguments, or assessment fingerprint
                is blank.

        Example:
            ``ApprovalIdentity("workspace.chapter.commit", "view-7", "args-digest", "assessment-9", ("workspace:novel-1/chapter/10#commit",))``

        """
        required = {
            "capability_id": self.capability_id,
            "tool_view_id": self.tool_view_id,
            "arguments_digest": self.arguments_digest,
            "assessment_fingerprint": self.assessment_fingerprint,
        }
        missing = [name for name, value in required.items() if not str(value).strip()]
        if missing:
            raise ValueError(f"approval identity requires {', '.join(missing)}")

    def matches(self, other: "ApprovalIdentity") -> bool:
        """Check whether another identity describes the exact same authorization boundary.

        Args:
            other: Identity requested by the later tool call. Shape:
                ``ApprovalIdentity``; e.g., one carrying ``fs.write`` and the same
                ``outline.md#write`` resource scope.

        Returns:
            ``True`` only when every identity field, including optional owner and
            subject digests, equals this identity; otherwise ``False``.

        Example:
            ``identity.matches(ApprovalIdentity("workspace.chapter.commit", "view-7", "args-digest", "assessment-9", ("workspace:novel-1/chapter/10#commit",), "draft", "skill-digest", "draft-digest"))``
            returns ``True`` for the same chapter-10 call; changing ``tool_view_id`` to ``"view-8"`` returns ``False``.
        """
        return self == other


@dataclass
class MainSession:
    """Durable identity and coarse-grained lifecycle state for one user session.

    The session is the top-level recovery boundary.  It records the active
    turn and the stable context needed to resume work, while detailed history
    remains in the related records and append-only control events.

Attributes:
    session_id: ``str`` Shape: ``str``; example value shape: ``"session-novel-17"``.
    principal_id: ``str`` Shape: ``str``; example value shape: ``"author-7"``.
    project_id: ``str`` Shape: ``str``; example value shape: ``"novel-project"``.
    workspace_id: ``str`` Shape: ``str``; example value shape: ``"novel-workspace"``.
    created_at: ``str`` Shape: ``str``; example value shape: ``"2026-10-08T09:00:00+08:00"``.
    updated_at: ``str`` Shape: ``str``; example value shape: ``"2026-10-08T09:02:00+08:00"``.
    novel_id: ``str | None`` Shape: ``str | None``; example value shape: ``"tcjbf"``.
    primary_world_id: ``str | None`` Shape: ``str | None``; example value shape: ``"W0"``.
    status: ``SessionStatus`` Shape: ``SessionStatus``; example value shape: ``SessionStatus.ACTIVE``.
    active_turn_id: ``str | None`` Shape: ``str | None``; example value shape: ``"turn-outline-50"``.
    anchor_summary: ``str`` Shape: ``str``; example value shape: ``"正在整理第50章大纲"``.
    active_goal_ids: ``tuple[str, ...]`` Shape: ``tuple[str, ...]``; example value shape: ``("goal-outline-chapter-50",)``.
    active_skill_digests: Skill package revisions pinned when skills are active; ``()`` in this session because its example has no active Skill.
    permission_profile: ``dict[str, Any]`` Shape: ``dict[str, Any]``; example value shape: ``{"profile_id": "novel-editor", "capabilities": ["fs.read", "fs.write"]}``.
    event_revision: ``int`` Shape: ``int``; example value shape: ``12``.
    snapshot_revision: ``int`` Shape: ``int``; example value shape: ``4``.

Example:
    ``session = MainSession(session_id="session-novel-17", principal_id="author-7", project_id="novel-project", workspace_id="novel-workspace", created_at="2026-10-08T09:00:00+08:00", updated_at="2026-10-08T09:02:00+08:00", novel_id="tcjbf", primary_world_id="W0", status=SessionStatus.ACTIVE, active_turn_id="turn-outline-50", anchor_summary="\u6b63\u5728\u6574\u7406\u7b2c50\u7ae0\u5927\u7eb2", active_goal_ids=("goal-outline-chapter-50",), active_skill_digests=(), permission_profile={"profile_id": "novel-editor", "capabilities": ["fs.read", "fs.write"]}, event_revision=12, snapshot_revision=4)``
    The turn and detailed messages remain in their own records.

Args:
    session_id: ``str``; for example: ``session_id="session-novel-17"``.
    principal_id: ``str``; for example: ``principal_id="author-7"``.
    project_id: ``str``; for example: ``project_id="novel-project"``.
    workspace_id: ``str``; for example: ``workspace_id="novel-workspace"``.
    created_at: ``str``; for example: ``created_at="2026-10-08T09:00:00+08:00"``.
    updated_at: ``str``; for example: ``updated_at="2026-10-08T09:02:00+08:00"``.
    novel_id: ``str | None``; for example: ``novel_id="tcjbf"``.
    primary_world_id: ``str | None``; for example: ``primary_world_id="W0"``.
    status: ``SessionStatus``; for example: ``status=SessionStatus.ACTIVE``.
    active_turn_id: ``str | None``; for example: ``active_turn_id="turn-outline-50"``.
    anchor_summary: ``str``; for example: ``anchor_summary="正在整理第50章大纲"``.
    active_goal_ids: ``tuple[str, ...]``; for example: ``active_goal_ids=("goal-outline-chapter-50",)``.
    active_skill_digests: Active Skill package revisions; pass ``()`` in this example because no Skill is loaded for the outline turn.
    permission_profile: ``dict[str, Any]``; for example: ``permission_profile={"profile_id": "novel-editor", "capabilities": ["fs.read", "fs.write"]}``.
    event_revision: ``int``; for example: ``event_revision=12``.
    snapshot_revision: ``int``; for example: ``snapshot_revision=4``.
    """

    session_id: str
    principal_id: str
    project_id: str
    workspace_id: str
    created_at: str
    updated_at: str
    novel_id: str | None = None
    primary_world_id: str | None = None
    status: SessionStatus = SessionStatus.ACTIVE
    active_turn_id: str | None = None
    anchor_summary: str = ""
    active_goal_ids: tuple[str, ...] = ()
    active_skill_digests: tuple[str, ...] = ()
    permission_profile: dict[str, Any] = field(default_factory=dict)
    event_revision: int = 0
    snapshot_revision: int = 0


@dataclass
class MessageRecord:
    """A session-visible user or MainAgent message retained for replay context.

    Large transient model traces are intentionally not represented here.  The
    ``committed`` flag distinguishes messages that are safe to expose as the
    durable conversation from intermediate work.

Attributes:
    message_id: ``str`` Shape: ``str``; example value shape: ``"msg-user-outline-50"``.
    session_id: ``str`` Shape: ``str``; example value shape: ``"session-novel-17"``.
    turn_id: ``str`` Shape: ``str``; example value shape: ``"turn-outline-50"``.
    role: ``str`` Shape: ``str``; example value shape: ``"user"``.
    content: ``str`` Shape: ``str``; example value shape: ``"请整理第50章大纲"``.
    created_at: ``str`` Shape: ``str``; example value shape: ``"2026-10-08T09:00:00+08:00"``.
    committed: ``bool`` Shape: ``bool``; example value shape: ``True``.

Example:
    ``message = MessageRecord(message_id="msg-user-outline-50", session_id="session-novel-17", turn_id="turn-outline-50", role="user", content="请整理第50章大纲", created_at="2026-10-08T09:00:00+08:00", committed=True)``
    Only committed user/assistant messages are included in durable conversation replay.

Args:
    message_id: ``str``; for example: ``message_id="msg-user-outline-50"``.
    session_id: ``str``; for example: ``session_id="session-novel-17"``.
    turn_id: ``str``; for example: ``turn_id="turn-outline-50"``.
    role: ``str``; for example: ``role="user"``.
    content: ``str``; for example: ``content="请整理第50章大纲"``.
    created_at: ``str``; for example: ``created_at="2026-10-08T09:00:00+08:00"``.
    committed: ``bool``; for example: ``committed=True``.
    """

    message_id: str
    session_id: str
    turn_id: str
    role: str
    content: str
    created_at: str
    committed: bool = True
    memory_reference: MemoryReference | None = None


@dataclass
class TurnRecord:
    """Durable lifecycle record for one user request and its single reply.

    A turn may pause while tasks or approvals remain unresolved, but once
    ``reply_message_id`` is set it is terminal from the replay perspective and
    must not produce a second reply.

Attributes:
    turn_id: ``str`` Shape: ``str``; example value shape: ``"turn-outline-50"``.
    session_id: ``str`` Shape: ``str``; example value shape: ``"session-novel-17"``.
    created_at: ``str`` Shape: ``str``; example value shape: ``"2026-10-08T09:00:00+08:00"``.
    updated_at: ``str`` Shape: ``str``; example value shape: ``"2026-10-08T09:02:00+08:00"``.
    status: ``TurnStatus``; approval pauses use ``TurnStatus.PAUSED_PERMISSION`` while the user decision is pending.
    user_message_id: ``str | None`` Shape: ``str | None``; example value shape: ``"msg-user-outline-50"``.
    reply_message_id: ``str | None`` Shape: ``str | None``; example value shape: ``None``.
    pause_reason: ``str`` Shape: ``str``; example value shape: ``"等待用户批准写入 outline.md"``.
    touched_task_ids: ``tuple[str, ...]`` Shape: ``tuple[str, ...]``; example value shape: ``("task-outline-50",)``.
    agent_run_ids: ``tuple[str, ...]`` Shape: ``tuple[str, ...]``; example value shape: ``("agent-run-outline-50",)``.

Example:
    ``turn = TurnRecord(turn_id="turn-outline-50", session_id="session-novel-17", created_at="2026-10-08T09:00:00+08:00", updated_at="2026-10-08T09:02:00+08:00", status=TurnStatus.PAUSED_PERMISSION, user_message_id="msg-user-outline-50", pause_reason="等待用户批准写入 outline.md", touched_task_ids=("task-outline-50",), agent_run_ids=("agent-run-outline-50",))``
    Once a reply ID is committed, this turn cannot emit a second reply during recovery.

Args:
    turn_id: ``str``; for example: ``turn_id="turn-outline-50"``.
    session_id: ``str``; for example: ``session_id="session-novel-17"``.
    created_at: ``str``; for example: ``created_at="2026-10-08T09:00:00+08:00"``.
    updated_at: ``str``; for example: ``updated_at="2026-10-08T09:02:00+08:00"``.
    status: ``TurnStatus``; for an outstanding approval pass ``TurnStatus.PAUSED_PERMISSION``; use ``PAUSED_USER`` for an explicit user pause.
    user_message_id: ``str | None``; for example: ``user_message_id="msg-user-outline-50"``.
    reply_message_id: ``str | None``; for example: ``reply_message_id=None``.
    pause_reason: ``str``; for example: ``pause_reason="等待用户批准写入 outline.md"``.
    touched_task_ids: ``tuple[str, ...]``; for example: ``touched_task_ids=("task-outline-50",)``.
    agent_run_ids: ``tuple[str, ...]``; for example: ``agent_run_ids=("agent-run-outline-50",)``.
    """

    turn_id: str
    session_id: str
    created_at: str
    updated_at: str
    status: TurnStatus = TurnStatus.RECEIVED
    user_message_id: str | None = None
    reply_message_id: str | None = None
    pause_reason: str = ""
    touched_task_ids: tuple[str, ...] = ()
    agent_run_ids: tuple[str, ...] = ()

    @property
    def reply_committed(self) -> bool:
        """Report whether this turn already has its one durable assistant reply.

        Returns:
            ``True`` when ``reply_message_id`` is set; otherwise ``False``.

        Example:
            Before recovery resumes ``turn-outline-50``, check
            ``turn.reply_committed``; a committed reply means the runtime must not
            emit another answer for that turn.
        """
        return bool(self.reply_message_id)


@dataclass
class TaskRecord:
    """Cross-turn unit of work supervised by the MainAgent runtime.

    Task records carry enough scope, dependency, resource, artifact, and
    acceptance metadata to recover work without inheriting the parent
    transcript.  ``candidate`` is proposed work; completion is established
    separately through an accepted evidence record.

Attributes:
    task_id: ``str`` Shape: ``str``; example value shape: ``"task-outline-50"``.
    session_id: ``str`` Shape: ``str``; example value shape: ``"session-novel-17"``.
    created_turn_id: ``str`` Shape: ``str``; example value shape: ``"turn-outline-50"``.
    goal: ``str`` Shape: ``str``; example value shape: ``"整理并写入第50章大纲"``.
    mode: ``TaskMode`` Shape: ``TaskMode``; example value shape: ``TaskMode.EXECUTE``.
    created_at: ``str`` Shape: ``str``; example value shape: ``"2026-10-08T09:01:00+08:00"``.
    updated_at: ``str`` Shape: ``str``; example value shape: ``"2026-10-08T09:02:00+08:00"``.
    status: ``TaskStatus`` Shape: ``TaskStatus``; example value shape: ``TaskStatus.READY``.
    last_touched_turn_id: ``str | None``; ``None`` in this newly READY Task until a later turn touches it.
    touched_turn_ids: ``tuple[str, ...]``; ``()`` before any later turn touches this Task.
    parent_task_id: ``str | None`` Shape: ``str | None``; example value shape: ``None``.
    dependencies: ``tuple[str, ...]``; ``()`` because this initial task reads the chapter directly rather than waiting on a child Task.
    assignee: ``str | None``; ``None`` until the supervisor claims the ready Task.
    input_artifact_ids: ``tuple[str, ...]``; ``()`` before the outline worker publishes or attaches a captured source artifact.
    output_artifact_ids: ``tuple[str, ...]`` Shape: ``tuple[str, ...]``; example value shape: ``()``.
    required_capabilities: ``tuple[str, ...]``; the outline-writing worker needs ``("fs.read", "fs.write")``.
    read_set: Resources and exact revisions observed by the worker; it is empty before the outline worker reads the chapter source.
    write_set: ``tuple[dict[str, Any], ...]`` Shape: ``tuple[dict[str, Any], ...]``; example value shape: ``({"resource": "outline.md", "operation": "replace"},)``.
    input_revision: Revision identity of the input snapshot used for stale-input checks; it remains ``None`` until the worker captures its read set.
    isolation: ``str`` Shape: ``str``; example value shape: ``"shared_read"``.
    idempotency_key: ``str | None``; ``None`` until the chapter write is issued with an idempotency key.
    acceptance_spec: ``dict[str, Any]`` Shape: ``dict[str, Any]``; example value shape: ``{"checks": [{"id": "chapter-50-events-covered", "required": True}], "required_outputs": ["outline.md"]}``.
    acceptance_spec_digest: Canonical digest of ``acceptance_spec`` computed with ``content_digest`` when the Task is created.
    attempt_count: ``int``; ``0`` on the newly READY Task, before a worker attempt starts.
    revision_count: ``int`` Shape: ``int``; example value shape: ``0``.
    candidate: ``dict[str, Any] | None``; ``None`` in the READY example; after submission it can reference ``artifact-outline-v1`` and summarize the chapter's three key turns.
    candidate_digest: Digest of the submitted candidate; ``None`` until the outline worker publishes that candidate.
    acceptance_report: ``dict[str, Any] | None`` Shape: ``dict[str, Any] | None``; example value shape: ``None``.
    acceptance_report_digest: ``str | None`` Shape: ``str | None``; example value shape: ``None``.
    revision_feedback: ``dict[str, Any] | None`` Shape: ``dict[str, Any] | None``; example value shape: ``None``.
    error: ``dict[str, Any] | None`` Shape: ``dict[str, Any] | None``; example value shape: ``None``.
    terminal_reason: ``str`` Shape: ``str``; example value shape: ``""``.
    paused_from_status: ``TaskStatus | None``; ``None`` while READY; an approval pause records the prior status here for later resume.

Example:
    ``from main_agent.acceptance import content_digest``
    ``acceptance_spec = {"checks": [{"id": "chapter-50-events-covered", "required": True}], "required_outputs": ["outline.md"]}``
    This READY Task has a reproducible acceptance-spec digest; its read revision is not captured and its candidate remains ``None`` until the worker reads and submits work.
    The candidate remains proposed work until its acceptance evidence is recorded.

Args:
    task_id: ``str``; for example: ``task_id="task-outline-50"``.
    session_id: ``str``; for example: ``session_id="session-novel-17"``.
    created_turn_id: ``str``; for example: ``created_turn_id="turn-outline-50"``.
    goal: ``str``; for example: ``goal="整理并写入第50章大纲"``.
    mode: ``TaskMode``; for example: ``mode=TaskMode.EXECUTE``.
    created_at: ``str``; for example: ``created_at="2026-10-08T09:01:00+08:00"``.
    updated_at: ``str``; for example: ``updated_at="2026-10-08T09:02:00+08:00"``.
    status: ``TaskStatus``; for example: ``status=TaskStatus.READY``.
    last_touched_turn_id: ``str | None``; ``None`` on creation, then the latest turn ID after a ``TASK_TOUCHED`` event.
    touched_turn_ids: ``tuple[str, ...]``; initially ``()``, then the ordered set of turns that revisit this Task.
    parent_task_id: ``str | None``; for example: ``parent_task_id=None``.
    dependencies: ``tuple[str, ...]``; empty when the Task has no child-Task prerequisite, as in the outline example.
    assignee: ``str | None``; ``None`` before claim; the supervisor fills it with the worker ID on ``TASK_CLAIMED``.
    input_artifact_ids: ``tuple[str, ...]``; initially ``()``, then IDs of source artifacts attached for the worker.
    output_artifact_ids: ``tuple[str, ...]``; for example: ``output_artifact_ids=()``.
    required_capabilities: ``tuple[str, ...]``; the outline writer needs ``("fs.read", "fs.write")``.
    read_set: Resource/revision pairs captured by the worker; it is initially empty and is populated when the chapter source is read.
    write_set: ``tuple[dict[str, Any], ...]``; for example: ``write_set=({"resource": "outline.md", "operation": "replace"},)``.
    input_revision: Captured input revision used to detect stale work; it is ``None`` before the first read.
    isolation: ``str``; for example: ``isolation="shared_read"``.
    idempotency_key: ``str | None``; set it when issuing the corresponding chapter write; it is not needed while the Task is only READY.
    acceptance_spec: ``dict[str, Any]``; for example: ``acceptance_spec={"checks": [{"id": "chapter-50-events-covered", "required": True}], "required_outputs": ["outline.md"]}``.
    acceptance_spec_digest: Digest of the canonical acceptance specification; use ``content_digest(acceptance_spec)`` rather than a hand-written label.
    attempt_count: ``int``; ``0`` before a worker attempt, then incremented as work is claimed and started.
    revision_count: ``int``; for example: ``revision_count=0``.
    candidate: ``dict[str, Any] | None``; ``None`` until candidate submission; an outline candidate can then reference ``artifact-outline-v1``.
    candidate_digest: Digest of the exact candidate after submission; it is ``None`` before the outline artifact is produced.
    acceptance_report: ``dict[str, Any] | None``; for example: ``acceptance_report=None``.
    acceptance_report_digest: ``str | None``; for example: ``acceptance_report_digest=None``.
    revision_feedback: ``dict[str, Any] | None``; for example: ``revision_feedback=None``.
    error: ``dict[str, Any] | None``; for example: ``error=None``.
    terminal_reason: ``str``; for example: ``terminal_reason=""``.
    paused_from_status: ``TaskStatus | None``; ``None`` until the Task pauses; an approval pause records the status from which it must resume.
    """

    task_id: str
    session_id: str
    created_turn_id: str
    goal: str
    mode: TaskMode
    created_at: str
    updated_at: str
    status: TaskStatus = TaskStatus.PENDING
    last_touched_turn_id: str | None = None
    touched_turn_ids: tuple[str, ...] = ()
    parent_task_id: str | None = None
    dependencies: tuple[str, ...] = ()
    assignee: str | None = None
    input_artifact_ids: tuple[str, ...] = ()
    output_artifact_ids: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ()
    read_set: tuple[dict[str, Any], ...] = ()
    write_set: tuple[dict[str, Any], ...] = ()
    input_revision: str | None = None
    isolation: str = "shared_read"
    idempotency_key: str | None = None
    acceptance_spec: dict[str, Any] = field(default_factory=dict)
    acceptance_spec_digest: str = ""
    attempt_count: int = 0
    revision_count: int = 0
    candidate: dict[str, Any] | None = None
    candidate_digest: str | None = None
    acceptance_report: dict[str, Any] | None = None
    acceptance_report_digest: str | None = None
    revision_feedback: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    terminal_reason: str = ""
    paused_from_status: TaskStatus | None = None


@dataclass
class ApprovalRecord:
    """Human authorization request bound to an exact capability invocation.

    ``identity`` captures the tool view, arguments, assessment, and resource
    scope that the decision covered.  A later execution must revalidate that
    identity instead of treating approval as a general permission.

Attributes:
    approval_id: ``str``; the chapter-draft recovery fixture uses ``"approval-1"``.
    session_id: ``str``; the chapter-draft recovery fixture uses ``"S1"``.
    kind: Workflow requiring human approval; ``ApprovalKind.EXTERNAL`` in the chapter-draft recovery fixture.
    identity: Exact Tool/Task/resource identity being submitted for approval; the Example constructs it from the chapter-10 test fixture values.
    requested_at: ``str``; event time supplied by the session event store for the approval request.
    requested_by: ``str``; the fixture event actor is ``"main-agent"``.
    risk_summary: ``str``; the fixture describes the exact submitted draft as ``"提交精确草稿"``.
    task_id: ``str | None``; this request belongs to ``"task-draft"``.
    agent_run_id: ``str | None``; omitted in the fixture because the approval is attached to the Task, not a separately persisted Agent Run.
    tool_call_id: ``str | None``; omitted in the fixture because the external approval is not a ToolRuntime call.
    status: ``ApprovalStatus`` Shape: ``ApprovalStatus``; example value shape: ``ApprovalStatus.PENDING``.
    decided_at: ``str | None``; remains ``None`` while the request is pending.
    decided_by: ``str | None``; remains ``None`` until the human decision event.
    decision_reason: ``str``; empty while pending, then populated by a decision event when supplied.

Example:
    ``identity = ApprovalIdentity("workspace.chapter.commit", "view-7", "args-digest", "assessment-9", ("workspace:novel-1/chapter/10#commit",), "draft", "skill-digest", "draft-digest")``
    ``approval = ApprovalRecord(approval_id="approval-1", session_id="S1", kind=ApprovalKind.EXTERNAL, identity=identity, requested_at="2026-08-28T00:00:00+00:00", requested_by="main-agent", risk_summary="提交精确草稿", task_id="task-draft")``
    This is the pending approval event used by ``test_cross_turn_task_approval_artifact_acceptance_and_recovery``; the identity binds it to one chapter commit.
    The record binds the decision to one assessed call and its resource scope.

Args:
    approval_id: ``str``; for the chapter-draft fixture, ``approval_id="approval-1"``.
    session_id: ``str``; for the chapter-draft fixture, ``session_id="S1"``.
    kind: ``ApprovalKind``; for the chapter-draft fixture, ``kind=ApprovalKind.EXTERNAL``.
    identity: Exact identity submitted with the approval request; use the ``identity`` constructed in this Example.
    requested_at: Event timestamp assigned when the approval request is appended.
    requested_by: ``str``; the fixture event actor is ``requested_by="main-agent"``.
    risk_summary: ``str``; the fixture records ``risk_summary="提交精确草稿"``.
    task_id: ``str | None``; the fixture uses ``task_id="task-draft"``.
    agent_run_id: ``str | None``; omit for the fixture because no Agent Run ID is attached to the request.
    tool_call_id: ``str | None``; omit for the fixture because the approval kind is external.
    status: ``ApprovalStatus``; the request starts as ``ApprovalStatus.PENDING``.
    decided_at: ``str | None``; ``None`` until an approval decision event is reduced.
    decided_by: ``str | None``; ``None`` until an approval decision event is reduced.
    decision_reason: ``str``; empty while pending.
    """

    approval_id: str
    session_id: str
    kind: ApprovalKind
    identity: ApprovalIdentity
    requested_at: str
    requested_by: str
    risk_summary: str
    task_id: str | None = None
    agent_run_id: str | None = None
    tool_call_id: str | None = None
    status: ApprovalStatus = ApprovalStatus.PENDING
    decided_at: str | None = None
    decided_by: str | None = None
    decision_reason: str = ""
    parameter_preview: str = ""
    inline_effect_decision: str | None = None
    inline_effect_choices: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Normalize a persisted string approval kind to its enum value.

        Returns:
            ``None``; ``self.kind`` is an ``ApprovalKind`` after initialization.

        Example:
            Restoring ``kind="tool_permission"`` for the pending outline write
            produces ``ApprovalKind.TOOL_PERMISSION``.
        """

        self.kind = ApprovalKind(self.kind)


@dataclass
class GrantRecord:
    """Derived, potentially reusable authorization issued by an approval.

    Grants are narrower and shorter-lived than user intent: use count,
    expiration, status, and optional revalidation keep recovery fail-closed
    when the invocation context changes.

Attributes:
    grant_id: ``str``; the chapter-draft recovery fixture uses ``"grant-1"``.
    approval_id: ``str``; the grant follows ``"approval-1"``.
    session_id: ``str``; the fixture stores this grant in session ``"S1"``.
    identity: Identity retained from the approved call; the Example reconstructs the same chapter-10 fixture identity that was attached to ``approval-1``.
    created_at: ``str`` Shape: ``str``; example value shape: ``"2026-10-08T09:03:00+08:00"``.
    status: ``GrantStatus`` Shape: ``GrantStatus``; example value shape: ``GrantStatus.ACTIVE``.
    expires_at: ``str | None`` Shape: ``str | None``; example value shape: ``None``.
    remaining_uses: Number of matching calls still authorized; the chapter-draft fixture starts the grant with five uses.
    revalidation_required: ``bool`` Shape: ``bool``; example value shape: ``False``.

Example:
    ``identity = ApprovalIdentity("workspace.chapter.commit", "view-7", "args-digest", "assessment-9", ("workspace:novel-1/chapter/10#commit",), "draft", "skill-digest", "draft-digest")``
    ``grant = GrantRecord(grant_id="grant-1", approval_id="approval-1", session_id="S1", identity=identity, created_at="2026-08-28T00:00:00+00:00", status=GrantStatus.ACTIVE, remaining_uses=5)``
    This is the grant created after ``approval-1`` is approved in the chapter-10 recovery fixture; recovery preserves it only for the same identity.
    The fixture's ``remaining_uses=5`` authorizes up to five matching calls before consumption reaches zero.

Args:
    grant_id: ``str``; the chapter-draft fixture uses ``grant_id="grant-1"``.
    approval_id: ``str``; this grant is derived from ``approval_id="approval-1"``.
    session_id: ``str``; the chapter-draft fixture uses ``session_id="S1"``.
    identity: The unchanged identity from the approved chapter-10 call; pass the ``identity`` constructed in this Example.
    created_at: ``str``; for example: ``created_at="2026-10-08T09:03:00+08:00"``.
    status: ``GrantStatus``; for example: ``status=GrantStatus.ACTIVE``.
    expires_at: ``str | None``; for example: ``expires_at=None``.
    remaining_uses: Remaining successful uses; the test approval creates the grant with ``5``.
    revalidation_required: ``bool``; for example: ``revalidation_required=False``.
    """

    grant_id: str
    approval_id: str
    session_id: str
    identity: ApprovalIdentity
    created_at: str
    status: GrantStatus = GrantStatus.ACTIVE
    expires_at: str | None = None
    remaining_uses: int | None = 1
    revalidation_required: bool = False

    def __post_init__(self) -> None:
        """Validate that the grant's remaining-use count agrees with its status.

        Returns:
            ``None`` when the count is valid; the method only validates and does not
            consume or persist the grant.

        Raises:
            ValueError: If ``remaining_uses`` is negative, or is zero while the grant
                is not already ``GrantStatus.CONSUMED``.

        Example:
            An active grant for the exact approved outline write with one remaining use
            is valid; after consuming it, a record with status ``CONSUMED`` and zero
            remaining uses is valid as well.
        """
        if self.remaining_uses is not None and (
            self.remaining_uses < 0
            or (self.remaining_uses == 0 and self.status != GrantStatus.CONSUMED)
        ):
            raise ValueError(
                "remaining_uses must be positive, None, or zero when consumed"
            )


@dataclass
class ArtifactRef:
    """Reference to durable task output without copying its body into state.

    The digest identifies the exact content and ``storage_ref`` locates it;
    only the bounded summary and metadata are projected into session context.
    ``supersedes`` links revisions without mutating the prior artifact.

Attributes:
    artifact_id: ``str`` Shape: ``str``; example value shape: ``"artifact-draft"``.
    session_id: ``str`` Shape: ``str``; example value shape: ``"S1"``.
    kind: ``str`` Shape: ``str``; example value shape: ``"chapter_draft"``.
    digest: ``str`` Shape: ``str``; example value shape: ``"draft-digest"``.
    storage_ref: ``str`` Shape: ``str``; example value shape: ``".novelagi/artifacts/draft-10.md"``.
    created_at: ``str`` Shape: ``str``; example value shape: ``"2026-08-28T00:00:00+00:00"``.
    mime_type: ``str`` Shape: ``str``; example value shape: ``"text/markdown"``.
    size: ``int`` Shape: ``int``; example value shape: ``12000``.
    producer_task_id: ``str | None`` Shape: ``str | None``; example value shape: ``"task-draft"``.
    producer_agent_run_id: ``str | None`` Shape: ``str | None``; example value shape: ``None``.
    scope: ``tuple[str, ...]`` Shape: ``tuple[str, ...]``; example value shape: ``()``.
    summary: ``str``; the test fixture labels the stored Chapter 10 draft ``"第十章候选草稿"``.
    metadata: ``dict[str, Any]``; the chapter-draft regression event omits metadata, so the materialized record has ``{}``.
    supersedes: ``str | None`` Shape: ``str | None``; example value shape: ``None``.

Example:
    ``artifact = ArtifactRef(artifact_id="artifact-draft", session_id="S1", kind="chapter_draft", digest="draft-digest", storage_ref=".novelagi/artifacts/draft-10.md", created_at="2026-08-28T00:00:00+00:00", mime_type="text/markdown", size=12000, producer_task_id="task-draft", scope=(), summary="第十章候选草稿", metadata={})``
    This matches the ``ARTIFACT_PUBLISHED`` event in ``test_cross_turn_task_approval_artifact_acceptance_and_recovery``; the full body remains outside the Session snapshot, which retains this reference only.

Args:
    artifact_id: ``str``; for example: ``artifact_id="artifact-draft"``.
    session_id: ``str``; for example: ``session_id="S1"``.
    kind: ``str``; for example: ``kind="chapter_draft"``.
    digest: ``str``; for example: ``digest="draft-digest"``.
    storage_ref: ``str``; for example: ``storage_ref=".novelagi/artifacts/draft-10.md"``.
    created_at: ``str``; for example: ``created_at="2026-08-28T00:00:00+00:00"``.
    mime_type: ``str``; for example: ``mime_type="text/markdown"``.
    size: ``int``; for example: ``size=12000``.
    producer_task_id: ``str | None``; for example: ``producer_task_id="task-draft"``.
    producer_agent_run_id: ``str | None``; for example: ``producer_agent_run_id=None``.
    scope: ``tuple[str, ...]``; for example: ``scope=()``.
    summary: ``str``; in the Chapter 10 event fixture, ``summary="第十章候选草稿"``.
    metadata: ``dict[str, Any]``; the event omits this optional field, so the reducer supplies ``metadata={}``.
    supersedes: ``str | None``; for example: ``supersedes=None``.
    """

    artifact_id: str
    session_id: str
    kind: str
    digest: str
    storage_ref: str
    created_at: str
    mime_type: str = "application/octet-stream"
    size: int = 0
    producer_task_id: str | None = None
    producer_agent_run_id: str | None = None
    scope: tuple[str, ...] = ()
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    supersedes: str | None = None

    def __post_init__(self) -> None:
        """Validate the required storage reference fields and nonnegative body size.

        Raises:
            ValueError: If artifact ID, kind, digest, or storage reference is
                empty, or if the artifact size is negative.

        Returns:
            ``None`` after the chapter-outline artifact reference passes validation.

        Example:
            ``ArtifactRef("artifact-draft", "S1", "chapter_draft", "draft-digest", ".novelagi/artifacts/draft-10.md", "2026-08-28T00:00:00+00:00", mime_type="text/markdown", size=12000, producer_task_id="task-draft", summary="第十章候选草稿")``

        """
        if not self.artifact_id or not self.kind or not self.digest or not self.storage_ref:
            raise ValueError("artifact_id, kind, digest and storage_ref are required")
        if self.size < 0:
            raise ValueError("artifact size must be non-negative")


@dataclass
class AcceptanceRecord:
    """Evidence-backed decision on whether a task candidate may be accepted.

    Acceptance is deliberately separate from task execution: a candidate can
    be produced, reviewed, rejected, or sent for revision without being
    mistaken for committed product state.

Attributes:
    acceptance_id: ``str``; the quality acceptance fixture uses ``"acceptance-1"``.
    session_id: ``str``; the fixture stores the decision in session ``"S1"``.
    task_id: ``str``; the accepted candidate belongs to ``"task-draft"``.
    created_at: ``str``; the reducer takes the acceptance event timestamp from the event envelope.
    decision: ``AcceptanceDecision`` Shape: ``AcceptanceDecision``; example value shape: ``AcceptanceDecision.ACCEPTED``.
    acceptance_spec_digest: Digest computed from the Task acceptance specification; the chapter-draft fixture reads the exact value from its verifying Task.
    candidate_digest: Digest computed from the submitted candidate; the fixture copies the exact value from the Task after candidate submission.
    harness_report_digest: ``content_digest(report)`` for the exact identity-bound harness report; changing any report field changes this digest.
    checks: ``tuple[dict[str, Any], ...]``; the accepted quality fixture stores ``({"name": "quality", "status": "pass"},)``.
    reviewer_artifact_ids: ``tuple[str, ...]``; empty in the quality fixture because its harness report is the evidence and no reviewer artifact is attached.
    decided_at: ``str | None``; the reducer uses the acceptance event timestamp when present; the example constructor leaves it ``None`` because the event supplies it separately.
    reason: ``str``; empty in the fixture because the accepted check report itself carries the decision evidence.

Example:
    ``from main_agent.acceptance import content_digest``
    ``acceptance_spec = {"required_checks": ["quality"]}``
    ``candidate = {"digest": "draft-digest"}``
    ``candidate_digest = content_digest(candidate)``
    ``spec_digest = content_digest(acceptance_spec)``
    ``report = {"task_id": "task-draft", "acceptance_spec_digest": spec_digest, "candidate_digest": candidate_digest, "checks": [{"name": "quality", "status": "pass"}], "mandatory_passed": True, "classification": ""}``
    ``acceptance = AcceptanceRecord(acceptance_id="acceptance-1", session_id="S1", task_id="task-draft", created_at="2026-08-28T00:00:00+00:00", decision=AcceptanceDecision.ACCEPTED, acceptance_spec_digest=spec_digest, candidate_digest=candidate_digest, harness_report_digest=content_digest(report), checks=tuple(report["checks"]))``
    These inputs mirror the accepted quality-check path in ``test_cross_turn_task_approval_artifact_acceptance_and_recovery``; ``content_digest(report)`` binds the record to the exact check result.
    Acceptance records the evidence decision separately from task execution.

Args:
    acceptance_id: ``str``; for example: ``acceptance_id="acceptance-outline-50-v1"``.
    session_id: ``str``; for example: ``session_id="session-novel-17"``.
    task_id: ``str``; for example: ``task_id="task-outline-50"``.
    created_at: ``str``; for example: ``created_at="2026-10-08T09:05:00+08:00"``.
    decision: ``AcceptanceDecision``; for example: ``decision=AcceptanceDecision.ACCEPTED``.
    acceptance_spec_digest: The exact digest stored on the Task; obtain it from ``task.acceptance_spec_digest`` rather than inventing a label.
    candidate_digest: The Task candidate digest after ``TASK_CANDIDATE_SUBMITTED``; copy ``task.candidate_digest``.
    harness_report_digest: Digest of the report mapping; compute it with ``content_digest(report)``.
    checks: ``tuple[dict[str, Any], ...]``; the fixture uses ``checks=({"name": "quality", "status": "pass"},)``.
    reviewer_artifact_ids: ``tuple[str, ...]``; omitted in the fixture, leaving ``()`` because no reviewer artifact is attached.
    decided_at: ``str | None``; omitted in the constructor example because the reducer takes the timestamp from the event envelope.
    reason: ``str``; empty in the fixture because acceptance is justified by the passing quality report.
    """

    acceptance_id: str
    session_id: str
    task_id: str
    created_at: str
    decision: AcceptanceDecision = AcceptanceDecision.PENDING
    acceptance_spec_digest: str = ""
    candidate_digest: str = ""
    harness_report_digest: str = ""
    checks: tuple[dict[str, Any], ...] = ()
    reviewer_artifact_ids: tuple[str, ...] = ()
    decided_at: str | None = None
    reason: str = ""


@dataclass
class EffectDecisionRecord:
    """Project a person's decision about one durable reconciliation obligation.

    The projection is keyed by the actual ``EffectDecisionSubmitted`` event ID;
    the durable obligation and its disposition remain authoritative. The
    ``SUBMITTED`` outcome exists only between submission and outcome events in one
    transaction, so readers observe the committed disposition.

    Attributes:
        submitted_event_id: Submission event ID and key in
            ``SessionState.effect_decisions``.
        approval_id: Approval identity associated with the same obligation.
        reconciliation_id: Durable obligation answered by the decision.
        decision_kind: ``"RESOLVE"`` to assert an effect finding or ``"WAIVE"``
            to accept unresolved risk.
        resolution_kind: Assertion kind for ``RESOLVE``; ``None`` for ``WAIVE``.
        statement: Human assertion text for ``RESOLVE``.
        reason: Human rationale for ``WAIVE``.
        outcome: Committed outcome, normally ``"APPLIED"`` after the atomic decision
            transaction.
        revision: Session stream revision of the submission event.

    Example:
        In ``test_resolve_closes_the_obligation_and_records_both_events``,
        ``_lost_service(tmp_path)`` supplies ``recon-svc-1`` and ``RESOLVE_NOT``
        asserts ``EFFECT_NOT_OCCURRED`` with statement
        ``"我查过了，发票没有发出去"``. After ``_decide(host, reconciliation_id,
        RESOLVE_NOT)`` commits, the stored record has
        ``approval_id="reconcile:recon-svc-1"``,
        ``reconciliation_id="recon-svc-1"``, ``decision_kind="RESOLVE"``,
        ``resolution_kind="EFFECT_NOT_OCCURRED"``, ``outcome="APPLIED"``, and
        ``revision=2``. The SessionCreated event is revision 1; the submission is
        revision 2 and its outcome event is revision 3. The record's
        ``submitted_event_id`` is the actual ``submitted.event_id`` from the test.
    """

    submitted_event_id: str
    approval_id: str
    reconciliation_id: str
    decision_kind: str
    resolution_kind: str | None = None
    statement: str = ""
    reason: str = ""
    outcome: str = "SUBMITTED"
    revision: int = 0


@dataclass
class AgentRunRef:
    """Durable pointer to an isolated Agent execution associated with a turn.

    This record correlates lifecycle state and produced artifacts while keeping
    provider details and potentially sensitive trace payloads in observability
    storage rather than the session snapshot.

Attributes:
    agent_run_id: ``str`` Shape: ``str``; example value shape: ``"agent-run-outline-50"``.
    session_id: ``str`` Shape: ``str``; example value shape: ``"session-novel-17"``.
    turn_id: ``str`` Shape: ``str``; example value shape: ``"turn-outline-50"``.
    started_at: ``str`` Shape: ``str``; example value shape: ``"2026-10-08T09:01:00+08:00"``.
    task_id: ``str | None`` Shape: ``str | None``; example value shape: ``"task-outline-50"``.
    agent_id: ``str`` Shape: ``str``; example value shape: ``"outline-agent"``.
    status: ``str`` Shape: ``str``; example value shape: ``"completed"``.
    finished_at: ``str | None`` Shape: ``str | None``; example value shape: ``"2026-10-08T09:04:00+08:00"``.
    result_artifact_id: ``str | None`` Shape: ``str | None``; example value shape: ``"artifact-outline-v1"``.

Example:
    ``run = AgentRunRef(agent_run_id="agent-run-outline-50", session_id="session-novel-17", turn_id="turn-outline-50", started_at="2026-10-08T09:01:00+08:00", task_id="task-outline-50", agent_id="outline-agent", status="completed", finished_at="2026-10-08T09:04:00+08:00", result_artifact_id="artifact-outline-v1")``
    The reference links the isolated run to its task and durable candidate artifact.

Args:
    agent_run_id: ``str``; for example: ``agent_run_id="agent-run-outline-50"``.
    session_id: ``str``; for example: ``session_id="session-novel-17"``.
    turn_id: ``str``; for example: ``turn_id="turn-outline-50"``.
    started_at: ``str``; for example: ``started_at="2026-10-08T09:01:00+08:00"``.
    task_id: ``str | None``; for example: ``task_id="task-outline-50"``.
    agent_id: ``str``; for example: ``agent_id="outline-agent"``.
    status: ``str``; for example: ``status="completed"``.
    finished_at: ``str | None``; for example: ``finished_at="2026-10-08T09:04:00+08:00"``.
    result_artifact_id: ``str | None``; for example: ``result_artifact_id="artifact-outline-v1"``.
    """

    agent_run_id: str
    session_id: str
    turn_id: str
    started_at: str
    task_id: str | None = None
    agent_id: str = ""
    status: str = "running"
    finished_at: str | None = None
    result_artifact_id: str | None = None
    failure_code: str | None = None


@dataclass
class BackgroundCompletion:
    """Correlate consumed completion evidence without changing Task lifecycle."""
    notification_id: str
    source_run_id: str
    recipient_run_id: str
    verdict: str
    task_id: str | None = None
    agent_id: str = ''
    run_kind: str = ''
    result_ref: str | None = None
    source_terminal_version: int | None = None
    terminal_reason: str | None = None
    completed_at_us: int | None = None


@dataclass
class SessionState:
    """Materialized aggregate used to reconstruct and resume a session.

    The maps are keyed by stable record IDs for deterministic event reduction;
    ``message_order`` is the only ordering index needed for conversation
    projection.  This aggregate is a snapshot/cache of append-only events, not
    an independent source of truth.

Attributes:
    session: MainSession containing the stable session identity and lifecycle metadata; the Example constructs a concrete chapter-50 session.
    turns: Turn records keyed by durable Turn ID; event reduction populates the map.
    messages: Durable user/assistant records keyed by message ID; committed message events populate the map.
    message_order: Ordered message IDs used to reconstruct conversation history; it is empty in the new-session example and filled as message events are reduced.
    tasks: Task records keyed by Task ID; event reduction creates and updates these records.
    approvals: Approval records keyed by approval ID, including pending and decided approvals.
    grants: Grants keyed by grant ID; consumption is materialized from events.
    artifacts: Published artifact references keyed by artifact ID; bodies remain outside this aggregate.
    acceptances: Candidate acceptance records keyed by acceptance ID.
    agent_runs: Durable Run projections keyed by Agent Run ID.
    effect_decisions: Effect-decision records keyed by decision ID; the new-session example starts with an empty mapping.

Example:
    ``session = MainSession(session_id="session-novel-17", principal_id="author-7", project_id="novel-project", workspace_id="workspace-novel-17", created_at="2026-10-08T09:00:00+08:00", updated_at="2026-10-08T09:00:00+08:00", novel_id="tcjbf", primary_world_id="W0")``
    ``state = SessionState(session=session)`` starts with empty ID-keyed maps and
    ``message_order == []``; the reducer fills them from committed events.

Args:
    session: MainSession containing the stable session identity and lifecycle metadata; the Example constructs a concrete chapter-50 session.
    turns: Turn records keyed by durable Turn ID; event reduction populates the map.
    messages: Durable user/assistant records keyed by message ID; committed message events populate the map.
    message_order: Ordered message IDs materialized from committed message events; it is initially ``[]`` for the constructed new session.
    tasks: Task records keyed by Task ID; event reduction creates and updates these records.
    approvals: Approval records keyed by approval ID, including pending and decided approvals.
    grants: Grants keyed by grant ID; consumption is materialized from events.
    artifacts: Published artifact references keyed by artifact ID; bodies remain outside this aggregate.
    acceptances: Candidate acceptance records keyed by acceptance ID.
    agent_runs: Durable Run projections keyed by Agent Run ID.
    effect_decisions: Effect-decision records keyed by decision ID; initially ``{}`` for the constructed new session.
    """

    session: MainSession
    turns: dict[str, TurnRecord] = field(default_factory=dict)
    messages: dict[str, MessageRecord] = field(default_factory=dict)
    message_order: list[str] = field(default_factory=list)
    tasks: dict[str, TaskRecord] = field(default_factory=dict)
    approvals: dict[str, ApprovalRecord] = field(default_factory=dict)
    grants: dict[str, GrantRecord] = field(default_factory=dict)
    artifacts: dict[str, ArtifactRef] = field(default_factory=dict)
    acceptances: dict[str, AcceptanceRecord] = field(default_factory=dict)
    agent_runs: dict[str, AgentRunRef] = field(default_factory=dict)
    background_completions: dict[str, BackgroundCompletion] = field(default_factory=dict)
    effect_decisions: dict[str, EffectDecisionRecord] = field(default_factory=dict)


@dataclass(frozen=True)
class RecoveryPlan:
    """Read-only classification of work discovered during session recovery.

    It separates safe resumptions from unresolved execute work, pending human
    decisions, invalidated grants, and already completed turns so the runtime
    can choose explicit recovery actions without replaying replies.

Attributes:
    state: Reconstructed ``SessionState`` whose Tasks, approvals, and completed turns are classified.
    resumable_turn_ids: Turn IDs safe to resume; empty in the new-session example.
    retryable_read_task_ids: IDs of read-only Tasks safe to retry; empty in the new-session example.
    unresolved_execute_task_ids: IDs of non-idempotent or uncertain Tasks requiring explicit recovery; empty in the new-session example.
    pending_approval_ids: Approval IDs still awaiting a decision; empty in the new-session example.
    invalidated_grant_ids: Grant IDs invalidated by changed call identity or policy; empty in the new-session example.
    completed_turn_ids: Turn IDs whose replies were already committed and must not be replayed; empty in the new-session example.

Example:
    ``session = MainSession(session_id="session-novel-17", principal_id="author-7", project_id="novel-project", workspace_id="workspace-novel-17", created_at="2026-10-08T09:00:00+08:00", updated_at="2026-10-08T09:00:00+08:00", novel_id="tcjbf", primary_world_id="W0")``
    ``state = SessionState(session=session)``
    ``plan = RecoveryPlan(state, (), (), (), (), (), ())`` represents a new
    session with no turns, Tasks, approvals, or completed replies to resume.

Args:
    state: The reconstructed aggregate; pass the ``state`` created above.
    resumable_turn_ids: Turn IDs safe to continue; pass ``()`` because this session has no turns.
    retryable_read_task_ids: Read-only Task IDs safe to retry; pass ``()`` because this session has no Tasks.
    unresolved_execute_task_ids: Uncertain write/execute Task IDs requiring explicit recovery; pass ``()`` because no work is pending.
    pending_approval_ids: Approval IDs still requiring a decision; pass ``()`` because none exist.
    invalidated_grant_ids: Grant IDs that no longer authorize the same request; pass ``()`` because no grants exist.
    completed_turn_ids: Turn IDs already completed with committed replies; pass ``()`` because this session has no turns.
    """

    state: SessionState
    resumable_turn_ids: tuple[str, ...]
    retryable_read_task_ids: tuple[str, ...]
    unresolved_execute_task_ids: tuple[str, ...]
    pending_approval_ids: tuple[str, ...]
    invalidated_grant_ids: tuple[str, ...]
    completed_turn_ids: tuple[str, ...]


_ENUM_FIELDS: dict[type, dict[str, type[StrEnum]]] = {
    MainSession: {"status": SessionStatus},
    TurnRecord: {"status": TurnStatus},
    TaskRecord: {"mode": TaskMode, "status": TaskStatus},
    ApprovalRecord: {"kind": ApprovalKind, "status": ApprovalStatus},
    GrantRecord: {"status": GrantStatus},
    AcceptanceRecord: {"decision": AcceptanceDecision},
}


def _jsonable(value: Any) -> Any:
    """Convert enum and nested collection values into JSON-compatible values.

    Mappings keep their keys, tuples become JSON arrays, and enum members become
    their persisted string values. The function does not serialize arbitrary
    domain objects.

    Args:
        value: Value to normalize. Shape: nested ``dict/list/tuple/Enum``; e.g.,
            ``{"status": SessionStatus.ACTIVE, "task_ids": ("task-outline-50",)}``.

    Returns:
        Recursively normalized value. Shape: same nested JSON-compatible
        structure; the example becomes ``{"status": "active", "task_ids": ["task-outline-50"]}``.

    Example:
        ``_jsonable({"status": SessionStatus.ACTIVE, "task_ids": ("task-outline-50",)})``
        produces the values stored in a session snapshot.
    """
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def record_to_dict(record: Any) -> dict[str, Any]:
    """Serialize a typed session record and normalize nested enum and tuple values.

    Args:
        record: Dataclass record such as ``MainSession`` or ``TaskRecord``. Shape:
            typed session record; e.g., the active session for a chapter-50 turn.

    Returns:
        Mapping of the dataclass fields with enums converted to their persisted
        strings and tuples converted to lists. Shape: ``dict[str, Any]``; for an
        active session, ``{"session_id": "session-novel-17", "status": "active", "active_goal_ids": ["goal-chapter-50"]}``.

    Example:
        ``payload = record_to_dict(session_record)``
        The payload can be placed in the versioned session-state snapshot.
    """
    return _jsonable(asdict(record))


_RecordT = TypeVar("_RecordT")


def _restore_record(cls: type[_RecordT], payload: Mapping[str, Any]) -> _RecordT:
    """Restore one typed record from its serialized field mapping.

    The selected class determines which enum fields and tuple-valued fields are
    reconstructed; unrelated payload keys are ignored by the dataclass
    constructor only when its schema permits them.

    Args:
        cls: Record class to instantiate. Shape: record type; e.g.,
            ``TaskRecord`` for the persisted outline task.
        payload: Serialized fields for that record. Shape: ``Mapping[str, Any]``;
            e.g., ``{"task_id": "task-outline-50", "mode": "execute", "status": "ready", "required_capabilities": ["fs.write"]}``.

    Returns:
        Instance of ``cls`` with enum and tuple fields restored. Shape: the
        requested record type; the example restores ``TaskRecord.status`` to
        ``TaskStatus.READY`` and capabilities to a tuple.

    Example:
        ``task = _restore_record(TaskRecord, task_payload)``
        Use this while rebuilding the task map from a saved session snapshot.
    """
    data = dict(payload)
    for name, enum_cls in _ENUM_FIELDS.get(cls, {}).items():
        if name in data:
            data[name] = enum_cls(data[name])
    if cls is TaskRecord and data.get("paused_from_status") is not None:
        data["paused_from_status"] = TaskStatus(data["paused_from_status"])
    tuple_fields = {
        MainSession: ("active_goal_ids", "active_skill_digests"),
        TurnRecord: ("touched_task_ids", "agent_run_ids"),
        TaskRecord: (
            "touched_turn_ids", "dependencies", "input_artifact_ids",
            "output_artifact_ids", "required_capabilities", "read_set", "write_set",
        ),
        ApprovalIdentity: ("resource_scope",),
        ArtifactRef: ("scope",),
        AcceptanceRecord: ("checks", "reviewer_artifact_ids"),
    }
    for name in tuple_fields.get(cls, ()):
        if name in data:
            data[name] = tuple(data[name])
    if cls in {ApprovalRecord, GrantRecord} and isinstance(data.get("identity"), Mapping):
        data["identity"] = _restore_record(ApprovalIdentity, data["identity"])
    return cls(**data)


def state_to_dict(state: SessionState) -> dict[str, Any]:
    """Serialize the materialized session aggregate as a versioned JSON-compatible snapshot.

    Args:
        state: Session state reduced from its append-only control events. Shape:
            ``SessionState``; e.g., the active chapter-50 turn, its user message,
            and the pending outline task.

    Returns:
        Versioned mapping containing the session and ID-keyed record collections.
        Shape: ``dict[str, Any]``; ``schema_version`` is ``1``; nested records
        carry persisted enum strings and JSON arrays. For example,
        ``snapshot["session"]["status"] == "active"`` and
        ``snapshot["tasks"]["task-outline-50"]["status"] == "ready"``.

    Example:
        ``snapshot = state_to_dict(state)``
        Persist this mapping as the recovery snapshot; events remain authoritative.
    """
    return {
        "schema_version": 1,
        "session": record_to_dict(state.session),
        "turns": {key: record_to_dict(value) for key, value in state.turns.items()},
        "messages": {key: record_to_dict(value) for key, value in state.messages.items()},
        "message_order": list(state.message_order),
        "tasks": {key: record_to_dict(value) for key, value in state.tasks.items()},
        "approvals": {key: record_to_dict(value) for key, value in state.approvals.items()},
        "grants": {key: record_to_dict(value) for key, value in state.grants.items()},
        "artifacts": {key: record_to_dict(value) for key, value in state.artifacts.items()},
        "acceptances": {key: record_to_dict(value) for key, value in state.acceptances.items()},
        "agent_runs": {key: record_to_dict(value) for key, value in state.agent_runs.items()},
        "background_completions": {key: record_to_dict(value) for key, value in state.background_completions.items()},
        "effect_decisions": {
            key: record_to_dict(value) for key, value in state.effect_decisions.items()
        },
    }


def state_from_dict(payload: Mapping[str, Any]) -> SessionState:
    """Reconstruct a typed materialized session aggregate from its versioned snapshot.

    Args:
        payload: Snapshot mapping produced by ``state_to_dict``. Shape:
            ``Mapping[str, Any]``; e.g., a mapping with ``schema_version=1``, an
            active session, and a ``task-outline-50`` record in ``ready`` state.

    Returns:
        Reconstructed ``SessionState`` with record maps keyed by stable IDs and
        enum/tuple fields restored to typed values. Shape: ``SessionState``; the
        example task is accessible at ``state.tasks["task-outline-50"]`` with
        ``status is TaskStatus.READY``.

    Raises:
        ValueError: If the snapshot schema version is unsupported.
        KeyError: If required session or record fields are missing.

    Example:
        ``state = state_from_dict(snapshot)``
        The caller can classify resumable turns and pending approvals from the restored maps.
    """
    if int(payload.get("schema_version", 0)) != 1:
        raise ValueError("unsupported SessionState schema version")
    return SessionState(
        session=_restore_record(MainSession, payload["session"]),
        turns={key: _restore_record(TurnRecord, value) for key, value in payload.get("turns", {}).items()},
        messages={key: _restore_record(MessageRecord, value) for key, value in payload.get("messages", {}).items()},
        message_order=list(payload.get("message_order", ())),
        tasks={key: _restore_record(TaskRecord, value) for key, value in payload.get("tasks", {}).items()},
        approvals={key: _restore_record(ApprovalRecord, value) for key, value in payload.get("approvals", {}).items()},
        grants={key: _restore_record(GrantRecord, value) for key, value in payload.get("grants", {}).items()},
        artifacts={key: _restore_record(ArtifactRef, value) for key, value in payload.get("artifacts", {}).items()},
        acceptances={key: _restore_record(AcceptanceRecord, value) for key, value in payload.get("acceptances", {}).items()},
        agent_runs={key: _restore_record(AgentRunRef, value) for key, value in payload.get("agent_runs", {}).items()},
        background_completions={key: BackgroundCompletion(**value) for key, value in payload.get('background_completions', {}).items()},
        effect_decisions={
            key: EffectDecisionRecord(**dict(value))
            for key, value in payload.get("effect_decisions", {}).items()
        },
    )
