"""Cache-aware projection of durable Session state into MainAgent context blocks."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from main_agent.models import (
    ApprovalStatus,
    GrantStatus,
    SessionState,
    TaskStatus,
)


class ContextPlacement(str, Enum):
    """Choose where a context block appears in the composed prompt.

    ``PREFIX`` precedes conversation history, ``HISTORY`` represents an ordinary conversation position, and ``VOLATILE_TAIL`` marks replaceable state rendered after history. For example, a stable project-memory index is a ``PREFIX`` block, while current approvals are in the volatile tail.

    Example:
        ``ContextPlacement.PREFIX.value == "prefix"`` places stable novel-memory context before conversation history."""

    PREFIX = "prefix"
    HISTORY = "history"
    VOLATILE_TAIL = "volatile_tail"


class ContextVolatility(str, Enum):
    """Classify how frequently a context block may change so prompt composition can keep stable prefixes cacheable.

    ``SESSION`` changes with the session, ``APPEND_ONLY`` grows without rewriting prior content, ``TURN`` changes between turns, and ``ITERATION`` may change at each model iteration. The host's dynamic approval/task state uses ``ITERATION`` volatility.

    Example:
        ``ContextVolatility.ITERATION.value == "iteration"`` marks the current approval and Task projection as replaceable each model iteration."""

    SESSION = "session"
    APPEND_ONLY = "append_only"
    TURN = "turn"
    ITERATION = "iteration"


class ContextTrust(str, Enum):
    """Record the origin of projected context so downstream prompt composition can preserve its trust boundary.

    ``HOST`` labels host-generated state, ``PRINCIPAL`` labels user-provided content, and ``EVIDENCE`` labels bounded external/project memory. For example, a current user chapter request is ``PRINCIPAL`` while a Session anchor summary is ``HOST``.

    Example:
        ``ContextTrust.PRINCIPAL.value == "principal"`` labels the author's current chapter request as user-supplied context."""

    HOST = "host"
    PRINCIPAL = "principal"
    EVIDENCE = "evidence"


def _canonical(value: Any) -> str:
    """Serialize a projection payload deterministically for stable prompt content.

    Args:
        value: JSON-compatible projection data; non-JSON objects fall back to their string representation.

    Returns:
        Compact JSON text with Unicode preserved, keys sorted, and separator whitespace removed. A mapping written with keys in either order serializes to the same string.

    Example:
        Serializing a dynamic Session payload such as ``{"revision": 18, "active_turn_id": "turn-ch12"}`` produces ``{"active_turn_id":"turn-ch12","revision":18}``."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(content: str) -> str:
    """Compute the UTF-8 SHA-256 identity digest for exact projected content.

    Args:
        content: Text of a context block, without normalization or truncation.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest. Changing even one chapter-summary character changes the digest.

    Example:
        ``_digest("林弦的身份线索")`` returns the digest stored by ``ContextBlock.build`` for that exact summary text."""

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ContextBlock:
    """Represent one immutable prompt fragment with its physical placement, change frequency, trust origin, priority, and digest.

    The content digest must correspond to the exact content. Use ``ContextBlock.build`` to create a block so callers cannot accidentally retain a stale digest.

    Attributes:
        block_id: Stable identifier used by the projection consumer.
        kind: Semantic content category such as ``"session_anchor_summary"``.
        content: Bounded prompt text.
        placement: Prompt position category.
        volatility: Expected change frequency.
        trust: Origin label preserved in composition.
        priority: Integer ordering importance used by consumers.
        content_digest: UTF-8 SHA-256 digest of ``content``.

    Example:
        ``ContextBlock.build(block_id="session.anchor-summary", kind="session_anchor_summary", content="林弦曾在 ch.00012 发现旧城印记。", placement=ContextPlacement.PREFIX, volatility=ContextVolatility.SESSION, trust=ContextTrust.HOST, priority=300)`` creates a host-trusted stable prefix block with a digest for the summary."""

    block_id: str
    kind: str
    content: str
    placement: ContextPlacement
    volatility: ContextVolatility
    trust: ContextTrust
    priority: int
    content_digest: str

    @classmethod
    def build(
        cls,
        *,
        block_id: str,
        kind: str,
        content: str,
        placement: ContextPlacement,
        volatility: ContextVolatility,
        trust: ContextTrust,
        priority: int,
    ) -> "ContextBlock":
        """Construct an immutable block and derive its digest from the exact content.

        Args:
            block_id: Stable ID for the block, for example ``"session.anchor-summary"``.
            kind: Semantic category used by the composer, for example ``"session_anchor_summary"``.
            content: Exact text to project; its UTF-8 bytes determine ``content_digest``.
            placement: Physical prompt placement such as ``ContextPlacement.PREFIX``.
            volatility: Change class such as ``ContextVolatility.SESSION``.
            trust: Origin such as ``ContextTrust.HOST``.
            priority: Ordering weight consumed by prompt composition.

        Returns:
            ``ContextBlock`` containing the supplied metadata and ``content_digest`` equal to SHA-256 of the exact ``content`` string.

        Example:
            Building block ``"session.anchor-summary"`` for the summary ``"林弦在 ch.00012 发现旧城印记。"`` returns a block with ``placement=PREFIX``, ``trust=HOST``, and a digest tied to that sentence."""

        return cls(
            block_id=block_id,
            kind=kind,
            content=content,
            placement=placement,
            volatility=volatility,
            trust=trust,
            priority=priority,
            content_digest=_digest(content),
        )


@dataclass(frozen=True)
class ProjectedMessage:
    """Represent one durable conversation message selected for the bounded history portion of a Session projection.

    Attributes:
        message_id: Durable message ID used to avoid duplicating the current input.
        role: Message role, normally ``"user"`` or ``"assistant"``.
        content: Possibly truncated message content retained in the prompt history.
        turn_id: Turn that produced the message; an empty ID is permitted by projection fallback for an unowned current input.
        trust: ``PRINCIPAL`` for user messages and ``HOST`` for non-user history messages.

    Example:
        A projected user message for turn ``turn-ch12`` can be represented as ``ProjectedMessage("message-user-ch12", "user", "第 12 章里这枚印记来自哪里？", "turn-ch12", ContextTrust.PRINCIPAL)``."""

    message_id: str
    role: str
    content: str
    turn_id: str
    trust: ContextTrust


@dataclass(frozen=True)
class SessionContextProjection:
    """Carry a cache-aware Session context split into stable prefix blocks, bounded conversation history, and a replaceable dynamic tail.

    The projection's ``revision`` binds it to the Session event revision. ``truncated`` reports any item or character-budget loss; it does not mean the underlying Session was modified.

    Attributes:
        session_id: Session whose state was projected.
        revision: Event revision observed by the projector.
        prefix_blocks: Stable context blocks composed before history.
        history_messages: Ordered, bounded messages from the Session and optional current input.
        volatile_tail_blocks: Host-generated dynamic state intended for replacement between iterations.
        truncated: Whether any part of the requested projection exceeded its budget.

    Example:
        ``projector.project(state, current_user_message="第 12 章的线索是什么？", current_message_id="message-ch12", current_turn_id="turn-ch12")`` returns a projection whose tail is the current host-generated Session state and whose history includes that user question."""

    session_id: str
    revision: int
    prefix_blocks: tuple[ContextBlock, ...]
    history_messages: tuple[ProjectedMessage, ...]
    volatile_tail_blocks: tuple[ContextBlock, ...]
    truncated: bool = False

    def ordered_parts(self) -> tuple[Any, ...]:
        """Return the physical prompt order defined by the projection contract.

        Returns:
            One tuple formed by concatenating ``prefix_blocks``, then ``history_messages``, then ``volatile_tail_blocks``. The source collections are retained; the result is a new tuple.

        Example:
            For a chapter turn with one anchor-summary prefix, two history messages, and one dynamic-state tail block, ``projection.ordered_parts()`` returns those four items in that order."""

        return (*self.prefix_blocks, *self.history_messages, *self.volatile_tail_blocks)


class SessionContextProjector:
    """Build a bounded projection of durable Session state without composing the final model prompt.

    Stable anchor summary occupies the prefix, recent messages form the middle, and active Tasks, pending approvals, grants, artifact metadata, and adopted effect decisions are rendered in a replaceable host-generated tail. Artifact bodies are not copied.

    Example:
        For ``state`` loaded from ``session-novel-17``, ``projection = SessionContextProjector().project(state, current_user_message="What does the mark in ch.00012 reveal?", current_message_id="msg-user-ch12", current_turn_id="turn-ch12")`` returns a bounded ``SessionContextProjection`` whose history contains that question and whose dynamic-state block is host-trusted."""

    def __init__(
        self,
        *,
        max_chars: int = 24_000,
        max_recent_messages: int = 20,
        max_active_tasks: int = 20,
        max_artifacts: int = 12,
        anchor_chars: int = 6_000,
        chapter_status: Callable[[], list[dict]] | None = None,
    ):
        """Configure character and record-count limits for one Session projection.

        Args:
            max_chars: Maximum serialized characters for the projection; must be at least 256 to leave room for the host-state wrapper.
            max_recent_messages: Maximum recent durable messages considered.
            max_active_tasks: Maximum nonterminal Task records included.
            max_artifacts: Maximum newest artifact metadata records included.
            anchor_chars: Maximum stable anchor-summary characters included in the prefix.
            chapter_status: Fresh novel status query. Requires at least 1,024
                characters so the latest commit's identifiers and result survive
                the compact fallback; messages may be omitted when truncated.

        Returns:
            ``None``; stores the limits for later projection.

        Raises:
            ValueError: Any limit is non-positive, or ``max_chars`` is below 256.

        Example:
            ``SessionContextProjector(max_chars=24000, max_recent_messages=20, max_active_tasks=20, max_artifacts=12, anchor_chars=6000)`` leaves up to 24,000 serialized characters for a session conversation and its dynamic state."""
        if min(max_chars, max_recent_messages, max_active_tasks, max_artifacts, anchor_chars) <= 0:
            raise ValueError("context projection limits must be positive")
        if max_chars < 256:
            raise ValueError("max_chars must leave room for a valid host state block")
        if chapter_status is not None and max_chars < 1024:
            raise ValueError('novel status projection requires at least 1024 characters')
        self.max_chars = max_chars
        self.max_recent_messages = max_recent_messages
        self.max_active_tasks = max_active_tasks
        self.max_artifacts = max_artifacts
        self.anchor_chars = anchor_chars
        self.chapter_status = chapter_status

    def project(
        self,
        state: SessionState,
        *,
        current_user_message: str | None = None,
        current_message_id: str = "current-turn-input",
        current_turn_id: str | None = None,
    ) -> SessionContextProjection:
        """Project durable Session state into bounded, trust-labelled prefix, history, and volatile-tail blocks.

        Args:
            state: Durable Session state snapshot to project; its event revision and session identifiers are copied into the result.
            current_user_message: Optional user input not yet represented in ``state.messages``.
            current_message_id: Stable ID used to avoid appending the current input twice when it is already in selected history.
            current_turn_id: Optional turn ID assigned to the projected current input; falls back to active turn and then empty text.

        Returns:
            ``SessionContextProjection`` with stable prefix blocks, bounded recent history, one host-generated dynamic-state tail block, source Session revision, and ``truncated=True`` if any section was shortened or bounded by item count.

        Example:
            On a chapter-12 turn, projecting ``current_user_message="第 12 章的印记能证明什么？"`` with message ID ``"message-ch12"`` and turn ID ``"turn-ch12"`` includes that exact input if it is not already in history, and renders pending approvals/tasks in the volatile tail."""

        tail_reserve = min(self.max_chars, max(256, min(4_000, self.max_chars // 3)))
        if self.chapter_status is not None:
            tail_reserve = max(1024, tail_reserve)
        remaining = self.max_chars - tail_reserve
        prefix, remaining, truncated = self._project_anchor_summary(state, remaining)
        history, remaining, history_truncated = self._project_history(
            state,
            remaining,
            current_user_message=current_user_message,
            current_message_id=current_message_id,
            current_turn_id=current_turn_id,
        )
        truncated = truncated or history_truncated
        (
            active_tasks,
            pending_approvals,
            active_grants,
            artifacts,
            item_truncated,
        ) = self._collect_dynamic_items(state)
        truncated = truncated or item_truncated
        dynamic_state = self._build_dynamic_state(
            state,
            active_tasks=active_tasks,
            pending_approvals=pending_approvals,
            active_grants=active_grants,
            artifacts=artifacts,
        )
        if self.chapter_status:
            dynamic_state['chapter_commits'] = self.chapter_status()
        body, tail_truncated = self._build_dynamic_tail(
            state,
            dynamic_state,
            active_tasks=active_tasks,
            pending_approvals=pending_approvals,
            artifacts=artifacts,
            tail_reserve=tail_reserve,
        )
        truncated = truncated or tail_truncated
        wrapper_prefix = "<session_state host_generated=\"true\">\n"
        wrapper_suffix = "\n</session_state>"
        tail_content = f"{wrapper_prefix}{body}{wrapper_suffix}"
        tail = (ContextBlock.build(
            block_id="session.dynamic-state",
            kind="session_dynamic_state",
            content=tail_content,
            placement=ContextPlacement.VOLATILE_TAIL,
            volatility=ContextVolatility.ITERATION,
            trust=ContextTrust.HOST,
            priority=1000,
        ),)
        return SessionContextProjection(
            session_id=state.session.session_id,
            revision=state.session.event_revision,
            prefix_blocks=tuple(prefix),
            history_messages=tuple(history),
            volatile_tail_blocks=tail,
            truncated=truncated,
        )

    def _project_anchor_summary(
        self,
        state: SessionState,
        remaining: int,
    ) -> tuple[list[ContextBlock], int, bool]:
        """Add the durable Session anchor summary as a host-trusted stable prefix block within the remaining character budget.

        Args:
            state: Session snapshot supplying ``session.anchor_summary``.
            remaining: Prefix/history budget available before this operation.

        Returns:
            ``(prefix_blocks, remaining, truncated)`` where the prefix is empty when no summary exists; a present summary is cut to the smaller of ``anchor_chars`` and remaining budget, and the returned flag reports that cut.

        Example:
            If the Session anchor summarizes chapters 1–11 and 800 characters remain while ``anchor_chars`` is 6,000, the method emits only the first 800 summary characters and sets ``truncated=True``."""
        prefix: list[ContextBlock] = []
        truncated = False
        summary = state.session.anchor_summary
        if summary:
            bounded = summary[: min(self.anchor_chars, remaining)]
            truncated = truncated or len(bounded) < len(summary)
            prefix.append(ContextBlock.build(
                block_id="session.anchor-summary",
                kind="session_anchor_summary",
                content=bounded,
                placement=ContextPlacement.PREFIX,
                volatility=ContextVolatility.SESSION,
                trust=ContextTrust.HOST,
                priority=300,
            ))
            remaining -= len(bounded)
        return prefix, remaining, truncated

    def _project_history(
        self,
        state: SessionState,
        remaining: int,
        *,
        current_user_message: str | None,
        current_message_id: str,
        current_turn_id: str | None,
    ) -> tuple[list[ProjectedMessage], int, bool]:
        """Select recent durable messages and optionally append the current user input while respecting the remaining history budget.

        Args:
            state: Session snapshot containing message order and message records.
            remaining: Character budget available after the stable prefix and tail reserve.
            current_user_message: Optional new user content not yet persisted in the Session.
            current_message_id: Stable ID to detect whether that input is already in selected history.
            current_turn_id: Turn assigned to the new input; falls back to active Session turn or ``""``.

        Returns:
            ``(messages, remaining, truncated)``. Messages preserve chronological order; old content is cut from the beginning when it exceeds available space, user entries are ``PRINCIPAL`` trust, and assistant entries are ``HOST`` trust.

        Example:
            When the budget has 120 characters and the latest chapter question is 160 characters, the projected message retains its final 120 characters and the returned truncation flag is true."""
        messages = [
            state.messages[mid]
            for mid in state.message_order
            if mid in state.messages
        ]
        selected = messages[-self.max_recent_messages:]
        truncated = len(selected) < len(messages)
        projected_reversed: list[ProjectedMessage] = []
        for message in reversed(selected):
            if remaining <= 0:
                truncated = True
                break
            content = message.content
            if message.memory_reference is not None:
                content += message.memory_reference.as_model_context()
            if len(content) > remaining:
                content = content[-remaining:]
                truncated = True
            projected_reversed.append(ProjectedMessage(
                message_id=message.message_id,
                role=message.role,
                content=content,
                turn_id=message.turn_id,
                trust=(ContextTrust.PRINCIPAL if message.role == "user" else ContextTrust.HOST),
            ))
            remaining -= len(content)
        history = list(reversed(projected_reversed))
        if current_user_message is not None:
            if current_message_id not in {message.message_id for message in history}:
                content = current_user_message[:remaining]
                truncated = truncated or len(content) < len(current_user_message)
                history.append(ProjectedMessage(
                    message_id=current_message_id,
                    role="user",
                    content=content,
                    turn_id=current_turn_id or state.session.active_turn_id or "",
                    trust=ContextTrust.PRINCIPAL,
                ))
                remaining -= len(content)
        return history, remaining, truncated

    def _collect_dynamic_items(self, state: SessionState) -> tuple[
        list[Any], list[Any], list[Any], list[Any], bool
    ]:
        """Collect and deterministically order bounded active Task, approval, grant, and artifact records for the dynamic tail.

        Args:
            state: Durable Session snapshot supplying Tasks, approvals, grants, and artifacts.

        Returns:
            Five values: nonterminal Tasks sorted by creation time/ID and capped at ``max_active_tasks``; pending approvals sorted by request time/ID; active grants sorted by creation time/ID; newest artifacts capped at ``max_artifacts``; and a boolean indicating Task/artifact truncation.

        Example:
            If the Session contains 23 active Tasks and this projector allows 20, it returns the earliest 20 active Tasks and ``truncated=True``; pending approval order remains deterministic by request time and ID."""
        active_tasks = [
            task for task in state.tasks.values()
            if task.status not in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
        ]
        active_tasks.sort(key=lambda task: (task.created_at, task.task_id))
        truncated = False
        if len(active_tasks) > self.max_active_tasks:
            truncated = True
            active_tasks = active_tasks[: self.max_active_tasks]
        pending_approvals = [
            approval for approval in state.approvals.values()
            if approval.status == ApprovalStatus.PENDING
        ]
        pending_approvals.sort(key=lambda item: (item.requested_at, item.approval_id))
        active_grants = [
            grant for grant in state.grants.values() if grant.status == GrantStatus.ACTIVE
        ]
        active_grants.sort(key=lambda item: (item.created_at, item.grant_id))
        artifacts = sorted(
            state.artifacts.values(), key=lambda item: (item.created_at, item.artifact_id)
        )[-self.max_artifacts:]
        if len(state.artifacts) > len(artifacts):
            truncated = True
        return active_tasks, pending_approvals, active_grants, artifacts, truncated

    @staticmethod
    def _build_dynamic_state(
        state: SessionState,
        *,
        active_tasks: list[Any],
        pending_approvals: list[Any],
        active_grants: list[Any],
        artifacts: list[Any],
    ) -> dict[str, Any]:
        """Build the host-generated machine-readable representation of the Session's current dynamic state.

        Args:
            state: Session snapshot supplying identity, revision, active goals, and adopted effect decisions.
            active_tasks: Bounded nonterminal Task records from ``_collect_dynamic_items``.
            pending_approvals: Pending approval records in deterministic order.
            active_grants: Active grant records in deterministic order.
            artifacts: Bounded newest artifact metadata records.

        Returns:
            JSON-compatible mapping with ``schema_version``, session identity/revision, permission profile, active goal IDs, Task summaries, pending approval summaries, grant scopes/uses, artifact metadata, and adopted effect-decision notes. It contains artifact summaries/digests, not artifact bodies.

        Example:
            For a paused chapter-12 write with one pending approval, the mapping's ``pending_approvals`` entry carries approval ID, kind, Task ID, risk summary, capability, resource scope, and subject digest for that approval."""
        return {
            "schema_version": 1,
            "session": {
                "session_id": state.session.session_id,
                "revision": state.session.event_revision,
                "project_id": state.session.project_id,
                "workspace_id": state.session.workspace_id,
                "novel_id": state.session.novel_id,
                "primary_world_id": state.session.primary_world_id,
                "active_turn_id": state.session.active_turn_id,
            },
            "permission_profile": state.session.permission_profile,
            "active_goal_ids": list(state.session.active_goal_ids),
            "tasks": [
                {
                    "task_id": task.task_id,
                    "goal": task.goal[:500],
                    "mode": task.mode.value,
                    "status": task.status.value,
                    "current_run_id": task.current_run_id,
                    "has_candidate": task.has_candidate,
                    "attempt_count": task.attempt_count,
                    "created_turn_id": task.created_turn_id,
                    "last_touched_turn_id": task.last_touched_turn_id,
                    "dependencies": list(task.dependencies),
                    "output_artifact_ids": list(task.output_artifact_ids),
                }
                for task in active_tasks
            ],
            "pending_approvals": [
                {
                    "approval_id": approval.approval_id,
                    "kind": approval.kind.value,
                    "task_id": approval.task_id,
                    "risk_summary": approval.risk_summary[:500],
                    "capability_id": approval.identity.capability_id,
                    "resource_scope": list(approval.identity.resource_scope),
                    "subject_digest": approval.identity.subject_digest,
                }
                for approval in pending_approvals
            ],
            "active_grants": [
                {
                    "grant_id": grant.grant_id,
                    "capability_id": grant.identity.capability_id,
                    "resource_scope": list(grant.identity.resource_scope),
                    "remaining_uses": grant.remaining_uses,
                    "expires_at": grant.expires_at,
                }
                for grant in active_grants
            ],
            "artifacts": [
                {
                    "artifact_id": artifact.artifact_id,
                    "kind": artifact.kind,
                    "digest": artifact.digest,
                    "summary": artifact.summary[:500],
                    "producer_task_id": artifact.producer_task_id,
                }
                for artifact in artifacts
            ],
            "effect_decisions": _effect_decision_notes(state),
        }

    @staticmethod
    def _build_dynamic_tail(
        state: SessionState,
        dynamic_state: dict[str, Any],
        *,
        active_tasks: list[Any],
        pending_approvals: list[Any],
        artifacts: list[Any],
        tail_reserve: int,
    ) -> tuple[str, bool]:
        """Serialize the dynamic Session payload into its reserved character budget, falling back to identifiers when required.

        Args:
            state: Session snapshot used for the final minimal revision marker fallback.
            dynamic_state: Full serializable mapping returned by ``_build_dynamic_state``.
            active_tasks: Bounded Tasks whose IDs are retained in the first fallback.
            pending_approvals: Bounded approvals whose IDs are retained in the first fallback.
            artifacts: Bounded artifacts whose IDs are retained in the first fallback.
            tail_reserve: Total reserved characters including host-state wrapper tags.

        Returns:
            ``(body, truncated)`` where body is compact canonical JSON. If the full payload is too large, it is reduced to session metadata and Task/approval/artifact/effect-decision IDs; if that still exceeds available space, only Session revision and ``projection_truncated`` remain.

        Example:
            If an unusually large set of chapter artifacts exceeds the 4,000-character tail reserve, the emitted state keeps their IDs instead of summaries and reports ``truncated=True``."""
        body = _canonical(dynamic_state)
        wrapper_prefix = "<session_state host_generated=\"true\">\n"
        wrapper_suffix = "\n</session_state>"
        available = tail_reserve - len(wrapper_prefix) - len(wrapper_suffix)
        truncated = False
        if len(body) > available:
            truncated = True
            fallback = {
                "schema_version": 1,
                "session": dynamic_state["session"],
                "projection_truncated": True,
                "active_task_ids": [task.task_id for task in active_tasks],
                "pending_approval_ids": [item.approval_id for item in pending_approvals],
                "artifact_ids": [item.artifact_id for item in artifacts],
                "chapter_commits": dynamic_state.get('chapter_commits', []),
                "effect_decision_ids": [
                    note["approval_id"] for note in dynamic_state["effect_decisions"]
                ],
            }
            body = _canonical(fallback)
            if len(body) > available:
                body = _canonical({
                    "revision": state.session.event_revision,
                    "projection_truncated": True,
                    "chapter_commits": [
                        {key: item.get(key) for key in ('draft_task_id', 'revision_count', 'approval', 'chapter', 'phase', 'status')}
                        for item in dynamic_state.get('chapter_commits', [])[-1:]
                    ],
                })
        return body, truncated


#: How many adopted effect decisions the dynamic state carries, newest first.
MAX_EFFECT_DECISION_NOTES = 10


def _effect_decision_notes(state: SessionState) -> list[dict[str, Any]]:
    """Return recent adopted effect-resolution decisions as host-generated notes without presenting user claims as verified facts.

    Args:
        state: Durable Session state containing effect-decision records.

    Returns:
        Up to ``MAX_EFFECT_DECISION_NOTES`` mappings, newest revision first, for records whose outcome is ``"APPLIED"``. ``WAIVE`` notes state the effect remains unknown; assertion notes retain the user's statement and explicitly label it as unverified. Superseded/conflicting decisions are excluded.

    Example:
        An applied waiver for uncertain chapter-save effect yields a note with ``kind="effect_waived"`` and the meaning that the effect remains unknown; a superseded answer does not appear."""
    adopted = sorted(
        (record for record in state.effect_decisions.values() if record.outcome == "APPLIED"),
        key=lambda record: record.revision,
        reverse=True,
    )[:MAX_EFFECT_DECISION_NOTES]
    notes: list[dict[str, Any]] = []
    for record in adopted:
        if record.decision_kind == "WAIVE":
            note = {
                "approval_id": record.approval_id,
                "reconciliation_id": record.reconciliation_id,
                "kind": "effect_waived",
                "meaning": "the user accepted that this effect stays unknown; it was not verified",
                "reason": record.reason[:500],
            }
        else:
            note = {
                "approval_id": record.approval_id,
                "reconciliation_id": record.reconciliation_id,
                "kind": "effect_asserted_by_user",
                "user_asserts": record.resolution_kind,
                "meaning": "the user's assertion about the effect; not machine-verified",
                "statement": record.statement[:500],
            }
        notes.append(note)
    return notes
