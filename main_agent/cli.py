"""UTF-8 terminal host for the existing TurnCoordinator public use cases."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Protocol, Sequence

from dotenv import load_dotenv

from graphMemory.config import resolve_model
from main_agent.memory_reference import MemoryReference
from agent.run_state import INLINE_EFFECT_DECISIONS
from durable_control.model.human_decision import HumanAnswer
from main_agent.chat_security import SecretRedactor
from main_agent.chat_records import (
    ApprovalDecision, ApprovalPrompt, BlockedEvent, ChatEvent, ChatRecord,
    ClosedEvent, CommandContext, CommitRetryEvent, DecisionEvent, EffectDecisionEvent, EffectsEvent,
    ErrorEvent, ErrorInfo, ModelCall, TurnEvent, WaiverNotice,
    render_error, render_event, serialize_record,
)
from main_agent.turn_result import TurnResult
from main_agent.runtime_contracts import ChildrenProgress
from main_agent.review_pause_view import pending_decision_notice
from main_agent.user_questions import AuthorQuestion


class SessionPort(Protocol):
    """Session queries used for presentation and startup identity checks."""

    def session_ids(self) -> tuple[str, ...]: ...
    def load_state(self, session_id: str) -> Any: ...
    def create_session(self, *, session_id: str, principal_id: str, project_id: str,
                       workspace_id: str, novel_id: str | None = None,
                       primary_world_id: str | None = None,
                       permission_profile: Mapping[str, Any] | None = None,
                       actor: str = "host", event_id: str | None = None,
                       occurred_at: str | None = None) -> Any: ...


class ChatRuntime(Protocol):
    """Public coordinator boundary; CLI never settles a durable Wait directly."""

    @property
    def store(self) -> SessionPort: ...

    async def submit(self, session_id: str, content: str, *,
                     memory_reference: MemoryReference | None = None) -> TurnResult: ...
    async def resume(self, session_id: str, turn_id: str) -> TurnResult: ...
    def end_failed_turn(self, session_id: str, turn_id: str) -> None: ...
    async def decide_approval(self, session_id: str, approval_id: str, *, approved: bool,
                              decided_by: str, reason: str = "") -> dict[str, Any]: ...
    async def decide_inline_effect(self, session_id: str, approval_id: str, *, decision: str,
                                   decided_by: str, reason: str = "") -> dict[str, Any]: ...
    def decidable_effects(self, session_id: str) -> tuple[Any, ...]: ...
    def decide_effect(self, session_id: str, reconciliation_id: str, answer: HumanAnswer, *, principal_id: str) -> Any: ...
    async def aclose(self) -> None: ...


def _question_text(question: AuthorQuestion) -> str:
    """Render the live author's question and its terminal actions."""
    return "\n".join((
        question.question,
        *(f"· {option}" for option in question.options),
        "输入选项或自由答复。输入 /end-question 可结束本轮。",
    ))


def _pause_message(result: TurnResult, state: Any) -> str:
    """Explain retryable failed-run pauses using persisted session facts only.

    Returns:
        Retry guidance only for paused_user with a reason and a failed latest
        run on that turn. Suspensions without failure evidence retain the
        unsupported notice. No turn or run state is changed.
    """
    turn = getattr(state, "turns", {}).get(result.turn_id)
    guard_notice = pending_decision_notice(state, result.turn_id)
    if guard_notice:
        return guard_notice
    runs = getattr(state, "agent_runs", {})
    last_run = runs.get(turn.agent_run_ids[-1]) if turn and turn.agent_run_ids else None
    tasks = getattr(state, 'tasks', {})
    if any(any(check.get('check_id') == 'chapter.draft.hard'
               for check in task.acceptance_spec.get('required_checks', ()))
           and (task.has_candidate or task.status.value == 'paused') for task in tasks.values()):
        return '宿主说明：本轮等待章节工作流处理，原因与下一步见下方章节状态。'
    if (result.status == "paused_user" and turn and turn.pause_reason
            and last_run and last_run.status == "failed"):
        return f"运行中止：{turn.pause_reason}\n可以输入 `/resume` 重试，或在重试后换个问法。"
    return "该暂停无法在命令行处理；可查看 /effects 中当前可决策的副作用。"


class ChatJournal:
    """Append sanitized UTF-8 conversation records and render the same safe text."""

    def __init__(self, path: Path, redactor: SecretRedactor, emit: Callable[[str], None] = print,
                 on_record: Callable[[dict[str, Any]], None] | None = None,
                 render_records: bool = True) -> None:
        """Bind sinks to a composition-owned secret snapshot without reading globals.

        Args:
            path: Append-only UTF-8 transcript destination.
            redactor: Immutable known-secret policy used for both output surfaces.
            emit: Console sink, receiving human-readable text only.
            on_record: Optional observer called with the sanitized persisted JSON.
            render_records: Whether to also emit the record's terminal rendering.
        """
        self.path = path
        self.emit = emit
        self.redactor = redactor
        self.on_record = on_record
        self.render_records = render_records

    def record(self, entry: ChatRecord) -> None:
        """Append one record, redacting credential values before file or console I/O.

        Args:
            entry: Named event and its input/timing/model-call context.

        Raises:
            OSError: Transcript cannot be appended; caller still closes runtime.
        """
        text = self.redactor.redact(json.dumps(serialize_record(entry), ensure_ascii=False))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")
        if self.on_record:
            self.on_record(json.loads(text))
        if self.render_records:
            self.emit(self.redactor.redact(render_event(entry.event)))


class ChatLoop:
    """Dispatch terminal commands through coordinator methods, retaining pauses."""

    def __init__(self, runtime: ChatRuntime, session: str, journal: ChatJournal,
                 audit_path: Path, clock: Callable[[], float]) -> None:
        self.runtime, self.session, self.journal = runtime, session, journal
        self.audit_path, self.clock = audit_path, clock
        self.pending: TurnResult | None = None
        self.failed = False
        self._children_progress: tuple[str, ...] = ()
        from main_agent.chapter_review_view import ChapterStatusPresenter
        commits = getattr(runtime, 'novel_commits', None)
        self.chapter_status = ChapterStatusPresenter(commits.snapshot if commits is not None else None)

    async def command(self, line: str, *, memory_reference: MemoryReference | None = None) -> None:
        """Handle one message/decision and journal its result and elapsed time.

        Args:
            line: User text or a slash command described by the CLI help.
            memory_reference: Optional host-verified memory selection on ordinary input.

        Errors preserve diagnostic messages and metadata through journal redaction.
        Failed commands leave the existing pending turn available for decisions.
        """
        started = self.clock()
        offset = self.audit_path.stat().st_size if self.audit_path.exists() else 0
        event: ChatEvent
        context_input = line
        try:
            command = line.partition(" ")[0]
            if command in {"/answer", "/end-question"}:
                context_input = command
            elif not line.startswith("/") and self._pending_question() is not None:
                context_input = "/answer"
            event = await self._dispatch_with_progress(line, memory_reference=memory_reference)
        except Exception as error:
            self.failed = True
            event = ErrorEvent(ErrorInfo.from_exception(error))
        context = CommandContext(self.session, context_input, round(self.clock() - started, 6),
                                 self._calls_since(offset), memory_reference)
        self.journal.record(ChatRecord(event, context))

    async def _dispatch_with_progress(self, line: str, *, memory_reference: MemoryReference | None = None) -> ChatEvent:
        """Poll authenticated host events while the normal command owns execution.

        This observer performs no decisions or domain writes. Fast operations get
        a final drain; unavailable presentation data cannot cancel the command.
        """
        from main_agent.chapter_review_view import ChapterReviewQuery
        store = self.runtime.store
        if not isinstance(store, ChapterReviewQuery):
            return await self._dispatch(line, memory_reference=memory_reference)
        cursor = len(store.events(self.session))
        operation = asyncio.create_task(self._dispatch(line, memory_reference=memory_reference))
        try:
            while True:
                await asyncio.wait((operation,), timeout=0.5)
                cursor = self._drain_progress(cursor)
                if operation.done():
                    return operation.result()
        finally:
            if not operation.done():
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)

    def _drain_progress(self, cursor: int) -> int:
        """Keep display failures outside command execution and its effect ownership."""
        from main_agent.chapter_progress_view import chapter_progress
        from main_agent.chapter_review_view import ChapterReviewQuery
        store = self.runtime.store
        if not isinstance(store, ChapterReviewQuery):
            return cursor
        try:
            events = store.events(self.session)
            progress = self.runtime.waiting_children() if isinstance(self.runtime, ChildrenProgress) else ()
            if progress != self._children_progress:
                for text in progress:
                    self.journal.emit(self.journal.redactor.redact(text))
                self._children_progress = progress
            for text in chapter_progress(events[cursor:]):
                self.journal.emit(self.journal.redactor.redact(text))
            return len(events)
        except Exception:
            return cursor

    async def _dispatch(self, line: str, *, memory_reference: MemoryReference | None = None) -> ChatEvent:
        """Route commands or reject new messages while a previous turn is pending.

        Args:
            line: Message or slash command from the shared interactive/script reader.
            memory_reference: Host-verified selection associated with a user message.

        Returns:
            Named operation event; blocked messages cause no coordinator submit.

        Raises:
            ValueError: Unknown command or resume without an active turn.
            Exception: Public coordinator operation refuses or fails.
        """
        command, _, rest = line.partition(" ")
        if command in {"/answer", "/end-question"}:
            return await self._question_command(command, rest)
        if command in {"/approve", "/reject"}:
            return await self._approval(command == "/approve", rest)
        if command == "/tool-effect":
            return await self._inline_effect(rest)
        if command == "/effects":
            return self._effects()
        if command == "/effect":
            return self._effect(rest)
        if command == "/retry-chapter":
            return self._retry_chapter(rest)
        if command == "/resume":
            active = self.runtime.store.load_state(self.session).session.active_turn_id
            if not active:
                raise ValueError("没有可恢复的当前轮次；可直接发送下一条消息。")
            if rest and rest != active:
                raise ValueError("当前轮次已变化，请查看最新状态。")
            read_recovery = getattr(self.runtime, "turn_recovery_status", None)
            if read_recovery is not None:
                status = read_recovery(self.session)
                if status is None or status["turn_id"] != active or not status["can_resume"]:
                    raise ValueError("当前无法续跑，请查看恢复状态。")
            return self._result(await self.runtime.resume(self.session, active))
        if command.startswith("/"):
            raise ValueError("未知命令；可用 /resume、/end-question、/approve、/reject、/tool-effect、/effects、/effect、/retry-chapter、/quit，格式见 --help。")
        question = self._pending_question()
        if question is not None:
            return await self._answer_question(question.question_id, line)
        if self.pending is not None:
            active = self.runtime.store.load_state(self.session).session.active_turn_id
            if active != self.pending.turn_id:
                self.pending = None
            elif not getattr(self.runtime, "accepts_review_message", lambda _session: False)(self.session):
                return BlockedEvent()
        if memory_reference is not None:
            return self._result(await self.runtime.submit(self.session, line, memory_reference=memory_reference))
        return self._result(await self.runtime.submit(self.session, line))

    def _pending_question(self) -> AuthorQuestion | None:
        """Read the current question, including after restarting the terminal."""
        reader = getattr(self.runtime, "pending_question", None)
        return reader(self.session) if reader else None

    async def _answer_question(self, question_id: str, answer: str) -> TurnEvent:
        submit = getattr(self.runtime, "answer_question")
        return self._result(await submit(self.session, question_id, answer))

    async def _question_command(self, command: str, rest: str) -> TurnEvent:
        """Route an explicitly addressed answer or cancellation to the shared host."""
        question = self._pending_question()
        if question is None:
            raise ValueError("当前没有待回答的问题。")
        if command == "/end-question":
            cancel = getattr(self.runtime, "cancel_question")
            return self._result(await cancel(self.session, rest or question.question_id))
        question_id, _, raw_answer = rest.partition(" ")
        answer = json.loads(raw_answer)
        if not isinstance(answer, str):
            raise ValueError("答复必须为文本。")
        return await self._answer_question(question_id, answer)

    async def _approval(self, approved: bool, rest: str) -> TurnEvent | DecisionEvent:
        """Decide the exact public approval, then expose its resumed turn if any.

        Args:
            approved: Human approval polarity; never inferred from model output.
            rest: Full approval ID or next, followed by an optional reason.

        Returns:
            Named decision event or resumed turn carrying the same decision.

        Raises:
            ValueError: next does not identify exactly one pending approval.
            Exception: Coordinator refuses/loses continuation; a decision may
                already be durable. The CLI does not roll it back or settle Waits.
        """
        identifier, _, reason = rest.strip().partition(" ")
        if identifier == "next":
            if self.pending is None or len(self.pending.pending_approval_ids) != 1:
                raise ValueError("next 需要恰好一项待审批请求；否则请指定完整审批ID。")
            identifier = self.pending.pending_approval_ids[0]
        decision = ApprovalDecision(identifier, approved, reason)
        return await self._decided_turn(await self._decide_permission(decision), decision)

    async def _decide_permission(self, decision: ApprovalDecision) -> Mapping[str, Any]:
        principal = self.runtime.store.load_state(self.session).session.principal_id
        return await self.runtime.decide_approval(
            self.session, decision.approval_id, approved=decision.approved,
            decided_by=principal, reason=decision.reason,
        )

    async def decide_observed_child(self, approval_id: str, approved: bool, reason: str) -> None:
        """Record a human decision while an existing caller observes the parent Turn.

        The approval coordinator owns the transition and resumes only the bound
        child. The existing parent observer retains ownership of the Turn reply.
        """
        started = self.clock()
        decision = ApprovalDecision(approval_id, approved, reason)
        event: ChatEvent
        try:
            await self._decide_permission(decision)
            event = DecisionEvent(decision)
        except Exception as error:
            event = ErrorEvent(ErrorInfo.from_exception(error))
        action = '/approve' if approved else '/reject'
        self.journal.record(ChatRecord(
            event, CommandContext(self.session, f'{action} {approval_id} {reason}'.rstrip(),
                                  round(self.clock() - started, 6), ()),
        ))

    async def _inline_effect(self, rest: str) -> TurnEvent | DecisionEvent:
        """Submit a human finding for the indicated Inline effect approval."""
        identifier, _, remaining = rest.strip().partition(" ")
        decision, _, reason = remaining.lstrip().partition(" ")
        if not identifier or decision not in INLINE_EFFECT_DECISIONS:
            raise ValueError("用法：/tool-effect 审批ID confirm_effect|confirm_no_effect|effect_unknown [依据]")
        principal = self.runtime.store.load_state(self.session).session.principal_id
        outcome = await self.runtime.decide_inline_effect(
            self.session, identifier, decision=decision, decided_by=principal, reason=reason,
        )
        return await self._decided_turn(outcome, ApprovalDecision(identifier, decision == "confirm_effect", reason, decision))

    async def _decided_turn(self, outcome: Mapping[str, Any], decision: ApprovalDecision) -> TurnEvent | DecisionEvent:
        """Present the decided approval and any continuation of the active Turn."""
        result = outcome.get("turn_result")
        if result is None:
            active = self.runtime.store.load_state(self.session).session.active_turn_id
            result = await self.runtime.resume(self.session, active) if active else None
        return replace(self._result(result), approval=decision) if result else DecisionEvent(decision)

    def _effects(self) -> EffectsEvent:
        """Snapshot eligible public obligations and registered waiver notices.

        Returns:
            Presentation-only event; the decision API revalidates eligibility at
            write time. No reconciliation state is changed by this query.
        """
        from main_agent.durable_v2.risk_notices import RISK_NOTICES

        return EffectsEvent(self.runtime.decidable_effects(self.session), tuple(
            WaiverNotice(n.notice_id, n.digest, n.text) for n in RISK_NOTICES.values()))

    def _effect(self, rest: str) -> EffectDecisionEvent:
        """Submit a canonical HumanAnswer through the public human-decision port.

        Args:
            rest: Reconciliation ID followed by its JSON decision body.

        Returns:
            Named decision outcome after the coordinator's transaction completes.

        Raises:
            ValueError: JSON cannot be decoded.
            Exception: HumanAnswer validation or the trusted decision API refuses
                the answer. No direct durable gateway call or retry is performed.
        """
        identifier, _, body = rest.partition(" ")
        principal = self.runtime.store.load_state(self.session).session.principal_id
        answer = HumanAnswer.from_payload(json.loads(body))
        outcome = self.runtime.decide_effect(self.session, identifier, answer, principal_id=principal)
        return EffectDecisionEvent(answer, outcome)

    def _retry_chapter(self, draft_task_id: str) -> CommitRetryEvent:
        """Ask the novel commit owner to retry the selected approved request."""
        novel = getattr(self.runtime, 'novel_commits', None)
        if novel is None or not draft_task_id:
            raise ValueError('没有可重试的章节入库请求。')
        result = novel.retry(self.session, draft_task_id)
        chapter = result['chapter']
        if result['status'] == 'dependency_unavailable':
            return CommitRetryEvent(chapter, f'第 {chapter} 章的入库依赖仍不可用。')
        return CommitRetryEvent(chapter, f'已请求重试第 {chapter} 章入库。')

    def _result(self, result: TurnResult) -> TurnEvent:
        """Retain nonterminal turns and snapshot only persisted public decision facts.

        Args:
            result: Coordinator result, including paused_user/paused_permission variants.

        Returns:
            Named turn record with approval identity, scope and risk summaries.
            Unsupported pauses remain pending and block subsequent submit calls.
            No command arguments or write content are inferred for presentation.
            An error or failed status also marks this loop's final exit as failed.
        """
        self.pending = result if result.status not in {"responded", "failed", "ended"} else None
        self.failed |= result.status == "failed" or result.error is not None
        prompts: tuple[ApprovalPrompt, ...] = ()
        effects = None
        message = ""
        if self.pending:
            state = self.runtime.store.load_state(self.session)
            prompts = tuple(
                ApprovalPrompt(key, state.approvals[key].identity.capability_id,
                               tuple(state.approvals[key].identity.resource_scope), state.approvals[key].risk_summary,
                               getattr(state.approvals[key], "parameter_preview", ""),
                               getattr(state.approvals[key], "inline_effect_choices", ()))
                for key in result.pending_approval_ids if key in state.approvals
            )
            effects = self._effects()
            if not result.pending_approval_ids:
                message = _pause_message(result, state)
        draft_findings = self._draft_findings(result.turn_id)
        if draft_findings:
            message = draft_findings
        from main_agent.chapter_review_view import ChapterReviewQuery
        if isinstance(self.runtime.store, ChapterReviewQuery):
            status = self.chapter_status.render(self.runtime.store, self.session)
            if status:
                message = "\n".join(part for part in (message, status) if part)
        question = self._pending_question() if self.pending else None
        if question is not None:
            message = _question_text(question)
        return TurnEvent(result, prompts, effects, message, question_id=question.question_id if question else None)

    def _draft_findings(self, turn_id: str) -> str:
        """Show persisted host hard-check findings even when a Task blocks the reply.

        This checkpoint displays evidence only; it does not approve the candidate
        or infer success from the model's narrative.
        """
        events = getattr(self.runtime.store, "events", None)
        if events is None:
            return ""
        from main_agent.chapter_draft_backend import HOST
        reports = [str(event.payload["summary"]) for event in events(self.session, turn_id=turn_id)
                   if event.actor == HOST and event.payload.get("kind") == "chapter-draft-check"]
        from main_agent.chapter_review_view import ChapterReviewQuery
        if isinstance(self.runtime.store, ChapterReviewQuery):
            reports = []  # The digest-bound host state view owns check presentation.
        return "\n".join(reports)

    def _calls_since(self, offset: int) -> tuple[ModelCall, ...]:
        """Read metadata appended during an operation after its public result.

        Args:
            offset: Byte position captured before dispatch against the shared audit.

        Returns:
            Typed call records, or empty when no audit file exists.

        Raises:
            OSError: Audit cannot be read.
            ValueError or TypeError: An audit entry is malformed; no raw provider
                response is used as a replacement for missing metadata.
        """
        if not self.audit_path.exists():
            return ()
        with self.audit_path.open("rb") as stream:
            stream.seek(offset)
            return tuple(ModelCall(**json.loads(line)) for line in stream if line.strip())


class ChatObservation:
    """Own the shared terminal/web commit observer and runtime shutdown order."""

    def __init__(self, runtime: ChatRuntime, emit: Callable[[str], None], *,
                 on_commits_changed: Callable[[], None] | None = None) -> None:
        """Bind a runtime and a sanitized progress sink without performing I/O."""
        from main_agent.novel_commit_gate import NovelCommitNotices
        self.runtime, self.emit = runtime, emit
        self.novel = getattr(runtime, 'novel_commits', None)
        self.dreaming = getattr(runtime, 'dreaming', None)
        self.notices = NovelCommitNotices()
        self.observer: asyncio.Task[None] | None = None
        self._on_commits_changed = on_commits_changed

    def drain(self) -> None:
        """Emit newly observed canonical commit facts; never advance work."""
        if self.novel:
            notices = self.notices.drain(self.novel.snapshot())
            for text in notices:
                self.emit(text)
            if notices and self._on_commits_changed is not None:
                self._on_commits_changed()

    async def start(self) -> None:
        """Recover approved commits before starting the idle notification task."""
        if self.novel:
            for diagnostic in await self.novel.recover() or ():
                self.emit(diagnostic)
            self.observer = asyncio.create_task(self._observe())
        if self.dreaming is not None:
            self.dreaming.start()

    async def _observe(self) -> None:
        while True:
            self.drain()
            await asyncio.sleep(0.25)

    async def close(self) -> None:
        """Cancel observation and close the runtime even if final display fails."""
        try:
            self.drain()
            if self.novel and any(item['status'] in {'pending', 'running', 'unknown'} for item in self.novel.snapshot()):
                self.emit('宿主通知：入库会在下次启动时继续；原批准请求和执行身份已保存。')
        finally:
            if self.observer:
                self.observer.cancel()
                await asyncio.gather(self.observer, return_exceptions=True)
            try:
                if self.dreaming is not None:
                    await self.dreaming.close()
            finally:
                await self.runtime.aclose()


async def run_chat(runtime: ChatRuntime, session: str, read_line: Callable[[], str],
                   journal: ChatJournal, audit_path: Path, *, clock: Callable[[], float] = perf_counter) -> int:
    """Run an injected input loop and always close its runtime, even on EOF/error.

    Args:
        runtime: Composed coordinator or offline double; session already exists.
        session: Session whose active turn is resumed before accepting new input.
        read_line: Synchronous terminal/script reader, raising EOFError at EOF.
        journal: Sanitized transcript sink.
        audit_path: Metadata-only model audit shared with isolated Workers.
        clock: Monotonic elapsed-time source, injectable for offline verification.

    Returns:
        Zero when no failure or pending turn remains, otherwise two.
    """
    loop = ChatLoop(runtime, session, journal, audit_path, clock)
    observation = ChatObservation(runtime, lambda text: journal.emit(journal.redactor.redact(text)))
    def read_input():
        try:
            return read_line()
        except (EOFError, StopIteration):
            return None
    try:
        await observation.start()
        question = loop._pending_question()
        if question is not None:
            journal.emit(journal.redactor.redact(_question_text(question)))
        elif runtime.store.load_state(session).session.active_turn_id:
            await loop.command("/resume")
        while True:
            observation.drain()
            raw = await asyncio.to_thread(read_input)
            observation.drain()
            if raw is None:
                break
            line = raw.strip()
            if line == "/quit":
                break
            if line:
                await loop.command(line)
    finally:
        try:
            await observation.close()
        finally:
            journal.record(ChatRecord(ClosedEvent(), CommandContext(session)))
    return 2 if loop.failed or loop.pending else 0


def parser() -> argparse.ArgumentParser:
    """Describe terminal arguments and the line-oriented script decision format."""
    result = argparse.ArgumentParser(description="织卷（Zhijuan）对话（默认 ask），UTF-8 每行一条消息。",
        epilog='命令：/quit；/resume；/end-question；/approve next|审批ID 理由；/reject next|审批ID 理由；'
               '/tool-effect 审批ID confirm_effect|confirm_no_effect|effect_unknown [依据]；'
               '/effects 显示可对账事项与放弃风险告知；/effect 对账ID JSON。'
               'JSON 为 HumanAnswer，例如 {"kind":"RESOLVE","resolution_kind":"EFFECT_NOT_OCCURRED","statement":"已核对未发生"}。'
               'WAIVE 需 kind、risk_notice_id、risk_notice_digest、reason（告知由 /effects 显示）。'
               '脚本与交互使用同一格式；next 仅在恰好一项审批时有效。自由文本是下一轮普通消息。'
               '无审批记录的 user_input、external_wait respond 无法在此处理。')
    result.add_argument("--workspace", type=Path, required=True)
    result.add_argument("--session", required=True)
    result.add_argument("--novel", required=True)
    result.add_argument("--model", default=None, help="覆盖 NOVELAGI_MODEL（默认 deepseek-flash）")
    result.add_argument("--chapter-commit-timeout-seconds", type=float, default=600,
                        help="单次章节编排超时秒数（至少 278，默认 600）")
    result.add_argument("--no-dreaming", dest="dreaming", action="store_false",
                        help="关闭当前宿主的后台项目记忆整理")
    result.add_argument("--permission-mode", choices=("ask", "auto", "manual", "bypass_permissions"), default="ask")
    result.add_argument("--sandbox", choices=("auto", "off"), default="auto")
    result.add_argument("--wsl-distro", default="Ubuntu-24.04")
    result.add_argument("--script", type=Path, help="UTF-8 文本，每行一条消息或决定")
    result.add_argument("--transcript", type=Path, help="追加 JSONL 对话记录，默认 workspace/.novelagi/chat/transcript.jsonl")
    return result


def _compose(args: argparse.Namespace, audit: Path) -> ChatRuntime:
    """Wire production providers and the existing durable coordinator without tools policy changes.

    Args:
        args: Parsed workspace/session/novel/model/permission CLI configuration.
        audit: Metadata-only model audit path shared with isolated Workers.

    Returns:
        Coordinator owning a host lease; caller must close it on every exit path.

    Raises:
        ValueError: Model/provider settings are invalid or credentials are missing.
        Exception: Existing database classification or host startup refuses startup.
            This function does not migrate databases or bypass those checks.
    """
    from main_agent.composition import create_main_agent_runtime
    from main_agent.production_providers import build
    from main_agent.runtime_config import MainAgentRuntimeConfig

    from workspace import WorkspaceManager
    WorkspaceManager(args.workspace).open_existing()
    providers = build({"model": resolve_model(args.model), "workspace": str(args.workspace.resolve()),
                       "novel": args.novel, "audit_path": str(audit.resolve())})
    runtime = create_main_agent_runtime(MainAgentRuntimeConfig(
        workspace_root=args.workspace, session_id=args.session, permission_mode=args.permission_mode,
        sandbox_mode=args.sandbox, wsl_distro=args.wsl_distro,
        write_roots=(args.workspace.resolve() / "drafts",),
        worker_bootstrap_timeout_seconds=60.0,
        chapter_commit_timeout_seconds=args.chapter_commit_timeout_seconds,
    ), providers)
    if getattr(args, "dreaming", True) and providers.memory_scope is not None:
        from main_agent.dreaming_production import build_durable_dreaming
        gateway = getattr(runtime, "durable_gateway", None)
        if gateway is None:
            raise RuntimeError("durable Dreaming requires the host durable gateway")
        runtime.dreaming = build_durable_dreaming(
            runtime.store, providers, gateway,
        )
    return runtime


def _ensure_session(runtime: ChatRuntime, args: argparse.Namespace) -> None:
    """Create a local session or require the existing session's exact novel binding.

    Args:
        runtime: Composed coordinator with the authoritative Session store.
        args: Requested session ID, novel ID and workspace root.

    Raises:
        ValueError: Existing session belongs to another novel; no session mutation.
        Exception: Session storage rejects creation or lookup.
    """
    if args.session not in runtime.store.session_ids():
        runtime.store.create_session(session_id=args.session, principal_id="local-user", project_id=args.novel,
                                     workspace_id=str(args.workspace.resolve()), novel_id=args.novel)
    elif runtime.store.load_state(args.session).session.novel_id != args.novel:
        raise ValueError("该会话属于另一部小说；请使用匹配的 --novel 或选择新会话。")


async def _run(args: argparse.Namespace, redactor: SecretRedactor | None = None) -> int:
    """Assemble one terminal session and keep startup failures from leaking its host.

    Args:
        args: Parsed CLI settings; scripts are read before host creation.
        redactor: Optional composition-owned snapshot; otherwise captured once here.

    Returns:
        Input loop's process exit status after coordinator shutdown.

    Raises:
        Exception: Script, composition or session validation fails; an already
            created runtime is closed before propagating session validation errors.
    """
    redactor = redactor or SecretRedactor.from_environment(dict(os.environ))
    transcript = args.transcript or args.workspace / ".novelagi/chat/transcript.jsonl"
    audit = args.workspace / ".novelagi/chat/model-calls.jsonl"
    # Read scripts before constructing a host so an unreadable script cannot leak it.
    lines = iter(args.script.read_text(encoding="utf-8-sig").splitlines()) if args.script else None
    from graphMemory.embedding.service_lifecycle import ensure_embedding_service
    with ensure_embedding_service():
        return await _run_with_service(args, redactor, transcript, audit, lines)


async def _run_with_service(args, redactor, transcript, audit, lines) -> int:
    """Keep the service ownership scope outside runtime construction and shutdown."""
    runtime = _compose(args, audit)
    try:
        _ensure_session(runtime, args)
    except BaseException:
        await runtime.aclose()
        raise
    def read() -> str:
        if lines is None:
            return input("你> ")
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None
    return await run_chat(runtime, args.session, read, ChatJournal(transcript, redactor), audit)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI settings and close the runtime before returning a process status.

    Args:
        argv: Optional arguments for tests; otherwise uses the process arguments.

    Returns:
        Zero on completed conversation, two on failure/pause, 130 on interruption.
        Diagnostic messages are redacted using the assembly-time secret snapshot.
    """
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8")
    load_dotenv()
    redactor = SecretRedactor.from_environment(dict(os.environ))
    args = parser().parse_args(argv)
    try:
        return asyncio.run(_run(args, redactor))
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(redactor.redact(render_error(ErrorInfo.from_exception(error))), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
