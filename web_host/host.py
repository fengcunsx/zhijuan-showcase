"""Session presentation and operation ownership over the shared ChatLoop."""
import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from collections.abc import Awaitable
from typing import Any, Callable
from agent.user_question import MAX_ANSWER_LENGTH

from main_agent.cli import ChatJournal, ChatLoop, ChatObservation, ChatRuntime, _ensure_session
from main_agent.chat_records import ChatRecord, ClosedEvent, CommandContext
from main_agent.chat_security import SecretRedactor
from main_agent.chapter_review_view import ChapterReviewQuery
from main_agent.durable_v2.sessions import SessionArchiveRefused
from main_agent.memory_reference import MemoryReference
from main_agent.models import ApprovalKind, ApprovalRecord
from web_host.contracts import ChapterReader, HostError, HostSettings, NovelMemoryReader
from web_host.approval_copy import project_approval_prompt
from web_host.chapter_review import chapter_review_snapshot, chapter_review_status
from web_host.events import SessionEvents
from web_host.memory_events import MemoryRevisionUnavailable
from web_host.recovery_copy import project_effects
from web_host.session_actions import SessionMetadataError, SessionMetadataStore


class WebHost:
    """Own one multi-session runtime, per-session operations and sanitized sinks.

    All operations and admission run on the ASGI event loop. Admission sets busy
    before scheduling, so two requests cannot both pass the same session gate.
    """

    def __init__(self, runtime: ChatRuntime, settings: HostSettings, redactor: SecretRedactor,
                 chapters: ChapterReader, *, transcript: Path, audit: Path,
                 new_id: Callable[[], str], clock: Callable[[], float] = perf_counter,
                 initial_session: str | None = None,
                 new_session_id: Callable[[], str] | None = None,
                 memory: NovelMemoryReader | None = None,
                 memory_revision: Callable[[], str] | None = None,
                 session_metadata: SessionMetadataStore | None = None,
                 live_execution: Callable[[], bool] | None = None,
                 on_idle: Callable[['WebHost'], Awaitable[bool]] | None = None) -> None:
        """Inject runtime/read ports, identities, elapsed clock and owned output paths."""
        self.runtime, self.settings, self.redactor, self.chapters = runtime, settings, redactor, chapters
        self.transcript, self.audit, self.new_id, self.clock = transcript, audit, new_id, clock
        self.new_session_id = new_session_id or new_id
        self.loops: dict[str, ChatLoop] = {}
        self.events: dict[str, SessionEvents] = {}
        self.operations: dict[str, str] = {}
        self.tasks: set[asyncio.Task[None]] = set()
        self._child_permission_operations: set[str] = set()
        self.closing = False
        self.initial_session = initial_session
        self.memory = memory
        self._read_memory_revision = memory_revision
        self._memory_revision = ""
        self._memory_check = asyncio.Event()
        self._memory_refresh_lock = asyncio.Lock()
        # Startup can be re-entered by the ASGI lifespan/settings replacement
        # path.  Keep recovery single-flight per host so a persisted Turn is
        # never resumed twice by two lifecycle callbacks.
        self._turn_recovery_lock = asyncio.Lock()
        self._turn_recovery_attempted: set[str] = set()
        self._turn_recovery_targets: dict[str, str] = {}
        self._turn_recovery_interval = 1.0
        self._turn_recovery_observer: asyncio.Task[None] | None = None
        self.observation = ChatObservation(runtime, self._progress, on_commits_changed=self._commits_changed)
        self._memory_observer: asyncio.Task[None] | None = None
        self.session_metadata = session_metadata or SessionMetadataStore(settings.workspace)
        self._live_execution = live_execution
        self._on_idle = on_idle
        self._idle_task: asyncio.Task[None] | None = None

    def set_idle_callback(self, callback: Callable[['WebHost'], Awaitable[bool]]) -> None:
        """Install the host-replacement callback used by deferred settings."""
        self._on_idle = callback

    def reconfiguration_busy(self) -> bool:
        """Tell settings admission whether shutting down would interrupt work."""
        if (self.operations or self._child_permission_operations
                or (self._live_execution is not None and self._live_execution())):
            return True
        # A Turn waiting for approval/effect has no Web operation in flight,
        # but replacing the host here would change the mode underneath the
        # original call.  Keep the effective settings until that Turn closes.
        for sid in self.runtime.store.session_ids():
            try:
                state = self.runtime.store.load_state(sid)
            except (KeyError, OSError, RuntimeError, ValueError):
                continue
            if (getattr(state.session, 'novel_id', None) == self.settings.novel
                    and getattr(state.session, 'active_turn_id', None)):
                return True
        return False

    def _progress(self, text: str) -> None:
        for events in self.events.values():
            events.publish({'type': 'progress', 'text': text})

    def _commits_changed(self) -> None:
        """Refresh durable commit state and schedule the published memory revision check."""
        self._memory_check.set()
        for events in self.events.values():
            events.publish({'type': 'commits_updated'})

    async def start(self) -> None:
        """Recover host jobs and reattach the selected persisted Turn once.

        The Web host owns presentation, not a second continuation protocol.  A
        selected session with a resumable active Turn is handed to the same
        ``ChatLoop`` ``/resume`` path used by the terminal.  The runtime keeps
        the durable Turn/Run identity and idempotency fence, so this does not
        submit the original user message or replay a committed reply.  Turns
        that still require a real approval/effect decision are left untouched
        for the browser's human fallback.

        Raises:
            HostError: If the configured initial session cannot be loaded.
        """
        if self.initial_session:
            _ensure_session(self.runtime, argparse.Namespace(session=self.initial_session, novel=self.settings.novel,
                                                           workspace=self.settings.workspace))
            state = self._raw_state(self.initial_session)
            if (not self._archived(state, self.initial_session)
                    and not self.session_metadata.is_hidden(self.settings.novel, self.initial_session)):
                self.session(self.initial_session)
        await self.observation.start()
        await self._resume_initial_turn()
        if self._read_memory_revision is not None:
            await self.refresh_memory_revision()
            self._memory_observer = asyncio.create_task(self._observe_memory())

    async def _resume_initial_turn(self) -> None:
        """Reattach safe active Turns through the existing public loop.

        This method deliberately does not manufacture a new user message.  A
        missing or conservative recovery status is treated as a no-op so the
        Web UI can expose the persisted state and any genuine human decision;
        the runtime remains the authority for the final continuation check.
        """
        if self.initial_session:
            # `start` only binds a visible/valid explicit session.  Do not
            # reopen a hidden or archived one merely because its old state
            # still carries an active marker.
            if self.initial_session not in self.loops:
                return
            sessions = (self.initial_session,)
        else:
            sessions = self._active_recovery_sessions()
        for sid in sessions:
            self.session(sid)
            active = getattr(self.state(sid).session, 'active_turn_id', None)
            if active:
                self._turn_recovery_targets.setdefault(sid, active)
            await self._resume_turn_once(sid)
        self._ensure_turn_recovery_observer()

    def _active_recovery_sessions(self) -> tuple[str, ...]:
        """Find visible active Turns belonging to this host's novel.

        The Web CLI normally leaves ``initial_session`` unset so the browser
        can choose among persisted sessions.  Recovery therefore discovers all
        unfinished sessions for this novel; each session still has its own
        admission gate and durable continuation identity.
        """
        sessions: list[str] = []
        for sid in self.runtime.store.session_ids():
            try:
                state = self._raw_state(sid)
            except (HostError, KeyError, ValueError):
                continue
            if (getattr(state.session, 'novel_id', None) != self.settings.novel
                    or not getattr(state.session, 'active_turn_id', None)
                    or self._archived(state, sid)
                    or self.session_metadata.is_hidden(self.settings.novel, sid)):
                continue
            sessions.append(sid)
        return tuple(sessions)

    async def _resume_turn_once(self, sid: str) -> None:
        """Schedule one safe active Turn through the existing public loop."""
        async with self._turn_recovery_lock:
            if sid in self._turn_recovery_attempted:
                self._turn_recovery_targets.pop(sid, None)
                return
            try:
                state = self.state(sid)
            except (HostError, KeyError):
                self._turn_recovery_targets.pop(sid, None)
                return
            turn_id = getattr(state.session, 'active_turn_id', None)
            if not turn_id:
                self._turn_recovery_targets.pop(sid, None)
                return
            expected = self._turn_recovery_targets.get(sid)
            if expected is not None and expected != turn_id:
                self._turn_recovery_targets.pop(sid, None)
                return
            read_status = getattr(self.runtime, 'turn_recovery_status', None)
            if callable(read_status):
                status = read_status(sid)
                if not status or status.get('turn_id') != turn_id:
                    self._turn_recovery_targets.pop(sid, None)
                    return
                if status.get('failure'):
                    # A recorded MainAgent failure is awaiting the author's
                    # choice to continue or end this Turn.
                    self._turn_recovery_targets.pop(sid, None)
                    return
                if not status.get('can_resume'):
                    # A durable Worker/child may still be settling after the
                    # host restart. Keep polling those read-only phases; real
                    # human blockers and stale turns stop automatic recovery.
                    if status.get('phase') not in {'running', 'waiting'}:
                        self._turn_recovery_targets.pop(sid, None)
                    return
            self._turn_recovery_attempted.add(sid)
            self._turn_recovery_targets.pop(sid, None)
            try:
                # Reuse the normal admission/single-flight path instead of
                # blocking ASGI startup on a model call.  `_execute` still
                # invokes the existing ChatLoop `/resume` command, so the
                # durable runtime owns the original Run/Turn identity.
                self.admit(sid, 'resume', f'/resume {turn_id}')
            except HostError:
                # The persisted state may have changed between the read-only
                # probe and admission.  Leave the current state visible for
                # the normal browser recovery/fallback path.
                return

    def _ensure_turn_recovery_observer(self) -> None:
        """Own one read-only probe task while startup Turns are settling."""
        if not self._turn_recovery_targets or self.closing:
            return
        if self._turn_recovery_observer is None or self._turn_recovery_observer.done():
            self._turn_recovery_observer = asyncio.create_task(self._observe_turn_recovery())

    async def _observe_turn_recovery(self) -> None:
        """Wait for startup Runs to become eligible, never retrying a Run."""
        try:
            while self._turn_recovery_targets and not self.closing:
                await asyncio.sleep(self._turn_recovery_interval)
                for sid in tuple(self._turn_recovery_targets):
                    await self._resume_turn_once(sid)
        finally:
            self._turn_recovery_observer = None

    def memory_reader(self) -> NovelMemoryReader:
        """Return the read-only view fixed to this host's novel."""
        if self.memory is None:
            raise HostError(503, '当前宿主没有连接记忆读取服务')
        return self.memory

    def memory_event(self) -> dict[str, str] | None:
        """Return the last committed revision so reconnects can reread the view."""
        if self._memory_revision:
            return {'type': 'memory_updated', 'revision': self._memory_revision}
        return None

    async def refresh_memory_revision(self) -> None:
        """Broadcast an invalidation after the committed receipt set changes."""
        if self._read_memory_revision is None:
            return
        async with self._memory_refresh_lock:
            try:
                revision = await asyncio.to_thread(self._read_memory_revision)
            except (OSError, MemoryRevisionUnavailable):
                return
            if revision == self._memory_revision:
                return
            self._memory_revision = revision
            event = self.memory_event()
            if event is not None:
                for events in self.events.values():
                    events.publish(event)

    async def _observe_memory(self) -> None:
        """Watch published chapters and repairs across isolated worker processes."""
        while True:
            try:
                await asyncio.wait_for(self._memory_check.wait(), timeout=1)
            except TimeoutError:
                pass
            self._memory_check.clear()
            await self.refresh_memory_revision()

    def state(self, sid: str) -> Any:
        """Validate exact novel ownership before exposing a session; no mutation."""
        if sid not in self.runtime.store.session_ids():
            raise HostError(404, '会话不存在')
        state = self.runtime.store.load_state(sid)
        if state.session.novel_id != self.settings.novel:
            raise HostError(404, '会话不存在')
        if self._archived(state, sid) or self.session_metadata.is_hidden(self.settings.novel, sid):
            raise HostError(404, '会话不存在')
        return state

    def _raw_state(self, sid: str) -> Any:
        """Load a current-novel session without hiding an archived row."""
        if sid not in self.runtime.store.session_ids():
            raise HostError(404, '会话不存在')
        state = self.runtime.store.load_state(sid)
        if state.session.novel_id != self.settings.novel:
            raise HostError(404, '会话不存在')
        return state

    def _archived(self, state: Any, sid: str) -> bool:
        """Recognize both durable and host-local archive markers."""
        status = getattr(state.session, 'status', None)
        value = getattr(status, 'value', status)
        return str(value).lower() == 'archived' or self.session_metadata.is_archived(self.settings.novel, sid)

    def session(self, sid: str) -> ChatLoop:
        """Lazily bind shared dispatcher and transcript broadcast for a valid session."""
        self.state(sid)
        if sid not in self.loops:
            events = SessionEvents(self.transcript, sid, self.redactor)
            self.events[sid] = events
            journal = ChatJournal(self.transcript, self.redactor,
                                  lambda text: events.publish({'type': 'progress', 'text': text}), events.recorded,
                                  render_records=False)
            self.loops[sid] = ChatLoop(self.runtime, sid, journal, self.audit, self.clock)
        return self.loops[sid]

    def create_session(self, sid: str | None) -> dict[str, Any]:
        """Use terminal session binding; reject an existing ID instead of reopening it."""
        if self.closing:
            raise HostError(409, '宿主正在关闭')
        sid = sid if sid is not None else self.new_session_id()
        if not sid.strip() or len(sid) > 200 or any(c.isspace() for c in sid):
            raise HostError(400, '会话 ID 无效')
        if sid in self.runtime.store.session_ids():
            raise HostError(409, '会话 ID 已存在')
        _ensure_session(self.runtime, argparse.Namespace(session=sid, novel=self.settings.novel,
                                                       workspace=self.settings.workspace))
        try:
            # Creation is already durable; this only initializes presentation
            # metadata when the title is first shown or edited.
            self.session_metadata.title(self.settings.novel, sid)
        except SessionMetadataError as error:
            raise HostError(500, str(error)) from error
        return self.snapshot(sid)

    def sessions(self, *, hidden: bool = False) -> list[dict[str, Any]]:
        """Read creation/activity from persisted projections, pending from active_turn_id."""
        result: list[dict[str, Any]] = []
        for sid in self.runtime.store.session_ids():
            state = self.runtime.store.load_state(sid)
            if state.session.novel_id != self.settings.novel or self._archived(state, sid):
                continue
            if self.session_metadata.is_hidden(self.settings.novel, sid) != hidden:
                continue
            result.append(dict(session_id=sid, title=self.session_metadata.title(self.settings.novel, sid),
                               created_at=state.session.created_at,
                               has_unfinished_turn=bool(state.session.active_turn_id),
                               last_record_at=state.session.updated_at))
        return result

    def set_session_hidden(self, sid: str, hidden: bool) -> dict[str, Any]:
        """Move a session between visible lists while retaining recovery access."""
        state = self._raw_state(sid)
        if self._archived(state, sid):
            raise HostError(404, '会话不存在')
        if sid in self.operations:
            raise HostError(409, '当前操作还未结束，暂时无法隐藏会话')
        self.session_metadata.set_hidden(self.settings.novel, sid, hidden)
        return {"session_id": sid, "hidden": hidden}

    def rename_session(self, sid: str, title: str) -> dict[str, Any]:
        """Set a display title without changing the immutable session stream."""
        self.state(sid)
        title = title.strip()
        if not title:
            raise HostError(400, '会话名称不能为空')
        if len(title) > 200:
            raise HostError(400, '会话名称不能超过 200 个字符')
        try:
            self.session_metadata.rename(self.settings.novel, sid, title)
        except SessionMetadataError as error:
            raise HostError(500, str(error)) from error
        return {'session_id': sid, 'title': title}

    def archive_session(self, sid: str) -> dict[str, Any]:
        """Durably archive an idle session and hide it from this host.

        The production runtime's ``archive`` method owns the durable archive
        gate.  Test or lightweight runtimes without that port still receive a
        host-local logical archive after the same active/pending checks; no
        durable history is ever deleted.

        Raises:
            HostError: 404 for another novel/missing session, or 409 while the
                session has an active turn, pending approval/effect, or the
                durable archive gate refuses it.
        """
        state = self._raw_state(sid)
        if self._archived(state, sid):
            return {'session_id': sid, 'archived': True}
        if sid in self.operations or state.session.active_turn_id:
            raise HostError(409, '会话仍有未完成的轮次，不能删除')
        if any(str(item.status) == 'pending' for item in getattr(state, 'approvals', {}).values()):
            raise HostError(409, '会话仍有待处理审批，不能删除')
        try:
            if tuple(self.runtime.decidable_effects(sid)):
                raise HostError(409, '会话仍有待处理对账，不能删除')
        except AttributeError:
            # A minimal injected runtime may not expose effect queries; the
            # durable runtime archive gate remains authoritative when present.
            pass

        archive = getattr(self.runtime, 'archive', None)
        if callable(archive):
            try:
                archive(sid)
            except SessionArchiveRefused as error:
                raise HostError(409, '会话仍有未完成的持久化工作，不能删除') from error
            except (RuntimeError, ValueError) as error:
                raise HostError(409, str(error)) from error
        try:
            self.session_metadata.archive(self.settings.novel, sid)
        except SessionMetadataError as error:
            raise HostError(500, str(error)) from error
        self.loops.pop(sid, None)
        self.events.pop(sid, None)
        return {'session_id': sid, 'archived': True}

    def snapshot(self, sid: str) -> dict[str, Any]:
        """Project persisted approvals, effects and chapter facts without decisions."""
        state = self.state(sid)
        loop = self.session(sid)
        pending = [(aid, item) for aid, item in state.approvals.items() if str(item.status) == 'pending']
        raw_effects = asdict(loop._effects())
        read_effects = getattr(self.runtime, 'describe_effects', None)
        descriptions = {}
        if read_effects is not None and (raw_effects['obligations'] or any(
            getattr(item, 'inline_effect_choices', ()) for _, item in pending
        )):
            descriptions = {item['reconciliation_id']: item for item in read_effects(sid)}
        optional_effects = self._optional_effect_ids(sid)
        prompts = [self._approval_prompt(state, sid, aid, item, descriptions.get(aid)) for aid, item in pending]
        review = (chapter_review_snapshot(self.runtime.store, sid, state=state)
                  if isinstance(self.runtime.store, ChapterReviewQuery) else None)
        review_status = (chapter_review_status(self.runtime.store, sid, state=state)
                         if isinstance(self.runtime.store, ChapterReviewQuery) else None)
        # The CLI presenter retains a verbose diagnostic history for terminal
        # troubleshooting.  The web surface has a self-contained candidate
        # card instead, so its legacy banner stays concise and disappears as
        # soon as the persisted exact approval is no longer pending.
        chapter = (f"第 {review['chapter']} 章：候选稿已保存，等待审阅。"
                   if review is not None else '')
        snapshot = dict(session_id=sid, active_turn_id=state.session.active_turn_id,
                        busy=sid in self.operations, operation=self.operations.get(sid), approval_prompts=prompts,
                        effects=project_effects(raw_effects, descriptions, optional_ids=optional_effects), chapter_status=chapter,
                        chapter_review_status=review_status, recovery=self.turn_recovery(sid),
                        chapter_commits=self.session_commits(sid))
        if review is not None:
            snapshot['chapter_review'] = review
        read_questions = getattr(self.runtime, 'question_history', None)
        if read_questions:
            snapshot['questions'] = [asdict(item) for item in read_questions(sid)]
        return snapshot

    @staticmethod
    def _active_child_permission(state: Any, item: ApprovalRecord) -> bool:
        """Verify that this is a Tool permission owned by the active Turn's child."""
        run = getattr(state, 'agent_runs', {}).get(getattr(item, 'agent_run_id', None))
        return bool(
            getattr(item, 'kind', None) == ApprovalKind.TOOL_PERMISSION
            and run is not None and run.task_id and run.task_id == item.task_id
            and run.agent_id != 'main-agent' and run.turn_id == state.session.active_turn_id
        )

    def _approval_prompt(self, state: Any, sid: str, aid: str, item: ApprovalRecord,
                         description: dict[str, Any] | None) -> dict[str, Any]:
        prompt = project_approval_prompt(aid, item, description=description)
        if self._active_child_permission(state, item):
            prompt['actionable_while_busy'] = sid not in self._child_permission_operations
        return prompt

    def _optional_effect_ids(self, sid: str) -> set[str]:
        """Mark only current-turn recoverable effects as browser-optional.

        The session effect endpoint intentionally returns obligations from the
        whole session. A resumable current Turn must not hide an unrelated
        remote or unidentified obligation, so the optional set is derived from
        that Turn's recovery view rather than from the session-wide list.
        """
        read = getattr(self.runtime, 'turn_recovery_status', None)
        if not callable(read):
            return set()
        try:
            status = read(sid)
        except Exception:
            return set()
        if not status or not status.get('can_resume'):
            return set()
        return {
            str(item.get('reconciliation_id'))
            for item in status.get('effects', ())
            if isinstance(item, dict) and item.get('state') == 'OPEN' and item.get('reconciliation_id')
        }

    def turn_recovery(self, sid: str) -> dict[str, Any] | None:
        """Read available continuation actions from the host runtime."""
        read = getattr(self.runtime, 'turn_recovery_status', None)
        status = read(sid) if read is not None else None
        if status is None:
            return None
        labels = {'ready': '待执行', 'running': '执行中', 'waiting': '等待结果', 'cancelling': '正在停止',
                  'finalizing': '正在收尾', 'success': '完成', 'failure': '失败', 'cancelled': '已取消',
                  'terminal': '已结束'}
        projected = {
            key: status[key] for key in ('turn_id', 'phase', 'message', 'can_resume', 'description', 'blockers')
            if key in status
        } | {'runs': [
            {'title': run['title'], 'description': run['description'],
             'status': labels.get(run['status'], '状态待确认')}
            for run in status.get('runs', ())
        ]}
        # ``failure`` is an explicit, bounded author-facing projection.  Do
        # not leak the durable Run record or the original exception here.  The
        # runtime remains the authority for ``can_end`` and rechecks it when
        # the synchronous end action is admitted below.
        failure = status.get('failure')
        if isinstance(failure, dict):
            projected['failure'] = {
                key: failure[key] for key in ('code', 'message', 'can_end')
                if key in failure
            }
        return projected

    def admit_resume(self, sid: str, turn_id: str) -> dict[str, str]:
        """Accept a browser continuation only for its exact currently resumable Turn."""
        if self.state(sid).session.active_turn_id != turn_id:
            raise HostError(409, '当前轮次已变化，请查看最新状态。', 'stale_turn')
        return self.admit(sid, 'resume', f'/resume {turn_id}')

    def end_failed_turn(self, sid: str, turn_id: str) -> dict[str, str]:
        """Synchronously close an author-visible MainAgent failure.

        This is a narrow host action, not a second recovery protocol.  The
        runtime rechecks the exact Turn, its failure classification, unfinished
        child work and uncertain effects before appending ``TurnFinished``.
        The host only serializes the request with other Web operations and
        publishes the existing busy event so every browser tab refreshes its
        snapshot.

        Raises:
            HostError: If the session is busy, the Turn is stale, the runtime
                cannot close this failure, or its durable preconditions reject
                the action.

        Returns:
            A small synchronous result.  No operation worker is left behind.
        """
        if self.closing or sid in self.operations or sid in self._child_permission_operations:
            raise HostError(409, '会话正忙', 'session_busy')
        # Bind the normal per-session transcript/event sink even when this is
        # the browser's first request for the session.  The durable close is
        # still delegated to the runtime, but the busy refresh must have a
        # subscriber queue to publish to.
        self.session(sid)
        state = self.state(sid)
        if state.session.active_turn_id != turn_id:
            raise HostError(409, '当前轮次已变化，请查看最新状态。', 'stale_turn')
        recovery = self.turn_recovery(sid)
        failure = recovery.get('failure') if recovery is not None else None
        if not isinstance(failure, dict) or not failure.get('can_end'):
            raise HostError(409, '当前轮次不是可结束的失败轮次，请先查看最新状态。', 'turn_not_endable')
        end = getattr(self.runtime, 'end_failed_turn', None)
        if not callable(end):
            raise HostError(409, '当前宿主不支持结束失败轮次。', 'turn_end_unavailable')

        self.operations[sid] = 'end_turn'
        self.events[sid].publish({'type': 'busy', 'busy': True, 'operation': 'end_turn'})
        try:
            end(sid, turn_id)
        except (RuntimeError, ValueError) as error:
            raise HostError(409, str(error), 'turn_end_conflict') from error
        finally:
            self.operations.pop(sid, None)
            self.events[sid].publish({'type': 'busy', 'busy': False, 'operation': None})
            self._schedule_idle_callback()
        return {'turn_id': turn_id, 'status': 'ended'}

    def admit_question(self, sid: str, question_id: str, *, answer: str | None = None) -> dict[str, str]:
        """Serialize an answer or cancellation against the exact open question."""
        self.state(sid)
        pending = getattr(self.runtime, 'pending_question', lambda _: None)(sid)
        if pending is None or pending.question_id != question_id:
            raise HostError(409, '这个问题已经处理，请查看当前轮次。', 'stale_question')
        if answer is None:
            return self.admit(sid, 'end_turn', f'/end-question {question_id}')
        if not answer.strip() or len(answer.strip()) > MAX_ANSWER_LENGTH:
            raise HostError(400, f'请输入 1 至 {MAX_ANSWER_LENGTH} 字的答复。')
        return self.admit(sid, 'question_answer', f'/answer {question_id} {json.dumps(answer, ensure_ascii=False)}')

    def admit_commit_retry(self, sid: str, draft_task_id: str) -> dict[str, str]:
        """Admit the same approved chapter request through the shared dispatcher."""
        self.state(sid)
        if not any(item['draft_task_id'] == draft_task_id and item['can_retry'] for item in self.commits()):
            raise HostError(409, '原入库请求当前无法重试，请查看最新状态。', 'commit_not_retryable')
        return self.admit(sid, 'chapter_retry', f'/retry-chapter {draft_task_id}')

    def admit_approval(self, sid: str, approval: ApprovalRecord, approved: bool,
                       reason: str) -> dict[str, str]:
        """Accept a child Tool decision without replacing an active parent observer."""
        if self.closing or sid in self._child_permission_operations:
            raise HostError(409, '会话正忙')
        if sid not in self.operations or not self._active_child_permission(self.state(sid), approval):
            action = '/approve' if approved else '/reject'
            return self.admit(sid, 'approval', f'{action} {approval.approval_id} {reason}')
        operation_id = self.new_id()
        self._child_permission_operations.add(sid)
        task = asyncio.create_task(self._decide_observed_child(sid, approval.approval_id, approved, reason))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return {'operation_id': operation_id}

    async def _decide_observed_child(self, sid: str, approval_id: str, approved: bool, reason: str) -> None:
        try:
            await self.session(sid).decide_observed_child(approval_id, approved, reason)
        finally:
            self._child_permission_operations.discard(sid)
            self._schedule_idle_callback()

    def admit(self, sid: str, operation: str, command: str, *,
              memory_reference: MemoryReference | None = None) -> dict[str, str]:
        """Validate state, claim one operation, then schedule the shared dispatcher.

        Raises:
            HostError: Missing session (404), busy/invalid turn or decision (409).
        """
        loop = self.session(sid)
        state = self.state(sid)
        if self.closing or sid in self.operations or sid in self._child_permission_operations:
            raise HostError(409, '会话正忙')
        active = state.session.active_turn_id
        if operation == 'resume':
            recovery = self.turn_recovery(sid)
            if not active or recovery is None or recovery['turn_id'] != active or not recovery['can_resume']:
                raise HostError(409, '当前无法续跑，请查看恢复状态。', 'turn_not_resumable')
        if memory_reference is not None and active:
            raise HostError(409, '请结束当前轮次后再发送带记忆引用的消息')
        if operation == 'message' and active and getattr(self.runtime, 'pending_question', lambda _: None)(sid):
            raise HostError(409, '当前轮次在等待答复，请使用问题的回答入口。', 'question_pending')
        if operation == 'message' and active and not getattr(self.runtime, 'accepts_review_message', lambda _: False)(sid):
            raise HostError(409, '当前轮尚未结束，请先续跑或决定审批')
        operation_id = self.new_id()
        self.operations[sid] = operation
        self.events[sid].publish({'type': 'busy', 'busy': True, 'operation': operation})
        task = asyncio.create_task(self._execute(sid, loop, command, memory_reference))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return {'operation_id': operation_id}

    async def _execute(self, sid: str, loop: ChatLoop, command: str,
                       memory_reference: MemoryReference | None) -> None:
        try:
            await loop.command(command, memory_reference=memory_reference)
            await self.refresh_memory_revision()
        finally:
            self.operations.pop(sid, None)
            self.events[sid].publish({'type': 'busy', 'busy': False, 'operation': None})
            self._schedule_idle_callback()

    def _schedule_idle_callback(self) -> None:
        """Run deferred host work after the current operation task unwinds."""
        if self._on_idle is None or self.closing:
            return
        if self._idle_task is None or self._idle_task.done():
            self._idle_task = asyncio.create_task(self._drain_idle_callback())

    def schedule_idle_check(self) -> None:
        """Wake deferred settings after a request observes a busy host."""
        self._schedule_idle_callback()

    async def _drain_idle_callback(self) -> None:
        """Retry deferred host work while a durable Worker is still settling."""
        # Let `_execute` leave its finally block before a callback can close the
        # host; otherwise close() would see the callback as the current task.
        await asyncio.sleep(0)
        while not self.closing and self._on_idle is not None:
            try:
                ready = await self._on_idle(self)
            except Exception as error:  # pragma: no cover - defensive UI path
                self._progress('延迟设置暂未应用：' + self.redactor.redact(str(error)))
                return
            if ready:
                return
            await asyncio.sleep(1)

    def commits(self) -> list[dict[str, Any]]:
        """Return approved chapter progress and currently eligible retry targets."""
        novel = getattr(self.runtime, 'novel_commits', None)
        records = novel.snapshot() if novel else []
        blocked = any(item['status'] in {'pending', 'running', 'unknown'} for item in records)
        return [{
            'chapter': item['chapter'], 'draft_task_id': item['draft_task_id'],
            'source_session': item['source_session'], 'phase': item['phase'],
            'status': item['status'], 'message': self._commit_copy(item),
            'can_retry': (not blocked and item['status'] in {'failed', 'dependency_unavailable'}
                          and item.get('budget_used', 0) < 3),
        } for item in records]

    @staticmethod
    def _commit_copy(item: dict[str, Any]) -> str:
        if item.get('recovery_hint') == 'workspace_changed':
            return '入库期间的文件版本与记录不一致。已保留工作区文件，请先核对 Git 版本和改动。'
        if item['status'] == 'dependency_unavailable':
            return str(item.get('message', ''))
        return ''

    def session_commits(self, sid: str) -> list[dict[str, Any]]:
        """Include active novel work and the most recent result from this chat."""
        commits = self.commits()
        unfinished = [item for item in commits if item['status'] != 'completed']
        last_completed = max((item for item in commits if item['source_session'] == sid
                              and item['status'] == 'completed'),
                             key=lambda item: item['chapter'], default=None)
        if last_completed is not None:
            unfinished.append(last_completed)
        return unfinished

    async def close(self, *, record_sessions: bool = True) -> None:
        """Stop admission, cancel operations/observer, close runtime, append closed rows."""
        self.closing = True
        idle_task = self._idle_task
        if idle_task is not None and idle_task is not asyncio.current_task():
            idle_task.cancel()
        turn_recovery_observer = self._turn_recovery_observer
        if turn_recovery_observer is not None:
            turn_recovery_observer.cancel()
        if self._memory_observer is not None:
            self._memory_observer.cancel()
        for task in tuple(self.tasks):
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if self._memory_observer is not None:
            await asyncio.gather(self._memory_observer, return_exceptions=True)
        if turn_recovery_observer is not None:
            await asyncio.gather(turn_recovery_observer, return_exceptions=True)
        if idle_task is not None and idle_task is not asyncio.current_task():
            await asyncio.gather(idle_task, return_exceptions=True)
        try:
            await self.observation.close()
        finally:
            if record_sessions:
                for sid, loop in self.loops.items():
                    loop.journal.record(ChatRecord(ClosedEvent(), CommandContext(sid)))
