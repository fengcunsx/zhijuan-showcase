"""Novel-owned commit admission and read-only state; no background Session writes."""
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Mapping, Protocol

from agent.execution import ExecutionPolicyError
from main_agent.acceptance import content_digest
from main_agent.chapter_commit import accepted_chapter, commit_execution_key, commit_tasks
from main_agent.chapter_draft_backend import DraftEvents
from main_agent.chapter_sequence import ChapterNumbering, FinalizedChapters
from main_agent.events import EventType
from main_agent.novel_commit_records import DEPENDENCY_NOT_STARTED, CommitAttempt, CommitIntent, CommitRecords
from main_agent.commit_dependencies import CommitDependencyProbe, DependencyReport

ADAPTER_ID = 'novel_chapter_commit'


class CommitRuns(Protocol):
    """Existing durable commands/receipts; the Engine alone advances executions."""
    def get(self, run_id: str) -> Any: ...
    def create(self, intent: CommitIntent, attempt: CommitAttempt) -> None: ...
    def bind(self, gateway: Any) -> None: ...


class CommitJournals(FinalizedChapters, Protocol):
    def load(self, novel_id: str, volume: int, chapter: int) -> dict | None: ...


class CommitApprovalSessions(DraftEvents, Protocol):
    def session_ids(self) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class NovelCommitStatus:
    """A fresh projection of canonical records, safe for notices and model context."""
    draft_task_id: str
    source_session: str
    chapter: int
    request_digest: str
    run_id: str
    attempt: int
    phase: str
    status: str
    message: str
    budget_used: int = 0
    recovery_hint: str = ''

    @property
    def active(self) -> bool:
        return self.status in {'pending', 'running', 'unknown'}


@dataclass(frozen=True)
class CommitRecoveryDiagnostic:
    """A sanitized per-draft startup failure, never a conversation event."""
    session_id: str
    draft_task_id: str
    code: str
    message: str

    def line(self) -> str:
        """Render one host line identifying the skipped draft and next action."""
        return (f'宿主恢复诊断：会话 {self.session_id}，草稿 {self.draft_task_id} '
                f'[{self.code}]：{self.message}；本次跳过该草稿，继续启动。请核对该草稿及已有提交记录，不要改正文盲目重发。')


@dataclass(frozen=True)
class NovelCommitRecovery:
    """Only newly repaired missing hooks may produce a foreground start audit."""
    started: tuple[NovelCommitStatus, ...]
    diagnostics: tuple[CommitRecoveryDiagnostic, ...]


class NovelCommitQuery:
    """Query all source sessions through novel indexes and durable Run identities."""
    def __init__(self, records: CommitRecords, runs: CommitRuns, journals: CommitJournals):
        self.records, self.runs, self.journals = records, runs, journals

    def statuses(self, *, novel_id: str | None = None) -> tuple[NovelCommitStatus, ...]:
        """Read fresh evidence for one novel, or the entire workspace for admission gates."""
        return tuple(self.status(intent) for intent in self.records.all()
                     if (intent.attempts or intent.blocked_dependencies)
                     and (novel_id is None or intent.request["chapter_request"]["novel_id"] == novel_id))

    def status(self, intent: CommitIntent) -> NovelCommitStatus:
        """Project one approved intent from admission or execution evidence.

        Args:
            intent: Persisted approval/index record with exact execution links.

        Returns:
            Dependency-blocked admission, or fresh journal/receipt execution state.
            Unknown effects stay active even if a receipt is terminal.

        Raises:
            Exception: A read port fails or persisted evidence is malformed.

        Transactions:
            Read ports own their snapshots. This query performs no writes,
            service probes, retries or lifecycle progression.
        """
        if intent.blocked_dependencies:
            return self._dependency_status(intent)
        return self._execution_status(intent)

    def _dependency_status(self, intent: CommitIntent) -> NovelCommitStatus:
        request = intent.request
        data = request['chapter_request']
        return NovelCommitStatus(request['draft_task_id'], request['session_id'], data['chapter'],
            intent.digest, intent.attempts[-1].run_id if intent.attempts else '',
            intent.attempts[-1].number if intent.attempts else 0, 'NOT_STARTED', 'dependency_unavailable',
            DependencyReport(intent.blocked_dependencies).message, intent.budget_used)

    def _execution_status(self, intent: CommitIntent) -> NovelCommitStatus:
        request = intent.request
        data = request['chapter_request']
        attempt = intent.attempts[-1]
        run = self.runs.get(attempt.run_id)
        journal = self.journals.load(data['novel_id'], data['volume'], data['chapter']) or {}
        if journal.get('idempotency_key') != intent.chapter_key:
            journal = {}
        phase = journal.get('phase', 'STARTING')
        report = journal.get('report') or {}
        message = str(report.get('error') or attempt.message or '')
        if run is not None and run.stage.value != 'TERMINAL':
            status = 'running'
        elif phase == 'FINALIZED':
            status = 'completed'
        elif report.get('status') == 'recovery_required' or (journal and phase != 'FAILED'):
            status = 'unknown'
        elif attempt.classification == 'NOT_EXECUTED':
            status = 'failed'
        elif attempt.classification == 'UNKNOWN':
            status = 'unknown'
        elif run is None:
            status = 'unknown' if attempt.classification else 'pending'
        else:
            status = 'completed' if run.verdict and run.verdict.verdict.value == 'SUCCESS' else 'failed'
            if not message and run.verdict:
                message = str(run.verdict.terminal_reason or '')
        actions = report.get('recovery_actions') or ()
        recovery_hint = ('workspace_changed' if any(str(action).startswith('workspace_restore_conflict:')
                                                   for action in actions)
                         or 'workspace restore refused' in message else '')
        return NovelCommitStatus(request['draft_task_id'], request['session_id'], data['chapter'],
            intent.digest, attempt.run_id, attempt.number, phase, status, message, intent.budget_used, recovery_hint)


class NovelCommitAuthorization:
    """Re-prove the approved source and immutable request at admission and execution."""
    def __init__(self, sessions: CommitApprovalSessions, records: CommitRecords, numbering: ChapterNumbering):
        self.sessions, self.records, self.numbering = sessions, records, numbering

    def derive(self, session: str, draft_id: str) -> dict:
        """Derive all canonical fields from the exact accepted host candidate."""
        chapter = accepted_chapter(self.sessions, session, draft_id)
        return chapter.request(self.numbering.volume(chapter.chapter))

    def validate(self, intent: CommitIntent) -> None:
        """Reject changed approval, content, digest, scope or chapter numbering."""
        request = intent.request
        expected = self.derive(request['session_id'], request['draft_task_id'])
        if content_digest(request) != intent.digest or expected != request:
            raise ExecutionPolicyError('novel_commit_digest_mismatch', '宿主提交请求与确切批准候选不一致；停止入库并检查原审批，不能覆盖正文或 digest。')
        if self.numbering.request_key(request['chapter_request']) != intent.chapter_key:
            raise ExecutionPolicyError('novel_commit_key_mismatch', '编排器业务身份不一致；请保留原批准请求并检查宿主记录。')
        self.numbering.require_commit(request['chapter_request'])

    def execution(self, value: Mapping[str, Any], run_id: str, session_id: str) -> CommitIntent:
        """Authorize only an indexed host execution under its original source scope."""
        digest = str(value.get('request_digest', ''))
        intent = next((item for item in self.records.all() if item.digest == digest), None)
        if intent is None or value.get('request') != intent.request or session_id != intent.request['session_id']:
            raise ExecutionPolicyError('novel_commit_origin_missing', '没有宿主批准的小说提交记录；请先审阅并批准确切章节候选。')
        if not any(a.run_id == run_id and a.key == value.get('idempotency_key')
                   and a.key == commit_execution_key(digest, a.number) for a in intent.attempts):
            raise ExecutionPolicyError('novel_commit_execution_mismatch', '执行身份与宿主 attempt 不一致；只可重试原批准请求。')
        self.validate(intent)
        return intent


class NovelCommitCoordinator:
    """Foreground admission creates root SERVICE Runs; background never writes Session events."""
    def __init__(self, authorization: NovelCommitAuthorization, query: NovelCommitQuery,
                 sanitize: Callable[[str], str], probe: CommitDependencyProbe | None = None):
        """Bind approval, state, redaction and read-only admission dependencies.

        Args:
            authorization: Exact approval and canonical chapter-number checks.
            query: Novel record, receipt and journal read/write ports.
            sanitize: Host-owned secret-safe diagnostic formatter.
            probe: Bounded external dependency reads. None declares the injected
                chapter effect has no external dependencies, as in offline effects.

        Returns:
            None; construction performs no I/O.

        Raises:
            None.

        Transactions:
            Admission uses the record lock, never a SQLite write transaction
            during health reads. Individual record and Run writes own commits.
        """
        self.authorization, self.query, self.sanitize = authorization, query, sanitize
        self.probe = probe

    def start(self, session: str, draft_id: str, *, retry: bool = False) -> NovelCommitStatus:
        """Validate → novel admission lock → reuse/create exact execution.

        New attempts require known failure; unknown results never get a new Run.
        A pre-create crash replays the deterministic current Run, not a new attempt.

        Args:
            session: Source session of the approved immutable draft.
            draft_id: Exact approved host chapter Task.
            retry: True only for the explicit user-requested retry entry.

        Returns:
            Current status. dependency_unavailable means no new Run was admitted
            and no business budget was spent; retry=False never clears that block.

        Raises:
            ExecutionPolicyError: Approval/order is invalid, another commit is
                active, retry is unsafe, or business attempts are exhausted.
            Exception: Storage, submission or probe configuration fails.

        Transactions:
            Caller is foreground. The record lock serializes admission; health
            I/O runs outside SQLite transactions. Record and Run ports own their
            separate commits; the persisted pending identity makes replay safe.
        """
        request = self.authorization.derive(session, draft_id)
        intent = CommitIntent(content_digest(request), request, self.authorization.numbering.request_key(request['chapter_request']))
        self.authorization.validate(intent)
        with self.query.records.locked():
            current = next((item for item in self.query.records.all() if item.digest == intent.digest), None)
            if current:
                return self._existing(current, retry)
            if retry:
                raise ExecutionPolicyError('novel_commit_retry_only', 'chapter.commit.request 只用于已知失败后的重试；请先批准草稿，由宿主自动启动入库。')
            self._require_idle()
            if not self._dependencies_ready(intent):
                return self.query.status(self._indexed(intent.digest))
            return self._create(intent)

    def _indexed(self, digest: str) -> CommitIntent:
        return next(item for item in self.query.records.all() if item.digest == digest)

    def _dependencies_ready(self, intent: CommitIntent) -> bool:
        """Probe before allocating an execution; caller holds only the admission lock."""
        report = self.probe.check() if self.probe is not None else DependencyReport()
        if not report.unavailable:
            return True
        attempts = intent.attempts
        if (attempts and not attempts[-1].classification
                and self.query.runs.get(attempts[-1].run_id) is None):
            attempts = (*attempts[:-1], replace(attempts[-1], classification=DEPENDENCY_NOT_STARTED))
        self.query.records.save(replace(intent, attempts=attempts, blocked_dependencies=report.unavailable))
        return False

    def _require_idle(self) -> None:
        busy = next((status for status in self.query.statuses() if status.active), None)
        if busy:
            raise ExecutionPolicyError('novel_commit_busy', f'第 {busy.chapter} 章后台入库中，阶段 {busy.phase}；预计剩余未知。可读批准候选、前章、设定和大纲，请等待完成。')

    def _existing(self, intent: CommitIntent, retry: bool) -> NovelCommitStatus:
        status = self.query.status(intent)
        if status.status == 'pending':
            if not self._dependencies_ready(intent):
                return self.query.status(self._indexed(intent.digest))
            return self._submit(intent)
        if not retry:
            return status
        if status.status not in {'failed', 'dependency_unavailable'}:
            raise ExecutionPolicyError('novel_commit_outcome_unknown', '上次提交未确定失败，不能重发；请查看宿主状态，等待既有 Run 或完成效果核对。')
        if status.budget_used >= 3:
            raise ExecutionPolicyError('novel_commit_attempts_exhausted', '原批准请求已尝试三次；请检查宿主失败原因并交给用户处理，不可改正文或清零重试。')
        busy = next((item for item in self.query.statuses()
                     if item.active and item.request_digest != intent.digest), None)
        if busy:
            raise ExecutionPolicyError('novel_commit_busy',
                f'第 {busy.chapter} 章后台入库中，阶段 {busy.phase}；预计剩余未知。可以读候选、前章、设定和大纲，请等待完成后重试。')
        if not self._dependencies_ready(intent):
            return self.query.status(self._indexed(intent.digest))
        intent = replace(intent, blocked_dependencies=())
        if intent.attempts and intent.attempts[-1].classification == DEPENDENCY_NOT_STARTED:
            intent = replace(intent, attempts=(*intent.attempts[:-1], replace(intent.attempts[-1], classification='')))
            self.query.records.save(intent)
            return self._submit(intent)
        return self._create(intent)

    def _create(self, intent: CommitIntent) -> NovelCommitStatus:
        number = len(intent.attempts) + 1
        attempt = CommitAttempt(number, 'novel-commit-' + intent.digest + f'-{number}', commit_execution_key(intent.digest, number))
        intent = replace(intent, attempts=(*intent.attempts, attempt))
        self.query.records.save(intent)
        return self._submit(intent)

    def _submit(self, intent: CommitIntent) -> NovelCommitStatus:
        attempt = intent.attempts[-1]
        try:
            self.query.runs.create(intent, attempt)
        except Exception as error:
            from main_agent.runtime_contracts import ServiceNotExecuted
            category = 'NOT_EXECUTED' if isinstance(error, ServiceNotExecuted) else 'UNKNOWN'
            attempt = replace(attempt, classification=category, message=self.sanitize(str(error) or type(error).__name__)[:700])
            self.query.records.save(replace(intent, attempts=(*intent.attempts[:-1], attempt)))
            raise
        return self.query.status(intent)

    def recover(self, novel_id: str) -> NovelCommitRecovery:
        """Repair pending indexed executions, then eligible missing hooks.

        Pending indexes replay the exact saved Run identity after authorization;
        every other indexed state is untouched. Durable owns already-created
        Runs. Unindexed completed host drafts must have TaskAccepted, no legacy
        service or finalized slot, and be D8's next chapter without the replay
        exception. Each failure returns a diagnostic, never a Session event.
        """
        sessions = self.authorization.sessions
        pending = self._recover_pending_indexes(novel_id)
        recovered = list(pending.started)
        diagnostics = list(pending.diagnostics)
        for session_id in sessions.session_ids():
            state = sessions.load_state(session_id)
            if state.session.novel_id != novel_id:
                continue
            for task in tuple(state.tasks.values()):
                try:
                    status = self._recover_missing_hook(session_id, task, novel_id)
                    if status is not None:
                        recovered.append(status)
                except Exception as error:
                    diagnostics.append(self.recovery_diagnostic(session_id, task.task_id, error))
        return NovelCommitRecovery(tuple(recovered), tuple(diagnostics))

    def _recover_pending_indexes(self, novel_id: str) -> NovelCommitRecovery:
        """Isolate each indexed repair; one refusal cannot abandon the next index."""
        recovered = []
        diagnostics = []
        for intent in self.query.records.all():
            try:
                if intent.request['chapter_request']['novel_id'] != novel_id:
                    continue
                status = self._resume_pending_index(intent.digest)
                if status is not None:
                    recovered.append(status)
            except Exception as error:
                diagnostics.append(self.recovery_diagnostic(intent.request.get('session_id', 'unknown'),
                    intent.request.get('draft_task_id', 'unknown'), error))
        return NovelCommitRecovery(tuple(recovered), tuple(diagnostics))

    def _resume_pending_index(self, digest: str) -> NovelCommitStatus | None:
        """Recheck under admission lock, authorize, and submit the saved identity.

        No attempt or request is allocated. A receipt, diagnostic classification,
        or non-pending journal projection forbids submission, including unknown
        outcomes. Failed authorization is recorded as NOT_EXECUTED because no
        Run exists; this releases the gate without authorizing a later retry.
        The normal foreground Run-bound audit handles deduplication.
        """
        with self.query.records.locked():
            current = next((item for item in self.query.records.all() if item.digest == digest), None)
            if current is None or not current.attempts:
                return None
            attempt = current.attempts[-1]
            if attempt.classification or self.query.runs.get(attempt.run_id) is not None:
                return None
            if self.query.status(current).status != 'pending':
                return None
            self._authorize_pending(current, attempt)
            if not self._dependencies_ready(current):
                return None
            self.query.runs.create(current, attempt)
            return self.query.status(current)

    def _authorize_pending(self, intent: CommitIntent, attempt: CommitAttempt) -> None:
        """Revalidate before creation; persist a safe, known failure on refusal.

        The caller owns the novel admission lock and has confirmed no Run or
        outcome exists. Only authorization exceptions are classified here;
        exceptions from durable creation retain their existing recovery rules.
        The original exception is raised for the per-index startup diagnostic.
        """
        try:
            self.authorization.validate(intent)
        except Exception as error:
            message = ' '.join(self.sanitize(str(error) or type(error).__name__).split())[:700]
            failed = replace(attempt, classification='NOT_EXECUTED', message=message)
            self.query.records.save(replace(intent, attempts=(*intent.attempts[:-1], failed)))
            raise

    def recovery_diagnostic(self, session_id: str, draft_id: str, error: Exception) -> CommitRecoveryDiagnostic:
        """Bound and redact a host error before it reaches the CLI, including newlines."""
        code = error.code if isinstance(error, ExecutionPolicyError) else type(error).__name__
        message = ' '.join(self.sanitize(str(error) or type(error).__name__).split())[:700]
        session = ' '.join(self.sanitize(session_id).split())[:128]
        draft = ' '.join(self.sanitize(draft_id).split())[:128]
        return CommitRecoveryDiagnostic(session, draft, code, message)

    def _recover_missing_hook(self, session_id: str, task: Any, novel_id: str) -> NovelCommitStatus | None:
        """Check the narrow missing-hook window under the novel admission lock."""
        if task.status.value != 'completed':
            return None
        with self.query.records.locked():
            if not self._missing_hook_source(session_id, task.task_id, novel_id):
                return None
            request = self.authorization.derive(session_id, task.task_id)
            data = request['chapter_request']
            self.authorization.numbering.require_next(data['chapter'], data['volume'])
            intent = CommitIntent(content_digest(request), request, self.authorization.numbering.request_key(data))
            self.authorization.validate(intent)
            self._require_idle()
            if not self._dependencies_ready(intent):
                return None
            return self._create(intent)

    def _missing_hook_source(self, session_id: str, draft_id: str, novel_id: str) -> bool:
        """Reject historical/indexed sources before deriving or starting a request."""
        from main_agent.chapter_draft_backend import draft_origin
        sessions = self.authorization.sessions
        origin = draft_origin(sessions, session_id, draft_id)
        if origin is None or any(item.request['session_id'] == session_id
                                and item.request['draft_task_id'] == draft_id for item in self.query.records.all()):
            return False
        if commit_tasks(sessions, session_id, draft_id):
            return False
        if not any(event.event_type == EventType.TASK_ACCEPTED for event in sessions.events(session_id, task_id=draft_id)):
            return False
        chapter = origin['brief']['chapter']
        return not any(number == chapter for _, number, _ in self.query.journals.finalized_chapters(novel_id))

    def snapshot(self) -> list[dict]:
        """Expose bounded metadata for host context/CLI without writing the conversation."""
        result = []
        for status in sorted(self.query.statuses(), key=lambda item: (item.chapter, item.attempt))[-3:]:
            task = self.authorization.sessions.load_state(status.source_session).tasks[status.draft_task_id]
            result.append({**asdict(status), 'message': self.sanitize(status.message)[:700],
                'revision_count': task.revision_count, 'candidate_digest': task.candidate_digest, 'approval': 'approved'})
        return result
