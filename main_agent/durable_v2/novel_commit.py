"""Taskless novel SERVICE adapter over unchanged durable safety/recovery contracts."""
import asyncio
from dataclasses import replace
import json
from typing import Callable

from durable_control.adapters.contract import AdapterRejected
from durable_control.errors import IdempotencyConflict
from durable_control.model.enums import RunKind
from durable_control.model.rejection import RejectionReason
from durable_control.model.evidence import digest_of
from main_agent.chapter_commit_effect import ChapterExecution
from main_agent.durable_v2.contracts import service_authorization_ref
from main_agent.durable_v2.service import ServiceAdapter, PreparedService, ServiceCompleted, ServiceCancelled
from main_agent.novel_commit import ADAPTER_ID, NovelCommitAuthorization, NovelCommitQuery
from main_agent.novel_commit_records import CommitAttempt, CommitIntent
from main_agent.runtime_contracts import ServiceNotExecuted


class NovelRunPort:
    """Read receipts without a host; bind foreground submission only in host composition."""
    def __init__(self, reader):
        self.reader, self.gateway = reader, None

    def get(self, run_id):
        return self.reader.find(run_id)

    def bind(self, gateway) -> None:
        """Bind the foreground host gateway; read-only Worker instances remain unbound."""
        self.gateway = gateway

    def create(self, intent: CommitIntent, attempt: CommitAttempt) -> None:
        """Submit the same root identity; no Task/turn/ownership is attached."""
        if self.gateway is None:
            raise RuntimeError('novel commit host is not bound')
        value = {'service_id': 'chapter.commit', 'request': dict(intent.request),
                 'request_digest': intent.digest, 'idempotency_key': attempt.key}
        try:
            self.gateway.create(run_id=attempt.run_id, kind=RunKind.SERVICE, adapter_id=ADAPTER_ID,
                run_input=value, session_id=intent.request['session_id'], task_id=None, turn_id=None,
                authorization_ref=service_authorization_ref(intent.digest), idempotency_key=attempt.key)
        except IdempotencyConflict as error:
            raise ServiceNotExecuted(str(error)) from error


class NovelCommitEffects:
    """Answer reconciliation only from positive canonical journal evidence."""
    def __init__(self, query: NovelCommitQuery):
        self.query = query

    def lookup(self, service_id, key):
        intent = next((i for i in self.query.records.all() if any(a.key == key for a in i.attempts)), None)
        if intent is None:
            raise RuntimeError('novel commit identity is unknown')
        data = intent.request['chapter_request']
        journal = self.query.journals.load(data['novel_id'], data['volume'], data['chapter']) or {}
        if journal.get('idempotency_key') == intent.chapter_key:
            if journal.get('phase') == 'FINALIZED':
                return journal['report']
            if journal.get('phase') == 'FAILED' and journal.get('status') == 'rolled_back':
                return None
        raise RuntimeError('canonical effect requires reconciliation')


class NovelCommitAdapter(ServiceAdapter):
    """Recheck host approval and request before each safe-replay execution.

    This distinct trusted registration never relaxes generic ServiceAdapter's
    Task acceptance. Execution reads Session authorization but writes no Session
    events, artifacts or progress; only canonical/index/receipt records change.
    """
    adapter_id = ADAPTER_ID

    def __init__(self, authorization: NovelCommitAuthorization, query: NovelCommitQuery,
                 execute: ChapterExecution, sanitize: Callable[[str], str], timeout: float):
        self.authorization, self.query, self.effect = authorization, query, execute
        self.sanitize, self.timeout = sanitize, timeout
        self._effects = NovelCommitEffects(query)

    def prepare(self, context) -> PreparedService:
        """Authenticate the taskless source and host index before the worker gate."""
        try:
            if context.task_id is not None or context.turn_id is not None:
                raise ValueError('novel commits cannot belong to a conversation Task/turn')
            value = json.loads(context.input_json)
            if digest_of(context.input_json) != context.input_digest:
                raise ValueError('input digest mismatch')
            if context.authorization_ref != service_authorization_ref(value['request_digest']):
                raise ValueError('authorization mismatch')
            self.authorization.execution(value, context.run_id, context.session_id)
        except Exception as error:
            raise AdapterRejected(RejectionReason.PRECONDITION_NOT_MET, self.sanitize(str(error))[:700]) from error
        return PreparedService({**value, 'run_id': context.run_id, 'source_session': context.session_id})

    async def execute(self, prepared, ports):
        """Run the exact approved chapter with a timeout, persisting safe diagnostics only."""
        if ports.cancellation_requested():
            return ServiceCancelled()
        value = prepared.value
        intent = self.authorization.execution(value, value['run_id'], value['source_session'])
        try:
            report = await asyncio.wait_for(self.effect(intent.request['chapter_request'], _JournalProgress()), self.timeout)
            if report.status != 'completed':
                raise RuntimeError(str(report.error or report.status))
            return ServiceCompleted(report.to_dict())
        except Exception as error:
            self._record_error(intent, value['run_id'], error)
            raise

    def _record_error(self, intent, run_id, error):
        with self.query.records.locked():
            current = next(i for i in self.query.records.all() if i.digest == intent.digest)
            attempts = tuple(replace(a, classification='UNKNOWN' if isinstance(error, TimeoutError) else 'EXECUTION_FAILED',
                message=self.sanitize(str(error) or type(error).__name__)[:700]) if a.run_id == run_id else a for a in current.attempts)
            self.query.records.save(replace(current, attempts=attempts))


class _JournalProgress:
    """The orchestrator saves each phase before notifying; no secondary event stream."""
    phase = 'STARTING'
    def publish(self, event):
        self.phase = event.phase
