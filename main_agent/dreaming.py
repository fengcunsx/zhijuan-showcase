"""Schedule bounded Session extraction and scoped Wiki memory consolidation."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import errno
import hashlib
import json
import logging
from typing import Any, Awaitable, Callable, Protocol

from main_agent.dreaming_state import (
    DreamingBatchResult, DreamingServiceReceipt, DreamingState, DreamingStateFile,
    PendingDreamingBatch, WikiInputFile,
)
from main_agent.dreaming_wiki import WikiInputChange, wiki_changes
from main_agent.memory_models import MemoryScope
from main_agent.models import MainSession, SessionState, SessionStatus, TurnStatus
from orchestration.journal_transaction import journal_lock


_LOG = logging.getLogger(__name__)


class DreamingSessionSource(Protocol):
    """Supply current Session identities and projections from the canonical log."""

    def session_ids(self) -> tuple[str, ...]: ...
    def load_state(self, session_id: str) -> SessionState: ...


class DreamingInputChanged(Exception):
    """Signal an unapplied or superseded plan whose live evidence needs refreshing."""


@dataclass(frozen=True, slots=True)
class DreamingPolicy:
    """Bound the age, idle interval and number of model calls per scan."""

    idle: timedelta = timedelta(hours=6)
    max_age: timedelta = timedelta(days=30)
    max_sessions: int = 8
    max_wiki_changes: int = 32
    scan_interval: float = 600.0


@dataclass(frozen=True, slots=True)
class DreamingInputs:
    """Give the consolidation adapter one worktree delta and selected artifacts."""

    batch_id: str
    artifacts: tuple[dict[str, Any], ...]
    wiki_changes: tuple[WikiInputChange, ...]
    wiki_paths: tuple[str, ...]

    @property
    def wiki_diff(self) -> str:
        """Return the selected textual changes in input order."""
        return "\n".join(item.diff for item in self.wiki_changes)


@dataclass(frozen=True, slots=True)
class DreamingPublication:
    """Report the scoped notes written by the plan and identify their own changes."""

    report: str
    written_wiki: dict[str, WikiInputFile] = field(default_factory=dict)
    deferred: bool = False


@dataclass(frozen=True, slots=True)
class DreamingPorts:
    """Provide application adapters without granting this scheduler tool authority."""

    sessions: DreamingSessionSource
    capture_wiki: Callable[[], dict[str, WikiInputFile]]
    extract: Callable[[SessionState], Awaitable[dict[str, Any] | None]]
    plan: Callable[[DreamingInputs], Awaitable[dict[str, Any]]]
    apply: Callable[[PendingDreamingBatch, Callable[[], None]], DreamingPublication]
    clock: Callable[[], datetime]
    chapter_is_active: Callable[[], bool] = lambda: False


class DreamingWorker:
    """Own the host's periodic maintenance task and its crash-safe progress file.

    A process-local task is cancelled on host close. A workspace/scope OS lock
    gives another process a chance to resume after exit. Model work has no
    write authority; the plan is saved before its note writer runs and the
    captured inputs are consumed only after that writer reports success.
    """

    def __init__(
        self, scope: MemoryScope, state: DreamingStateFile, ports: DreamingPorts,
        policy: DreamingPolicy = DreamingPolicy(),
    ) -> None:
        self._scope, self._state, self._ports, self._policy = scope, state, ports, policy
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Schedule a startup scan without joining or delaying the foreground turn."""
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="novelagi-dreaming")

    async def close(self) -> None:
        """Stop the scan, leaving durable candidates and any pending plan replayable."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await self.scan()
            except Exception as error:
                _LOG.warning("Dreaming scan deferred (%s)", type(error).__name__)
            await asyncio.sleep(self._policy.scan_interval)

    async def scan(self) -> bool:
        """Run one pass if the process owns the slot; return true on consolidation."""
        return (await self.run_batch()).status == "published"

    async def run_batch(self, service_batch_id: str | None = None) -> DreamingBatchResult:
        """Resume a bounded batch or replay its receipt under the workspace slot.

        The publication receipt advances with the consumed inputs. A Worker
        interrupted after that save can return the same result without opening
        another model request or including newly eligible Sessions.
        """
        with ExitStack() as worker_slot:
            if not self._claim(worker_slot):
                return DreamingBatchResult("deferred", None, "工作区已有一轮后台记忆正在处理。")
            state = self._state.load()
            receipt = state.service_receipt
            if receipt is not None and receipt.service_batch_id == service_batch_id:
                return receipt.result
            if state.pending is None:
                await self._extract_candidates(state)
            result = await self._scan_publication(state, service_batch_id)
            if result is not None:
                return result
            status = "deferred" if state.pending is not None or state.artifacts else "no_work"
            result = DreamingBatchResult(status, state.pending.batch_id if state.pending else None,
                                         state.last_report if state.pending else "")
            if service_batch_id is not None:
                state.service_receipt = DreamingServiceReceipt(service_batch_id, result)
                self._state.save(state)
            return result

    async def _scan_publication(self, state: DreamingState, service_batch_id: str | None) -> DreamingBatchResult | None:
        if self._ports.chapter_is_active():
            return None
        if state.pending is not None:
            return self._publish(state, service_batch_id)
        return await self._consolidate(state, service_batch_id)

    def service_result(self, service_batch_id: str) -> DreamingBatchResult | None:
        """Read positive outcome evidence for the exact SERVICE batch."""
        receipt = self._state.load().service_receipt
        return receipt.result if receipt is not None and receipt.service_batch_id == service_batch_id else None

    def _claim(self, worker_slot: ExitStack) -> bool:
        try:
            worker_slot.enter_context(journal_lock(self._state.path, blocking=False))
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                return False
            raise
        return True

    async def _extract_candidates(self, state: DreamingState) -> None:
        for session in await asyncio.to_thread(self._candidates, state):
            sid = session.session.session_id
            revision = session.session.event_revision
            try:
                artifact = await self._ports.extract(session)
            except Exception as error:
                _LOG.warning("Dreaming extraction deferred (%s)", type(error).__name__)
                continue
            state.record_extraction(sid, revision, artifact)
            self._state.save(state)

    def _candidates(self, state: DreamingState) -> list[SessionState]:
        now = self._ports.clock()
        selected = []
        for sid in self._ports.sessions.session_ids():
            current = self._ports.sessions.load_state(sid)
            session = current.session
            if not self._eligible_session(session, state, now):
                continue
            if not any(turn.status == TurnStatus.RESPONDED for turn in current.turns.values()):
                continue
            selected.append(current)
            if len(selected) == self._policy.max_sessions:
                break
        return selected

    def _eligible_session(self, session: MainSession, state: DreamingState, now: datetime) -> bool:
        scope = self._scope
        scoped = (session.principal_id, session.project_id, session.workspace_id, session.novel_id)
        if scoped != (scope.principal_id, scope.project_id, scope.workspace_id, scope.novel_id):
            return False
        if session.status != SessionStatus.ACTIVE or session.active_turn_id is not None:
            return False
        if session.permission_profile.get("generate_memories") is False:
            return False
        age = now - datetime.fromisoformat(session.updated_at)
        return (self._policy.idle <= age <= self._policy.max_age
                and session.event_revision > state.extracted.get(session.session_id, 0))

    async def _consolidate(self, state: DreamingState, service_batch_id: str | None) -> DreamingBatchResult | None:
        wiki = await asyncio.to_thread(self._ports.capture_wiki)
        if state.wiki is None:
            state.wiki = wiki
            self._state.save(state)
        changes = wiki_changes(state.wiki, wiki)[:self._policy.max_wiki_changes]
        if not changes and not state.artifacts:
            return None
        keys = tuple(state.artifacts)[:self._policy.max_sessions]
        batch_id = _batch_id(keys, changes)
        inputs = DreamingInputs(
            batch_id, tuple(state.artifacts[key] for key in keys), changes, tuple(wiki),
        )
        plan = await self._ports.plan(inputs)
        state.pending = PendingDreamingBatch(
            batch_id, keys, wiki, tuple(item.path for item in changes), plan,
        )
        self._state.save(state)
        return self._publish(state, service_batch_id)

    def _publish(self, state: DreamingState, service_batch_id: str | None) -> DreamingBatchResult | None:
        pending = state.pending
        assert pending is not None
        try:
            result = self._ports.apply(pending, lambda: self._verify_wiki_input(pending))
        except DreamingInputChanged:
            state.pending = None
            self._state.save(state)
            return None
        if result.deferred:
            state.last_report = result.report
            self._state.save(state)
            return None
        wiki = _update_files(state.wiki or {}, pending.wiki, pending.wiki_inputs)
        wiki.update(result.written_wiki)
        state.complete(wiki, result.report)
        outcome = DreamingBatchResult("published", pending.batch_id, result.report)
        if service_batch_id is not None:
            state.service_receipt = DreamingServiceReceipt(service_batch_id, outcome)
        self._state.save(state)
        return outcome

    def _verify_wiki_input(self, pending: PendingDreamingBatch) -> None:
        live = self._ports.capture_wiki()
        if _other_wiki(live) != _other_wiki(pending.wiki):
            raise DreamingInputChanged("Wiki changed after Dreaming read it")

def _update_files(
    baseline: dict[str, WikiInputFile], source: dict[str, WikiInputFile], files: tuple[str, ...],
) -> dict[str, WikiInputFile]:
    result = dict(baseline)
    for path in files:
        if path in source:
            result[path] = source[path]
        else:
            result.pop(path, None)
    return result


def _other_wiki(wiki: dict[str, WikiInputFile]) -> dict[str, WikiInputFile]:
    return {path: file for path, file in wiki.items() if not path.startswith("memory/")}


def _batch_id(keys: tuple[str, ...], changes: tuple[WikiInputChange, ...]) -> str:
    inputs = [keys, [(item.path, item.before_digest, item.after_digest) for item in changes]]
    return hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode("utf-8")).hexdigest()
