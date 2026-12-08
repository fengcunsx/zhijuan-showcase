"""Exact accepted-draft guard around the canonical orchestrator port."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Mapping, Protocol
from uuid import uuid4

from agent.execution import ExecutionPolicyError
from main_agent.acceptance import content_digest
from main_agent.chapter_commit import commit_tasks, validate_commit, commit_origin, commit_execution_key
from main_agent.chapter_draft_backend import DraftEvents, DraftReports
from orchestration.models import ChapterEvent, ChapterProgressSink, ChapterReport


class ChapterExecution(Protocol):
    """Domain effect port; its implementation owns graph and workspace transactions."""

    async def __call__(self, request: Mapping[str, Any], progress: ChapterProgressSink, /) -> ChapterReport: ...


class CommitProgress:
    """Publish metadata only; an observation failure cannot change saga outcomes.

    The final report publication is mandatory and owned by the handler. Intermediate
    notification errors are retained as diagnostic types rather than raised into
    the orchestrator's transaction. No chapter prose or tool arguments are emitted.
    Each report gets its own artifact ID, so the latest event is the latest report:
    the content-addressed default would drop a retry that repeats earlier content.
    IDs stay no longer than that default so artifact paths fit the Windows path limit.
    """

    def __init__(self, reports: DraftReports, task_id: str, clock: Callable[[], float]):
        """Start an injected elapsed clock; the publisher owns all storage/events."""
        self.reports, self.task_id, self.clock = reports, task_id, clock
        self.started = clock()
        self.phase = "STARTING"
        self.observer_errors: list[str] = []
        self.report_prefix = f"progress-{uuid4().hex[:16]}"
        self.report_count = 0

    def publish(self, event: ChapterEvent) -> None:
        """Observe a durably saved transition; the final report still determines completion."""
        self.phase = event.phase
        try:
            self.record(status="running", run_id=event.run_id, timestamp=event.timestamp)
        except Exception as error:
            self.observer_errors.append(type(error).__name__)

    def record(self, **result: Any) -> None:
        """Persist one compact authenticated status summary and its full JSON body."""
        data = {"phase": self.phase, "elapsed_seconds": round(self.clock() - self.started, 3), **result}
        text = json.dumps(data, ensure_ascii=False, sort_keys=True)
        self.report_count += 1
        self.reports.publish(text, kind="chapter-commit-progress", mime_type="application/json",
                             summary=text, artifact_id=f"{self.report_prefix}-{self.report_count}",
                             producer_task_id=self.task_id)


class ChapterCommitHandler:
    """Recheck host binding → execute with timeout → persist result or honest failure.

    Only the canonical service adapter calls this handler. The host guard is repeated
    immediately before the domain effect, so altered candidates and generic service
    Tasks cannot authorize prose. Exceptions propagate to the existing durable
    failure/recovery protocol; failed reports are never returned as service success.
    """

    def __init__(self, store: DraftEvents, execute: ChapterExecution,
                 reports: Callable[[str, str], DraftReports], sanitize: Callable[[str], str],
                 clock: Callable[[], float], timeout: float,
                 check_sequence: Callable[[Mapping[str, Any]], None]):
        """Bind effect/report ports and a per-attempt timeout without executing work."""
        self.store, self.execute, self.reports = store, execute, reports
        self.sanitize, self.clock, self.timeout = sanitize, clock, timeout
        self.check_sequence = check_sequence

    async def __call__(self, request: Mapping[str, Any], *, idempotency_key: str) -> dict:
        """Execute an authorized exact request; replay is owned by ChapterOrchestrator.

        Raises:
            ExecutionPolicyError: Host binding/key is invalid, or the orchestrator
                returns a failed report. Domain conflicts and timeout propagate after
                their safe reason is persisted for the CLI and retry policy.
        """
        session, task_id = self._binding(request, idempotency_key)
        progress = CommitProgress(self.reports(session, task_id), task_id, self.clock)
        progress.record(status="running")
        try:
            self.check_sequence(request['chapter_request'])
            report = await asyncio.wait_for(self.execute(request["chapter_request"], progress), timeout=self.timeout)
            if report.status == "recovery_required":
                raise ExecutionPolicyError("chapter_commit_outcome_unknown", str(report.error or report.status))
            if report.status != "completed":
                raise ExecutionPolicyError("chapter_commit_failed", str(report.error or report.status))
        except Exception as error:
            unknown = isinstance(error, TimeoutError) or getattr(error, "code", "") == "chapter_commit_outcome_unknown"
            progress.record(status="unknown" if unknown else "failed", error_code=getattr(error, "code", type(error).__name__),
                            message=self.sanitize(str(error))[:700])
            raise
        body = self.sanitize(json.dumps(report.to_dict(), ensure_ascii=False, default=str))
        artifact = progress.reports.publish(body, kind="chapter-commit-report", mime_type="application/json",
                                            summary="Canonical ChapterOrchestrator report", producer_task_id=task_id)
        progress.phase = report.phase
        progress.record(status="completed", run_id=report.run_id, report_artifact_id=artifact["artifact_id"],
                        observer_errors=progress.observer_errors[:10])
        return {"status": report.status, "phase": report.phase, "run_id": report.run_id,
                "chapter_id": report.chapter_id, "report_artifact_id": artifact["artifact_id"]}

    def _binding(self, request, key):
        """Find the authentic execution and recheck source/key before entering the effect."""
        session = str(request.get("session_id", ""))
        digest = content_digest(request)
        tasks = commit_tasks(self.store, session, str(request.get("draft_task_id", "")))
        matching = [task for task in tasks if task.idempotency_key == key
                    and task.candidate and task.candidate["result"].get("request_digest") == digest]
        if not matching:
            raise ExecutionPolicyError("chapter_commit_binding_missing", "Use chapter.commit.request on the accepted draft; do not create a generic service Task")
        task = matching[-1]
        origin = commit_origin(self.store, session, task.task_id)
        if key != commit_execution_key(digest, origin["attempt"]):
            raise ExecutionPolicyError("chapter_commit_execution_key_mismatch", "Execution key must match this host Task's attempt; use chapter.commit.request to retry the approved request")
        validate_commit(self.store, request, task.task_id)
        return session, task.task_id
