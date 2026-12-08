"""Read-only host-authenticated canonical submission status projection."""
import json

from main_agent.chapter_commit import HOST, commit_tasks
from main_agent.events import EventType
from main_agent.runtime_contracts import ServiceFailureClassification


def latest_commit_progress(store, session: str, task_id: str) -> dict:
    """Return host progress, or conservatively project an authenticated escalation.

    Absence of progress is never success. Only a proven creation refusal can
    authorize retry; ambiguous failures retain unknown outcome semantics.
    """
    records = [event for event in store.events(session, task_id=task_id)
               if event.actor == HOST and event.event_type == EventType.ARTIFACT_PUBLISHED
               and event.payload.get("kind") == "chapter-commit-progress"]
    if records:
        return json.loads(records[-1].payload["summary"])
    return _execution_failure(store, session, task_id)


def _execution_failure(store, session: str, task_id: str) -> dict:
    """Surface pre-handler host failures without guessing that effects are safe.

    Alias refusal proves creation never executed the new handler. Other failures
    without handler evidence remain unknown and cannot authorize blind retry.
    """
    failures = [event for event in store.events(session, task_id=task_id)
                if event.actor == "turn-coordinator" and event.event_type == EventType.TASK_ESCALATED]
    if not failures:
        return {}
    failure = failures[-1].payload
    reason = str(failure.get("reason", ""))
    known_refusal = failure.get('classification') == ServiceFailureClassification.NOT_EXECUTED.value
    return {"phase": "无领域进度", "status": "failed" if known_refusal else "unknown",
            "error_code": failure.get("classification", "service_failed"), "message": reason,
            "source": "TaskEscalated"}


def render_commit_status(store, session: str, draft_id: str) -> str:
    """Display service state, saga phase and host result without interpreting model prose."""
    tasks = commit_tasks(store, session, draft_id)
    if not tasks:
        return "提交状态：未请求"
    task = tasks[-1]
    record = latest_commit_progress(store, session, task.task_id)
    text = (f"提交状态：服务任务 {task.task_id}；{task.status.value}；"
            f"编排器 phase={record.get('phase', '尚未执行')}；结果={record.get('status', '等待执行')}"
            + (f"；{record.get('error_code', '')}：{record['message']}" if record.get("message") else ""))
    return text + _recovery_hint(record)


def _recovery_hint(record) -> str:
    if record.get("error_code") == "ChapterConflictError":
        return "\n冲突保留原章；重试不能覆盖原章。若要另写章节，请 /resume 后先取消此服务任务，再为新的章号确认简报。"
    if record.get("status") == "failed":
        return "\n已知失败：可 /resume，让 MainAgent 用同一 draft_task_id 调用 chapter.commit.request 重试；不重审同一正文，最多三次执行任务。"
    if record.get("status") == "unknown":
        return "\n提交结果未知：先核对宿主报告、编排器日志和 /effects，完成现有核对流程；不要盲目重发。"
    return ""
