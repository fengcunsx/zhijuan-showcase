"""Read-only CLI projection of host chapter events, never model narration."""
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from main_agent.chapter_review_events import ChapterEventReader, HOST, host_records
from main_agent.events import EventType
from main_agent.chapter_commit_view import render_commit_status
from main_agent.review_pause_view import pending_decision_notice
from agent.decision_requests import CHAPTER_REVIEW_RETURN_LIMIT


@runtime_checkable
class ChapterReviewQuery(ChapterEventReader, Protocol):
    """Reduced lifecycle plus authenticated event evidence for presentation."""

    def load_state(self, session_id: str) -> Any: ...
    def review_returns(self, session_id: str, task_id: str, revision: int) -> tuple[str, ...]: ...


def render_chapter_status(store: ChapterReviewQuery, session: str) -> str:
    """Render current host chapter state and exact-candidate review evidence.

    Args:
        store: Read-only session/event/return-reason provider.
        session: Session whose host chapter Tasks are displayed.

    Returns:
        Chinese status, hard and soft findings, revision count and parent reasons.

    Raises:
        Exception: Read errors propagate; absent evidence is never called passed.

    Transactions:
        Read only; storage providers own snapshots. No approval or model call.
    """
    return ChapterStatusPresenter().render(store, session)


class ChapterStatusPresenter:
    """Keep CLI-local display history; never mutate workflow or approval state.

    A restarted CLI shows all evidence once. Subsequent renders omit unchanged
    review content, even when lifecycle/approval/commit progress has advanced.
    Only authenticated host review events provide the comparison data.
    """

    def __init__(self, commit_status: Callable[[], Sequence[Mapping[str, Any]]] | None = None) -> None:
        """Bind read-only novel status and local review deduplication.

        Args:
            commit_status: Fresh novel status query; None supports legacy service tasks.

        Returns:
            None; no status is cached as execution truth.

        Raises:
            None at construction.

        Transactions:
            Query providers own read snapshots; this presenter owns no writes.
        """
        self._reviews: dict[tuple[str, str], str] = {}
        self._commit_status = commit_status

    def render(self, store: ChapterReviewQuery, session: str) -> str:
        """Render changed evidence fully, retaining unchanged lifecycle notices.

        Args:
            store: Read-only host projections and persisted return-reason provider.
            session: Session being displayed.

        Returns:
            Chinese review/status text; unchanged findings are elided locally.

        Raises:
            Exception: Provider read failures propagate to the caller.

        Transactions:
            Read only; local display history never changes durable workflow state.
        """
        state = store.load_state(session)
        latest = {}
        for event in store.events(session):
            if event.actor == HOST and event.event_type == EventType.TASK_CREATED:
                latest[event.payload["chapter_draft"]["brief"]["chapter"]] = event.task_id
        commits = self._commit_status() if self._commit_status is not None else ()
        return "\n\n".join(_task_view(store, state, session, chapter, task_id, self._reviews, commits)
                            for chapter, task_id in latest.items())


def _task_view(store, state, session, chapter, task_id, previous_reviews, commits=()) -> str:
    task = state.tasks[task_id]
    reports = host_records(store, session, task_id, "chapter-draft-review")
    current = [report for report in reports if report["report"]["candidate_digest"] == task.candidate_digest]
    report = current[-1] if current else reports[-1] if reports else None
    approvals = [approval for approval in state.approvals.values() if approval.task_id == task_id
                 and approval.identity.subject_digest == task.candidate_digest]
    approval = approvals[-1].status.value if approvals else "未请求"
    commit = render_commit_status(store, session, task_id)
    novel = next((item for item in commits if item.get('draft_task_id') == task_id
                  and item.get('source_session') == session), None)
    if novel is not None:
        commit = (f"提交状态：{novel['status']}；编排器 phase={novel['phase']}；"
                  f"业务入库预算 {novel.get('budget_used', novel['attempt'])}/3；" + str(novel.get('message', '')))
    reasons = store.review_returns(session, task_id, task.revision_count)
    return_text = "MainAgent \u672c\u8f6e\u6253\u56de " + str(len(reasons)) + f"/{CHAPTER_REVIEW_RETURN_LIMIT}" + ("\uff1b\u7406\u7531\uff1a" + "\uff1b".join(reasons) if reasons else "")
    review_text = (report["report"]["candidate_digest"] + "\n" + "\n".join(_review_view(report, True))) if report else ""
    review_text += return_text
    key = (session, task_id)
    guard_notice = pending_decision_notice(state) if task.status.value in {'verifying', 'ready', 'running', 'paused'} else ''
    pause_hint = (guard_notice or
                  (_pause_hint(task, store.events(session, task_id=task_id)) + _review_wait_hint(task, report, approval)))
    if previous_reviews.get(key) == review_text:
        return (f"宿主状态：第 {chapter} 章；任务 {task_id}；修改 {task.revision_count}/{task.acceptance_spec['max_revisions']}；"
                f"阶段 {task.status.value}；候选 {(task.candidate_digest or '无')[:12]}；审批 {approval}；"
                + commit.replace("\n", "；") + pause_hint + " " + return_text)
    previous_reviews[key] = review_text
    lines = [f"宿主状态：第 {chapter} 章；任务 {task_id}",
             f"状态：{task.status.value}；候选：{(task.candidate_digest or '无')[:12]}；修改：{task.revision_count}/{task.acceptance_spec['max_revisions']}；审批：{approval}"]
    lines.append(return_text)
    if pause_hint:
        lines.append(pause_hint)
    if report:
        lines.extend(_review_view(report, bool(current)))
    else:
        lines.append("硬检查：尚未完成；软检查：尚未完成（不能当作通过）。")
    lines.append(commit)
    return "\n".join(lines)


def _pause_hint(task, events=()) -> str:
    """Render the recorded host cause even when unchanged review details are elided."""
    if task.status.value != 'paused':
        return ''
    failed = next((event.payload.get('error', {}) for event in reversed(events)
                   if event.event_type == EventType.AGENT_RUN_FINISHED and event.payload.get('status') == 'failed'), {})
    labels = {'model_output_truncated': '输出截断重做次数已用尽',
              'empty_model_response': '空输出重做次数已用尽',
              'structured_result_rejected': '交稿格式重做次数已用尽'}
    if failed.get('code') in labels:
        return ('；宿主说明：' + labels[failed['code']] + '，没有完整稿件可供审阅。请查看 task.get 的原因，'
                '由用户检查模型配置并明确下一步；不会自动新建 executor 或清零重试。')
    if task.revision_count >= task.acceptance_spec['max_revisions']:
        return '；修改次数已用尽，暂停交给用户；请查看当前检查结果并明确下一步方向，保留原任务与修改记录。' + (task.error or {}).get('message', '')
    if task.error:
        return '；' + task.error.get('message', '')
    return ''


def _review_wait_hint(task, report, approval) -> str:
    if task.status.value != 'verifying' or not report or not report['report']['mandatory_passed']:
        return ''
    failed = [finding for check in report['report']['checks'] if check.get('hard_passed') is False
              for finding in check.get('findings', ())]
    hint = ('；宿主说明：硬检查改正轮次已用尽，带标记交审。未通过硬检查：' + '；'.join(failed)) if failed else ''
    if approval == 'pending':
        return hint + '；宿主说明：等待审批，等待用户审阅，尚未入库。请用 /approve next 批准当前候选，或 /reject next 加修改意见。'
    return hint + '；宿主说明：等待 MainAgent 处理审阅请求，尚未入库。当前候选的审批尚未发起，请先请求确切审批；不要重新生成已交稿。'


def _review_view(report, current: bool) -> list[str]:
    review = report["review"]
    lines = ([] if current else ["以下是上一候选的检查与发现，当前修改尚未产出新候选："])
    lines.extend(["标题：" + review["title"], "摘要：" + review["summary"],
                  "关键情节（已确认简报）：" + "；".join(review["beats"])])
    failures = [finding for check in report["report"]["checks"] if check.get("hard_passed") is False
                for finding in check.get("findings", ())]
    if failures:
        lines.append("未通过硬检查：" + "；".join(failures) + "。三轮改正已用尽，交由用户审阅决定。")
    lines.append("宿主硬检查：" + ("通过" if report["report"]["mandatory_passed"] and not failures else "未通过"))
    for check in report["report"]["checks"]:
        if check["check_id"] == "chapter.draft.soft":
            lines.extend(_soft_view(check))
        else:
            lines.append(f"硬检查 {check['check_id']}：{'PASS' if check.get('hard_passed', check['passed']) else 'FAIL'} " + "；".join(check.get("findings", ())))
    lines.append("可读副本：" + report.get("readable_copy", {}).get("path", "未生成"))
    time = review.get("writing_time", {})
    if time:
        lines.extend([f"最近揭示的故事日期：{time['story_date']}（{time['source']}，依据：{time['quote'] or '无'}）",
                      f"系统日期（运行记录）：{time['system_date']}", time["rule"]])
    return lines


def _soft_view(check) -> list[str]:
    if check.get("status") != "completed":
        attempts = check.get("attempts", ())
        detail = attempts[-1].get("detail", "") if attempts else ""
        return [f"软检查：未完成（{check.get('error_code', check.get('status', 'unavailable'))}），不能当作通过；仅作提醒。" + detail]
    findings = check.get("findings", ())
    lines = [f"软检查：完成，{len(findings)} 条提醒（模型分析，依据未经宿主语义核实，不作为通过门槛）；耗时 {check.get('model_seconds', 0)}s；tokens={check.get('usage', {})}"]
    for finding in findings:
        evidence = "；".join(f"{item['source']}：{item.get('basis', item.get('quote', ''))}" for item in finding["evidence"])
        lines.append(f"[{finding['category']}] {finding['issue']}；依据：{evidence}")
    return lines
