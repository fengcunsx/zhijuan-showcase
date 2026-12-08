"""Small, authoritative chapter-candidate projection for the web host.

The web approval surface must show the exact candidate that the durable
acceptance approval names.  The human-readable host review artifact is a
summary and the ``drafts/`` copy is a mutable workspace convenience, so neither
is an identity source for this projection.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from main_agent.approval_policies import approval_policy
from main_agent.chapter_review_events import HOST, host_records
from main_agent.events import EventType


_REVIEWABLE_TASK_STATES = frozenset({"verifying", "paused"})
_ACTIVE_TASK_STATES = frozenset({"pending", "ready", "claimed", "running", "verifying", "paused"})


def chapter_review_snapshot(store: Any, session: str, *, state: Any | None = None) -> dict[str, Any] | None:
    """Return the latest active chapter candidate bound to a pending approval.

    Args:
        store: Read-only session store exposing ``load_state`` and ``events``.
        session: Session whose chapter task should be projected.
        state: Optional already-loaded session state.  The web host passes its
            snapshot here so approval and candidate are read from one boundary.

    Returns:
        A JSON-safe mapping containing the exact candidate ``title`` and
        ``text``, a check warning and the pending acceptance approval ID.
        ``None`` means there is no
        candidate currently awaiting review.  A candidate whose matching
        approval was already approved or denied is deliberately omitted, so a
        stale browser cannot keep displaying a completed review after reload.

    Raises:
        Exception: Storage read failures propagate; this projection never
            fabricates a candidate or falls back to a mutable draft file.

    Transactions:
        Read only.  The supplied store owns the durable session snapshot and
        event boundary.
    """
    state = state if state is not None else store.load_state(session)
    pending_approvals = [approval for approval in getattr(state, "approvals", {}).values()
                         if _value(getattr(approval, "status", "")) == "pending"
                         and _is_acceptance(approval)]
    if not pending_approvals:
        return None
    pending_task_ids = {approval.task_id for approval in pending_approvals if approval.task_id}
    for event in reversed(tuple(store.events(session))):
        if event.actor != HOST or event.event_type != EventType.TASK_CREATED:
            continue
        if event.task_id not in pending_task_ids:
            continue
        origin = event.payload.get("chapter_draft")
        brief = origin.get("brief") if isinstance(origin, Mapping) else None
        chapter = brief.get("chapter") if isinstance(brief, Mapping) else None
        task = getattr(state, "tasks", {}).get(event.task_id)
        if task is None or not isinstance(chapter, int):
            continue
        status = _value(getattr(task, "status", ""))
        if status not in _REVIEWABLE_TASK_STATES:
            continue
        candidate = _candidate_payload(task)
        if candidate is None:
            continue
        digest = str(getattr(task, "candidate_digest", "") or "")
        if not digest:
            continue

        pending = next((approval for approval in reversed(pending_approvals)
                        if approval.task_id == task.task_id and approval.identity.subject_digest == digest), None)
        if pending is None:
            continue
        report = getattr(task, "acceptance_report", None)
        return {
            "chapter": chapter,
            "title": candidate["title"],
            "text": candidate["text"],
            "revision_count": int(getattr(task, "revision_count", 0)),
            "approval_id": pending.approval_id,
            "hard_check_failed": _hard_check_failed(report),
        }
    return None


def chapter_review_status(store: Any, session: str, *, state: Any | None = None) -> dict[str, Any] | None:
    """Project a compact, non-actionable phase for an active chapter draft.

    The exact candidate remains available only from :func:`chapter_review_snapshot`
    after the durable acceptance request exists.  Before that point the web host
    still needs to tell the author whether the executor is drafting, the host is
    checking, or the MainAgent is completing its internal review.  This projection
    deliberately contains no task IDs, digests, approval controls, model traces,
    or elapsed-time assumptions.

    Args:
        store: Read-only session store exposing ``load_state`` and ``events``.
        session: Session whose latest chapter task should be projected.
        state: Optional already-loaded session state from the same snapshot.

    Returns:
        A JSON-safe ``phase``, human-readable ``message`` and ``actionable`` flag,
        or ``None`` when no active chapter draft exists.  ``actionable`` is true
        only when the exact durable user approval is pending.  The caller should
        still use :func:`chapter_review_snapshot` for the candidate and controls.

    Raises:
        Exception: Storage read failures propagate.  The projection does not
            invent a phase when the durable event boundary is unavailable.

    Transactions:
        Read only.  The supplied store owns the state and event snapshots.
    """
    state = state if state is not None else store.load_state(session)
    events = tuple(store.events(session))
    for chapter, task in _latest_chapter_tasks(events, state):
        status = _value(getattr(task, "status", ""))
        if status not in _ACTIVE_TASK_STATES:
            continue
        candidate = _candidate_payload(task)
        digest = str(getattr(task, "candidate_digest", "") or "")
        approvals = [approval for approval in getattr(state, "approvals", {}).values()
                     if _is_acceptance(approval) and approval.task_id == task.task_id
                     and digest and approval.identity.subject_digest == digest]
        pending = any(_value(getattr(approval, "status", "")) == "pending" for approval in approvals)
        if pending:
            return {"chapter": chapter, "phase": "user_review",
                    "message": f"第 {chapter} 章候选正文已准备，等待审阅。", "actionable": True}
        if any(_value(getattr(approval, "status", "")) == "approved" for approval in approvals):
            # The candidate has left the review surface.  Commit progress is
            # projected by the chapter commit stream, not by a stale review card.
            return None
        if status in {"pending", "ready", "claimed", "running"}:
            return {"chapter": chapter, "phase": "drafting",
                    "message": f"第 {chapter} 章正在起草，候选正文尚未提交。", "actionable": False}
        if candidate is None or not digest:
            return {"chapter": chapter, "phase": "checking",
                    "message": f"第 {chapter} 章正在检查候选稿，尚未进入审阅。", "actionable": False}
        if not _has_review_report(store, session, task.task_id, digest):
            return {"chapter": chapter, "phase": "checking",
                    "message": f"第 {chapter} 章正在检查候选稿，尚未进入内部审阅。", "actionable": False}
        return {"chapter": chapter, "phase": "internal_review",
                "message": f"第 {chapter} 章候选稿已提交，正在完成内部审阅。", "actionable": False}
    return None


def _latest_chapter_tasks(events: tuple[Any, ...], state: Any):
    """Yield host-created chapter tasks newest first with their chapter number."""
    for event in reversed(events):
        if event.actor != HOST or event.event_type != EventType.TASK_CREATED:
            continue
        origin = event.payload.get("chapter_draft")
        brief = origin.get("brief") if isinstance(origin, Mapping) else None
        chapter = brief.get("chapter") if isinstance(brief, Mapping) else None
        task = getattr(state, "tasks", {}).get(event.task_id)
        if task is not None and isinstance(chapter, int):
            yield chapter, task


def _has_review_report(store: Any, session: str, task_id: str, digest: str) -> bool:
    """Check the candidate digest in the host's structured acceptance report."""
    for entry in host_records(store, session, task_id, "chapter-draft-review"):
        report = entry.get("report")
        if isinstance(report, Mapping) and report.get("candidate_digest") == digest:
            return True
    return False


def _candidate_payload(task: Any) -> dict[str, str] | None:
    """Extract the exact chapter payload from the durable candidate envelope."""
    candidate = getattr(task, "candidate", None)
    result = candidate.get("result") if isinstance(candidate, Mapping) else None
    payload = result.get("payload") if isinstance(result, Mapping) else None
    if not isinstance(payload, Mapping):
        return None
    title, text = payload.get("title"), payload.get("text")
    if not isinstance(title, str) or not title.strip() or not isinstance(text, str) or not text.strip():
        return None
    return {"title": title, "text": text}


def _is_acceptance(approval: Any) -> bool:
    """Return whether an approval belongs to the Task acceptance workflow."""
    try:
        return approval_policy(getattr(approval, "kind", "")).binds_task_acceptance
    except ValueError:
        return False


def _hard_check_failed(report: Any) -> bool:
    """Keep the author warning while omitting raw check names and statuses."""
    return isinstance(report, Mapping) and any(
        isinstance(item, Mapping)
        and item.get("mandatory", True)
        and item.get("check_id") != "chapter.draft.soft"
        and item.get("hard_passed", item.get("passed")) is False
        for item in report.get("checks", ())
    )


def _value(value: Any) -> str:
    """Read enum-like values without allowing their display representation to drift."""
    return str(getattr(value, "value", value))


__all__ = ["chapter_review_snapshot", "chapter_review_status"]
