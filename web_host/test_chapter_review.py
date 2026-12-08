"""Focused regressions for the web chapter approval candidate projection."""

import asyncio
import json
from dataclasses import dataclass
from types import SimpleNamespace

from main_agent.events import EventType
from main_agent.models import ApprovalKind, ApprovalStatus, TaskStatus
from web_host.chapter_review import chapter_review_snapshot, chapter_review_status


@dataclass
class _Store:
    state: object
    history: tuple[object, ...]

    def load_state(self, session: str):
        return self.state

    def events(self, session: str, **kwargs):
        return self.history


def _fixture():
    task = SimpleNamespace(
        task_id="task-chapter-4",
        status=TaskStatus.VERIFYING,
        candidate={"result": {"payload": {
            "title": "木匣里的钟",
            "text": "雨停了。\n\n沈砚打开木匣，铜钟停在三点十七分。",
        }}},
        candidate_digest="candidate-4-v1",
        revision_count=0,
        acceptance_report={"checks": [{"check_id": "chapter.draft.hard", "hard_passed": True, "status": "completed"}]},
    )
    approval = SimpleNamespace(
        approval_id="approval-accept-task-chapter-4",
        kind=ApprovalKind.ACCEPTANCE,
        task_id=task.task_id,
        status=ApprovalStatus.PENDING,
        identity=SimpleNamespace(subject_digest=task.candidate_digest),
    )
    state = SimpleNamespace(tasks={task.task_id: task}, approvals={approval.approval_id: approval})
    event = SimpleNamespace(
        actor="chapter-draft-host",
        event_type=EventType.TASK_CREATED,
        task_id=task.task_id,
        payload={"chapter_draft": {"brief": {"chapter": 4}}},
    )
    return _Store(state, (event,)), task, approval


def test_projection_contains_exact_candidate_and_pending_binding():
    store, task, approval = _fixture()

    review = chapter_review_snapshot(store, "s")

    assert review is not None
    assert review["approval_id"] == approval.approval_id
    assert review["text"] == task.candidate["result"]["payload"]["text"]
    assert "drafts" not in review
    assert set(review) == {"chapter", "title", "text", "revision_count", "approval_id", "hard_check_failed"}
    assert review["hard_check_failed"] is False
    task.acceptance_report["checks"][0]["hard_passed"] = False
    assert chapter_review_snapshot(store, "s")["hard_check_failed"] is True


def test_projection_disappears_after_decision_and_without_request():
    store, _, approval = _fixture()
    approval.status = ApprovalStatus.APPROVED
    assert chapter_review_snapshot(store, "s") is None

    store, _, _ = _fixture()
    store.state.approvals = {}
    assert chapter_review_snapshot(store, "s") is None

    store, _, approval = _fixture()
    approval.identity.subject_digest = "older-candidate"
    assert chapter_review_snapshot(store, "s") is None


def test_status_marks_internal_review_without_exposing_an_action():
    store, _, approval = _fixture()
    store.state.approvals = {}
    digest = "candidate-4-v1"
    store.history += (
        SimpleNamespace(
            actor="chapter-draft-host",
            event_type=EventType.ARTIFACT_PUBLISHED,
            task_id="task-chapter-4",
            payload={
                "kind": "chapter-draft-soft",
                "artifact_id": "soft-1",
                "summary": json.dumps({"candidate_digest": digest}),
            },
        ),
        SimpleNamespace(
            actor="chapter-draft-host",
            event_type=EventType.ARTIFACT_PUBLISHED,
            task_id="task-chapter-4",
            payload={
                "kind": "chapter-draft-review",
                "artifact_id": "review-1",
                "summary": json.dumps({"report": {"candidate_digest": digest}}),
            },
        ),
    )

    status = chapter_review_status(store, "s")

    assert status == {
        "chapter": 4,
        "phase": "internal_review",
        "message": "第 4 章候选稿已提交，正在完成内部审阅。",
        "actionable": False,
    }


def test_status_marks_user_review_only_for_the_pending_exact_candidate():
    store, _, _ = _fixture()

    status = chapter_review_status(store, "s")

    assert status is not None
    assert status["phase"] == "user_review"
    assert status["actionable"] is True


def test_status_marks_checking_after_candidate_before_soft_evidence():
    store, task, approval = _fixture()
    task.acceptance_report = None
    store.state.approvals = {}

    status = chapter_review_status(store, "s")

    assert status is not None
    assert status["phase"] == "checking"
    assert status["actionable"] is False


def test_chapter_flow_projects_exact_candidate_from_session_events(tmp_path):
    from main_agent.test_chapter_draft import setup, start_confirmed

    fixture = setup(tmp_path)

    async def run():
        task_id = await start_confirmed(fixture)
        result = await fixture.agents.agent_result("child-run")
        task = fixture.store.load_state("s").tasks[task_id]
        assert chapter_review_snapshot(fixture.store, "s") is None
        status = chapter_review_status(fixture.store, "s")
        assert status is not None and status["phase"] == "internal_review"

        outcome = fixture.tasks.task_decide(
            task_id, "accept", "checks passed", task.acceptance_spec_digest,
            task.candidate_digest, result["chapter_draft"]["harness_report_digest"],
        )
        review = chapter_review_snapshot(fixture.store, "s")
        assert review is not None
        assert review["approval_id"] == outcome["approval_id"]
        assert review["text"] == task.candidate["result"]["payload"]["text"]
        assert "林弦停下脚步" in review["text"]

    asyncio.run(run())
