"""Pure progress rendering from persisted chapter host events."""
import json
from main_agent.events import EventType


def chapter_progress(events) -> list[str]:
    """Render draft/check/review/commit stages; model text has no authority here."""
    lines = []
    for event in events:
        if event.actor == "chapter-draft-host":
            if event.event_type == EventType.TASK_CREATED:
                lines.append("阶段：起草")
            if event.event_type == EventType.ARTIFACT_PUBLISHED:
                kind = event.payload.get("kind")
                if kind == "chapter-draft-soft-start":
                    lines.append("阶段：检查")
                elif kind == "chapter-draft-review":
                    lines.append("阶段：等待审阅")
        if (event.actor == "chapter-commit-host" and event.event_type == EventType.ARTIFACT_PUBLISHED
                and event.payload.get("kind") == "chapter-commit-progress"):
            data = json.loads(event.payload["summary"])
            stage = {"completed": "完成", "failed": "提交失败", "unknown": "提交结果未知，请先核对 /effects"}.get(data["status"], "提交中")
            lines.append(f"阶段：{stage}；{data['phase']}；{data.get('message', '')}")
    return lines
