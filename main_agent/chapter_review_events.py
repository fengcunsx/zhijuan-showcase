"""Host-authenticated chapter review evidence and revision input projections."""
import json
from typing import Any, Protocol

from main_agent.events import EventType
from main_agent.acceptance import content_digest


HOST = "chapter-draft-host"


class ChapterEventReader(Protocol):
    """Session-scoped event query, supplied by composition rather than SQL."""

    def events(self, session_id: str, *, task_id: str | None = None) -> tuple[Any, ...]: ...


def host_records(store: ChapterEventReader, session: str, task: str, kind: str) -> list[dict]:
    """Read structured host summaries; model-published artifacts cannot impersonate them."""
    events = [event for event in store.events(session, task_id=task)
              if event.actor == HOST and event.event_type == EventType.ARTIFACT_PUBLISHED]
    parts = {event.payload["artifact_id"]: event for event in events if event.payload.get("kind") == "chapter-record-part"}
    return [_decode_record(event, parts) for event in events if event.payload.get("kind") == kind]


def _decode_record(event, parts) -> dict:
    header = json.loads(event.payload["summary"])
    if header.get("record_format") != "chapter-record-v1":
        return header
    text = "".join(json.loads(parts[f"{event.payload['artifact_id']}-part-{index}"].payload["summary"])["text"]
                   for index in range(header["part_count"]))
    data = json.loads(text)
    if content_digest(data) != header["data_digest"]:
        raise ValueError("chapter record digest mismatch; inspect host evidence publication")
    return data


def soft_evidence(store: ChapterEventReader, session: str, task: str, digest: str) -> dict | None:
    """Find the immutable outcome for this candidate, never a different revision."""
    return next((record for record in reversed(host_records(store, session, task, "chapter-draft-soft"))
                 if record["candidate_digest"] == digest), None)


class SoftEvidenceCheck:
    """Deterministic Harness reader; no model calls occur during task.verify."""

    def __init__(self, store: ChapterEventReader, session: str) -> None:
        self.store, self.session = store, session

    def __call__(self, candidate, definition) -> dict:
        """Return advisory evidence; unavailable and failed never appear as passed."""
        return soft_evidence(self.store, self.session, candidate.task_id, candidate.digest) or {
            "passed": False, "status": "unavailable", "findings": [],
            "message": "软检查尚未完成；请用 agent.result 取得宿主检查结果。"}


def revision_input(store: ChapterEventReader, session: str, task: str, count: int) -> dict | None:
    """Return the host-recorded interpretation for this exact revision number."""
    return next((record for record in reversed(host_records(store, session, task, "chapter-draft-revision"))
                 if record["revision_count"] == count), None)


def rejected_user_words(store: ChapterEventReader, session: str, task: str, feedback: dict) -> str:
    """Attribute words to the user only when a real denial event proves origin.

    A model can request a semantic revision too. Its reason must not be labelled
    user speech merely because both paths use TaskRevisionRequested.
    """
    if feedback.get("classification") != "user_rejected":
        return ""
    reason = str(feedback.get("reason", ""))
    denials = [event for event in store.events(session, task_id=task)
               if event.event_type == EventType.APPROVAL_DECIDED and not event.payload.get("approved")]
    if not denials or denials[-1].payload.get("reason", "") != reason:
        raise ValueError("revision user words do not match a persisted user denial")
    return reason
