"""Model-visible summaries of child Run reconciliation obligations."""

import json
from collections.abc import Iterable, Mapping
from typing import TypedDict

from durable_control.model.reconciliation import Reconciliation
from main_agent.run_human_view import project_reconciliation


class ChildReconciliationSummary(TypedDict):
    reconciliation_id: str
    run_id: str
    source_attempt_id: str
    state: str
    reason: str
    target_kind: str
    target: dict[str, str]
    question: str
    title: str
    goal: str
    known: list[str]
    unknown: list[str]
    check: str


def child_reconciliation_summaries(
    obligations: Iterable[Reconciliation],
    *, run=None,
) -> list[ChildReconciliationSummary]:
    """Expose record identity and bounded target hints without raw arguments or evidence."""
    return [_summarize(occurrence, run=run) for occurrence in obligations]


def _summarize(occurrence: Reconciliation, *, run) -> ChildReconciliationSummary:
    identity = json.loads(occurrence.target_identity_json)
    target = {
        key: value[:160]
        for key in ("tool", "approval_id", "invocation_id", "run_id")
        if isinstance(identity, Mapping) and isinstance(value := identity.get(key), str)
    }
    question = (
        "请先核对远端执行是否已经停止。"
        if str(occurrence.reason) == "REMOTE_UNCONFIRMED"
        else "请先只读核对原操作是否生效，再决定后续写入。"
    )
    human = project_reconciliation(occurrence, run=run)
    return {
        "reconciliation_id": occurrence.reconciliation_id,
        "run_id": occurrence.run_id,
        "source_attempt_id": occurrence.source_attempt_id,
        "state": str(occurrence.state),
        "reason": str(occurrence.reason),
        "target_kind": str(occurrence.target_kind),
        "target": {**human.target, **target},
        "question": question,
        "title": human.title,
        "goal": human.goal,
        "known": list(human.known),
        "unknown": list(human.unknown),
        "check": human.check,
    }
