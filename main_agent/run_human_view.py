"""Conservative, human-readable projections of durable Run evidence.

The durable control plane deliberately stores normalized identifiers, digests and
JSON request bodies.  Those records are excellent recovery facts but are not a
useful explanation for an author.  This module is the small translation seam
between the two: it composes already-persisted Run/Turn/Task/Reconciliation
records and never calls a model, a Tool, or an external service.

The projection is intentionally evidence-first.  A missing task description is
reported as missing; this module never infers a purpose from an opaque ID and
never exposes raw Tool arguments or effect evidence to a browser.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from durable_control.model.enums import RunKind, RunStage


_MAX_TEXT = 180
_MAX_TARGET_VALUE = 120
_SENSITIVE_KEY_PARTS = (
    "arg",
    "body",
    "content",
    "credential",
    "input",
    "prompt",
    "secret",
    "text",
    "token",
)
_TARGET_KEYS = frozenset(
    {
        "adapter_id",
        "approval_id",
        "chapter",
        "chapter_id",
        "document",
        "file",
        "invocation_id",
        "operation",
        "resource",
        "service_id",
        "tool",
        "tool_call_id",
        "world_id",
    }
)


class DurableRunReader(Protocol):
    """Read-only durable evidence needed by the human projection.

    Implementations may use a real ``RunReader`` or an isolated test double.
    The projection only needs reads and therefore cannot advance, retry, cancel,
    or otherwise mutate a Run.
    """

    def runs_of_session(self, session_id: str) -> tuple[Any, ...]:
        """Return durable Runs belonging to ``session_id`` in creation order."""
        ...

    def open_waits(self, run_id: str) -> tuple[Any, ...]:
        """Return unresolved Wait members for one Run."""
        ...

    def reconciliations_of_session(self, session_id: str) -> tuple[Any, ...]:
        """Return persisted reconciliation records for one session."""
        ...


@dataclass(frozen=True, slots=True)
class HumanEffectView:
    """One author-readable effect fact derived from an existing obligation.

    ``known`` and ``unknown`` are explicit because an OPEN obligation can prove
    neither that the outside effect happened nor that it did not.  ``target`` is
    an allow-listed identity preview; raw arguments and evidence JSON are never
    copied into this record.
    """

    reconciliation_id: str
    run_id: str
    title: str
    goal: str
    target: Mapping[str, str] = field(default_factory=dict)
    known: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    check: str = ""
    state: str = "OPEN"
    reason: str = ""
    inline: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe presentation record without widening its scope."""
        return {
            "reconciliation_id": self.reconciliation_id,
            "run_id": self.run_id,
            "title": self.title,
            "goal": self.goal,
            "target": dict(self.target),
            "known": list(self.known),
            "unknown": list(self.unknown),
            "check": self.check,
            "state": self.state,
            "reason": self.reason,
            "inline": self.inline,
        }


@dataclass(frozen=True, slots=True)
class HumanRunView:
    """One author-readable Run projection composed from persisted facts."""

    run_id: str
    kind: str
    title: str
    description: str
    stage: str
    status: str
    blocking: bool = False
    can_resume: bool = False
    blockers: tuple[str, ...] = ()
    known: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    turn_id: str | None = None
    task_id: str | None = None
    updated_at_us: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-safe shape for host/API callers."""
        return {
            "run_id": self.run_id,
            "kind": self.kind,
            "title": self.title,
            "description": self.description,
            "stage": self.stage,
            "status": self.status,
            "blocking": self.blocking,
            "can_resume": self.can_resume,
            "blockers": list(self.blockers),
            "known": list(self.known),
            "unknown": list(self.unknown),
            "turn_id": self.turn_id,
            "task_id": self.task_id,
            "updated_at_us": self.updated_at_us,
        }


@dataclass(frozen=True, slots=True)
class MainRunFailureView:
    """Safe terminal reason and current permission to end the enclosing Turn."""

    code: str
    message: str
    can_end: bool

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "can_end": self.can_end}


_MAIN_RUN_FAILURE_MESSAGES = {
    "checkpoint_tool_view_changed": "工具定义在本轮暂停期间发生了变化，原执行无法恢复。",
    "recovery_exhausted": "主 Agent 的故障重试已结束，原执行无法继续。",
    "recovery_budget_exhausted": "主 Agent 的故障重试次数已用尽。",
    "recovery_window_elapsed": "主 Agent 的故障恢复窗口已结束。",
    "max_iterations": "主 Agent 已达到本次执行的步数上限。",
    "agent_recovery_verification_failed": "主 Agent 未能核实先前执行的结果。",
}


def main_run_failure_message(code: str) -> str:
    """Return an author-facing summary without exposing tool or provider details."""
    return _MAIN_RUN_FAILURE_MESSAGES.get(code, "主 Agent 未能完成本次执行。")


@dataclass(frozen=True, slots=True)
class RecoveryStatusView:
    """Read-only status of one current conversational Turn.

    ``can_resume`` is only a presentation/admission hint.  The actual resume
    path still rechecks durable ownership and all recovery preconditions in its
    existing transaction boundary.
    """

    session_id: str
    turn_id: str | None
    phase: str
    message: str
    can_resume: bool
    description: str = ""
    blockers: tuple[str, ...] = ()
    runs: tuple[HumanRunView, ...] = ()
    effects: tuple[HumanEffectView, ...] = ()
    updated_at: str | None = None
    failure: MainRunFailureView | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the public host/API representation."""
        return {
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "phase": self.phase,
            "message": self.message,
            "can_resume": self.can_resume,
            "description": self.description,
            "blockers": list(self.blockers),
            "runs": [run.to_dict() for run in self.runs],
            "effects": [effect.to_dict() for effect in self.effects],
            "updated_at": self.updated_at,
            **({"failure": self.failure.to_dict()} if self.failure else {}),
        }


def project_run_view(
    run: Any,
    *,
    task: Any | None = None,
    user_message: str | None = None,
    blockers: Iterable[str] = (),
    can_resume: bool = False,
    known: Iterable[str] = (),
    unknown: Iterable[str] = (),
) -> HumanRunView:
    """Project one durable Run without consulting a model or external Tool.

    Args:
        run: Durable ``Run``-like record. Only stable identity, kind, stage,
            adapter and canonical input metadata are read.
        task: Optional application ``TaskRecord`` used for an evidence-backed
            human goal.
        user_message: Optional current user message for a MainAgent Run.
        blockers: Existing read-side blockers for this Run.
        can_resume: Caller-computed admission hint; this function never grants
            permission by itself.
        known: Facts already established by durable records.
        unknown: Facts deliberately left unresolved by durable records.

    Returns:
        A bounded ``HumanRunView``. Opaque input values are reduced to an
        allow-listed target preview and raw argument/body text is omitted.
    """
    kind = _enum_value(getattr(run, "kind", ""))
    run_id = str(getattr(run, "run_id", ""))
    stage = _enum_value(getattr(run, "stage", ""))
    verdict = getattr(getattr(run, "verdict", None), "verdict", None)
    status = _status_for(stage, verdict)
    input_data = _json_mapping(getattr(run, "input_json", ""))
    task_goal = _text(getattr(task, "goal", ""))
    title = _run_title(kind)
    description = task_goal or _purpose_from_input(kind, input_data)
    if kind == RunKind.MAIN_AGENT.value and user_message:
        description = _shorten(user_message) or description
    if not description:
        description = "任务描述未记录，当前仅能展示持久化运行状态。"
    safe_blockers = _unique_text(blockers)
    safe_known = _unique_text(known)
    safe_unknown = _unique_text(unknown)
    return HumanRunView(
        run_id=run_id,
        kind=kind,
        title=title,
        description=description,
        stage=stage,
        status=status,
        blocking=bool(safe_blockers),
        can_resume=bool(can_resume and not safe_blockers),
        blockers=safe_blockers,
        known=safe_known,
        unknown=safe_unknown,
        turn_id=_optional_text(getattr(run, "turn_id", None)),
        task_id=_optional_text(getattr(run, "task_id", None)),
        updated_at_us=_optional_int(getattr(run, "updated_at_us", None)),
    )


def project_reconciliation(
    occurrence: Any,
    *,
    run: Any | None = None,
    task_goal: str = "",
    inline: bool = False,
    inline_title: str = "",
    inline_goal: str = "",
    inline_target: Mapping[str, str] | None = None,
) -> HumanEffectView:
    """Project one durable or inline effect obligation.

    Durable ``Reconciliation`` records are authoritative for state and reason.
    Inline records may supply the same bounded fields through an approval-like
    object.  Neither path includes ``evidence_json`` or normalized raw Tool
    arguments in the returned view.
    """
    reconciliation_id = str(
        getattr(occurrence, "reconciliation_id", "")
        or getattr(occurrence, "approval_id", "")
        or "inline-effect"
    )
    run_id = str(getattr(occurrence, "run_id", "") or getattr(run, "run_id", ""))
    state = _enum_value(getattr(occurrence, "state", "OPEN"))
    reason = _enum_value(getattr(occurrence, "reason", "UNCERTAIN_EFFECT"))
    kind = _enum_value(getattr(run, "kind", ""))
    inputs = _json_mapping(getattr(run, "input_json", ""))
    target = _run_target(kind, inputs)
    target.update(inline_target or _safe_target(getattr(occurrence, "target_identity_json", "")))
    title = inline_title or _effect_title(reason, kind, target)
    goal = inline_goal or _text(task_goal) or _purpose_from_input(
        kind,
        inputs,
    )
    if not goal and target.get("tool"):
        goal = f"调用工具 {target['tool']}"
    if not goal:
        goal = "核对这次操作是否已经产生预期结果。"
    if state == "RESOLVED":
        resolution = getattr(occurrence, "resolution", None)
        resolution_kind = _enum_value(getattr(getattr(resolution, "evidence", None), "kind", ""))
        known = (f"已记录结论：{resolution_kind or '已解决'}。",)
        unknown: tuple[str, ...] = ()
        check = "该义务已有持久化结论。"
    else:
        known = (
            f"系统记录了目标身份（{_target_label(target)}）。" if target else "系统记录了本次操作的义务。",
        )
        unknown = ("尚不能确认外部操作是否已经生效。",)
        check = "请核对目标系统或文件的实际结果，再决定是否继续。"
    if reason == "REMOTE_UNCONFIRMED":
        unknown = ("尚不能确认远端是否已经停止。",)
        check = "请确认远端任务是否已经停止；这不等同于确认业务效果。"
    return HumanEffectView(
        reconciliation_id=reconciliation_id,
        run_id=run_id,
        title=title,
        goal=goal,
        target=target,
        known=known,
        unknown=unknown,
        check=check,
        state=state,
        reason=reason,
        inline=inline,
    )


def project_inline_approval(
    approval: Any,
    *,
    run: Any | None = None,
    task_goal: str = "",
) -> HumanEffectView:
    """Project an inline uncertain-effect approval using safe approval metadata."""
    identity = getattr(approval, "identity", None)
    target = _safe_target_mapping(
        {
            "tool": _text(getattr(identity, "capability_id", "")),
            "resource": _first_resource(getattr(identity, "resource_scope", ())),
            "tool_call_id": _text(getattr(approval, "tool_call_id", "")),
        }
    )
    return project_reconciliation(
        approval,
        run=run,
        task_goal=task_goal,
        inline=True,
        inline_title="等待核对工具效果",
        inline_goal=_text(getattr(approval, "risk_summary", "")) or task_goal,
        inline_target=target,
    )


def _run_title(kind: str) -> str:
    return {
        RunKind.MAIN_AGENT.value: "主 Agent 对话",
        RunKind.SUBAGENT.value: "子 Agent 任务",
        RunKind.TOOL.value: "工具调用",
        RunKind.SERVICE.value: "后台服务任务",
    }.get(kind, "后台任务")


def _run_target(kind: str, inputs: Mapping[str, Any]) -> dict[str, str]:
    if kind == RunKind.TOOL.value:
        receipt = _json_mapping(inputs.get("prepared_tool"))
        assessment = _json_mapping(receipt.get("assessment"))
        tool = receipt.get("capability_id") or receipt.get("tool_name") or receipt.get("name")
        if not tool:
            return {}
        resources = assessment.get("resolved_resources") or receipt.get("resource_scope")
        call = _json_mapping(receipt.get("context"))
        return _safe_target_mapping({"tool": tool, "resource": _first_resource(resources),
                                     "tool_call_id": call.get("tool_call_id"), "world_id": call.get("world_id")})
    if kind == RunKind.SERVICE.value:
        chapter = _json_mapping(_json_mapping(inputs.get("request")).get("chapter_request"))
        return _safe_target_mapping({"service_id": inputs.get("service_id"), "chapter": chapter.get("chapter")})
    if kind == RunKind.SUBAGENT.value:
        brief = _json_mapping(inputs.get("task_brief"))
        return _safe_target_mapping({"operation": inputs.get("definition_id"),
                                     "chapter": brief.get("chapter"), "world_id": brief.get("world_id")})
    return {}


def _purpose_from_input(kind: str, input_data: Mapping[str, Any]) -> str:
    target = _run_target(kind, input_data)
    if kind == RunKind.SUBAGENT.value:
        return _text(_json_mapping(input_data.get("task_brief")).get("goal"))
    if (tool := target.get("tool") or _text(input_data.get("tool_name"))) and kind == RunKind.TOOL.value:
        return f"调用工具 {tool}"
    if service := target.get("service_id"):
        if service == "chapter.commit" and target.get("chapter"):
            return f"将第 {target['chapter']} 章的已批准正文和记忆入库"
        return f"执行后台服务 {service}"
    return ""


def _effect_title(reason: str, kind: str, target: Mapping[str, str]) -> str:
    if reason == "REMOTE_UNCONFIRMED":
        return "远端停止结果待核对"
    if target.get("service_id") == "chapter.commit" and target.get("chapter"):
        return f"第 {target['chapter']} 章入库结果待核对"
    if target.get("tool"):
        return f"工具 {target['tool']} 的效果待核对"
    if kind:
        return f"{_run_title(kind)}的效果待核对"
    return "操作效果待核对"


def _status_for(stage: str, verdict: Any) -> str:
    verdict_text = _enum_value(verdict)
    if verdict_text:
        return verdict_text.lower()
    return {
        RunStage.READY.value: "ready",
        RunStage.RUNNING.value: "running",
        RunStage.WAITING.value: "waiting",
        RunStage.CANCELLING.value: "cancelling",
        RunStage.FINALIZING.value: "finalizing",
        RunStage.TERMINAL.value: "terminal",
    }.get(stage, "unknown")


def _safe_target(raw: Any) -> dict[str, str]:
    return _safe_target_mapping(_json_mapping(raw))


def _safe_target_mapping(value: Mapping[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, raw in value.items():
        normalized = str(key).strip().lower()
        if normalized not in _TARGET_KEYS or any(part in normalized for part in _SENSITIVE_KEY_PARTS):
            continue
        if isinstance(raw, (str, int, float, bool)) and str(raw).strip():
            result[normalized] = _shorten(str(raw), _MAX_TARGET_VALUE)
    return result


def _target_label(target: Mapping[str, str]) -> str:
    if target.get("chapter"):
        return f"第 {target['chapter']} 章"
    for key in ("resource", "file", "chapter_id", "service_id", "tool"):
        if target.get(key):
            return target[key]
    return "已登记目标"


def _json_mapping(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return dict(value) if isinstance(value, Mapping) else {}


def _unique_text(values: Iterable[Any]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = _shorten(value)
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return tuple(result)


def _shorten(value: Any, limit: int = _MAX_TEXT) -> str:
    text = " ".join(str(value or "").split())
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


def _text(value: Any) -> str:
    return _shorten(value)


def _optional_text(value: Any) -> str | None:
    text = _text(value)
    return text or None


def _optional_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _enum_value(value: Any) -> str:
    if value is None:
        return ""
    return str(getattr(value, "value", value))


def _first_resource(resources: Any) -> str:
    if isinstance(resources, Sequence) and not isinstance(resources, (str, bytes)):
        return _text(resources[0]) if resources else ""
    return ""


__all__ = [
    "DurableRunReader",
    "HumanEffectView",
    "HumanRunView",
    "RecoveryStatusView",
    "project_inline_approval",
    "project_reconciliation",
    "project_run_view",
]
