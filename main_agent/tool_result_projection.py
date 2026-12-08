"""Shared public projection for durable Tool outcomes."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from agent.tools import ToolResult


def project_tool_result(
    body: Any,
    *,
    verdict: str | None,
    terminal_reason: str | None,
) -> dict[str, Any]:
    """Normalize stored Tool output to a model-safe ``ToolResult`` mapping.

    Args:
        body: Decoded business result body, or ``None`` when durable storage
            has no trustworthy business reference.
        verdict: Durable terminal verdict, such as ``"SUCCESS"`` or
            ``"CANCELLED"``.
        terminal_reason: Durable terminal reason used only in bounded messages.

    Returns:
        Public ToolResult fields with host-only authorization metadata removed.
        A missing/malformed result is represented by ``tool_outcome_unknown``;
        it is never re-executed.

    Example:
        A stored ``ToolResult(status="success", data={"ok": True})`` becomes
        the same public mapping, while a successful Run without a body becomes
        a typed failed result.
    """
    if verdict == "CANCELLED":
        return ToolResult(
            status="cancelled",
            error_code="durable_tool_cancelled",
            message="宿主取消了后台工具运行。若附有待核验事项，请检查目标的实际状态。",
            data={"effect_state": "cancelled", "terminal_reason": terminal_reason or verdict},
        ).to_dict()
    if isinstance(body, Mapping) and body.get("kind") == "prepare_refused":
        return {
            "status": "failed",
            "error_code": "prepare_refused",
            "message": "工具在进入执行前被拒绝。",
            "data": {"effect_state": "not_started"},
        }
    if isinstance(body, Mapping):
        try:
            return ToolResult.from_durable_dict(body).to_dict()
        except (KeyError, TypeError, ValueError):
            pass
    return {
        "status": "failed",
        "error_code": "tool_outcome_unknown",
        "message": "后台工具没有可核实的结果。原操作可能已经生效，请先检查目标，再决定是否重试。",
        "data": {"effect_state": "unknown", "terminal_reason": terminal_reason or verdict or "UNKNOWN"},
    }


def bounded_tool_result_json(
    value: Mapping[str, Any], *, max_chars: int,
) -> str:
    """Serialize a ToolResult under a context limit without changing status."""
    text = json.dumps(dict(value), ensure_ascii=False, default=str, sort_keys=True)
    if len(text) <= max_chars:
        return text
    bounded: dict[str, Any] = {
        "status": str(value.get("status") or "failed"),
        "truncated": True,
        "message": "后台 Tool 结果超过通知上下文上限；用 run.result 查询受限结果。",
    }
    for key in ("error_code", "error_kind", "retryable"):
        if key in value:
            bounded[key] = value[key]
    return json.dumps(bounded, ensure_ascii=False, sort_keys=True)


__all__ = ["bounded_tool_result_json", "project_tool_result"]
