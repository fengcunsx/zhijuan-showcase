"""A journal recovery snapshot is not a suspension or an approval decision."""

from dataclasses import dataclass
from typing import Any, Mapping

from agent.run_state import RuntimeSuspension, RunCheckpoint


@dataclass(frozen=True)
class RecoverySnapshot:
    """Materialized latest accepted state, including its precise next action."""

    run_id: str
    root_run_id: str
    parent_run_id: str | None
    agent_id: str
    invocation: Mapping[str, Any]
    iteration: int
    phase: str
    tool_view_id: str
    conversation: tuple
    context: Mapping[str, Any]
    domain_state: Mapping[str, Any]
    usage: Mapping[str, Any]
    model_calls: int
    model_turns: tuple
    tool_calls: tuple
    truncation_retries: int
    progress_guard: Mapping[str, Any]
    runtime_state: Mapping[str, Any]
    version: int
    suspension: RuntimeSuspension | None
    current_tool_call: Mapping[str, Any]
    remaining_tool_calls: tuple
    next_step: Mapping[str, Any]
    seq: int
    checkpoint: RunCheckpoint | None = None

    @classmethod
    def from_state(cls, state: Mapping[str, Any], next_step: Mapping[str, Any], seq: int):
        """Validate identity and dispatch metadata before mutating a live Agent."""
        if seq <= 0 or int(state["iteration"]) < 0 or state.get("recovery_format", 1) != 1:
            raise ValueError("unsupported journal recovery state")
        action = next_step.get("action")
        if action not in {"run_started", "context_synchronized", "context_prepared", "model", "tool",
                          "approved_tool", "final_reply", "finalizing", "end", "cancelled", "suspend"}:
            raise ValueError("journal recovery requires a supported non-suspended boundary")
        values = {name: state[name] for name in cls.__dataclass_fields__
                  if name not in {"next_step", "seq", "version", "suspension", "checkpoint"}}
        values["version"] = int(state["checkpoint_version"])
        values["suspension"] = RuntimeSuspension.from_dict(state["suspension"]) if state.get("suspension") is not None else None
        pending = state["runtime_state"]["pending_tool_calls"]
        if action in {"tool", "approved_tool"} and (not pending or pending[0]["id"] != next_step["tool_call_id"]):
            raise ValueError("journal next tool does not match pending calls")
        checkpoint = None
        if action == "suspend":
            if values["suspension"] is None:
                raise ValueError("suspension journal has no genuine suspension")
            raw = {key: state[key] for key in ("checkpoint_id", "schema_version", "run_id", "root_run_id", "parent_run_id",
                "agent_id", "invocation", "iteration", "phase", "tool_view_id", "current_tool_call", "remaining_tool_calls",
                "conversation", "context", "domain_state", "usage", "model_calls", "model_turns", "tool_calls",
                "truncation_retries", "progress_guard", "suspension")}
            raw["version"] = state["version"]
            raw["runtime_state"] = {key: value for key, value in state["runtime_state"].items() if key != "terminal_result"}
            checkpoint = RunCheckpoint.from_dict(raw)
        return cls(**values, next_step=dict(next_step), seq=seq, checkpoint=checkpoint)


class ToolEffectUncertain(RuntimeError):
    """A tool has a durable unresolved effect that the Agent must inspect."""

    def __init__(self, execution_id: str):
        super().__init__("工具已进入执行，但其效果尚未核实。")
        self.execution_id = execution_id
