"""Versioned suspended-checkpoint reference codec, independent of storage."""

from typing import Any, Mapping, Protocol

from agent.run_state import RunCheckpoint

JOURNAL_CHECKPOINT_FORMAT = "agent-journal-checkpoint-v1"


class CheckpointMaterializer(Protocol):
    """Application read port shared by host queries and continuation readers."""

    def materialize_checkpoint_json(self, payload_json: str) -> str:
        """Return full checkpoint JSON from a legacy payload or journal reference."""
        ...


def checkpoint_reference(checkpoint: RunCheckpoint, seq: int) -> dict[str, Any]:
    """Reference one committed suspension batch while binding the full digest.

    The transaction publisher must resolve and validate the batch before storing
    this reference together with its waits. This is never a mid-run checkpoint.
    """
    if seq <= 0:
        raise ValueError("journal checkpoint requires a positive sequence")
    return {"format": JOURNAL_CHECKPOINT_FORMAT, "run_id": checkpoint.run_id,
            "seq": seq, "checkpoint_id": checkpoint.checkpoint_id,
            "version": checkpoint.version, "digest": checkpoint.digest,
            "suspension": checkpoint.suspension.to_dict(),
            "current_tool_call": dict(checkpoint.current_tool_call),
            "remaining_tool_calls": [dict(item) for item in checkpoint.remaining_tool_calls]}


def is_journal_checkpoint(value: Mapping[str, Any]) -> bool:
    """Identify the explicit versioned format; never infer from missing fields."""
    return value.get("format") == JOURNAL_CHECKPOINT_FORMAT
