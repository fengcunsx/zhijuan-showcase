"""Versioned evidence for reconstructing a verified suspended tool result."""
from typing import Any, Mapping, TypedDict

from agent.tools import ActionAssessment, ToolResult


class VerifiedToolResult(TypedDict):
    """Explicit envelope distinguishing a Tool result from business output."""
    verified_tool_result_version: int
    tool_result: dict[str, Any]


def verified_tool_result(result: ToolResult) -> VerifiedToolResult:
    """Encode the positively verified original result, including paused status.

    Args:
        result: Host-reconstructed result with the original suspension intent.

    Returns:
        Versioned mapping accepted by the existing verification port.

    Raises:
        ValueError: The result cannot be serialized under its normal codec.

    Transactions:
        Pure encoding; the effect coordinator owns later persistence.
    """
    return {'verified_tool_result_version': 1, 'tool_result': result.to_durable_dict()}


def restore_verified_result(value: Mapping[str, Any] | None, assessment: ActionAssessment) -> ToolResult:
    """Restore an explicit Tool envelope or wrap ordinary verified business data.

    Args:
        value: Read-only verifier result; absence is ordinary successful output.
        assessment: Authorized call assessment used for ordinary output.

    Returns:
        Exact original Tool result for a versioned envelope, including pauses.

    Raises:
        ValueError: A marked envelope has an unsupported version or malformed body.

    Transactions:
        Pure decoding; no approval is decided or wait answered.
    """
    if value is not None and 'verified_tool_result_version' in value:
        if value['verified_tool_result_version'] != 1:
            raise ValueError('unsupported verified Tool result version')
        return ToolResult.from_durable_dict(value['tool_result'])
    return ToolResult.successful(value, assessment)
