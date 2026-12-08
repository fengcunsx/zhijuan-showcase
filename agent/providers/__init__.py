"""Model provider adapters."""

from agent.providers.fake import (
    ProcessScriptedModelGateway,
    ScriptedModelGateway,
    process_shared_list,
)
from agent.providers.openai_compatible import (
    LegacyInvokeGateway,
    OpenAICompatibleGateway,
    ensure_model_gateway,
    model_response_from_openai,
)

__all__ = [
    "LegacyInvokeGateway",
    "OpenAICompatibleGateway",
    "ProcessScriptedModelGateway",
    "ScriptedModelGateway",
    "process_shared_list",
    "ensure_model_gateway",
    "model_response_from_openai",
]
