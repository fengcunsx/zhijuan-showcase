"""MainAgent builtin capability catalog, backends, and progressive projection."""

from main_agent.builtin_tools.projection import (
    LoadedCapability,
    ProgressiveToolProjection,
    ProjectionMessage,
    definition_digest,
)
from main_agent.builtin_tools.control import (
    ArtifactBackend,
    ControlContext,
    SessionControlBackend,
)
from main_agent.builtin_tools.agent_control import (
    BoundSubAgentControlPort,
    SubAgentControlBackend,
    SubAgentControlPort,
)
from main_agent.builtin_tools.platform import (
    BuiltinDefaultMatrixEntry,
    BuiltinToolPlatform,
    CORE_NATIVE_CAPABILITIES,
    DEFAULT_ALLOWANCE,
    TOOL_INVOKE_DEFINITION,
    TOOL_SEARCH_DEFINITION,
)

__all__ = [
    "LoadedCapability",
    "ProgressiveToolProjection",
    "ProjectionMessage",
    "definition_digest",
    "BoundSubAgentControlPort",
    "SubAgentControlBackend",
    "SubAgentControlPort",
    "ArtifactBackend",
    "ControlContext",
    "SessionControlBackend",
    "BuiltinDefaultMatrixEntry",
    "BuiltinToolPlatform",
    "CORE_NATIVE_CAPABILITIES",
    "DEFAULT_ALLOWANCE",
    "TOOL_INVOKE_DEFINITION",
    "TOOL_SEARCH_DEFINITION",
]
