"""CLI-scoped MemoryToolLayer and projector over the existing Workspace store."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Callable

from agent.tools import ToolBinding
from main_agent.chat_security import SecretRedactor
from main_agent.memory_bridge import MemoryBridge
from main_agent.memory_models import MemoryScope
from main_agent.memory_tools import MemoryToolLayer
from main_agent.production_read_audit import AuditedRead, ReadAudit
from main_agent.project_memory import ProjectMemoryProjector
from workspace import WorkspaceManager


@dataclass(frozen=True)
class ProjectMemoryPorts:
    """Existing project-memory tool bindings and matching context projection scope."""

    bindings: tuple[ToolBinding, ...] = ()
    scope: MemoryScope | None = None
    projector: ProjectMemoryProjector | None = None
    bridge: MemoryBridge | None = None


def project_memory_ports(workspace: str, novel: str, redactor: SecretRedactor,
                          audit: ReadAudit, clock: Callable[[], float]) -> ProjectMemoryPorts:
    """Assemble tools/projection without creating or mutating any storage.

    Returns:
        Ports bound to the CLI's local-user, novel and resolved Workspace identity.
        Existing forget/apply host authorization remains fail-closed: no verifier
        is invented and no user authorization is inferred from model text.
        Definitions include the bound scope so the model need not guess IDs.
    """
    # Project memory is the novel/workspace notebook, not a world-scoped graph
    # view.  A world may be selected by a graph operation, but the notebook's
    # identity and policy boundary remain the owning novel/workspace.
    scope = MemoryScope("local-user", novel, str(Path(workspace).resolve()),
                        novel_id=novel)
    store = WorkspaceManager(workspace).memory
    bridge = MemoryBridge(store, bound_scope=scope)
    layer = MemoryToolLayer(bridge)
    bindings = tuple(_scoped_binding(binding, scope, redactor, audit, clock) for binding in layer.bindings)
    return ProjectMemoryPorts(bindings, scope, ProjectMemoryProjector(store, scope), bridge)


def _scoped_binding(binding, scope, redactor, audit, clock):
    """Annotate reproducible bound IDs while preserving owner policy/authorization.

    Returns:
        Binding with the original identity/policy and a production description.
        Only declared reads receive an evidence wrapper; write handlers retain
        their existing mandatory host-authorization checks unchanged.
    """
    payload = {key: value for key, value in asdict(scope).items() if value is not None}
    definition = replace(binding.definition, description=binding.definition.description +
                          "\nBound production scope: " + json.dumps(payload, ensure_ascii=False))
    handler = (AuditedRead(binding.handler, scope.novel_id, binding.capability_id, redactor, audit, clock)
               if binding.policy.possible_effects == frozenset({"read"}) else binding.handler)
    return replace(binding, definition=definition, handler=handler)
