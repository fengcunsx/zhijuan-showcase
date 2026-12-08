"""Open Graph and Wiki resources on demand for a scoped MemoryEdit Run."""

from dataclasses import dataclass

from graphMemory.models.correction_records import MemoryEditRequest, MemoryPatch
from main_agent.production_graph import GraphMemoryFactory


@dataclass(frozen=True)
class MemoryEditReader:
    """Expose reader operations through one graph session per call."""

    open_memory: GraphMemoryFactory

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)

        def read(*args, **kwargs):
            with self.open_memory() as memory, memory.session() as graph:
                return getattr(graph.reader, name)(*args, **kwargs)

        return read


@dataclass(frozen=True)
class MemoryEditRepairPort:
    """Locate the existing domain repair service only when a write executes."""

    open_memory: GraphMemoryFactory
    workspace: object
    novel_id: str

    def execute(self, request: MemoryEditRequest, patch: MemoryPatch, *, approved: bool) -> object:
        """Apply a bound repair using a caller-owned graph connection."""
        from orchestration.memory_repair import MemoryRepairOrchestrator

        if request.novel_id != self.novel_id:
            raise ValueError("memory repair request is outside the configured novel")
        with self.open_memory() as memory:
            return MemoryRepairOrchestrator(self.workspace, memory).execute(
                request, patch, approved=approved,
            )


@dataclass(frozen=True)
class ProductionMemoryEditProvider:
    """Supply a novel-bound world directory and recreate the child's ports."""

    workspace_root: str
    novel_id: str
    open_memory: GraphMemoryFactory

    def list_worlds(self) -> list[dict]:
        """Read the configured novel's world directory without opening a write transaction."""
        with self.open_memory() as memory, memory.session() as graph:
            return graph.reader.list_worlds(novel_id=self.novel_id)

    def __call__(self, request: MemoryEditRequest):
        """Reopen the same bound workspace and supply the child's Graph ports."""
        from workspace import WorkspaceManager

        if request.novel_id != self.novel_id:
            raise ValueError("memory edit request is outside the configured workspace")
        workspace = WorkspaceManager(self.workspace_root)
        return (
            MemoryEditReader(self.open_memory), workspace,
            MemoryEditRepairPort(self.open_memory, workspace, self.novel_id),
        )
