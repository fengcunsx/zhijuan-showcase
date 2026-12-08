"""Production composition of chapter commits; external clients open only on effect."""
from time import perf_counter

from main_agent.builtin_tools import ArtifactBackend, ControlContext
from main_agent.chapter_commit import HOST
from main_agent.chapter_commit_effect import ChapterCommitHandler


def chapter_dependency_probe(connection):
    """Bind bounded read-only probes without opening any external resource.

    Args:
        connection: GraphConnection with the shared local graph/embedding settings.

    Returns:
        CommitDependencyProbe checking graph connectivity and embedding health.

    Raises:
        ValueError: Embedding endpoint configuration is invalid.

    Transactions:
        Construction performs no I/O. Each later check owns only bounded external
        reads; the foreground coordinator owns subsequent admission writes.
    """
    from graphMemory import config
    from graphMemory.embedding.service_client import ServiceEmbedder
    from main_agent.commit_dependencies import ReadOnlyCommitProbe
    embedder = ServiceEmbedder(connection.embedding_url or config.EMBEDDING_SERVICE_URL, timeout=1.0)
    return ReadOnlyCommitProbe(connection.check_readonly, embedder.check_health)


def chapter_commit_factory(settings, connection, gateway_factory, redactor):
    """Return a lazy canonical handler factory over production adapters.

    Assembly opens neither graph connections nor workspace checkpoints. The
    returned effect owns its graph-client context; ChapterOrchestrator alone
    owns the chapter/graph transaction and recovery journal. The caller supplies
    the classified event store and configured per-attempt timeout.
    """
    def factory(store, timeout):
        """Bind classified host storage after startup's workspace database gate."""
        execute = chapter_execution(settings, connection, gateway_factory)

        def reports(session, task):
            state = store.load_state(session)
            turn = state.session.active_turn_id or state.tasks[task].last_touched_turn_id
            return ArtifactBackend(settings["workspace"], store=store, context=ControlContext(session, turn, actor=HOST))

        from pathlib import Path
        from main_agent.chapter_sequence_composition import chapter_sequence
        sequence = chapter_sequence(Path(settings['workspace']), settings['novel'])
        return ChapterCommitHandler(store, execute, reports, redactor.redact, perf_counter, timeout, sequence.require_commit)
    return factory

def chapter_execution(settings, connection, gateway_factory):
    """Build the pure canonical effect; it publishes no conversation events."""
    async def execute(data, progress):
        """Map the already-validated envelope to the canonical chapter request."""
        from agent.memory_agent import MemoryAgent
        from orchestration import ChapterOrchestrator, ChapterRequest, ChapterDerivation
        from workspace import WorkspaceManager

        def memory_agent(reader, writer, **kwargs):
            return MemoryAgent(reader, writer, **kwargs, model="deepseek-flash", cure=False,
                               model_gateway=gateway_factory(progress))

        # Preserve every host-approved derivation field.  Older callers may only
        # provide summary/next_plan; dataclass defaults keep those requests
        # replayable while production now carries the full Wiki projection.
        derivation = ChapterDerivation(**dict(data.get("derivation") or {}))
        request = ChapterRequest(**{key: value for key, value in data.items() if key != "derivation"}, derivation=derivation)
        with connection.memory() as memory:
            _require_registered_worlds(memory, request)
            orchestrator = ChapterOrchestrator(WorkspaceManager(settings["workspace"]), memory,
                memory_agent_factory=memory_agent, progress=progress)
            return await orchestrator.execute(request)

    return execute


def _require_registered_worlds(memory, request) -> None:
    """Keep model-supplied IDs from creating worlds during chapter execution.

    An empty main line can bootstrap W0. Non-default worlds must already
    belong to the approved request's novel.
    """
    from main_agent.chapter_draft import require_registered_worlds

    if set(request.active_world_ids) <= {"W0"}:
        return
    with memory.session() as graph:
        require_registered_worlds(request.active_world_ids, graph.reader.list_worlds(novel_id=request.novel_id))
