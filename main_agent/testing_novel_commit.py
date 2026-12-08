"""Offline process fixture: real orchestrator/Workers with a persistent fake graph."""
import asyncio
import json
from pathlib import Path
import sys
import time

from main_agent.composition import create_main_agent_runtime
from main_agent.runtime_config import MainAgentRuntimeConfig, RuntimeProviders, ProviderManifest
from orchestration import ChapterOrchestrator, ChapterRequest, ChapterDerivation
from orchestration.test_orchestrator import FakeMemorySystem, FakeGraphUnit, FakeMemoryAgent
from workspace import WorkspaceManager


class PersistentGraph(FakeMemorySystem):
    """Persist fake commit markers so process replacement exercises canonical replay."""
    def __init__(self, root):
        super().__init__()
        self.path = Path(root) / '.novelagi' / 'offline-markers.json'
        if self.path.exists():
            self.markers = json.loads(self.path.read_text(encoding='utf-8'))

    def chapter_unit_of_work(self):
        memory = self
        class Unit(FakeGraphUnit):
            def commit(self):
                result = super().commit()
                temporary = memory.path.with_suffix('.tmp')
                temporary.write_text(json.dumps(memory.markers) + '\n', encoding='utf-8', newline='\n')
                temporary.replace(memory.path)
                return result
        return Unit(self)


def build(config):
    """Reconstruct the offline effect in actual production Worker processes."""
    root = Path(config['target'])
    async def execute(data, progress):
        def inject(phase):
            if phase == 'GRAPH_PROJECTED':
                (root / '.novelagi' / 'offline-entered').write_text('entered\n', encoding='utf-8', newline='\n')
                while not (root / '.novelagi' / 'offline-release').exists():
                    time.sleep(0.05)
        request = ChapterRequest(**{k: v for k, v in data.items() if k != 'derivation'},
            derivation=ChapterDerivation(summary=data['derivation']['summary'], next_plan=data['derivation']['next_plan']))
        return await ChapterOrchestrator(WorkspaceManager(root), PersistentGraph(root),
            memory_agent_factory=FakeMemoryAgent, progress=progress, failure_injector=inject).execute(request)
    def no_model(*_):
        raise AssertionError('offline commit must not call a model')
    return RuntimeProviders(turn_id=lambda: None, main_gateway=no_model, subagent_gateway=no_model,
        chapter_execution=execute, manifest=ProviderManifest('main_agent.testing_novel_commit:build', dict(config)))


async def serve(root):
    """Hold the process host; a test may kill it during canonical projection."""
    runtime = create_main_agent_runtime(MainAgentRuntimeConfig(root, 's', worker_bootstrap_timeout_seconds=60),
        build({'target': str(root), 'novel': 'n'}))
    assert runtime.novel_commits is not None
    try:
        await runtime.novel_commits.recover()
        deadline = asyncio.get_running_loop().time() + 100
        while asyncio.get_running_loop().time() < deadline:
            states = runtime.novel_commits.snapshot()
            if states and states[-1]['status'] == 'completed':
                print(json.dumps(states), flush=True)
                return
            if states and states[-1]['status'] == 'failed':
                raise AssertionError(states[-1]['message'])
            await asyncio.sleep(0.1)
        raise TimeoutError('offline novel commit did not finish')
    finally:
        await runtime.aclose()


if __name__ == '__main__':
    asyncio.run(serve(Path(sys.argv[1])))
