"""Test-only real Worker probe over production provider/graph client assembly."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from main_agent.production_providers import build as production_build
from main_agent.durable_v2.testing_providers import StatelessScriptGateway
from main_agent.runtime_config import ProviderManifest

class ProbeGateway(StatelessScriptGateway):
    def __init__(self, path):
        super().__init__([{"reply": "embedding-worker-probed"}])
        self.path = path
    async def complete(self, request):
        # Exercise the real lazy MemorySystem imports as well as Worker bootstrap.
        # Only the driver is a double: no real graph data or model calls occur.
        from graphMemory.memory_system import MemorySystem
        from graphMemory.embedding.service_client import ServiceEmbedder
        from graphMemory.tests.test_inspection import FakeDriver, FakeSession
        with_memory = MemorySystem(embedder=ServiceEmbedder("http://127.0.0.1:8766"),
                                   driver=FakeDriver(FakeSession()))
        with with_memory.session():
            pass
        with_memory.close()
        self.path.write_text(json.dumps({"pid": os.getpid(),
            "torch": "torch" in sys.modules, "sentence_transformers": "sentence_transformers" in sys.modules}),
            encoding="utf-8")
        return await super().complete(request)

def build(config):
    providers = production_build({k:v for k,v in config.items() if k != "probe_path"})
    gateway = ProbeGateway(Path(config["probe_path"]))
    return replace(providers, main_gateway=lambda *_: gateway,
                   manifest=ProviderManifest("main_agent.testing_embedding_providers:build", dict(config)))
