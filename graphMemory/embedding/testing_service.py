"""Network-only embedding subprocess double; never imported by production."""
import sys
from graphMemory.embedding.embedder import Embedder
from graphMemory.embedding.service import EmbeddingServer
from graphMemory.embedding.service_client import EmbeddingIdentity, local_endpoint

class FixtureEmbedder(Embedder):
    def embed(self, text):
        return [float(len(text)), 0.25, -0.5]
    def embed_batch(self, texts):
        return [self.embed(text) for text in texts]

if __name__ == "__main__":
    with EmbeddingServer(local_endpoint(sys.argv[1]), FixtureEmbedder(),
                         EmbeddingIdentity("fixture", 3), idle_timeout=float(sys.argv[2])) as server:
        server.serve_forever(poll_interval=0.05)
