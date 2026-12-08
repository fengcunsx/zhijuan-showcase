"""Serialized LocalEmbedder HTTP service, bound only to trusted local loopback."""

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from time import monotonic
from typing import Callable

from graphMemory import config
from graphMemory.embedding.embedder import Embedder, LocalEmbedder
from graphMemory.embedding.service_client import MAX_BATCH, EmbeddingIdentity, configured_identity, local_endpoint

MAX_BODY = 1024 * 1024


@dataclass(frozen=True)
class RequestFailure(Exception):
    """Safe client repair guidance; raw input never appears in the HTTP error."""

    status: int
    message: str


class EmbeddingServer(ThreadingHTTPServer):
    """Own an injected embedder and serialize encoding without changing its inputs."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], embedder: Embedder, identity: EmbeddingIdentity,
                 *, idle_timeout: float, clock: Callable[[], float] = monotonic) -> None:
        """Bind loopback after weights are loaded; inject a clock for idle checks.

        Raises:
            ValueError: Address or idle timeout violates the local service contract.
            OSError: The selected local port is already occupied.
        """
        if address[0] != "127.0.0.1" or idle_timeout <= 0:
            raise ValueError("embedding server requires 127.0.0.1 and positive idle timeout")
        self.embedder, self.identity = embedder, identity
        self.idle_timeout, self.clock = idle_timeout, clock
        self._state_lock, self._encode_lock = threading.Lock(), threading.Lock()
        self._last_activity, self._active = clock(), 0
        super().__init__(address, EmbeddingHandler)

    def activity(self, delta: int) -> None:
        """Count in-flight requests so long encodes cannot trigger idle shutdown."""
        with self._state_lock:
            self._active += delta
            self._last_activity = self.clock()

    def service_actions(self) -> None:
        """Stop accepting requests once the service has been idle for the limit."""
        with self._state_lock:
            expired = self._active == 0 and self.clock() - self._last_activity >= self.idle_timeout
        if expired:
            threading.Thread(target=self.shutdown, daemon=True).start()

    def encode(self, body: dict) -> dict:
        """Validate then serialize the original scalar or batch embedding call.

        Raises:
            RequestFailure: Invalid shape/model/encoding or batch limit exceeded.
        """
        inputs = _validate_input(body, self.identity)
        with self._encode_lock:
            vectors = ([self.embedder.embed(inputs)] if isinstance(inputs, str)
                       else self.embedder.embed_batch(inputs))
        return {"object": "list", "model": self.identity.model,
                "data": [{"object": "embedding", "index": i, "embedding": vector}
                         for i, vector in enumerate(vectors)],
                "usage": {"prompt_tokens": 0, "total_tokens": 0}}


def _validate_input(body: dict, identity: EmbeddingIdentity) -> str | list[str]:
    if body.get("model") != identity.model:
        raise RequestFailure(400, "Use the model reported by GET /health.")
    if body.get("encoding_format", "float") != "float" or body.get("dimensions", identity.dimensions) != identity.dimensions:
        raise RequestFailure(400, "Only float encoding and the health-reported dimension are supported.")
    inputs = body.get("input")
    if isinstance(inputs, str):
        return inputs
    if not isinstance(inputs, list) or not inputs or any(not isinstance(t, str) for t in inputs):
        raise RequestFailure(400, "input must be a string or a nonempty array of strings.")
    if len(inputs) > MAX_BATCH:
        raise RequestFailure(413, f"Split input into batches of at most {MAX_BATCH} strings.")
    return inputs


class EmbeddingHandler(BaseHTTPRequestHandler):
    """Bounded JSON endpoints with no request-content logging."""

    server: EmbeddingServer

    def setup(self) -> None:
        """Bound socket reads so incomplete bodies cannot pin a request forever."""
        super().setup()
        self.connection.settimeout(10.0)

    def log_message(self, format: str, *args) -> None:
        """Suppress default URL/body-adjacent access logging on the local service."""

    def do_GET(self) -> None:
        """Return compatibility only for a loaded model; count health as activity."""
        self._dispatch(False)

    def do_POST(self) -> None:
        """Serve one bounded embedding request; failures use OpenAI error shape."""
        self._dispatch(True)

    def _dispatch(self, post: bool) -> None:
        self.server.activity(1)
        try:
            if not post and self.path == "/health":
                self._reply(200, self.server.identity.payload())
            elif post and self.path == "/v1/embeddings":
                self._reply(200, self.server.encode(self._body()))
            else:
                raise RequestFailure(404, "Use GET /health or POST /v1/embeddings.")
        except RequestFailure as error:
            self._reply(error.status, {"error": {"message": error.message, "type": "invalid_request_error"}})
        except (TimeoutError, ConnectionError):
            pass
        except Exception:
            self._reply(500, {"error": {"message": "Local embedding failed; check model cache and restart the service.",
                                       "type": "server_error"}})
        finally:
            self.close_connection = True
            self.server.activity(-1)

    def _body(self) -> dict:
        if self.headers.get("Transfer-Encoding"):
            raise RequestFailure(400, "Send JSON with Content-Length; chunked requests are unsupported.")
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            raise RequestFailure(413, f"Send a JSON body no larger than {MAX_BODY} bytes with Content-Length.")
        try:
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("object required")
            return body
        except (ValueError, UnicodeError):
            raise RequestFailure(400, "Send a valid JSON object containing model and input.") from None

    def _reply(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main(argv: list[str] | None = None) -> int:
    """Run the foreground local service until interruption or idle expiry.

    Returns:
        Zero after shutdown. Invalid endpoints/cache failures raise before health.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("--url", default=config.EMBEDDING_SERVICE_URL)
    parser.add_argument("--idle-timeout", type=float, default=config.EMBEDDING_SERVICE_IDLE_TIMEOUT)
    args = parser.parse_args(argv)
    address = local_endpoint(args.url)
    with EmbeddingServer(address, LocalEmbedder(), configured_identity(), idle_timeout=args.idle_timeout) as server:
        try:
            server.serve_forever(poll_interval=0.1)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
