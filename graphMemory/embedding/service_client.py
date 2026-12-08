"""Loopback embedding transport; importing this module never loads native ML code."""

from dataclasses import dataclass
import json
from http.client import HTTPException
import math
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler

from graphMemory import config
from graphMemory.embedding.embedder import Embedder

#: Protocol limit on strings per /v1/embeddings request; the server enforces it
#: and ``ServiceEmbedder.embed_batch`` splits larger inputs to stay within it.
MAX_BATCH = 64


class EmbeddingServiceError(RuntimeError):
    """Non-retryable protocol/configuration failure with safe repair guidance."""

    code = "embedding_service_incompatible"
    retryable = False
    kind = "change_strategy"


class EmbeddingServiceUnavailable(EmbeddingServiceError):
    """Transient transport failure; restore the local service before retrying."""

    code = "embedding_service_unavailable"
    retryable = True
    kind = "retry_later"


@dataclass(frozen=True)
class EmbeddingIdentity:
    """Compatibility contract for stored graph vectors, independent of transport."""

    model: str
    dimensions: int
    normalized: bool = True

    def payload(self) -> dict[str, Any]:
        """Return the exact health contract served only after model loading."""
        return {"model": self.model, "dimensions": self.dimensions, "normalized": self.normalized}

    def check(self, health: dict[str, Any]) -> None:
        """Refuse incompatible health data without echoing untrusted response text.

        Raises:
            EmbeddingServiceError: Model, dimension or normalization differs.
        """
        if any(type(health.get(k)) is not type(v) or health.get(k) != v
               for k, v in self.payload().items()):
            raise EmbeddingServiceError(
                "Embedding service model/dimensions/normalization mismatch; stop the service "
                "and restart novelagi-embed serve with matching graphMemory settings. Do not retry unchanged.")


def configured_identity() -> EmbeddingIdentity:
    """Snapshot the existing local embedding contract without loading the model."""
    return EmbeddingIdentity(config.EMBEDDING_MODEL, config.EMBEDDING_DIMENSIONS)


def local_endpoint(url: str) -> tuple[str, int]:
    """Validate the loopback-only endpoint before any network/process side effect.

    Raises:
        ValueError: URL contains credentials, path, query, or a non-loopback host.
    """
    try:
        parsed = urlsplit(url)
        if (parsed.scheme == "http" and parsed.hostname == "127.0.0.1" and parsed.port
                and not parsed.username and not parsed.password and parsed.path in {"", "/"}
                and not parsed.query and not parsed.fragment):
            return "127.0.0.1", parsed.port
    except ValueError:
        pass
    raise ValueError("EMBEDDING_SERVICE_URL must be http://127.0.0.1:<port> without credentials or path")


class JsonTransport(Protocol):
    """Bounded JSON request capability; adapters must not expose response secrets."""

    def request(self, url: str, body: dict | None, timeout: float) -> dict: ...


class HttpJsonTransport:
    """Standard-library loopback HTTP adapter; proxy environment is ignored."""

    def request(self, url: str, body: dict | None, timeout: float) -> dict:
        """Exchange bounded JSON and classify transport versus protocol failures.

        Raises:
            EmbeddingServiceUnavailable: Refused connection, timeout or server 5xx.
            EmbeddingServiceError: Invalid JSON, excessive response or HTTP 4xx.
        """
        request = Request(url, data=json.dumps(body).encode("utf-8") if body is not None else None,
                          headers={"Content-Type": "application/json"})
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
                data = response.read(16 * 1024 * 1024 + 1)
            if len(data) > 16 * 1024 * 1024:
                raise ValueError("oversize response")
            result = json.loads(data)
            if not isinstance(result, dict):
                raise ValueError("expected object")
            return result
        except HTTPError as error:
            if error.code >= 500:
                raise EmbeddingServiceUnavailable(_UNAVAILABLE) from None
            raise EmbeddingServiceError("Embedding service rejected the request; check model, input and batch limits.") from None
        except (URLError, TimeoutError, OSError, HTTPException):
            raise EmbeddingServiceUnavailable(_UNAVAILABLE) from None
        except (ValueError, UnicodeError):
            raise EmbeddingServiceError("Embedding service returned invalid JSON; check the configured local service.") from None


_UNAVAILABLE = ("Local embedding service is unavailable or timed out. Start/restart novelagi-embed serve "
                "using the configured EMBEDDING_SERVICE_URL, then retry this graph read; "
                "do not invent graph facts while it is unavailable.")


class ServiceEmbedder(Embedder):
    """Embed through a compatible resident service, with no in-process fallback."""

    def __init__(self, url: str, *, identity: EmbeddingIdentity | None = None,
                 transport: JsonTransport | None = None, timeout: float = 60.0) -> None:
        """Bind dependencies without making requests; check health on first use.

        Args:
            url: Dedicated http://127.0.0.1:<port> embedding endpoint.
            identity: Expected stored-vector contract; defaults to graphMemory config.
            transport: JSON request port; defaults to proxy-free standard-library HTTP.
            timeout: Positive per-request socket timeout in seconds (default 60).
                Health probes use at most two seconds.

        Raises:
            ValueError: Endpoint is not credential-free loopback, or timeout is nonpositive.
        """
        local_endpoint(url)
        if timeout <= 0:
            raise ValueError("embedding request timeout must be positive")
        self.url = url.rstrip("/")
        self.identity = identity or configured_identity()
        self.transport = transport or HttpJsonTransport()
        self.timeout = timeout
        self._checked = False

    def check_health(self) -> None:
        """Check all compatibility fields; failures never enable native fallback."""
        health = self.transport.request(self.url + "/health", None, min(self.timeout, 2.0))
        self.identity.check(health)
        self._checked = True

    def embed(self, text: str) -> list[float]:
        """Return one vector using the server's scalar LocalEmbedder path."""
        return self._embed(text, 1)[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return vectors in input order, one request per ``MAX_BATCH`` strings.

        Args:
            texts: Strings to embed; any length, including more than ``MAX_BATCH``.

        Returns:
            One vector per input in the same order. Inputs larger than the protocol
            limit are sent as consecutive chunks through the unchanged batch path.

        Raises:
            EmbeddingServiceUnavailable: A chunk request is unreachable or times out.
            EmbeddingServiceError: A chunk response violates the service contract.
        """
        vectors: list[list[float]] = []
        for start in range(0, len(texts), MAX_BATCH):
            chunk = texts[start:start + MAX_BATCH]
            vectors.extend(self._embed(chunk, len(chunk)))
        return vectors

    def _embed(self, inputs: str | list[str], count: int) -> list[list[float]]:
        if not self._checked:
            self.check_health()
        result = self.transport.request(self.url + "/v1/embeddings",
            {"model": self.identity.model, "input": inputs, "encoding_format": "float"}, self.timeout)
        try:
            if result["model"] != self.identity.model:
                raise ValueError("model mismatch")
            rows = result["data"]
            if len(rows) != count or [r["index"] for r in rows] != list(range(count)):
                raise ValueError("order/count mismatch")
            vectors = [row["embedding"] for row in rows]
            if any(len(v) != self.identity.dimensions or
                   any(type(x) not in (int, float) or not math.isfinite(x) for x in v) for v in vectors):
                raise ValueError("invalid vector")
            return vectors
        except (KeyError, TypeError, ValueError):
            raise EmbeddingServiceError("Embedding service returned an invalid vector contract; restart a compatible service.") from None
