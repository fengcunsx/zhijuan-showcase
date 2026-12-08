"""Entry-point ownership of a reusable loopback embedding subprocess."""

from dataclasses import dataclass
import socket
import subprocess
import sys
from time import monotonic, sleep
from typing import Callable, Protocol

from graphMemory import config
from graphMemory.embedding.service_client import (
    EmbeddingIdentity, EmbeddingServiceError, EmbeddingServiceUnavailable,
    ServiceEmbedder, configured_identity, local_endpoint,
)


class ChildProcess(Protocol):
    """Minimal process lifetime capability owned by one entry point."""

    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int: ...


class ServiceLauncher(Protocol):
    """Launch only the configured local embedding service."""

    def __call__(self, url: str, idle_timeout: float, /) -> ChildProcess: ...


@dataclass
class EmbeddingServiceHandle:
    """Close only a child this caller started; reused processes have no owner here."""

    url: str
    child: ChildProcess | None = None

    def close(self) -> None:
        """Idempotently reap an owned child, escalating after a bounded grace period."""
        if self.child is None:
            return
        if self.child.poll() is None:
            self.child.terminate()
        try:
            self.child.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait(timeout=5.0)
        self.child = None

    def __enter__(self) -> "EmbeddingServiceHandle":
        """Return this ownership scope; embedding calls use the independent client."""
        return self

    def __exit__(self, *_exc) -> None:
        """Release owned server resources on success, error or interruption."""
        self.close()


def _launch(url: str, idle_timeout: float) -> ChildProcess:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.Popen([sys.executable, "-m", "graphMemory.embedding.service", "serve",
                             "--url", url, "--idle-timeout", str(idle_timeout)],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=flags)


def _occupied(address: tuple[str, int]) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1.0)
        return probe.connect_ex(address) == 0


def ensure_embedding_service(
    url: str | None = None, *, idle_timeout: float | None = None, startup_timeout: float = 90.0,
    identity: EmbeddingIdentity | None = None, launcher: ServiceLauncher = _launch,
    clock: Callable[[], float] = monotonic, wait: Callable[[float], None] = sleep,
    occupied: Callable[[tuple[str, int]], bool] = _occupied,
) -> EmbeddingServiceHandle:
    """Reuse a compatible server or start one, waiting for loaded-model health.

    Args:
        url: Dedicated loopback endpoint; absent means graphMemory configuration.
        idle_timeout: Child idle expiry in seconds; defaults to the configured 900.
        startup_timeout: Maximum readiness wait in seconds, plus one bounded probe.
        identity: Expected stored-vector contract; absent means graphMemory configuration.
        launcher: Child-process creation port; used only if the address is free.
        clock: Monotonic deadline source.
        wait: Poll backoff capability; never used after a compatible health result.
        occupied: TCP occupancy probe used after an unavailable health response.

    Returns:
        Handle owning only the newly spawned process, if any.

    Raises:
        EmbeddingServiceError: Occupied/incompatible endpoint; no child is started.
        EmbeddingServiceUnavailable: Startup fails or exceeds its bounded deadline.
            Any owned child is stopped before propagating the failure.
        ValueError: Invalid local URL or nonpositive timeout.
    """
    url = url or config.EMBEDDING_SERVICE_URL
    idle = config.EMBEDDING_SERVICE_IDLE_TIMEOUT if idle_timeout is None else idle_timeout
    address = local_endpoint(url)
    if startup_timeout <= 0 or idle <= 0:
        raise ValueError("embedding startup and idle timeouts must be positive")
    client = ServiceEmbedder(url, identity=identity or configured_identity())
    try:
        client.check_health()
        return EmbeddingServiceHandle(url)
    except EmbeddingServiceUnavailable:
        if occupied(address):
            raise EmbeddingServiceError("Embedding port is occupied by an unhealthy/incompatible process; stop it or change EMBEDDING_SERVICE_URL before startup.") from None
    except EmbeddingServiceError:
        raise EmbeddingServiceError("Embedding port serves an incompatible endpoint; stop that process or correct EMBEDDING_SERVICE_URL before startup.") from None
    handle = EmbeddingServiceHandle(url, launcher(url, idle))
    try:
        _wait_ready(client, handle.child, clock() + startup_timeout, clock, wait)
        return handle
    except BaseException:
        handle.close()
        raise


def _wait_ready(client: ServiceEmbedder, child: ChildProcess | None, deadline: float,
                clock: Callable[[], float], wait: Callable[[float], None]) -> None:
    while clock() < deadline:
        if child is not None and child.poll() is not None:
            raise EmbeddingServiceUnavailable("Embedding child exited before readiness; check the offline model cache with novelagi-embed serve, then retry startup.")
        try:
            client.check_health()
            return
        except EmbeddingServiceUnavailable:
            wait(0.1)
    raise EmbeddingServiceUnavailable("Embedding startup timed out; check the offline model cache using novelagi-embed serve, then retry startup.")
