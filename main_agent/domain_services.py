"""Narrow adapters to existing canonical domain owners; no persistence lives here."""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from main_agent.acceptance import content_digest


CANONICAL_SERVICE_IDS = frozenset({
    "chapter.commit",
    "memory.edit.plan",
    "memory.repair",
})


@dataclass(frozen=True)
class ServiceCandidate:
    """Carry the canonical service identity and its structured result after the service adapter has executed its own commit flow.

    Attributes:
        service_id: Whitelisted canonical service identifier.
        request_digest: Digest of the exact structured request passed to the service.
        idempotency_key: Caller-supplied stable key used by the service's own journal.
        result: Copy of the service's returned mapping.

    Example:
        A committed chapter service result is carried as ``ServiceCandidate("chapter.commit", request_digest, "turn-ch12-commit", {"chapter_id": "ch.00012", "status": "committed"})``."""
    service_id: str
    request_digest: str
    idempotency_key: str
    result: Mapping[str, Any]


class CanonicalServiceRouter:
    """Dispatch only explicitly injected canonical services.

    Service implementations retain ownership of persistence and commit journals;
    the router does not provide a generic fallback executor.

    Example:
        A chapter-12 commit routed as ``"chapter.commit"`` is delegated to the injected handler; if it returns ``{"chapter_id": "ch.00012", "status": "committed"}``, that mapping appears unchanged in ``ServiceCandidate.result``. An unregistered ID is rejected rather than sent to a fallback handler."""

    def __init__(self, services: Mapping[str, Callable[..., Any]] | None = None):
        """Store only the supported canonical service handlers.

        Args:
            services: Optional mapping from canonical service ID to handler; defaults to an empty mapping. Supported IDs are ``chapter.commit``, ``memory.edit.plan``, and ``memory.repair``.

        Returns:
            ``None``; copies the mapping so later mutation of the caller's mapping does not alter router registration.

        Raises:
            ValueError: A supplied key is not one of the canonical service IDs.

        Example:
            Runtime composition constructs ``CanonicalServiceRouter({"chapter.commit": chapter_commit_service})`` to expose the canonical chapter commit adapter."""
        supplied = dict(services or {})
        unknown = set(supplied) - CANONICAL_SERVICE_IDS
        if unknown:
            raise ValueError(f"unknown canonical service IDs: {sorted(unknown)}")
        self.services = supplied

    async def execute(
        self,
        service_id: str,
        request: Mapping[str, Any],
        *,
        request_digest: str,
        idempotency_key: str,
    ) -> ServiceCandidate:
        """Validate the canonical service request identity, invoke its injected handler, and wrap the structured result.

        Args:
            service_id: Registered canonical service ID.
            request: Structured service payload; its canonical content digest must match ``request_digest``.
            request_digest: Digest binding the request to its expected content.
            idempotency_key: Non-empty stable key passed to the service's commit journal.

        Returns:
            ``ServiceCandidate`` carrying the service ID, request digest, idempotency key, and a shallow ``dict`` copy of the handler's mapping result.

        Raises:
            ValueError: Service is unsupported/unregistered, idempotency key is empty, or request digest does not match the payload.
            TypeError: Handler result is not a mapping.
            Exception: Handler failures propagate; async handlers are awaited.

        Example:
            Calling the registered ``chapter.commit`` handler with the exact digest for a chapter-12 commit request and key ``"turn-ch12-commit"`` awaits its commit result and returns it in ``ServiceCandidate.result`` without taking ownership of the service's journal."""
        if service_id not in CANONICAL_SERVICE_IDS or service_id not in self.services:
            raise ValueError("canonical service is unavailable")
        if not idempotency_key:
            raise ValueError("canonical service requires an idempotency key")
        if content_digest(request) != request_digest:
            raise ValueError("canonical service request digest mismatch")
        value = self.services[service_id](
            dict(request), idempotency_key=idempotency_key
        )
        if inspect.isawaitable(value):
            value = await value
        if not isinstance(value, Mapping):
            raise TypeError("canonical service result must be structured")
        return ServiceCandidate(
            service_id=service_id,
            request_digest=request_digest,
            idempotency_key=idempotency_key,
            result=dict(value),
        )


__all__ = ["CANONICAL_SERVICE_IDS", "CanonicalServiceRouter", "ServiceCandidate"]
