"""Shared evidence boundary for production graph and project-memory reads."""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Callable, Protocol

from main_agent.chat_security import SecretRedactor


@dataclass(frozen=True)
class ReadEvidence:
    """Bounded sanitized result of an actual read; never an authorization record."""

    capability_id: str
    novel_id: str
    arguments_digest: str
    elapsed_seconds: float
    result_json: str
    result_truncated: bool
    error: str | None


class ReadAudit(Protocol):
    def __call__(self, evidence: ReadEvidence, /) -> None: ...


class SanitizedReadError(RuntimeError):
    """Preserve host error disposition while exposing only redacted diagnostics."""

    def __init__(self, message: str, cause: Exception) -> None:
        """Copy disposition metadata without copying the raw diagnostic text.

        Args:
            message: Already-redacted error type and repair guidance.
            cause: Host exception providing optional code, kind and retryable fields.
                Its raw message is never copied or persisted here.
        """
        self.code = getattr(cause, "code", None)
        self.kind = getattr(cause, "kind", None)
        self.retryable = bool(getattr(cause, "retryable", False))
        super().__init__(message)


@dataclass(frozen=True)
class AuditedRead:
    """Preserve an injected read's result and append redacted evidence in one place."""

    read: Callable[..., Any]
    novel_id: str
    capability_id: str
    redactor: SecretRedactor
    audit: ReadAudit
    clock: Callable[[], float]

    def __call__(self, **arguments):
        """Execute the read before recording its bounded result or sanitized failure.

        Returns:
            Original result; display/audit truncation never changes Tool data.

        Raises:
            RuntimeError: Read fails, with credentials removed before Tool persistence.
            OSError: Injected audit sink cannot store evidence.
        """
        started = self.clock()
        try:
            result = self.read(**arguments)
        except Exception as error:
            safe = self.redactor.redact(f"{type(error).__name__}: {error}")
            self._record(arguments, started, None, safe)
            raise SanitizedReadError(safe, error) from None
        self._record(arguments, started, result, None)
        return result

    def _record(self, arguments, started, result, error):
        text = self.redactor.redact(json.dumps(result, ensure_ascii=False, default=str))
        digest = sha256(json.dumps(arguments, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        self.audit(ReadEvidence(self.capability_id, self.redactor.redact(self.novel_id), digest,
                   round(self.clock() - started, 6), text[:12_000], len(text) > 12_000, error))
