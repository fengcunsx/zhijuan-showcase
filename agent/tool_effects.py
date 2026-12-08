"""Trusted tool-effect declarations and verification ports, without persistence."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping, Protocol, runtime_checkable


class ToolEffectKind(StrEnum):
    NONE = "none"
    QUERYABLE = "queryable"
    UNCONFIRMABLE = "unconfirmable"


class VerificationState(StrEnum):
    DONE = "done"
    NOT_DONE = "not_done"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class EffectVerification:
    """A three-way observation, optionally including a reconstructed result."""
    state: VerificationState
    result: Mapping[str, Any] | None = None


class ToolEffectVerifier(Protocol):
    """Prepare before/expected states, then query without performing the effect."""
    def prepare(self, arguments: Mapping[str, Any], context: Any) -> Mapping[str, Any]: ...
    def verify(self, snapshot: Mapping[str, Any]) -> EffectVerification: ...


class ToolEffectPort(Protocol):
    """Required effect marker boundary, injected for a durable invocation."""
    async def before(self, prepared: Any) -> Any: ...
    async def after(self, prepared: Any, result: Any) -> None: ...
    async def recover_call(self, runtime: Any, view: Any, name: str, arguments: Any, context: Any) -> Any: ...


@runtime_checkable
class JournalProgress(Protocol):
    """Read the accepted journal anchor and stop flag without owning its writer."""
    @property
    def seq(self) -> int: ...
    @property
    def failed(self) -> bool: ...


class ProcessHandleState(Protocol):
    """Serialize process identities, never process objects or OS handles."""
    def journal_handles(self) -> list[str]: ...
    def restore_handles(self, handles: list[str]) -> None: ...
