"""The immutable stored result body, inline or by stable external reference."""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import ResultKind, StorageKind


@dataclass(frozen=True, slots=True)
class StoredResult:
    """Immutable typed body referenced from Run, Attempt, Wait or Notification rows.

        The storage one-of is strict: INLINE carries canonical JSON and no external reference;
        EXTERNAL carries a stable external reference and no payload. Digest and byte count permit
        verification after restart, and uniqueness prevents the same kind/digest from naming
        conflicting content.

        Args:
            result_ref: Stable id written into lifecycle rows.
            result_kind: Semantic role such as RUN_OUTPUT, CHECKPOINT or WAIT_ROUND.
            storage_kind: INLINE or EXTERNAL representation.
            result_digest: Digest of the canonical inline body or externally stored bytes.
            byte_count: Size of the represented body in bytes.
            payload_json: Canonical inline JSON, or None for external storage.
            external_ref: Stable external object location, or None for inline storage.
            created_at_us: Creation time in the injected clock domain.

        Example:
            A small extraction report for ``run-novel7-ch12`` uses result ref
            ``result-run-novel7-ch12``, RUN_OUTPUT and INLINE storage with canonical JSON plus
            its digest and encoded byte count; a large report keeps only an external object ref.
    """

    result_ref: str
    result_kind: ResultKind
    storage_kind: StorageKind
    result_digest: str
    byte_count: int
    payload_json: str | None
    external_ref: str | None
    created_at_us: int

    def __post_init__(self) -> None:
        """Enforce non-empty identity/digest, non-negative size and one-of storage fields.

            Raises:
                InvariantViolation: The result lacks its id/digest, has negative byte count, or has
                    both/neither body representations for the selected StorageKind.

            Returns:
                None when the immutable result can be verified using its selected storage form.

            Example:
                An INLINE chapter report with JSON payload and no external ref passes; supplying both
                payload JSON and an external ref is rejected before persistence.
        """
        if not self.result_ref or not self.result_digest:
            raise InvariantViolation("a stored result needs its reference and digest")
        if self.byte_count < 0:
            raise InvariantViolation("byte_count must not be negative")
        if self.storage_kind is StorageKind.INLINE:
            if self.payload_json is None or self.external_ref is not None:
                raise InvariantViolation("an INLINE result holds only a canonical payload")
            return
        if self.external_ref is None or self.payload_json is not None:
            raise InvariantViolation("an EXTERNAL result holds only a stable reference")
