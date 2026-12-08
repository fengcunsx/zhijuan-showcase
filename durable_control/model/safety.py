"""The trusted safety contract of an Adapter version, and the binding a Run fixes.

Core model section 17.3 names five capabilities that bound what recovery may do
with a Run. Section 17.2 makes the trusted registry their only authority and
requires the Run to keep an immutable snapshot of them, so that a restart judges
the task by the contract it was created under rather than by whatever code the
host happens to have installed now.

These are values, not behaviour. The registry that produces them lives in
``durable_control.adapters``; the Run row stores them as five closed columns; the
one function that reads them to decide recovery lives in
``durable_control.model.recovery``.
"""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    CancellationCapability,
    CheckpointCapability,
    EffectKind,
    ReconciliationCapability,
    RetrySafety,
    RunKind,
)
from durable_control.model.evidence import canonical_json, digest_of


@dataclass(frozen=True, slots=True)
class SafetyContract:
    """The five trusted capabilities of one registered Adapter version.

        Invariant: An Adapter with no outside effect must allow safe replay; forbidding retries for pure computation would make recovery fail without protecting an external resource.

        Attributes:
            retry_safety: Whether a possibly executed Attempt may be retried safely.
            effect_kind: Class of outside effect the Adapter can perform.
            cancellation: Strength of cancellation confirmation supported by the Adapter.
            reconciliation: Whether affected targets can be queried by stable identity.
            checkpoint: Whether the Adapter can resume exactly from an accepted checkpoint.

        Example:
            A chapter extractor that writes Graph state declares its actual effect and replay safety; the registry binds that contract to version 2.
    """

    retry_safety: RetrySafety
    effect_kind: EffectKind
    cancellation: CancellationCapability
    reconciliation: ReconciliationCapability
    checkpoint: CheckpointCapability

    def __post_init__(self) -> None:
        """Reject a pure-computation contract that forbids replay.

            Raises:
                InvariantViolation: If ``effect_kind`` is NONE and ``retry_safety`` is not SAFE_REPLAY.

            Returns:
                ``None``.
            Example:
                A pure chapter formatter with SAFE_REPLAY is valid; declaring it non-replayable is refused.
        """
        if self.effect_kind is EffectKind.NONE and self.retry_safety is not RetrySafety.SAFE_REPLAY:
            raise InvariantViolation(
                "an adapter without outside effects must allow safe replay"
            )

    def payload(self) -> dict[str, str]:
        """Return the canonical fields of this safety contract.

            Returns:
                Mapping of the five capability names to their string enum values; this is the input to the capability digest.

            Example:
                A chapter-extractor@2 binding hashes retry safety, effect kind, cancellation, reconciliation and checkpoint behavior together.
        """
        return {
            "retry_safety": str(self.retry_safety),
            "effect_kind": str(self.effect_kind),
            "cancellation": str(self.cancellation),
            "reconciliation": str(self.reconciliation),
            "checkpoint": str(self.checkpoint),
        }


def capability_digest(
    kind: RunKind, adapter_id: str, adapter_version: str, contract: SafetyContract
) -> str:
    """Digest the exact Adapter identity and its safety contract.

        Args:
            kind: RunKind executed by this Adapter.
            adapter_id: Registered Adapter identity.
            adapter_version: Exact registered version.
            contract: Trusted safety contract for that version.

        Returns:
            SHA-256 digest of the canonical identity-plus-contract body.

        Example:
            The registry computes a digest for MEMORY_EXTRACT / chapter-extractor / 2; changing the version or any capability changes the digest checked by Workers.
    """
    return digest_of(
        canonical_json(
            {
                "kind": str(kind),
                "adapter_id": adapter_id,
                "adapter_version": adapter_version,
                "contract": contract.payload(),
            }
        )
    )


@dataclass(frozen=True, slots=True)
class AdapterBinding:
    """The exact Adapter a Run is fixed to, together with its creation-time contract.

        Only the trusted registry constructs production bindings. ``create_run`` recomputes the digest inside its transaction, so editing the contract without its digest is refused.

        Attributes:
            kind: RunKind executed by the Adapter.
            adapter_id: Registered Adapter identity.
            adapter_version: Exact registered version.
            contract: Safety contract frozen on this Run.
            digest: Capability digest over the preceding four fields.

        Example:
            A chapter-12 Run persists the binding for chapter-extractor@2 so a restarted Worker can reject a changed contract.
    """

    kind: RunKind
    adapter_id: str
    adapter_version: str
    contract: SafetyContract
    digest: str

    def __post_init__(self) -> None:
        """Reject a binding with an empty Adapter identity, version or digest.

            Raises:
                InvariantViolation: If any of those required identity fields is empty.

            Returns:
                ``None``.
            Example:
                A chapter-extractor@2 binding with its computed digest is valid; an empty digest is rejected.
        """
        if not self.adapter_id or not self.adapter_version or not self.digest:
            raise InvariantViolation("an adapter binding needs an id, a version and a digest")

    def is_consistent(self) -> bool:
        """Report whether the stored digest describes this exact binding.

            Returns:
                True when recalculating the digest from kind, Adapter id, version and contract matches ``digest``.

            Example:
                The Worker accepts chapter-extractor@2 only when the launch binding's digest matches the contract in its own registry.
        """
        return self.digest == capability_digest(
            self.kind, self.adapter_id, self.adapter_version, self.contract
        )


@dataclass(frozen=True, slots=True)
class BindingRef:
    """Exact Adapter identity and capability digest carried across the process boundary.

        A Worker resolves this reference against its own trusted registry; the launch does not transfer a trusted contract object.

        Attributes:
            kind: RunKind executed by the Adapter.
            adapter_id: Registered Adapter identity.
            adapter_version: Exact registered version.
            capability_digest: Digest fixed on the Run at creation.

        Example:
            The supervisor launches run-chapter-12 with chapter-extractor@2 and its digest; the Worker must independently reproduce that exact binding.
    """

    kind: RunKind
    adapter_id: str
    adapter_version: str
    capability_digest: str

    def payload(self) -> dict[str, str]:
        """Return the canonical identity fields used for Worker-side binding verification.

            Returns:
                Mapping of kind, Adapter id, version and capability digest as strings.

            Example:
                A Worker compares the payload for chapter-extractor@2 with its locally rebuilt registry entry before READY.
        """
        return {
            "kind": str(self.kind),
            "adapter_id": self.adapter_id,
            "adapter_version": self.adapter_version,
            "capability_digest": self.capability_digest,
        }
