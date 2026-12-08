"""Typed evidence unions and the canonical JSON / digest rules they share.

Every place the design says "typed evidence, not free text" is one of the four
frozen dataclasses below. Each renders to canonical JSON and a digest so that a
replay with identical content is recognisable and a replay with different content
conflicts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    EMPTY_PROVING_EVIDENCE,
    ObservationEvidenceKind,
    ReconciliationResolutionKind,
    Verdict,
)


def canonical_json(payload: Mapping[str, Any]) -> str:
    """Render a mapping to the canonical JSON representation stored and hashed by this package.

        Args:
            payload: JSON-serializable evidence fields, such as a typed kind and target id.

        Returns:
            Compact JSON text with sorted keys and Unicode preserved; equivalent mappings produce identical text.

        Raises:
            TypeError: If a value cannot be serialized as JSON.

        Example:
            Encoding a resolution finding with kind RESOLVED and target job-ch12 produces stable compact JSON used by its receipt digest.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sequence(values: Sequence[Any]) -> str:
    """Render ordered components as a JSON array with type and boundary information preserved.

        Args:
            values: Ordered identity components; for example, a scope string and an integer generation.

        Returns:
            Compact JSON array text; components containing separators remain unambiguous.

        Raises:
            TypeError: If a component is not JSON-serializable.

        Example:
            The tuples ("chapter", 12) and ("chapter12",) render differently, so concatenated identity parts cannot collide.
    """
    return json.dumps(list(values), separators=(",", ":"), ensure_ascii=False)


def digest_of(canonical: str) -> str:
    """Return the SHA-256 lowercase hexadecimal digest of canonical text.

        Args:
            canonical: Canonical JSON string produced by this module.

        Returns:
            Exactly 64 lowercase hexadecimal characters.

        Example:
            A receipt replay hashes the same canonical evidence string and compares its digest to the originally accepted submission.
    """
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Evidence:
    """Common rendering contract for typed durable evidence values.

        Subclasses provide a JSON-serializable payload; the base class canonicalizes and hashes that payload for persistence and replay checks.

        Example:
            A ReleaseEvidence value renders its child id, terminal version and verdict before the shared digest method hashes it.
    """

    def payload(self) -> Mapping[str, Any]:
        """Return the JSON-serializable body of this evidence value.

            Returns:
                Mapping whose fields fully determine the typed evidence.

            Example:
                ObservationEvidence for an EMPTY containment includes its kind, containment reference, proving scope and detail.
        """
        raise NotImplementedError

    def canonical(self) -> str:
        """Return the canonical JSON stored for this evidence.

            Returns:
                Compact JSON with sorted keys and Unicode preserved.

            Example:
                A chapter Worker's proving observation has stable canonical text regardless of mapping insertion order.
        """
        return canonical_json(self.payload())

    def digest(self) -> str:
        """Return the SHA-256 digest persisted alongside this evidence.

            Returns:
                Lowercase 64-character digest of the canonical evidence text.

            Example:
                Replaying an identical containment observation reproduces its digest; changing the observation kind changes it.
        """
        return digest_of(self.canonical())


@dataclass(frozen=True, slots=True)
class ObservationEvidence(Evidence):
    """Typed basis for an UNKNOWN, LIVE or EMPTY containment observation.

        Invariant: ``proves_empty`` is true only for evidence kinds that establish the entire containment is empty and rule out a late join. Process disappearance and a successful kill call are not sufficient proof.

        Attributes:
            kind: Typed observation finding, such as an authoritative empty-container check.
            containment_ref: Exact physical containment identity observed.
            scope: What the observation covered; it must not imply more than the backend proved.
            detail: Optional diagnostic explanation retained with the evidence.

        Example:
            A chapter Worker Group can be marked EMPTY only when its backend finding covers the full named containment; a missing root process alone is insufficient.
    """

    kind: ObservationEvidenceKind
    containment_ref: str
    scope: str
    detail: str = ""

    def __post_init__(self) -> None:
        """Reject an observation that does not identify its containment and scope.

            Raises:
                InvariantViolation: If ``containment_ref`` or ``scope`` is empty.

            Returns:
                ``None``.
            Example:
                An observation for the chapter-12 Worker names its Group and whole-containment scope; an empty scope is rejected.
        """
        if not self.containment_ref:
            raise InvariantViolation("observation evidence must name a containment_ref")
        if not self.scope:
            raise InvariantViolation("observation evidence must state its scope")

    @property
    def proves_empty(self) -> bool:
        """Report whether this evidence kind may support an EMPTY observation.

            Returns:
                True only for kinds in ``EMPTY_PROVING_EVIDENCE``; diagnostic kinds return False.

            Example:
                A verified whole-containment empty finding returns True; an observation that only the root process vanished returns False.
        """
        return self.kind in EMPTY_PROVING_EVIDENCE

    def payload(self) -> Mapping[str, Any]:
        """Return the persisted body of this containment observation.

            Returns:
                Mapping with kind, containment reference, scope and detail; enum kind is serialized as its string value.

            Example:
                A chapter Group observation serializes the exact Group id and its proving scope so the later terminal transaction can retain the evidence.
        """
        return {
            "kind": str(self.kind),
            "containment_ref": self.containment_ref,
            "scope": self.scope,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class ReleaseEvidence(Evidence):
    """Proof used when a child's terminal transaction releases its LIVE Ownership edge.

        Attributes:
            child_run_id: Child whose ownership edge is released.
            terminal_version: Positive terminal version observed by the release command.
            verdict: Child's persisted terminal verdict.
            cancellation_id: Cancellation request that drove release, or None when completion was ordinary.

        Example:
            When ``run-chapter-12-extract`` reaches terminal version 4 with SUCCESS, the edge-release evidence records that child and version.
    """

    child_run_id: str
    terminal_version: int
    verdict: Verdict
    cancellation_id: str | None = None

    def __post_init__(self) -> None:
        """Reject release evidence without a child identity and positive terminal version.

            Raises:
                InvariantViolation: If ``child_run_id`` is empty or ``terminal_version`` is not positive.

            Returns:
                ``None``.
            Example:
                Evidence naming ``run-chapter-12-extract`` at version 4 is valid; version 0 is refused.
        """
        if not self.child_run_id:
            raise InvariantViolation("release evidence must name the child run")
        if self.terminal_version <= 0:
            raise InvariantViolation("release evidence needs a positive terminal version")

    def payload(self) -> Mapping[str, Any]:
        """Return the persisted body of this ownership-release proof.

            Returns:
                Mapping with child Run id, terminal version, string verdict and nullable cancellation id.

            Example:
                The parent transaction stores the child id and terminal version that justify LIVE-to-RELEASED.
        """
        return {
            "child_run_id": self.child_run_id,
            "terminal_version": self.terminal_version,
            "verdict": str(self.verdict),
            "cancellation_id": self.cancellation_id,
        }


@dataclass(frozen=True, slots=True)
class CompletionEvidence(Evidence):
    """Proof that a cancellation Member's Run owes no further local work.

        Invariant: The cutoff Attempt is finalized, every local Group is reaped and no outgoing Ownership edge remains before this evidence can be issued.

        Attributes:
            run_id: Run whose cancellation Member is being completed.
            terminal_version: Persisted version verified by the completion command.
            verdict: Run's terminal verdict.
            reaped_group_ids: Exact local Groups verified REAPED for this Run.

        Example:
            A cancelled chapter Run is complete only after its final Attempt and every Worker Group have settled; the evidence names those reaped Groups.
    """

    run_id: str
    terminal_version: int
    verdict: Verdict
    reaped_group_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        """Reject completion evidence without a Run identity and positive terminal version.

            Raises:
                InvariantViolation: If ``run_id`` is empty or ``terminal_version`` is not positive.

            Returns:
                ``None``.
            Example:
                Completion for ``run-chapter-12`` at terminal version 8 passes identity validation; version 0 is refused.
        """
        if not self.run_id:
            raise InvariantViolation("completion evidence must name the run")
        if self.terminal_version <= 0:
            raise InvariantViolation("completion evidence needs a positive terminal version")

    def payload(self) -> Mapping[str, Any]:
        """Return the persisted body of this cancellation-completion proof.

            Returns:
                Mapping with Run id, terminal version, verdict string and reaped Group ids as a JSON list.

            Example:
                A cancellation member record stores each verified Worker Group id alongside the chapter Run's terminal version.
        """
        return {
            "run_id": self.run_id,
            "terminal_version": self.terminal_version,
            "verdict": str(self.verdict),
            "reaped_group_ids": list(self.reaped_group_ids),
        }


@dataclass(frozen=True, slots=True)
class ResolutionEvidence(Evidence):
    """Typed finding about the exact outside target named by a reconciliation obligation.

        A resolution records what was observed at the affected end; a human acknowledgment or approval alone is not evidence about that end.

        Attributes:
            kind: Typed conclusion from the target investigation.
            observed_target: Canonical identity of the target actually queried; it must match the obligation.
            detail: Optional canonical JSON with the finding details.

        Example:
            A query for the persisted chapter export job may report that exact job completed; a finding for another job cannot resolve the obligation.
    """

    kind: ReconciliationResolutionKind
    #: Canonical JSON of the target identity that was queried. It must be the
    #: identity the reconciliation recorded; ``submit_reconciliation`` refuses
    #: any other.
    observed_target: str
    detail: str = ""

    def __post_init__(self) -> None:
        """Reject a resolution that does not identify the target it observed.

            Raises:
                InvariantViolation: If ``observed_target`` is empty.

            Returns:
                ``None``.
            Example:
                A chapter export finding names the canonical job identity; an empty identity is refused before submission.
        """
        if not self.observed_target:
            raise InvariantViolation("resolution evidence must name the observed target")

    def payload(self) -> Mapping[str, Any]:
        """Return the persisted body of this reconciliation finding.

            Returns:
                Mapping with resolution kind, exact observed target and detail.

            Example:
                The command stores the target identity queried for an uncertain chapter effect so a different target cannot be substituted on replay.
        """
        return {
            "kind": str(self.kind),
            "observed_target": self.observed_target,
            "detail": self.detail,
        }
