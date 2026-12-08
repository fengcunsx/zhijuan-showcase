"""The shape of a person's decision about one reconciliation obligation (Q23 design §2).

A person answers an obligation through the application's trusted entry, which
appends ``EffectDecisionSubmitted`` to the session stream; the control
database's ``decide_reconciliation`` participant then verifies that event and
closes or waives the obligation in the same transaction. Both sides must agree,
to the byte, on what an answer is and how it is named, so the definitions live
here and nowhere else:

* the approval is **derived** from the obligation, never stored:
  ``approval_id = "reconcile:" + reconciliation_id`` (§2.1);
* ``answer_digest`` covers the approval, the whole decision and the principal —
  nothing an entry generates (request ids, instants) — so an identical answer
  replayed gets the same event id and a different answer a different one (R12);
* the submitted event's id is ``"effect-decision:" + approval_id + ":" +
  answer_digest``.

A decision is a person's **assertion**. It never becomes machine-verified
evidence: a resolution records ``EvidenceProvenance.HUMAN_ASSERTION``, and a
waiver records only that the risk was accepted.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass
from typing import Any, Mapping

from durable_control.errors import InvariantViolation
from durable_control.model.enums import ReconciliationResolutionKind
from durable_control.model.evidence import canonical_json, digest_of

#: Prefix of every approval id.
APPROVAL_PREFIX = "reconcile:"

#: Prefix of every submitted decision event id.
SUBMITTED_EVENT_PREFIX = "effect-decision:"

#: Suffix of the outcome event recorded beside a submitted decision.
OUTCOME_EVENT_SUFFIX = ":outcome"


class DecisionKind(enum.StrEnum):
    """What a person decided about an obligation.

    Example:
        ``DecisionKind.RESOLVE`` records a person's assertion about whether a
        chapter-export effect occurred; ``DecisionKind.WAIVE`` accepts that it
        remains unknown.
    """

    RESOLVE = "RESOLVE"
    """The person asserts what happened at the affected end."""

    WAIVE = "WAIVE"
    """The person accepts that the effect stays unknown and stops reconciling."""


class DecisionOutcome(enum.StrEnum):
    """What the control database did with a submitted decision (R19).

    Example:
        For a chapter-export obligation, a first authenticated
        ``RESOLVE(EFFECT_NOT_OCCURRED)`` answer is returned as ``APPLIED`` and
        closes the obligation. A first ``WAIVE`` answer is also ``APPLIED``
        because the decision was recorded, but the reconciliation remains
        ``OPEN``: the person accepted the unresolved risk without asserting
        whether the export effect occurred.
    """

    APPLIED = "APPLIED"
    SUPERSEDED = "SUPERSEDED"
    CONFLICT = "CONFLICT"


class DecisionDelivery(enum.StrEnum):
    """Whether this call decided, or answered from what an earlier call decided (R19).

    Example:
        ``DecisionDelivery.REPLAYED`` means this delivery returned the previously
        recorded result for the same submitted event.
    """

    FIRST = "FIRST"
    REPLAYED = "REPLAYED"


@dataclass(frozen=True, slots=True)
class HumanAnswer:
    """A person's structured answer, exactly as it is digested.

    Attributes:
        kind: Selects exactly one body: a factual ``RESOLVE`` assertion or a
            ``WAIVE`` acknowledgment of the unresolved risk.
        resolution_kind: Required only for ``RESOLVE``; absent for ``WAIVE``.
        statement: Human-readable audit explanation for ``RESOLVE``. It is not
            used as verified evidence or included for ``WAIVE``.
        risk_notice_id: Versioned notice shown to the person for ``WAIVE``.
        risk_notice_digest: Digest of that exact displayed notice for ``WAIVE``.
        reason: Required explanation for accepting the unresolved effect on
            ``WAIVE``.

    Example:
        The Q23 decision test's ``RESOLVED_NOT`` answer is
        ``HumanAnswer(kind=DecisionKind.RESOLVE,
        resolution_kind=ReconciliationResolutionKind.EFFECT_NOT_OCCURRED,
        statement="I checked: no invoice was sent")``. Its payload contains only
        those three RESOLVE fields; waiver fields are rejected.
    """

    kind: DecisionKind
    resolution_kind: ReconciliationResolutionKind | None = None
    statement: str = ""
    risk_notice_id: str = ""
    risk_notice_digest: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        """Reject an answer whose fields do not match its kind.

        Raises:
            InvariantViolation: If a RESOLVE lacks its resolution or carries
            waiver fields, or a WAIVE lacks its notice or reason or carries a
            resolution.

        Returns:
            Returns ``None`` after validating the selected branch.

        Example:
            ``HumanAnswer(kind=DecisionKind.RESOLVE,
            resolution_kind=ReconciliationResolutionKind.EFFECT_NOT_OCCURRED,
            statement="I checked: no invoice was sent")`` passes validation;
            the same answer with a waiver notice raises ``InvariantViolation``.
        """
        waiver_fields = (self.risk_notice_id, self.risk_notice_digest, self.reason)
        if self.kind is DecisionKind.RESOLVE:
            if self.resolution_kind is None:
                raise InvariantViolation("a RESOLVE answer must name what happened")
            if any(waiver_fields):
                raise InvariantViolation("a RESOLVE answer carries no waiver fields")
            return
        if self.resolution_kind is not None or self.statement:
            raise InvariantViolation("a WAIVE answer asserts no fact")
        if not self.risk_notice_id or not self.risk_notice_digest:
            raise InvariantViolation("a WAIVE answer must name the risk notice shown")
        if not self.reason.strip():
            raise InvariantViolation("a WAIVE answer must give a reason")

    def payload(self) -> dict[str, Any]:
        """Return the canonical body of this answer.

        Returns:
            JSON-compatible mapping with exactly the fields permitted for this
            answer kind. A ``RESOLVE`` body has ``kind``, ``resolution_kind``
            and ``statement``; a ``WAIVE`` body has ``kind``, ``risk_notice_id``,
            ``risk_notice_digest`` and ``reason``.

        Example:
            The Q23 ``RESOLVED_NOT`` answer serializes with
            ``{"kind": "RESOLVE", "resolution_kind": "EFFECT_NOT_OCCURRED",
            "statement": "I checked: no invoice was sent"}``.
        """
        if self.kind is DecisionKind.RESOLVE:
            assert self.resolution_kind is not None
            return {
                "kind": str(self.kind),
                "resolution_kind": str(self.resolution_kind),
                "statement": self.statement,
            }
        return {
            "kind": str(self.kind),
            "risk_notice_id": self.risk_notice_id,
            "risk_notice_digest": self.risk_notice_digest,
            "reason": self.reason,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "HumanAnswer":
        """Rebuild an answer from its canonical body.

        Args:
            payload: Exact mapping previously produced by :meth:`payload`, such
                as the three-key ``RESOLVE`` body for an invoice reconciliation.

        Returns:
            Reconstructed ``HumanAnswer`` with the same answer-kind fields.

        Raises:
            InvariantViolation: If the body is not exactly one kind's shape.

        Example:
            Passing the Q23 ``RESOLVED_NOT`` payload to
            ``HumanAnswer.from_payload`` reconstructs its
            ``EFFECT_NOT_OCCURRED`` assertion and audit statement.
        """
        try:
            kind = DecisionKind(str(payload["kind"]))
            if kind is DecisionKind.RESOLVE:
                if set(payload) != {"kind", "resolution_kind", "statement"}:
                    raise InvariantViolation("malformed RESOLVE answer")
                return cls(
                    kind=kind,
                    resolution_kind=ReconciliationResolutionKind(str(payload["resolution_kind"])),
                    statement=str(payload["statement"]),
                )
            if set(payload) != {"kind", "risk_notice_id", "risk_notice_digest", "reason"}:
                raise InvariantViolation("malformed WAIVE answer")
            return cls(
                kind=kind,
                risk_notice_id=str(payload["risk_notice_id"]),
                risk_notice_digest=str(payload["risk_notice_digest"]),
                reason=str(payload["reason"]),
            )
        except (KeyError, ValueError) as error:
            raise InvariantViolation(f"malformed answer: {error}") from error


def approval_id_of(reconciliation_id: str) -> str:
    """Return the approval a person answers for one obligation (§2.1).

    Args:
        reconciliation_id: Stable id of the uncertain-effect obligation whose
            approval the person is answering, such as ``"rec-2"`` in the Q23
            decision tests.

    Returns:
        The derived approval id, ``"reconcile:"`` followed by the obligation id.

    Example:
        ``approval_id_of("rec-2")`` returns ``"reconcile:rec-2"``.
    """
    return APPROVAL_PREFIX + reconciliation_id


def answer_digest_of(approval_id: str, answer: HumanAnswer, principal_actor: str) -> str:
    """Return the digest that names one answer by one principal to one approval (R12).

    Args:
        approval_id: Approval derived from the reconciliation id, for example
            ``"reconcile:rec-2"``.
        answer: Structured human assertion or waiver; the decision test uses
            ``RESOLVED_NOT`` to assert ``EFFECT_NOT_OCCURRED``.
        principal_actor: Authenticated session principal in the persisted
            ``"principal:<id>"`` form, such as ``"principal:user-1"``.

    Returns:
        SHA-256 digest of the approval id, exact answer body and principal.
        Entry-generated request ids and timestamps do not affect it.

    Example:
        The Q23 decision test computes ``answer_digest_of("reconcile:rec-2",
        RESOLVED_NOT, "principal:user-1")``; changing the answer or principal
        produces a different digest.
    """
    return digest_of(
        canonical_json(
            {
                "approval_id": approval_id,
                "decision": answer.payload(),
                "principal_actor": principal_actor,
            }
        )
    )


def submitted_event_id_of(approval_id: str, answer_digest: str) -> str:
    """Return the id of the event that submits one answer.

    Args:
        approval_id: Approval id derived from the obligation, such as
            ``"reconcile:rec-2"``.
        answer_digest: Digest from :func:`answer_digest_of` for this answer and
            principal.

    Returns:
        Event id in the canonical form
        ``"effect-decision:<approval_id>:<answer_digest>"``.

    Example:
        For approval ``"reconcile:rec-2"`` and its 64-character decision digest,
        the result begins ``"effect-decision:reconcile:rec-2:"`` and ends with
        that digest.
    """
    return f"{SUBMITTED_EVENT_PREFIX}{approval_id}:{answer_digest}"


def outcome_event_id_of(submitted_event_id: str) -> str:
    """Return the id of the outcome event recorded beside a submission.

    Args:
        submitted_event_id: Canonical submitted-event id containing the derived
            approval and answer digest, such as the one returned by
            :func:`submitted_event_id_of`.

    Returns:
        Outcome-event id formed by appending ``":outcome"``.

    Example:
        If ``submitted_event_id`` is the event returned for ``reconcile:rec-2``,
        the outcome event id is that exact id with ``":outcome"`` appended.
    """
    return submitted_event_id + OUTCOME_EVENT_SUFFIX


def split_submitted_event_id(event_id: str) -> tuple[str, str]:
    """Return the approval id and answer digest an event id names.

    Args:
        event_id: Canonical ``EffectDecisionSubmitted`` event id for the
            obligation decision.

    Returns:
        Pair ``(approval_id, answer_digest)`` parsed from the event identity.

    Raises:
        InvariantViolation: If the id is not of that form.

    Example:
        Splitting an id built for ``"reconcile:rec-2"`` returns that approval id
        and the exact digest suffix; an id without the ``effect-decision:``
        prefix raises ``InvariantViolation``.
    """
    if not event_id.startswith(SUBMITTED_EVENT_PREFIX + APPROVAL_PREFIX):
        raise InvariantViolation(f"{event_id!r} is not a submitted decision id")
    approval_id, _, digest = event_id[len(SUBMITTED_EVENT_PREFIX):].rpartition(":")
    if not approval_id or not digest:
        raise InvariantViolation(f"{event_id!r} is not a submitted decision id")
    return approval_id, digest


@dataclass(frozen=True, slots=True)
class SubmittedDecision:
    """The payload of ``EffectDecisionSubmitted``: an answer bound to one obligation.

    Attributes:
        approval_id: Derived ``"reconcile:<id>"`` approval being answered.
        reconciliation_id: Open uncertain-effect obligation id.
        source_attempt_id: Attempt that created this reconciliation obligation.
        target_identity_digest: Digest of the immutable affected-target identity.
        answer: Person's structured resolution assertion or risk waiver.
        answer_digest: Digest binding approval, exact answer and authenticated
            principal, as produced by :func:`answer_digest_of`.

    Example:
        When the trusted entry submits the Q23 answer for ``rec-2``, the event
        carries approval ``"reconcile:rec-2"``, the obligation's source attempt
        and target digest, ``RESOLVED_NOT``, and the digest computed for
        ``"principal:user-1"``. The body is then appended as
        ``EffectDecisionSubmitted`` for the command to verify.
    """

    approval_id: str
    reconciliation_id: str
    source_attempt_id: str
    target_identity_digest: str
    answer: HumanAnswer
    answer_digest: str

    def payload(self) -> dict[str, Any]:
        """Return the event payload the trusted entry appends.

        Returns:
            JSON-compatible mapping containing the approval, obligation id,
            source Attempt, target digest, decision body and bound answer digest.

        Example:
            For ``rec-2``, the payload's ``approval_id`` is
            ``"reconcile:rec-2"`` and its ``decision`` field is the nested
            ``HumanAnswer.payload()`` body; this is the mapping serialized into
            the session event.
        """
        return {
            "approval_id": self.approval_id,
            "reconciliation_id": self.reconciliation_id,
            "source_attempt_id": self.source_attempt_id,
            "target_identity_digest": self.target_identity_digest,
            "decision": self.answer.payload(),
            "answer_digest": self.answer_digest,
        }

    @classmethod
    def from_payload_json(cls, payload_json: str) -> "SubmittedDecision":
        """Rebuild the submitted decision from a stored event payload.

        Args:
            payload_json: JSON text from an ``EffectDecisionSubmitted`` session
                event.

        Returns:
            Reconstructed event payload as a ``SubmittedDecision`` whose answer
            body and binding fields match the persisted event.

        Raises:
            InvariantViolation: If the payload is not exactly this shape.

        Example:
            Serializing a ``SubmittedDecision`` for ``rec-2`` and passing that
            JSON text to ``SubmittedDecision.from_payload_json`` restores the
            same obligation id, derived approval, answer and digest. Missing or
            extra event keys raise ``InvariantViolation``.
        """
        try:
            payload = json.loads(payload_json)
        except ValueError as error:
            raise InvariantViolation("decision payload is not JSON") from error
        expected = {
            "approval_id",
            "reconciliation_id",
            "source_attempt_id",
            "target_identity_digest",
            "decision",
            "answer_digest",
        }
        if not isinstance(payload, dict) or set(payload) != expected:
            raise InvariantViolation("decision payload is not an EffectDecisionSubmitted body")
        return cls(
            approval_id=str(payload["approval_id"]),
            reconciliation_id=str(payload["reconciliation_id"]),
            source_attempt_id=str(payload["source_attempt_id"]),
            target_identity_digest=str(payload["target_identity_digest"]),
            answer=HumanAnswer.from_payload(payload["decision"]),
            answer_digest=str(payload["answer_digest"]),
        )


@dataclass(frozen=True, slots=True)
class DecisionResult:
    """What ``decide_reconciliation`` reports; outcome and delivery are independent (R19).

    Attributes:
        reconciliation_id: Obligation whose submitted human decision was handled.
        outcome: Business result: applied, superseded by another closure path,
            or recorded as a conflict with an existing decision.
        delivery: ``FIRST`` for the transaction that made/recorded the result;
            ``REPLAYED`` when the same event identity returns that prior result.

    Example:
        The first Q23 submission resolving ``rec-2`` returns a result with
        ``outcome is DecisionOutcome.APPLIED`` and ``delivery is
        DecisionDelivery.FIRST``. Replaying that event returns the same outcome
        with ``delivery is DecisionDelivery.REPLAYED``.
    """

    reconciliation_id: str
    outcome: DecisionOutcome
    delivery: DecisionDelivery


__all__ = [
    "APPROVAL_PREFIX",
    "DecisionDelivery",
    "DecisionKind",
    "DecisionOutcome",
    "DecisionResult",
    "HumanAnswer",
    "SubmittedDecision",
    "answer_digest_of",
    "approval_id_of",
    "outcome_event_id_of",
    "split_submitted_event_id",
    "submitted_event_id_of",
]
