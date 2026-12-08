"""Submission identity, content digests, and the receipts that make replay work.

A caller that lost the response to a command must be able to retry it and get the
original answer back, with no second effect. Deciding that from current state is
not possible, because later commands overwrite the very columns the original
request set — a renewed lease replaces the claim's lease, a fresh observation
replaces the one the READY handshake recorded, a new claim clears the retry
arrangement a seal wrote. ADR-0029 therefore persists a receipt.

The receipt carries three things and nothing else: the stable identity the caller
submitted under, a digest of the semantic content so a *different* request under
the same identity is a conflict rather than a silent success, and the first
return value so a replay can hand it back. It is never read by scheduling; the
authoritative tables remain the only source of current state.
"""

from __future__ import annotations

import json
import sqlite3
import enum
from dataclasses import dataclass, field
from typing import Any, Mapping, TypeVar

from durable_control.errors import IdempotencyConflict, ReceiptCorrupted
from durable_control.model.evidence import canonical_json, canonical_sequence, digest_of
from durable_control.ports import FaultPoints

#: A closed enum a stored result field must belong to.
EnumT = TypeVar("EnumT", bound=enum.Enum)


@dataclass(frozen=True, slots=True)
class SubmissionIdentity:
    """The stable key a caller submits under.

        The identity must be recomputable by the caller *after* the state it names
        has moved on, so it never contains a value derived from current rows. A
        generation read from the Run, for instance, would change under the caller's
        feet and make the retry address a different obligation.

        Only the components are stored. The persisted key is derived from them, so
        an object whose key disagrees with its own components cannot be built.

    Args:
        command_kind: Stable command namespace, such as ``"claim_run"``.
        components: Caller-recomputable identity parts in their original order;
            a claim uses its attempt id and a Wait answer uses its Wait id.
        identity: Derived canonical encoding of ``components``. It is
            ``init=False`` so callers cannot supply a key inconsistent with parts.

    Example:
        ``SubmissionIdentity.of("claim_run", "attempt-novel7-ch12-1")``
        creates one stable receipt identity that can be recomputed after the Run
        moves to a later attempt.
    """

    command_kind: str
    components: tuple[str | int | None, ...]
    identity: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Derive the persisted key and reject a keyless identity.

        Raises:
            ValueError: If the command kind is empty or no component is given.
            The encoded form cannot say whether it came from zero
            components, so this has to be refused here rather than inferred
            from the string later.

        Returns:
            ``None`` after deriving ``identity`` from the command kind and ordered
            components.

        Example:
            The dataclass derives its key from
            ``SubmissionIdentity("claim_run", ("attempt-novel7-ch12-1",))``;
            an empty component tuple raises ValueError instead of creating a
            receipt that cannot be addressed on retry.
        """
        if not self.command_kind:
            raise ValueError("a submission identity needs a command kind")
        if not self.components:
            raise ValueError(
                f"{self.command_kind} submitted an identity with no components"
            )
        object.__setattr__(self, "identity", canonical_sequence(self.components))

    @classmethod
    def of(cls, command_kind: str, *parts: str | int | None) -> "SubmissionIdentity":
        """Build an identity from its ordered components.

        Args:
            command_kind: Receipt namespace such as ``"claim_run"`` or
                ``"settle_wait"``.
            *parts: Ordered components. Each keeps its own type, and the encoding
                has structural boundaries, so no two distinct component tuples
                can produce the same key.

        Returns:
            Identity whose canonical key encodes the ordered components without
            ambiguity between strings, integers and null values.

        Example:
            ``SubmissionIdentity.of("claim_run", "attempt-novel7-ch12-1")``
            yields a claim identity addressable again after the Run has changed.
        """
        return cls(command_kind=command_kind, components=parts)


@dataclass(frozen=True, slots=True)
class ContentDigest:
    """Digest the contract's content fields for one durable submission.

        Two submissions sharing an identity but differing in any declared content
        field are a conflict. The command's ``SubmissionContract`` determines those
        fields; the digest does not include incidental transport metadata.

    Args:
        value: SHA-256 digest of the canonical JSON content mapping selected by the
            command's ``SubmissionContract``; it does not encode current row state.

    Example:
        A claim digest covers the worker, lease, backend, containment reference,
        and execution basis; retrying the same attempt id with another worker
        therefore conflicts.
    """

    value: str

    @classmethod
    def of(cls, content: Mapping[str, Any]) -> "ContentDigest":
        """Build a digest from a request's canonical content.

        Args:
            content: Canonicalizable mapping of fields whose change under the
                same submission identity must be treated as a conflict.

        Returns:
            SHA-256 ContentDigest of the canonical JSON representation.

        Example:
            Digesting a chapter Run creation request includes its canonical prompt
            input and binding identity; a changed prompt yields a different digest.
        """
        return cls(value=digest_of(canonical_json(content)))


@dataclass(frozen=True, slots=True)
class Fresh:
    """This identity has never been accepted; the command should apply.

    Example:
        When no receipt exists for the ``create_run`` submission identity of
        ``run-novel7-ch12``, classification returns ``Fresh()`` so the command
        applies its creation write set.
    """


@dataclass(frozen=True, slots=True)
class Replay:
    """This identity was accepted before with identical content.

    Args:
        result_payload: Verified decoded business result stored with the first
            accepted receipt; command code revalidates its exact fields.
        applied_activity_version: Positive activity version produced by the
            original transaction, not the database's current version.

    Example:
        Replaying a chapter Run creation returns its original run/root/owner ids
        and the version of the commit that created them, even if later commands
        have advanced the database.
    """

    result_payload: Mapping[str, Any]
    applied_activity_version: int


ReplayDecision = Fresh | Replay


def classify_submission(
    connection: sqlite3.Connection,
    identity: SubmissionIdentity,
    content: ContentDigest,
) -> ReplayDecision:
    """Decide whether a submission is new, a replay, or a conflict.

    Args:
        connection: Caller-owned transaction used to read the receipt consistently
            with the command's other reads; this function performs no writes.
        identity: Command namespace and stable caller-supplied identity being
            classified.
        content: Digest of this request's semantic fields.

    Returns:
        Fresh when no receipt exists, or Replay carrying the verified original
        result payload and applied activity version when content matches.

    Raises:
        IdempotencyConflict: If the identity was accepted with different content.
        The transaction performs no write.

    Example:
        After the first accepted ``create_run`` for ``run-novel7-ch12`` and its
        canonical chapter input, resubmitting that same identity and input returns
        ``Replay``; changing the prompt under that identity raises
        ``IdempotencyConflict``.
    """
    row = connection.execute(
        """
        SELECT content_digest, result_json, result_digest, applied_activity_version
          FROM durable_command_receipts
         WHERE command_kind = ? AND submission_identity = ?
        """,
        (identity.command_kind, identity.identity),
    ).fetchone()
    if row is None:
        return Fresh()
    stored = str(row["content_digest"])
    if stored != content.value:
        raise IdempotencyConflict(
            f"{identity.command_kind}:{identity.identity}",
            stored_digest=stored,
            submitted_digest=content.value,
        )
    return Replay(
        result_payload=_verified_payload(row, identity),
        applied_activity_version=_verified_version(row, identity),
    )


def _verified_payload(
    row: sqlite3.Row, identity: SubmissionIdentity
) -> Mapping[str, Any]:
    """Return the stored result body, or refuse to speak for it.

        ``result_digest`` is written next to the body precisely so a body that no
        longer matches it can be recognised. Reading the body without checking the
        digest would make that column decoration; answering a replay from an
        unverified body would make the receipt worse than useless, because the
        caller cannot tell a faithful answer from a damaged one.

    Args:
        row: Receipt row whose result JSON and result digest must agree.
        identity: Stable key used to identify receipt corruption in diagnostics.

    Returns:
        Decoded JSON object containing the first accepted command result.

    Raises:
        ReceiptCorrupted: If the body does not match its digest, is not valid
            JSON, or is not a JSON object.

    Example:
        A receipt body whose bytes hash to its stored digest and decode to an
        object is returned; a changed result body raises ReceiptCorrupted rather
        than being returned as a replay answer.
    """
    body = str(row["result_json"])
    stored_digest = str(row["result_digest"])
    actual = digest_of(body)
    if actual != stored_digest:
        raise ReceiptCorrupted(
            f"{identity.command_kind}:{identity.identity} result body does not "
            f"match its digest: stored {stored_digest!r}, recomputed {actual!r}"
        )
    try:
        decoded = json.loads(body)
    except json.JSONDecodeError as error:
        raise ReceiptCorrupted(
            f"{identity.command_kind}:{identity.identity} result body is not JSON"
        ) from error
    if not isinstance(decoded, dict):
        raise ReceiptCorrupted(
            f"{identity.command_kind}:{identity.identity} result body is "
            f"{type(decoded).__name__}, expected an object"
        )
    return decoded


def _verified_version(row: sqlite3.Row, identity: SubmissionIdentity) -> int:
    """Return the activity version the first submission committed at.

    Args:
        row: Receipt row produced by the original accepted command.
        identity: Stable receipt key included in corruption diagnostics.

    Returns:
        Positive activity version committed by the first accepted submission.

    Raises:
        ReceiptCorrupted: If it is not a positive integer. Version zero would
        claim the commit happened before the database had any activity.

    Example:
        A receipt written by the first version-bumping command returns that
        original positive version even after later writes advance activity.
    """
    version = row["applied_activity_version"]
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ReceiptCorrupted(
            f"{identity.command_kind}:{identity.identity} has an impossible "
            f"applied activity version: {version!r}"
        )
    return version


def require_exact_keys(
    payload: Mapping[str, Any], *, expected: frozenset[str], context: str
) -> None:
    """Refuse a stored result whose key set is not the one this command wrote.

        Unknown keys are refused rather than ignored. This package is the only
        writer of receipts, so an unexpected key means the row was written by
        something else or by a different version of this code — and silently
        tolerating it is how a schema drift becomes a wrong answer.

    Args:
        payload: Decoded receipt body being validated before command-specific
            fields are read.
        expected: Exact key set emitted by that command's result encoder.
        context: Command kind and stable identity used in corruption errors.

    Raises:
        ReceiptCorrupted: If any key is missing or unexpected.

    Returns:
        None only when the receipt has exactly the expected keys.

    Example:
        A Run-creation receipt must contain its encoded run id, root id, owner id,
        and other declared result fields; an extra unknown field is rejected as
        corruption instead of silently ignored.
    """
    actual = frozenset(payload)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ReceiptCorrupted(
            f"{context} result keys are wrong: missing {missing}, unknown {unknown}"
        )


def require_str(payload: Mapping[str, Any], key: str, *, context: str) -> str:
    """Return a required string field of a stored result.

    Args:
        payload: Decoded receipt object.
        key: Required result field name emitted by the command encoder.
        context: Command and submission identity for the corruption diagnostic.

    Returns:
        String value stored at ``key``.

    Raises:
        ReceiptCorrupted: If it is absent or not a string.

    Example:
        Decoding ``{"run_id": "run-novel7-ch12"}`` with key ``"run_id"``
        returns that identity; a null run id raises ReceiptCorrupted.
    """
    value = payload.get(key)
    if not isinstance(value, str):
        raise ReceiptCorrupted(
            f"{context} field {key!r} is {type(value).__name__}, expected str"
        )
    return value


def require_optional_str(
    payload: Mapping[str, Any], key: str, *, context: str
) -> str | None:
    """Return a nullable string field of a stored result.

    Args:
        payload: Decoded receipt object.
        key: Result field that may be absent as JSON null or contain a string.
        context: Command and submission identity for the corruption diagnostic.

    Returns:
        String field value, or None when the command stored a JSON null.

    Raises:
        ReceiptCorrupted: If it is present as a non-string.

    Example:
        ``owner_run_id`` decodes to None for a root Run and to its parent id for
        an owned extraction child.
    """
    value = payload.get(key)
    if value is not None and not isinstance(value, str):
        raise ReceiptCorrupted(
            f"{context} field {key!r} is {type(value).__name__}, expected str or null"
        )
    return value


def require_int(payload: Mapping[str, Any], key: str, *, context: str) -> int:
    """Return a required integer field of a stored result.

    Args:
        payload: Decoded receipt object.
        key: Required integer result field name.
        context: Command and submission identity for the corruption diagnostic.

    Returns:
        Stored integer value; booleans are rejected even though bool subclasses int.

    Raises:
        ReceiptCorrupted: If it is absent, not an integer, or a ``bool`` — which
        is an ``int`` in Python and would otherwise pass unnoticed.

    Example:
        A stored ``run_version`` of 12 decodes as integer 12, while ``true`` is
        rejected rather than accepted as integer 1.
    """
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ReceiptCorrupted(
            f"{context} field {key!r} is {type(value).__name__}, expected int"
        )
    return value


def require_bool(payload: Mapping[str, Any], key: str, *, context: str) -> bool:
    """Return a required boolean field of a stored result.

    Args:
        payload: Decoded receipt object.
        key: Required boolean result field name.
        context: Command and submission identity for the corruption diagnostic.

    Returns:
        Stored boolean value.

    Raises:
        ReceiptCorrupted: If it is absent or not a ``bool``.

    Example:
        A settlement receipt's ``already_answered`` field decodes to the exact
        first-submission fact; it is never inferred from whether the current call
        is a replay.
    """
    value = payload.get(key)
    if not isinstance(value, bool):
        raise ReceiptCorrupted(
            f"{context} field {key!r} is {type(value).__name__}, expected bool"
        )
    return value


def require_enum(
    payload: Mapping[str, Any], key: str, *, enum_type: type[EnumT], context: str
) -> EnumT:
    """Return a required closed-enum field of a stored result.

    Args:
        payload: Decoded receipt object.
        key: Required enum-valued result field name.
        enum_type: Closed enum class accepted for this field, such as WaitConclusion.
        context: Command and submission identity for the corruption diagnostic.

    Returns:
        Enum member reconstructed from its persisted string value.

    Raises:
        ReceiptCorrupted: If it is absent, not a string, or not a member.

    Example:
        A stored ``"PENDING"`` wait conclusion returns ``WaitConclusion.PENDING``;
        a string outside that enum raises ReceiptCorrupted.
    """
    raw = require_str(payload, key, context=context)
    try:
        return enum_type(raw)
    except ValueError as error:
        raise ReceiptCorrupted(
            f"{context} field {key!r} is {raw!r}, not a {enum_type.__name__}"
        ) from error


def require_str_tuple(
    payload: Mapping[str, Any], key: str, *, context: str
) -> tuple[str, ...]:
    """Return a required list-of-strings field of a stored result.

    Args:
        payload: Decoded receipt object.
        key: Result field persisted as a JSON list of strings.
        context: Command and submission identity for the corruption diagnostic.

    Returns:
        Tuple preserving the order of the stored string list.

    Raises:
        ReceiptCorrupted: If it is absent, not a list, or holds a non-string.

    Example:
        A stored withdrawn Wait list ``["wait-child-a", "wait-child-b"]``
        decodes to that ordered tuple; a numeric list member is corruption.
    """
    value = payload.get(key)
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ReceiptCorrupted(
            f"{context} field {key!r} is not a list of strings"
        )
    return tuple(value)


def receipt_exists(
    connection: sqlite3.Connection, identity: SubmissionIdentity
) -> bool:
    """Report whether an identity has already been accepted.

    Args:
        connection: Caller transaction used to test whether a receipt row exists.
        identity: Command namespace and stable submission key to look up.

    Returns:
        True if a receipt row exists; its body is not decoded or verified here.

    Example:
        Before creating ``run-novel7-ch12``, a matching create-run receipt means
        the command should classify a replay rather than insert another Run.
    """
    row = connection.execute(
        """
        SELECT 1 FROM durable_command_receipts
         WHERE command_kind = ? AND submission_identity = ?
        """,
        (identity.command_kind, identity.identity),
    ).fetchone()
    return row is not None


def write_receipt(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    identity: SubmissionIdentity,
    content: ContentDigest,
    result_payload: Mapping[str, Any],
    applied_activity_version: int,
    now_us: int,
) -> None:
    """Record the accepted submission in the caller's transaction.

        The receipt commits with the state change, the event and the activity
        version, so an injected failure here rolls all of them back together: there
        is never a committed effect without the receipt that lets its caller learn
        about it.

    Args:
        connection: Caller-owned transaction that already contains the command's
            state writes, events and activity-version bump.
        faults: Injector checked at ``<command>.write_receipt`` so receipt-write
            failure rolls the entire command back.
        identity: Stable command namespace/key supplied for idempotent retry.
        content: Digest of all semantic request fields under this identity.
        result_payload: JSON-compatible encoded business result returned on replay.
        applied_activity_version: Activity version produced by this transaction.
        now_us: Persisted receipt creation instant in Unix microseconds.

    Returns:
        ``None`` after inserting the immutable receipt in the caller's transaction.

    Raises:
        Any exception from the armed fault point, JSON canonicalization, or SQLite
        insert propagates to the transaction owner, which rolls back the write set.

    Example:
        A create-run receipt and its READY Run are committed together; if the
        ``create_run.write_receipt`` fault fires, neither the Run nor receipt is
        visible after rollback.
    """
    faults.check(f"{identity.command_kind}.write_receipt")
    body = canonical_json(dict(result_payload))
    connection.execute(
        """
        INSERT INTO durable_command_receipts(
            command_kind, submission_identity, content_digest,
            result_json, result_digest, applied_activity_version, created_at_us
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            identity.command_kind,
            identity.identity,
            content.value,
            body,
            digest_of(body),
            applied_activity_version,
            now_us,
        ),
    )


def resolve_alias(
    connection: sqlite3.Connection,
    *,
    statement: str,
    params: tuple[Any, ...],
) -> str | None:
    """Resolve a secondary identity to the canonical one, if it exists.

        ``create_run`` accepts two identities: the run id, and the
        ``(scope, idempotency_key)`` pair. Both must reach the *same* receipt, so the
        secondary one is resolved to the canonical run id before classification. A
        caller reusing a key under a different run id then finds the existing receipt
        and receives a typed conflict, rather than a raw unique-constraint error from
        the index.

    Args:
        connection: Caller-owned transaction in which alias resolution and
            subsequent receipt classification must observe the same state.
        statement: Internal parameterized SELECT returning one canonical
            submission identity; callers must not pass untrusted SQL.
        params: Bound values for that SELECT, in placeholder order.

    Returns:
        Canonical identity stored for the alias, or None if it has no mapping.

    Example:
        The accepted ``(novel-7:chapter-extraction, chapter-12)`` alias resolves
        to ``run-novel7-ch12`` before receipt classification; reusing that alias
        while requesting ``run-novel7-ch13`` therefore raises
        ``IdempotencyConflict``.
    """
    row = connection.execute(statement, params).fetchone()
    return None if row is None else str(row[0])
