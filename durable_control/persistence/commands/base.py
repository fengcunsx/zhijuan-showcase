"""Shape shared by every unit-of-work command.

Each command is one short control flow — classify the submission, check
preconditions and compare-and-set, apply the write set, append the event, bump
the activity version, write the receipt — and each reports the same envelope.

The envelope is a closed disposition rather than independent booleans, because
booleans can encode states that cannot exist: "replayed, and also wrote rows" is
not a thing, and the type should say so.
"""

from __future__ import annotations

import enum
import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from durable_control.persistence import internals
from durable_control.persistence.submission import (
    ContentDigest,
    Replay,
    SubmissionIdentity,
    write_receipt,
)
from durable_control.ports import FaultPoints


class CommandDisposition(enum.StrEnum):
    """Classify whether a command committed new facts, returned its receipt, or made no change.

    APPLIED identifies a writing transaction. REPLAYED returns the original result for the same identity and semantic content with zero writes. NO_CHANGE means a legal monotonic request was already satisfied and also wrote nothing.

    Example:
        Replaying creation of ``run-novel7-ch12-agent`` returns REPLAYED;
        repeating GRACEFUL after ``run-novel7-ch12-export-group-1`` already has a
        FORCE stop intent returns NO_CHANGE; the first accepted write returns
        APPLIED."""

    APPLIED = "APPLIED"
    """The transaction wrote authoritative facts."""

    REPLAYED = "REPLAYED"
    """Same identity and same content: the original result was returned, zero writes."""

    NO_CHANGE = "NO_CHANGE"
    """The request was legal but this transaction had nothing to write, zero writes."""


@dataclass(frozen=True, slots=True)
class CommandOutcome:
    """Report the transaction disposition and activity-version horizon observed by one command call.

    Attributes:
        disposition: APPLIED, REPLAYED, or NO_CHANGE classification.
        activity_version: Version produced by this commit for APPLIED; current database version for the two zero-write outcomes, for the Driver's lost-wakeup check.
        applied_activity_version: Version of the original applied fact: same as activity_version for APPLIED, copied from the receipt for REPLAYED, and None for NO_CHANGE.

    Example:
        Creating ``run-novel7-ch12-agent`` at activity version 42 reports both
        versions as 42; replaying its receipt at version 57 reports
        ``activity_version=57`` and ``applied_activity_version=42``."""

    disposition: CommandDisposition
    activity_version: int
    applied_activity_version: int | None = None

    @property
    def wrote_rows(self) -> bool:
        """Report whether this outcome represents a transaction that wrote authoritative rows.

    Returns:
        True exactly for APPLIED; False for REPLAYED and NO_CHANGE, both of which guarantee zero writes by this call.

    Example:
        Creating ``run-novel7-ch12-agent`` returns APPLIED and
        ``outcome.wrote_rows is True``; replaying that receipt returns False even
        though ``applied_activity_version`` still identifies the original write."""
        return self.disposition is CommandDisposition.APPLIED

    @classmethod
    def applied(cls, activity_version: int) -> "CommandOutcome":
        """Build the command envelope for a transaction that just committed authoritative facts.

    Args:
        activity_version: Positive activity version produced by that transaction after its write set and event commit.

    Returns:
        CommandOutcome with disposition APPLIED, activity_version set to the supplied version, and applied_activity_version equal to it.

    Example:
        If creating ``run-novel7-ch12-agent`` commits activity version 42,
        ``CommandOutcome.applied(42)`` records both versions as 42."""
        return cls(
            disposition=CommandDisposition.APPLIED,
            activity_version=activity_version,
            applied_activity_version=activity_version,
        )

    @classmethod
    def replayed(
        cls, *, activity_version: int, applied_activity_version: int
    ) -> "CommandOutcome":
        """Build the command envelope for an identical request receipt replay.

    Args:
        activity_version: Current database activity version read by the replaying transaction.
        applied_activity_version: Original version recorded by the accepted receipt; it may be older than the current version.

    Returns:
        CommandOutcome with disposition REPLAYED, current activity_version, and the receipt's original applied_activity_version; the replay writes no rows.

    Example:
        Replaying a create-run receipt first committed at version 42 when the database is at 57 yields REPLAYED, activity_version=57, applied_activity_version=42."""
        return cls(
            disposition=CommandDisposition.REPLAYED,
            activity_version=activity_version,
            applied_activity_version=applied_activity_version,
        )

    @classmethod
    def no_change(cls, activity_version: int) -> "CommandOutcome":
        """Build the command envelope for a legal monotonic request that has no remaining write to make.

    Args:
        activity_version: Current database activity version observed by the command; no version is advanced for this no-op.

    Returns:
        CommandOutcome with disposition NO_CHANGE, the current activity_version, and applied_activity_version=None.

    Example:
        A repeated GRACEFUL request after FORCE is stored for
        ``run-novel7-ch12-export-group-1`` returns NO_CHANGE at the current
        activity version and writes no rows."""
        return cls(
            disposition=CommandDisposition.NO_CHANGE,
            activity_version=activity_version,
            applied_activity_version=None,
        )


def replayed_envelope(
    connection: sqlite3.Connection, decision: Replay
) -> CommandOutcome:
    """Build a receipt-replay outcome using the current database version and the receipt's original applied version.

    Args:
        connection: Caller-owned open transaction from which to read the current durable activity version.
        decision: Verified Replay carrying the original result payload and applied_activity_version.

    Returns:
        CommandOutcome with disposition REPLAYED, activity_version read from the current database, and applied_activity_version copied from decision. It does not write a receipt or bump the version.

    Example:
        Replaying creation of ``run-novel7-ch12-agent`` reads current activity
        version 57 while its receipt says the Run was applied at 42; the envelope
        preserves both values separately."""
    return CommandOutcome.replayed(
        activity_version=internals.read_activity_version(connection),
        applied_activity_version=decision.applied_activity_version,
    )


def record_submission(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    identity: SubmissionIdentity,
    content: ContentDigest,
    result_payload: Mapping[str, Any],
    outcome: CommandOutcome,
    now_us: int,
) -> None:
    """Write the idempotency receipt for a command that has already applied its write set.

    Args:
        connection: Caller-owned write transaction; the receipt joins the command's atomic commit.
        faults: Command fault-injection surface checked at the command-specific write_receipt point.
        identity: Stable SubmissionIdentity accepted for this command.
        content: Digest of request semantics, used to distinguish exact replay from changed-content conflict.
        result_payload: Encoded business result fields needed to reconstruct the original response, such as created run/root/owner IDs.
        outcome: APPLIED CommandOutcome whose activity_version becomes the receipt's applied version.
        now_us: Caller-supplied command instant in Unix microseconds.

    Returns:
        None after write_receipt inserts the receipt within the still-open transaction; the outer command owns commit or rollback.

    Raises:
        ValueError: If outcome is REPLAYED or NO_CHANGE; neither is a new application and neither may write a receipt.

    Example:
        A successful ``create_run`` for ``run-novel7-ch12-agent`` records its
        accepted identity/content, result payload with matching Run/root IDs and
        ``owner_run_id=None``, applied activity version, and caller timestamp before
        the command transaction commits."""
    if outcome.disposition is not CommandDisposition.APPLIED:
        raise ValueError("only an applied call writes a receipt")
    write_receipt(
        connection,
        faults,
        identity=identity,
        content=content,
        result_payload=result_payload,
        applied_activity_version=outcome.activity_version,
        now_us=now_us,
    )
