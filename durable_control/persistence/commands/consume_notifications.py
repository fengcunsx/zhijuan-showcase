"""``consume_notifications``: inject background results into recoverable context.

Write set: the context events published through the injected
:class:`~durable_control.ports.ContextAppender` on this same connection, the
notifications moved to CONSUMED bound to that context commit, one event, and the
activity version.

Consumption means the result is reliably part of a context that a restart will
reload. It does not mean the model read it, and it never claims the model was
called exactly once. Two separate commits on one database are not jointly atomic,
which is why the context appender joins *this* transaction instead of running its
own.
"""

from __future__ import annotations

import sqlite3
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import (
    AttemptStage,
    EventType,
    NotificationState,
    NotificationType,
    ResultKind,
)
from durable_control.model.evidence import canonical_json
from durable_control.persistence import canonical, internals
from durable_control.persistence.commands.base import (
    CommandOutcome,
    record_submission,
    replayed_envelope,
)
from durable_control.persistence.submission import (
    ContentDigest,
    Replay,
    SubmissionIdentity,
    classify_submission,
    require_exact_keys,
    require_str,
    require_str_tuple,
)
from durable_control.persistence.internals import WorkerFence
from durable_control.ports import ContextAppender, FaultPoints

COMMAND = "consume_notifications"

_CONSUMING_STAGES = frozenset({AttemptStage.RUNNING})


@dataclass(frozen=True, slots=True)
class ConsumeResult:
    """Result of binding inbox notifications to a durable context commit.

    Attributes:
        recipient_run_id: Run whose context received the completion events.
        consumed_notification_ids: Selected PENDING notification IDs consumed by this submission.
        context_commit_ref: Commit reference returned by the ContextAppender in the same transaction.
        outcome: Applied or replayed command envelope with activity-version information.

    Example:
        Consuming one chapter-child completion for ``run-novel7-turn-18`` returns
        that Run id, a one-element ``consumed_notification_ids`` tuple in creation
        order, the exact commit ref returned by the ContextAppender, and an APPLIED
        outcome. An identical retry returns the same three business fields with a
        REPLAYED outcome."""

    recipient_run_id: str
    consumed_notification_ids: tuple[str, ...]
    context_commit_ref: str
    outcome: CommandOutcome


def open_consume_notifications(
    database: ControlDatabase,
    appender: ContextAppender,
    *,
    fence: WorkerFence,
    context_submission_id: str,
    notification_ids: Sequence[str],
    expected_context_version: int,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ConsumeResult:
    """Consume notifications through a new database-owned unit-of-work transaction.

    Args:
        database: Control database whose transaction owns the command write set.
        appender: Context port that appends recoverable events on the supplied connection.
        fence: Current Worker execution identity for the recipient Run.
        context_submission_id: Stable idempotency identity for this context-injection attempt.
        notification_ids: Requested inbox notification IDs; duplicates are collapsed and ordering is normalized for receipt identity.
        expected_context_version: Recipient context version observed by the caller.
        now_us: Caller-supplied persisted instant for event and consumption timestamps.
        faults: Fault injector for the command's write points.

    Returns:
        ``ConsumeResult`` with recipient Run, consumed notification IDs, context commit reference, and command outcome; an identical retry replays this result.

    Raises:
        PreconditionFailed: Selection is empty, context version changed, a notification is unavailable to this recipient, or its source result is missing or inconsistent with terminal facts.
        FenceRejected: The Worker fence is stale or the Attempt is not RUNNING.
        IdempotencyConflict: The same recipient/context submission ID is reused with a different context version or notification set.
        ReceiptCorrupted: An exact retry's stored consumption result is malformed.

    Example:
        The live Agent Worker consumes a pending chapter-child completion using its current fence and ``context_submission_id="ctx-turn18-batch1"``; the returned result carries the appender's commit reference and selected row IDs, and the inbox rows store that reference as CONSUMED in the same transaction."""
    return internals.commit(
        database,
        lambda connection: consume_notifications_participant(
            connection,
            appender,
            fence=fence,
            context_submission_id=context_submission_id,
            notification_ids=notification_ids,
            expected_context_version=expected_context_version,
            now_us=now_us,
            faults=faults,
        ),
    )


@dataclass(frozen=True, slots=True)
class ConsumeSubmission:
    """Semantic identity and content of one notification-consumption request.

    Identity consists of recipient Run and context-submission ID; expected context
    version and selected notification IDs are content, so changing either makes a
    same-identity retry conflict rather than silently replaying another batch.

    Attributes:
        fence: Worker fence; the Run ID supplies the recipient identity.
        context_submission_id: Stable idempotency key for this consumption.
        expected_context_version: Context version the appender must compare-and-set.
        notification_ids: Canonical sorted/deduplicated IDs selected for this batch.

    Example:
        A retry for ``run-novel7-turn-18`` and ``ctx-turn18-batch1`` must keep the
        same expected version and notification set to replay its prior receipt."""

    fence: WorkerFence
    context_submission_id: str
    expected_context_version: int
    notification_ids: tuple[str, ...]


#: What a consumption is addressed by, and what makes it *this* consumption.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=ConsumeSubmission,
    identity_paths=("fence.run_id", "context_submission_id"),
    exclusions={},
)


def consume_notifications_participant(
    connection: sqlite3.Connection,
    appender: ContextAppender,
    *,
    fence: WorkerFence,
    context_submission_id: str,
    notification_ids: Sequence[str],
    expected_context_version: int,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ConsumeResult:
    """Append selected background completions and mark them consumed atomically.

    The caller owns the transaction. The appender receives the same connection; context events, notification state updates, audit event, activity version, and idempotency receipt commit or roll back together. Consumption guarantees recoverable context storage, not that a model read the content.

    Args:
        connection: Caller-owned write transaction.
        appender: ContextAppender that writes recoverable events on ``connection``.
        fence: Current recipient Worker identity, required to be RUNNING.
        context_submission_id: Stable idempotency ID usable after a lost response.
        notification_ids: Non-empty IDs of PENDING notifications for ``fence.run_id``.
        expected_context_version: Appender version to compare-and-set.
        now_us: Persisted instant for event, result, and activity writes.
        faults: Fault injector for atomic write steps.

    Returns:
        ``ConsumeResult`` naming the notifications consumed and context commit reference. Replayed identical submissions return the original business result.

    Raises:
        PreconditionFailed: Selection is empty, context version is stale, notification is missing/non-pending/owned by another recipient, or its result record is missing/inconsistent.
        FenceRejected: The Worker no longer owns the current RUNNING Attempt.
        IdempotencyConflict: The same recipient/context submission identity has different context-version or notification content.
        ReceiptCorrupted: A replay receipt's stored body is malformed.

    Example:
        When ``run-novel7-turn-18`` consumes a pending child-result notification, the appender writes a ``BackgroundRunCompleted`` context event on this connection and the inbox row stores that commit reference as CONSUMED; a fault before commit rolls both writes back."""
    if not notification_ids:
        raise PreconditionFailed("nothing to consume")
    submission = ConsumeSubmission(
        fence=fence,
        context_submission_id=context_submission_id,
        expected_context_version=expected_context_version,
        notification_ids=tuple(sorted(set(notification_ids))),
    )
    identity = SubmissionIdentity.of(COMMAND, *CONTRACT.identity_components(submission))
    content = ContentDigest.of(CONTRACT.content(submission))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    run_row, _ = internals.require_worker_fence(
        connection, fence, allowed_stages=_CONSUMING_STAGES
    )
    rows = _load_pending(connection, fence.run_id, notification_ids)
    commit_ref = appender.append_background_completions(
        connection,
        session_id=str(run_row["session_id"]),
        recipient_run_id=fence.run_id,
        attempt_id=fence.attempt_id,
        expected_context_version=expected_context_version,
        events=[_context_event(connection, row) for row in rows],
    )
    _mark_consumed(
        connection,
        faults,
        notification_ids=[str(row["notification_id"]) for row in rows],
        context_commit_ref=commit_ref,
        now_us=now_us,
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{fence.attempt_id}:consumed:{commit_ref}",
        event_type=EventType.NOTIFICATIONS_CONSUMED,
        run_id=fence.run_id,
        attempt_id=fence.attempt_id,
        aggregate_version=expected_context_version + 1,
        occurred_at_us=now_us,
        payload={"notification_ids": [str(row["notification_id"]) for row in rows]},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = ConsumeResult(
        recipient_run_id=fence.run_id,
        consumed_notification_ids=tuple(str(row["notification_id"]) for row in rows),
        context_commit_ref=commit_ref,
        outcome=CommandOutcome.applied(activity),
    )
    record_submission(
        connection,
        faults,
        identity=identity,
        content=content,
        result_payload=_encode_result(result),
        outcome=result.outcome,
        now_us=now_us,
    )
    return result


def _encode_result(result: ConsumeResult) -> dict[str, object]:
    """Encode the business fields stored in a consumption receipt.

    Args:
        result: Applied result whose command envelope is stored separately.

    Returns:
        JSON-compatible mapping with exactly ``recipient_run_id``,
        ``consumed_notification_ids`` as a list of strings, and ``context_commit_ref``.

    Example:
        For ``run-novel7-turn-18``, the receipt mapping contains the recipient Run id,
        a JSON list of selected notification IDs, and the appender's context commit
        ref. It does not serialize the activity-version envelope here."""
    return {
        "recipient_run_id": result.recipient_run_id,
        "consumed_notification_ids": list(result.consumed_notification_ids),
        "context_commit_ref": result.context_commit_ref,
    }


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> ConsumeResult:
    """Reconstruct the original business result from an idempotency receipt.

    Args:
        payload: Receipt mapping with exactly ``recipient_run_id``,
            ``consumed_notification_ids`` (a list of strings), and
            ``context_commit_ref``.
        outcome: Applied/replayed command envelope computed for this invocation.

    Returns:
        ``ConsumeResult`` with the stored recipient, notification IDs and context
        commit ref plus the supplied replay outcome.

    Raises:
        ReceiptCorrupted: If payload keys or field values do not match this
            command's receipt schema.

    Example:
        Retrying ``ctx-turn18-batch1`` restores its original context commit ref and
        consumed IDs; it does not call the ContextAppender a second time."""
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset(
            {"recipient_run_id", "consumed_notification_ids", "context_commit_ref"}
        ),
        context=context,
    )
    return ConsumeResult(
        recipient_run_id=require_str(payload, "recipient_run_id", context=context),
        consumed_notification_ids=require_str_tuple(
            payload, "consumed_notification_ids", context=context
        ),
        context_commit_ref=require_str(payload, "context_commit_ref", context=context),
        outcome=outcome,
    )


def _load_pending(
    connection: sqlite3.Connection, recipient_run_id: str, notification_ids: Sequence[str]
) -> tuple[sqlite3.Row, ...]:
    """Load and validate the complete requested notification batch for one recipient.

    Rows are returned in stable creation order so context messages remain
    deterministic, independent of the caller's input ordering.

    Args:
        connection: Caller-owned transaction used to read inbox, source Run and result rows.
        recipient_run_id: Context-owning Run ID, such as ``run-novel7-turn-18``.
        notification_ids: Requested inbox IDs; duplicates are allowed by the query contract.

    Returns:
        Tuple of PENDING notification rows ordered by creation time and then ID.

    Raises:
        PreconditionFailed: If the requested unique IDs are not all PENDING rows of this recipient.

    Example:
        If a batch for ``run-novel7-turn-18`` includes a child-completion row owned by
        another recipient Run, the helper refuses the whole batch instead of injecting
        that result into the chapter Agent's context."""
    placeholders = ",".join("?" * len(notification_ids))
    rows = connection.execute(
        f"""
        SELECT n.*, u.terminal_reason_code AS terminal_reason
          FROM durable_notifications AS n
          JOIN durable_runs AS u ON u.run_id = n.source_run_id
         WHERE n.notification_id IN ({placeholders})
           AND n.recipient_run_id = ? AND n.state = ?
         ORDER BY n.created_order, n.notification_id
        """,
        (*notification_ids, recipient_run_id, str(NotificationState.PENDING)),
    ).fetchall()
    if len(rows) != len(set(notification_ids)):
        raise PreconditionFailed(
            "every requested notification must be a PENDING record of this recipient"
        )
    return tuple(rows)


def _context_event(connection: sqlite3.Connection, row: sqlite3.Row) -> str:
    """Render one notification into the canonical context completion event.

    The event refers to the result rather than copying its body. For an evidence
    result, the helper validates the terminal record against its source Run before
    selecting the underlying business result reference.

    Args:
        connection: Same transaction used to resolve and validate result records.
        row: PENDING notification row already checked for the recipient Run.

    Returns:
        Canonical JSON text for ``BACKGROUND_RUN_COMPLETED`` with event name,
        notification/source IDs, verdict, terminal reason, result ref and
        ``completed_at_us`` copied from the notification's creation instant.

    Raises:
        PreconditionFailed: If a referenced terminal result is missing, unreadable,
            or disagrees with the notification's source facts.

    Example:
        A child chapter extraction completion event cites its persisted result ref and
        notification creation time; the result body stays in durable result storage
        instead of being copied into the recipient context."""
    business_ref = None if row["result_ref"] is None else str(row["result_ref"])
    if business_ref is not None:
        stored = connection.execute(
            "SELECT result_kind, payload_json FROM durable_results WHERE result_ref = ?",
            (business_ref,),
        ).fetchone()
        if stored is None:
            raise PreconditionFailed("notification result is missing")
        if ResultKind(str(stored["result_kind"])) is ResultKind.EVIDENCE:
            try:
                terminal = json.loads(str(stored["payload_json"]))
            except (TypeError, ValueError) as error:
                raise PreconditionFailed("terminal record is unreadable") from error
            if (
                not isinstance(terminal, dict)
                or set(terminal) != {
                    "run_id", "terminal_version", "verdict", "terminal_reason", "result_ref"
                }
                or terminal["run_id"] != str(row["source_run_id"])
                or terminal["terminal_version"] != int(row["source_terminal_version"])
                or terminal["verdict"] != str(row["verdict"])
                or terminal["terminal_reason"] != row["terminal_reason"]
                or (terminal["result_ref"] is not None
                    and not isinstance(terminal["result_ref"], str))
            ):
                raise PreconditionFailed("notification terminal record disagrees with source")
            business_ref = terminal["result_ref"]
    return canonical_json(
        {
            "event": str(NotificationType.BACKGROUND_RUN_COMPLETED),
            "notification_id": str(row["notification_id"]),
            "source_run_id": str(row["source_run_id"]),
            "verdict": str(row["verdict"]),
            "terminal_reason": None if row["terminal_reason"] is None else str(row["terminal_reason"]),
            "result_ref": business_ref,
            "completed_at_us": int(row["created_at_us"]),
        }
    )


def _mark_consumed(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    notification_ids: Sequence[str],
    context_commit_ref: str,
    now_us: int,
) -> None:
    """Bind each selected PENDING notification to the committed context write.

    Args:
        connection: Caller-owned transaction shared with the ContextAppender.
        faults: Fault injector checked at ``consume_notifications.mark_consumed``.
        notification_ids: Unique selected rows to transition to CONSUMED.
        context_commit_ref: Appender commit ref that makes their events recoverable.
        now_us: Persisted instant recorded as each row's consumption time.

    Raises:
        PreconditionFailed: If any selected row is no longer PENDING at update time.

    Returns:
        ``None`` after every selected row is updated; a row-count mismatch aborts
        the outer transaction.

    Example:
        After appending chapter child completions under context commit ``ctx-18-4``,
        this update stores that same ref on each inbox row; if one row was consumed
        concurrently, the caller rolls back the context append as well."""
    faults.check(f"{COMMAND}.mark_consumed")
    placeholders = ",".join("?" * len(notification_ids))
    cursor = connection.execute(
        f"""
        UPDATE durable_notifications
           SET state = ?, consumed_at_us = ?, context_commit_ref = ?
         WHERE notification_id IN ({placeholders}) AND state = ?
        """,
        (
            str(NotificationState.CONSUMED),
            now_us,
            context_commit_ref,
            *notification_ids,
            str(NotificationState.PENDING),
        ),
    )
    if cursor.rowcount != len(notification_ids):
        raise PreconditionFailed("a notification left PENDING before consumption committed")
