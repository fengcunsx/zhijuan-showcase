"""Append an application journal batch under the current RUNNING Worker fence."""

from __future__ import annotations

import sqlite3
import json
from dataclasses import asdict, dataclass

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import AttemptStage
from durable_control.model.evidence import canonical_json
from durable_control.persistence import canonical, internals
from durable_control.persistence.commands.base import CommandOutcome, record_submission, replayed_envelope
from durable_control.persistence.internals import WorkerFence
from durable_control.persistence.submission import (
    ContentDigest, Replay, SubmissionIdentity, classify_submission,
    require_exact_keys, require_int, require_str,
)
from durable_control.ports import FaultPoints, JournalPublisher, ContextAppender
from durable_control.persistence.commands.consume_notifications import consume_notifications_participant

COMMAND = "append_journal_batch"


@dataclass(frozen=True, slots=True)
class JournalResult:
    """Accepted sequence and the applied/replayed command envelope."""

    run_id: str
    seq: int
    outcome: CommandOutcome


@dataclass(frozen=True, slots=True)
class JournalSubmission:
    """Receipt identity is Run/sequence; the fence and exact batch are content."""

    fence: WorkerFence
    seq: int
    batch_json: str


CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND, request_type=JournalSubmission,
    identity_paths=("fence.run_id", "seq"), exclusions={},
)


def open_append_journal_batch(
    database: ControlDatabase, publisher: JournalPublisher, *, request: JournalSubmission,
    now_us: int, faults: FaultPoints = internals.NO_FAULTS, context_appender: ContextAppender | None = None,
) -> JournalResult:
    """Commit content, layout, state, anchor, activity and receipt together.

    Args:
        database: Shared application/control database, owning this transaction.
        publisher: Application writer that participates without committing.
        request: Canonical batch and exact Worker identity.
        now_us: Injected persisted time.
        faults: Optional atomic-write fault injector.

    Raises:
        FenceRejected: A new submission has a stale fence or non-RUNNING Attempt.
        PreconditionFailed: The sequence is not contiguous or payload is invalid.
        IdempotencyConflict: An existing Run/sequence has different content.

    Returns:
        JournalResult containing the accepted Run/sequence and APPLIED or the
        original receipt's REPLAYED command envelope.
    """
    return internals.commit(database, lambda connection: append_journal_batch_participant(
        connection, publisher, request=request, now_us=now_us, faults=faults, context_appender=context_appender))


def append_journal_batch_participant(
    connection: sqlite3.Connection, publisher: JournalPublisher, *, request: JournalSubmission,
    now_us: int, faults: FaultPoints = internals.NO_FAULTS, context_appender: ContextAppender | None = None,
) -> JournalResult:
    """Join the caller transaction; never commit or open a nested transaction.

    Receipt classification precedes lifecycle checks, matching other submissions:
    replay of an old accepted batch cannot create a new write. A new batch must
    belong to the current RUNNING Attempt. Publisher checks sequence continuity
    in the same write transaction before inserting any content.
    """
    if request.seq <= 0:
        raise PreconditionFailed("journal sequence must be positive")
    identity = SubmissionIdentity.of(COMMAND, *CONTRACT.identity_components(request))
    content = ContentDigest.of(CONTRACT.content(request))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        payload = decision.result_payload
        require_exact_keys(payload, expected=frozenset({"run_id", "seq"}), context=COMMAND)
        return JournalResult(require_str(payload, "run_id", context=COMMAND),
            require_int(payload, "seq", context=COMMAND), replayed_envelope(connection, decision))
    run, _ = internals.require_worker_fence(connection, request.fence,
        allowed_stages=frozenset({AttemptStage.RUNNING}))
    faults.check(f"{COMMAND}.publish")
    publisher.publish_journal_batch(connection, session_id=str(run["session_id"]),
        run_id=request.fence.run_id, seq=request.seq,
        attempt_id=request.fence.attempt_id,
        fence_json=canonical_json(asdict(request.fence)),
        batch_json=request.batch_json, now_us=now_us)
    _consume_selected_notifications(connection, request, context_appender, str(run['session_id']), now_us)
    outcome = CommandOutcome.applied(internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us))
    record_submission(connection, faults, identity=identity, content=content,
        result_payload={"run_id": request.fence.run_id, "seq": request.seq},
        outcome=outcome, now_us=now_us)
    return JournalResult(request.fence.run_id, request.seq, outcome)


def _consume_selected_notifications(connection, request, appender, session_id, now_us):
    """Join notification consumption to this batch; failure rolls back both.

    The application publisher has already checked transcript coverage. The
    existing notification command validates terminal evidence and Worker fence.
    """
    ids = [item['id'] for item in json.loads(request.batch_json).get('mailbox', []) if item['kind'] == 'notification']
    if not ids:
        return
    if appender is None:
        raise PreconditionFailed('notification context publisher is unavailable')
    consume_notifications_participant(connection, appender, fence=request.fence,
        context_submission_id=f'journal:{request.seq}', notification_ids=ids,
        expected_context_version=appender.current_context_version(connection, session_id=session_id), now_us=now_us)
