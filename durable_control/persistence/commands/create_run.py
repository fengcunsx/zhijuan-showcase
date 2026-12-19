"""``create_run``: admit one new logical task, with its owner edge if it has one.

Write set: the Run, an optional LIVE Ownership edge, the fixed adapter binding,
delivery contract and recovery policy, one event, and the activity version.

A child Run and its Ownership edge are created in the same transaction, so a
second connection never observes a half-created child, and a child whose owner
has already closed admission is rejected rather than escaping the scope.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping, Protocol

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import (
    CancellationCapability,
    CompletionDelivery,
    EventType,
    OwnershipState,
    RunKind,
    RunStage,
)
from durable_control.model.evidence import digest_of
from durable_control.model.recovery import policy_exceeds_bound
from durable_control.model.run import RecoveryPolicy
from durable_control.model.safety import AdapterBinding
from durable_control.persistence import canonical, internals, session_authority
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
    receipt_exists,
    require_exact_keys,
    require_optional_str,
    require_str,
    resolve_alias,
)
from durable_control.ports import FaultPoints

COMMAND = "create_run"


@dataclass(frozen=True, slots=True)
class CreateRunRequest:
    """Everything fixed when one durable Run is created.

    The exact Adapter binding, policy, authorization and canonical task input are
    persisted with the Run and remain fixed across Attempts. ``owner_run_id`` makes
    a child an owned execution; ``created_by_run_id`` alone is provenance and grants
    no right to cancel or release it.

    Attributes:
        run_id: Stable logical task id, e.g. ``"run-novel7-ch12-agent"``.
        session_id: Application-owned session, e.g. ``"session-novel7"``.
        kind: Run category; a user-turn chapter agent uses
            ``RunKind.MAIN_AGENT``.
        input_json: Canonical JSON task input whose digest is reused by recovery
            Attempts.
        idempotency_scope: Scope for an optional caller key, e.g.
            ``"session:session-novel7"``.
        binding: Exact registry-produced adapter kind/id/version and safety
            contract bound to this Run.
        authorization_ref: Durable authority reference checked by the application
            before execution.
        policy: Versioned retry and backoff policy bounded by the adapter contract.
        priority: Admission ordering value used by the scheduler.
        idempotency_key: Optional caller key that aliases this Run's receipt.
        owner_run_id: Owning parent Run for an owned child, otherwise None.
        created_by_run_id: Provenance Run that initiated creation; it does not
            establish ownership.
        turn_id: Optional user turn this root Run serves.
        task_id: Optional application Task associated with this Run.
        completion_delivery: Whether completion is delivered to an owner.
        completion_recipient_run_id: Recipient parent when delivery is enabled.
        event_id: Optional audit identity excluded from semantic creation content.

    Example:
        A root chapter-12 Agent request uses MAIN_AGENT, session
        ``session-novel7`` and turn ``turn-novel7-ch12`` with no owner. Its recovery
        Attempts keep the same binding, input digest and authorization reference."""

    run_id: str
    session_id: str
    kind: RunKind
    input_json: str
    idempotency_scope: str
    binding: AdapterBinding
    authorization_ref: str
    policy: RecoveryPolicy
    priority: int = 0
    idempotency_key: str | None = None
    owner_run_id: str | None = None
    created_by_run_id: str | None = None
    turn_id: str | None = None
    task_id: str | None = None
    completion_delivery: CompletionDelivery = CompletionDelivery.NONE
    completion_recipient_run_id: str | None = None
    event_id: str | None = None

    def input_digest(self) -> str:
        """Return the digest that identifies this Run's task definition.

        Returns:
            SHA-256 digest of ``input_json``; recovery can never silently
            change the task it re-executes.

        Example:
            Re-serializing the same chapter-12 extraction input produces the
            same digest for each recovery attempt.
        """
        return digest_of(self.input_json)


@dataclass(frozen=True, slots=True)
class CreateRunResult:
    """Identity of the admitted Run and whether the edge was created.

    Attributes:
        run_id: Identity of the created or replayed Run.
        root_run_id: Root Run identity inherited by this Run.
        owner_run_id: Parent Run identity for an owned child, otherwise ``None``.
        outcome: Applied/replayed command metadata; distinct from the Run verdict.

    Example:
        Creating root ``run-novel7-ch12-agent`` yields matching ``run_id`` and
        ``root_run_id`` with ``owner_run_id=None``.
    """

    run_id: str
    root_run_id: str
    owner_run_id: str | None
    outcome: CommandOutcome

class CreationParticipant(Protocol):
    """Host callbacks share the creation transaction. Neither may commit."""

    def validate(self, connection: sqlite3.Connection, request: CreateRunRequest) -> None: ...
    def publish(self, connection: sqlite3.Connection, run_id: str) -> None: ...


def open_attached_run(database: ControlDatabase, request: CreateRunRequest, *,
                      now_us: int, participant: CreationParticipant, limit: int) -> CreateRunResult:
    """Atomically admit a child and publish its application binding.

    Roll back Run, ownership, receipt and events together on any failed check.
    The existing create receipt owns replay and never charges a second slot.
    """
    def write(connection: sqlite3.Connection) -> CreateRunResult:
        participant.validate(connection, request)
        result = create_run_participant(connection, request, now_us=now_us)
        if result.outcome.wrote_rows:
            count = connection.execute(
                "SELECT count(*) FROM durable_runs WHERE session_id=? AND kind=? AND stage!='TERMINAL'",
                (request.session_id, str(request.kind)),
            ).fetchone()[0]
            if count > limit:
                raise PreconditionFailed("concurrency_limit")
            participant.publish(connection, result.run_id)
        return result
    return internals.commit(database, write)


def open_create_run(
    database: ControlDatabase,
    request: CreateRunRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> CreateRunResult:
    """Create a Run in a command-owned short transaction.

    The transaction validates the supplied binding's digest, kind and admission
    policy; trusted caller code obtains that binding from the registry. It verifies
    owner/session/turn authority, inserts the READY Run and any LIVE
    Ownership edge, appends its creation event, bumps activity and writes the
    idempotency receipt atomically.

    Args:
        database: ControlDatabase owning the durable Run and receipt tables.
        request: Immutable Run creation facts, including canonical input, exact
            binding, policy and optional ownership/turn references.
        now_us: Caller-supplied Unix-microsecond instant used for the creation event.
        faults: Optional named fault injector for transaction rollback checks.

    Returns:
        CreateRunResult with created or replayed Run id, root id, nullable owner id
        and command outcome. An identical receipt replay returns those same ids and
        does not create a second Run or Ownership edge.

    Raises:
        IdempotencyConflict: If the Run id or scoped idempotency key was accepted
            with different semantic content.
        PreconditionFailed: If binding/policy, ownership, session or user-turn
            authority does not satisfy the creation contract.
        ReceiptCorrupted: If an exact retry's stored creation result is malformed.

    Example:
        The MainAgent gateway submits the registered root request for
        ``run-novel7-ch12-agent`` using session ``session-novel7`` and turn
        ``turn-novel7-ch12``. ``open_create_run(database, request,
        now_us=5_000_000)`` returns that id as both run_id and root_run_id with
        owner_run_id=None; an exact retry returns the same result as REPLAYED."""
    return internals.commit(
        database,
        lambda connection: create_run_participant(
            connection, request, now_us=now_us, faults=faults
        ),
    )


def create_run_participant(
    connection: sqlite3.Connection,
    request: CreateRunRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> CreateRunResult:
    """Admit one Run inside the caller's transaction.

    Args:
        connection: Caller-owned transaction; this participant neither commits
            nor rolls it back.
        request: Immutable creation input with its exact binding and owner.
        now_us: Caller-supplied Unix microsecond instant for event/version writes.
        faults: Optional injected write points for rollback tests.

    Returns:
        Created Run identity, or the original identity when the same idempotency
        key was replayed with identical content.

    Raises:
        IdempotencyConflict: If the run id, or the ``(scope, key)`` pair that
        resolves to it, was already accepted with different content.
        PreconditionFailed: If the owner does not exist, has closed admission,
            or the edge would close an ownership cycle; if the adapter binding's
            digest does not describe it or names another RunKind; if the
            RecoveryPolicy asks for more than the binding's upper bound allows;
            if the session is archived (Q17); or if a root MAIN_AGENT Run names a
            turn that is not a real, open turn of the session's principal (D4),
            or that the turn coordinator did not record as started (D5).
        ReceiptCorrupted: If an exact retry's stored Run identity result is malformed.

    Example:
        Creating owned child ``run-novel7-ch12-extract`` under
        ``run-novel7-ch12-agent`` writes the child Run, LIVE Ownership edge, event,
        activity version and receipt together in the caller's transaction.
    """
    identity = _identity(connection, request)
    content = ContentDigest.of(_content(request))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    _check_binding(request)
    session_authority.require_open_session(connection, request.session_id)
    origin = _turn_origin(connection, request)
    root_run_id = _resolve_scope(connection, request)
    _insert_run(
        connection, faults, request, root_run_id=root_run_id, turn_origin=origin, now_us=now_us
    )
    if request.owner_run_id is not None:
        _insert_ownership(connection, faults, request, now_us=now_us)
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=request.event_id or f"{request.run_id}:created",
        event_type=EventType.RUN_CREATED,
        run_id=request.run_id,
        aggregate_version=1,
        occurred_at_us=now_us,
        payload={"kind": str(request.kind), "owner_run_id": request.owner_run_id},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = CreateRunResult(
        run_id=request.run_id,
        root_run_id=root_run_id,
        owner_run_id=request.owner_run_id,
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


def _identity(
    connection: sqlite3.Connection, request: CreateRunRequest
) -> SubmissionIdentity:
    """Resolve this creation's canonical submission identity.

    A creation has two identities: the Run id and the ``(scope, key)`` pair. Both
    must reach the same receipt, so the pair is resolved to the Run id it already
    names. Reusing a key under a different Run id therefore finds the existing
    receipt and gets a typed content conflict instead of a raw unique-constraint
    error.

    Args:
        connection: Caller-owned transaction used to resolve a key alias.
        request: Creation input whose Run id and optional scope/key identify a
            single canonical receipt.

    Returns:
        Canonical ``SubmissionIdentity`` addressed by the Run id, resolving an
        existing ``(scope, key)`` alias to its prior Run when present.

    Example:
        If ``("session:session-novel7", "chapter-12-extract")`` already names
        ``run-novel7-ch12-extract``, submitting that key with another Run id
        resolves to the first receipt; changed content produces
        ``IdempotencyConflict`` rather than a uniqueness error.
    """
    direct = SubmissionIdentity.of(COMMAND, request.run_id)
    if request.idempotency_key is None or receipt_exists(connection, direct):
        return direct
    existing = resolve_alias(
        connection,
        statement=(
            "SELECT run_id FROM durable_runs "
            "WHERE idempotency_scope = ? AND idempotency_key = ?"
        ),
        params=(request.idempotency_scope, request.idempotency_key),
    )
    return direct if existing is None else SubmissionIdentity.of(COMMAND, existing)


#: What a creation is addressed by, and what makes it *this* creation.
#:
#: The canonical identity is the run id. A caller may also present
#: ``(scope, idempotency_key)``; that alias is a database lookup rather than a
#: property of the request, so it is resolved to the run id in :func:`_identity`
#: before classification, not here.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=CreateRunRequest,
    identity_paths=("run_id",),
    exclusions={"event_id": "audit identifier; names the record, not the fact"},
    omitted_when_default={
        "policy.remote_stop_window_us": canonical.OmittedDefault(
            default=None,
            reason=(
                "added by schema 7 (Q24 S5); absent for every non-REMOTE_CONFIRMABLE "
                "Run, so a create_run replayed for a version-6 Run keeps its digest"
            ),
        ),
    },
)


def _content(request: CreateRunRequest) -> dict[str, object]:
    """Return every field that makes this creation.

    Args:
        request: Immutable creation input whose binding, policy, authorization
            and task fields are compared for replay identity.

    Returns:
        Canonical JSON-compatible mapping of the request's immutable creation
        fields: Run/session identity, kind, input, idempotency scope/key, Adapter
        binding, authorization, policy, priority, ownership/provenance, turn/task,
        and completion-delivery facts. ``event_id`` is excluded, and the schema-7
        default remote-stop window may be omitted for digest compatibility.

    Example:
        Changing a chapter request's Adapter binding or recovery policy changes
        the content digest even when its ``run_id`` stays the same.
    """
    return CONTRACT.content(request)


def _encode_result(result: CreateRunResult) -> dict[str, object]:
    """Render the business result for storage in the receipt.

    Args:
        result: Created/replayed Run identity and command outcome.

    Returns:
        JSON-serializable mapping with ``run_id``, ``root_run_id`` and
        ``owner_run_id`` keys.

    Example:
        For root ``run-novel7-ch12-agent``, the receipt mapping stores that id as both
        Run and root ids and stores ``None`` for the owner.
    """
    return {
        "run_id": result.run_id,
        "root_run_id": result.root_run_id,
        "owner_run_id": result.owner_run_id,
    }


def _decode_result(payload: Mapping[str, Any], *, outcome: CommandOutcome) -> CreateRunResult:
    """Rebuild the original business result from a receipt.

    Args:
        payload: Stored receipt mapping with exactly the three Run identity keys.
        outcome: Current invocation's applied/replayed command envelope.

    Returns:
        The original business result reconstructed from the receipt, with the
        current replay envelope attached.

    Raises:
        ReceiptCorrupted: If the stored body is not exactly this result.

    Example:
        A valid root receipt reconstructs ``run_id="run-novel7-ch12-agent"``, its
        matching root id, ``owner_run_id=None`` and the supplied replay outcome.
    """
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset({"run_id", "root_run_id", "owner_run_id"}),
        context=context,
    )
    return CreateRunResult(
        run_id=require_str(payload, "run_id", context=context),
        root_run_id=require_str(payload, "root_run_id", context=context),
        owner_run_id=require_optional_str(payload, "owner_run_id", context=context),
        outcome=outcome,
    )


def _check_binding(request: CreateRunRequest) -> None:
    """Require the persisted Adapter binding and recovery policy to agree.

    This persistence check does not load or depend on the process-local registry.
    It verifies that the binding's own digest is correct, that its RunKind matches
    the request, and that the requested policy does not exceed the immutable safety
    contract carried by the binding.

    Args:
        request: Candidate creation request with its registry-produced binding,
            RunKind and RecoveryPolicy.

    Returns:
        None when the binding digest and kind match and the policy is within the
        Adapter's declared safe-replay and remote-stop bounds.

    Raises:
        PreconditionFailed: If the binding digest is inconsistent, the binding
            names another RunKind, RETRY is requested when replay is not safe, or
            a remote-stop window is missing for a REMOTE_CONFIRMABLE Adapter or is
            present for another cancellation capability.

    Example:
        A REMOTE_CONFIRMABLE chapter adapter request with no frozen remote-stop
        window is rejected before any Run row is inserted; a valid binding and
        bounded policy pass without consulting a runtime registry object."""
    binding = request.binding
    if binding.kind is not request.kind:
        raise PreconditionFailed(
            f"adapter binding executes {binding.kind}, not {request.kind}"
        )
    if not binding.is_consistent():
        raise PreconditionFailed("capability digest does not describe the adapter binding")
    if policy_exceeds_bound(request.policy, binding.contract):
        raise PreconditionFailed(
            "recovery policy retries handler failures but the adapter does not allow safe replay"
        )
    confirmable = binding.contract.cancellation is CancellationCapability.REMOTE_CONFIRMABLE
    if confirmable != (request.policy.remote_stop_window_us is not None):
        # Q24 S5: the window is frozen here, exactly for a confirmable remote
        # stop; the schema's NULL-explicit CHECK is the second line (S20).
        raise PreconditionFailed(
            "a REMOTE_CONFIRMABLE adapter needs a remote-stop window in its policy, "
            "and no other adapter may carry one"
        )


def _turn_origin(connection: sqlite3.Connection, request: CreateRunRequest) -> int | None:
    """Verify a user-turn Agent Run against the real turn it claims (rework D4).

    A root MAIN_AGENT Run that names a turn is the only kind of Run a later
    reconciliation may accept as "the user's turn". Its turn is verified in the
    creating transaction against the session event stream, and the message revision
    is recorded on this Run. Several Runs of one turn are each verified and record
    the same revision when a resumed turn creates its next Run.

    Args:
        connection: Caller-owned transaction used to verify the session event
            stream and run-start record.
        request: Candidate root Run with its claimed session and turn identity.

    Returns:
        User-message revision associated with a verified root MAIN_AGENT turn;
        ``None`` for child Runs and other kinds.

    Raises:
        PreconditionFailed: If the named turn is not a real, open turn of this
        session's principal, or the turn coordinator did not record this
        Run as started in it (ruling D5).

    Example:
        A root MainAgent Run recorded as started in chapter turn 12 returns that
        turn's ``UserMessageReceived`` revision; an owned extraction child
        returns ``None``.
    """
    if (
        request.kind is not RunKind.MAIN_AGENT
        or request.created_by_run_id is not None
        or request.owner_run_id is not None
        or request.turn_id is None
    ):
        return None
    revision = session_authority.verify_turn_origin(connection, request.session_id, request.turn_id)
    session_authority.verify_run_started_record(
        connection,
        request.session_id,
        request.turn_id,
        request.run_id,
        message_revision=revision,
    )
    return revision


def _resolve_scope(connection: sqlite3.Connection, request: CreateRunRequest) -> str:
    """Verify the owner may adopt this child and return the Run's root.

    Args:
        connection: Caller-owned transaction used to verify the owner row and
            session boundary.
        request: New root or child Run request being admitted.

    Returns:
        Root Run id: the owner's root for an owned child, otherwise this Run's
        for an independent root.

    Raises:
        PreconditionFailed: If the owner is missing, has closed admission, sits
        in another session, or the edge would close a cycle.

    Example:
        Creating ``run-novel7-ch12-extract`` under ``run-novel7-ch12-agent``
        returns ``run-novel7-ch12-agent`` as its root; a standalone chapter Run
        is its own root.
    """
    if request.owner_run_id is None:
        return request.run_id
    owner_row = internals.load_run_row(connection, request.owner_run_id)
    if not internals.run_is_admitting(owner_row):
        raise PreconditionFailed(
            f"owner {request.owner_run_id!r} has closed admission for new children"
        )
    if str(owner_row["session_id"]) != request.session_id:
        raise PreconditionFailed("an ownership edge may not cross sessions")
    if internals.ownership_would_cycle(
        connection, owner_run_id=request.owner_run_id, owned_run_id=request.run_id
    ):
        raise PreconditionFailed("ownership edge would close a cycle")
    return str(owner_row["root_run_id"])


def _insert_run(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: CreateRunRequest,
    *,
    root_run_id: str,
    turn_origin: int | None,
    now_us: int,
) -> None:
    """Insert the new Run as READY without an execution position or verdict.

    Args:
        connection: Caller-owned transaction receiving this row and the rest of the Run creation write set.
        faults: Fault injector checked at ``create_run.insert_run`` before the row write.
        request: Immutable Run definition and admission fields.
        root_run_id: Root resolved from the request's ownership chain.
        turn_origin: Verified user-message revision for a root MainAgent Run, or ``None`` for other Run kinds.
        now_us: Creation event time in Unix microseconds.

    Returns:
        ``None``; the caller appends the creation event, records the receipt, and commits the full write set.

    Example:
        The parent create transaction inserts ``run-novel7-ch12-extract`` as READY
        with no Attempt or terminal verdict before recording its RunCreated event.
    """
    faults.check(f"{COMMAND}.insert_run")
    policy = request.policy
    binding = request.binding
    contract = binding.contract
    connection.execute(
        """
        INSERT INTO durable_runs(
            candidacy_version, run_id, session_id, root_run_id, created_by_run_id, turn_id,
            turn_origin_revision, task_id, kind,
            input_json, input_digest, idempotency_scope, idempotency_key,
            adapter_id, adapter_version, capability_digest, authorization_ref,
            cap_retry_safety, cap_effect_kind, cap_cancellation, cap_reconciliation,
            cap_checkpoint,
            stage, version, priority, created_at_us, updated_at_us, terminal_at_us,
            current_attempt_id, execution_epoch, checkpoint_ref,
            recovery_policy_version, failure_action, orphan_action, max_retries,
            backoff_kind, backoff_base_us, backoff_max_us, recovery_deadline_at_us,
            retry_budget_used,
            retry_source_attempt_id, retry_not_before_at_us, retry_reason_code,
            retry_reason_ref,
            wait_generation, wait_join_mode, wait_acceptance, wait_conclusion,
            wait_winner_wait_id, wait_result_ref, wait_resolved_at_us,
            completion_delivery, completion_recipient_run_id,
            verdict, verdict_at_us, result_ref, terminal_reason_code,
            policy_remote_stop_window_us
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?,
            ?, 1, ?, ?, ?, NULL,
            NULL, 0, NULL,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            0,
            NULL, NULL, NULL,
            NULL,
            0, NULL, NULL, NULL,
            NULL, NULL, NULL,
            ?, ?,
            NULL, NULL, NULL, NULL,
            ?
        )
        """,
        (
            internals.candidacy_stamp(connection),
            request.run_id,
            request.session_id,
            root_run_id,
            request.created_by_run_id,
            request.turn_id,
            turn_origin,
            request.task_id,
            str(request.kind),
            request.input_json,
            request.input_digest(),
            request.idempotency_scope,
            request.idempotency_key,
            binding.adapter_id,
            binding.adapter_version,
            binding.digest,
            request.authorization_ref,
            str(contract.retry_safety),
            str(contract.effect_kind),
            str(contract.cancellation),
            str(contract.reconciliation),
            str(contract.checkpoint),
            str(RunStage.READY),
            request.priority,
            now_us,
            now_us,
            policy.version,
            str(policy.failure_action),
            str(policy.orphan_action),
            policy.max_retries,
            str(policy.backoff_kind),
            policy.backoff_base_us,
            policy.backoff_max_us,
            policy.recovery_deadline_at_us,
            str(request.completion_delivery),
            request.completion_recipient_run_id,
            policy.remote_stop_window_us,
        ),
    )


def _insert_ownership(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: CreateRunRequest,
    *,
    now_us: int,
) -> None:
    """Insert the LIVE Ownership edge for an owned child Run.

    Args:
        connection: Caller-owned create transaction receiving both the child and its ownership edge.
        faults: Fault injector checked at ``create_run.insert_ownership`` before the edge write.
        request: Child creation request naming its live owner Run.
        now_us: Edge creation event time in Unix microseconds.

    Returns:
        ``None``; the edge commits or rolls back with the child Run and creation receipt.

    Example:
        Creating ``run-novel7-ch12-extract`` records its LIVE edge to
        ``run-novel7-ch12-agent`` in the same transaction as the child row.
    """
    faults.check(f"{COMMAND}.insert_ownership")
    connection.execute(
        """
        INSERT INTO durable_run_ownership(
            owned_run_id, owner_run_id, state, created_at_us,
            released_at_us, release_evidence_json, release_evidence_digest
        ) VALUES (?, ?, ?, ?, NULL, NULL, NULL)
        """,
        (request.run_id, request.owner_run_id, str(OwnershipState.LIVE), now_us),
    )
