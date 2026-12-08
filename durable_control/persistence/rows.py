"""Mapping between SQLite rows and the closed model types.

Reading a row back through these functions re-runs every row-local invariant in
``__post_init__``, so a snapshot assertion in a test proves the stored row is a
legal value and not merely the bytes the command wrote.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Mapping

from durable_control.errors import InvariantViolation
from durable_control.model.attempt import Attempt, AttemptSeal, RetryOrigin
from durable_control.model.cancellation import (
    Cancellation,
    CancellationMember,
    CancellationRequest,
)
from durable_control.model.recovery import RecoveryInputs
from durable_control.model.safety import SafetyContract
from durable_control.model.enums import (
    Acceptance,
    AttemptStage,
    BackendKind,
    BackoffKind,
    CancellationCapability,
    CancellationMode,
    CancellationState,
    CheckpointCapability,
    CompletionDelivery,
    DesiredStop,
    EffectKind,
    EventType,
    ExecutionReason,
    FailureAction,
    GroupStage,
    JoinMode,
    NotificationState,
    NotificationType,
    Observation,
    ObservationEvidenceKind,
    OrphanAction,
    OutcomeKind,
    OwnershipState,
    ReconciliationCapability,
    ReconciliationReason,
    ReconciliationResolutionKind,
    ReconciliationState,
    ReconciliationTargetKind,
    RequestDisposition,
    ResultKind,
    RetryReason,
    RetrySafety,
    RunKind,
    RunStage,
    SealReason,
    StopReason,
    StorageKind,
    SuppressionReason,
    TerminalReason,
    Verdict,
    WaitCancelReason,
    WaitConclusion,
    WaitKind,
    WaitResolutionKind,
    WaitState,
    WaitSubmissionSource,
)
from durable_control.model.event import ControlEvent
from durable_control.model.evidence import (
    CompletionEvidence,
    ObservationEvidence,
    ReleaseEvidence,
    ResolutionEvidence,
)
from durable_control.model.execution_group import (
    ExecutionGroup,
    GroupObservation,
    ReaperFence,
)
from durable_control.model.notification import Notification
from durable_control.model.ownership import Ownership
from durable_control.model.reconciliation import Reconciliation, ReconciliationResolution
from durable_control.model.result import StoredResult
from durable_control.model.run import (
    RecoveryPolicy,
    RetryArrangement,
    Run,
    RunVerdict,
    WaitRound,
)
from durable_control.model.wait import Wait, WaitResolution, WaitWithdrawal


def _text(row: sqlite3.Row, column: str) -> str:
    """Decode a required row column as text.

    Args:
        row: ``sqlite3.Row`` from a query selecting the requested column, such as
            the ``durable_runs`` row decoded by ``to_run``.
        column: Required text column name, such as ``"run_id"`` from
            ``durable_runs``.

    Returns:
        Stored column coerced to ``str``; callers use this for ids, enum values and
        canonical JSON text. The schema makes required text fields non-NULL; this
        helper itself would turn SQL NULL into the text ``"None"``.

    Raises:
        ``IndexError`` if the selected row does not contain ``column``.

    Example:
        ``_text(run_row, "run_id")`` decodes ``"run-novel7-ch12-export"`` for the
        Run model constructor.
    """
    return str(row[column])


def _opt_text(row: sqlite3.Row, column: str) -> str | None:
    """Decode a nullable row column as text while preserving SQL NULL.

    Args:
        row: ``sqlite3.Row`` from a query selecting the nullable field, such as the
            ``durable_runs`` row decoded by ``to_run``.
        column: Nullable text column, such as ``"current_attempt_id"`` in
            ``durable_runs``.

    Returns:
        ``None`` for SQL NULL, otherwise the column value as ``str``.

    Raises:
        ``IndexError`` if the selected row does not contain ``column``.

    Example:
        A READY root Run has ``current_attempt_id`` SQL NULL, so
        ``_opt_text(run_row, "current_attempt_id")`` returns ``None``; after claim it
        returns ``"attempt-1"``.
    """
    value = row[column]
    return None if value is None else str(value)


def _int(row: sqlite3.Row, column: str) -> int:
    """Decode a required row column as an integer.

    Args:
        row: ``sqlite3.Row`` from the query whose numeric column is being mapped.
        column: Required numeric column, such as ``"version"`` from ``durable_runs``.

    Returns:
        Column value converted to ``int``.

    Raises:
        ``IndexError`` if the row lacks ``column``; ``TypeError`` or ``ValueError``
        if a non-NULL value cannot be converted to an integer. SQL NULL is not
        accepted by required integer fields.

    Example:
        ``_int(run_row, "version")`` returns the persisted Run version used by its
        optimistic update.
    """
    return int(row[column])


def _opt_int(row: sqlite3.Row, column: str) -> int | None:
    """Decode an optional integer column while preserving SQL NULL.

    Args:
        row: ``sqlite3.Row`` from the query selecting the optional numeric field.
        column: Nullable integer column, such as ``"terminal_at_us"`` in
            ``durable_runs``.

    Returns:
        ``None`` for SQL NULL, otherwise the stored value as ``int``.

    Raises:
        ``IndexError`` if the row lacks ``column``; ``TypeError`` or ``ValueError``
        if a non-NULL value cannot be converted to an integer.

    Example:
        A nonterminal ``run-1`` has no ``terminal_at_us`` and returns ``None``; its
        terminal projection returns the persisted microsecond instant.
    """
    value = row[column]
    return None if value is None else int(value)


def _require_absent(row: sqlite3.Row, columns: tuple[str, ...], context: str) -> None:
    """Enforce that columns forbidden by the row's lifecycle state are all SQL NULL.

    Args:
        row: Persisted row being decoded. Shape: ``sqlite3.Row``.
        columns: Column names required to be absent in this state. Shape: tuple of
            ``str``.
        context: Model/row label used in the invariant diagnostic. Shape: ``str``.

    Returns:
        ``None`` when all named columns are empty.

    Raises:
        InvariantViolation listing populated forbidden columns; the mapper does not
        silently ignore hidden state that the model cannot represent.

    Example:
        A CLAIMED Attempt cannot have finalized-only fields populated; if a bypassing
        writer sets one, the decoder raises instead of constructing a lossy Attempt.
    """
    populated = [column for column in columns if row[column] is not None]
    if populated:
        raise InvariantViolation(
            f"{context} carries {', '.join(populated)}, which its state forbids"
        )


def _payload(raw: str) -> Mapping[str, Any]:
    """Decode a stored canonical JSON object from a JSON text column.

    Args:
        raw: Canonical JSON text persisted for a typed payload. Shape: ``str``.

    Returns:
        The mutable ``dict[str, Any]`` produced by ``json.loads`` when the JSON
        value is an object; valid non-object JSON values produce an empty dict.

    Raises:
        ``json.JSONDecodeError`` when the stored text is not valid JSON. A caller
        that requires object keys can then raise ``KeyError`` if the object is
        missing a required field; non-object JSON is deliberately normalized to
        an empty mapping here.

    Example:
        A control event payload ``'{"resolution_kind":"EFFECT_NOT_OCCURRED"}'``
        decodes to ``{"resolution_kind": "EFFECT_NOT_OCCURRED"}``; a valid JSON
        list decodes to ``{}`` and cannot supply required event fields.
    """
    decoded = json.loads(raw)
    return decoded if isinstance(decoded, dict) else {}


def to_result(row: sqlite3.Row) -> StoredResult:
    """Build a StoredResult projection from one immutable result row.

    Args:
        row: Selected durable_results row. Shape: ``sqlite3.Row``.

    Returns:
        ``StoredResult`` with result reference/kind, storage location, digest, byte
        count and inline payload or external URI.

    Raises:
        ``ValueError`` for unknown result/storage enum text, or ``InvariantViolation``
        when the decoded fields do not form a valid inline or external StoredResult.

    Example:
        The chapter-12 export body row returns reference
        ``result:run-novel7-ch12-export`` with RUN_OUTPUT and its inline JSON receipt.
    """
    return StoredResult(
        result_ref=_text(row, "result_ref"),
        result_kind=ResultKind(_text(row, "result_kind")),
        storage_kind=StorageKind(_text(row, "storage_kind")),
        result_digest=_text(row, "result_digest"),
        byte_count=_int(row, "byte_count"),
        payload_json=_opt_text(row, "payload_json"),
        external_ref=_opt_text(row, "external_ref"),
        created_at_us=_int(row, "created_at_us"),
    )


def _to_policy(row: sqlite3.Row) -> RecoveryPolicy:
    """Rebuild a Run's immutable recovery policy from its persisted policy columns.

    Args:
        row: durable_runs row carrying retry/safety policy values. Shape:
            ``sqlite3.Row``.

    Returns:
        Typed ``RecoveryPolicy`` snapshot used for later retries; current repository
        configuration is not consulted during decode.

    Raises:
        ``ValueError`` for unknown action/backoff enum text or
        ``InvariantViolation`` when persisted retry bounds violate the policy.

    Example:
        ``run-novel7-ch12-export`` decodes the retry bounds stored at creation, so a
        later policy change cannot silently alter that Run's recovery contract.
    """
    return RecoveryPolicy(
        version=_int(row, "recovery_policy_version"),
        failure_action=FailureAction(_text(row, "failure_action")),
        orphan_action=OrphanAction(_text(row, "orphan_action")),
        max_retries=_int(row, "max_retries"),
        backoff_kind=BackoffKind(_text(row, "backoff_kind")),
        backoff_base_us=_int(row, "backoff_base_us"),
        backoff_max_us=_int(row, "backoff_max_us"),
        recovery_deadline_at_us=_opt_int(row, "recovery_deadline_at_us"),
        remote_stop_window_us=_opt_int(row, "policy_remote_stop_window_us"),
    )


def _to_contract(row: sqlite3.Row) -> SafetyContract:
    """Rebuild the Run's creation-time safety contract from its persisted capabilities.

    Args:
        row: durable_runs row carrying the five contract capability columns. Shape:
            ``sqlite3.Row``.

    Returns:
        ``SafetyContract`` typed snapshot used by recovery and cancellation rules.

    Raises:
        ``ValueError`` for a capability value outside its closed enum.

    Example:
        The chapter extraction Run's stored contract reconstructs its cancellation,
        checkpoint, retry, reconciliation and remote-stop capabilities exactly as
        admitted at creation.
    """
    return SafetyContract(
        retry_safety=RetrySafety(_text(row, "cap_retry_safety")),
        effect_kind=EffectKind(_text(row, "cap_effect_kind")),
        cancellation=CancellationCapability(_text(row, "cap_cancellation")),
        reconciliation=ReconciliationCapability(_text(row, "cap_reconciliation")),
        checkpoint=CheckpointCapability(_text(row, "cap_checkpoint")),
    )


def _to_retry(row: sqlite3.Row) -> RetryArrangement | None:
    """Decode the Run's pending retry arrangement only when its columns are present.

    Args:
        row: durable_runs row containing the grouped retry fields. Shape:
            ``sqlite3.Row``.

    Returns:
        ``RetryArrangement`` with source Attempt, due instant and reason when all
        retry fields are populated; ``None`` when all are SQL NULL.

    Raises:
        ``ValueError`` for unknown retry-reason text or ``InvariantViolation`` when
        the reconstructed arrangement violates its model. The durable_runs CHECK
        makes the four persisted fields wholly absent or wholly present.

    Example:
        After ``run-1`` fails, source ``attempt-1`` and HANDLER_FAILURE due time
        reconstruct one arrangement; a Run with no retry has a NULL source id and
        the durable_runs CHECK requires its other three retry columns to be NULL.
    """
    source = _opt_text(row, "retry_source_attempt_id")
    if source is None:
        return None
    return RetryArrangement(
        source_attempt_id=source,
        not_before_at_us=_int(row, "retry_not_before_at_us"),
        reason=RetryReason(_text(row, "retry_reason_code")),
        reason_ref=_text(row, "retry_reason_ref"),
    )


def _to_wait_round(row: sqlite3.Row) -> WaitRound | None:
    """Decode the Run's current suspended Wait round when round fields exist.

    Args:
        row: durable_runs row carrying wait-round identity and resume metadata. Shape:
            ``sqlite3.Row``.

    Returns:
        ``WaitRound`` for a suspended Run, or ``None`` when it never suspended.

    Raises:
        ``InvariantViolation`` when a generation-zero row carries round metadata or
        the reconstructed ``WaitRound`` violates its model invariants. The schema
        CHECK requires a positive generation's join mode, acceptance and conclusion
        to be present; invalid enum text raises ``ValueError`` during decoding.

    Example:
        A chapter Agent suspended on its ``wait-memory-index`` round decodes the same
        generation and checkpoint reference after restart; an ordinary READY Run has
        no round projection.
    """
    generation = _int(row, "wait_generation")
    if generation == 0:
        _require_absent(
            row,
            ("wait_join_mode", "wait_acceptance", "wait_conclusion",
             "wait_winner_wait_id", "wait_result_ref", "wait_resolved_at_us"),
            f"run {row['run_id']!r} with no wait round",
        )
        return None
    return WaitRound(
        generation=generation,
        join_mode=JoinMode(_text(row, "wait_join_mode")),
        acceptance=Acceptance(_text(row, "wait_acceptance")),
        conclusion=WaitConclusion(_text(row, "wait_conclusion")),
        winner_wait_id=_opt_text(row, "wait_winner_wait_id"),
        result_ref=_opt_text(row, "wait_result_ref"),
        resolved_at_us=_opt_int(row, "wait_resolved_at_us"),
    )


def _to_verdict(row: sqlite3.Row) -> RunVerdict | None:
    """Decode the Run's accepted immutable verdict when present.

    Args:
        row: durable_runs row carrying verdict fields. Shape: ``sqlite3.Row``.

    Returns:
        ``RunVerdict`` with typed verdict, accepted timestamp and terminal reason, or
        ``None`` when no verdict has been accepted.

    Raises:
        ``ValueError`` for unknown verdict or terminal-reason text, or
        ``InvariantViolation`` when the accepted timestamp violates RunVerdict's
        model. The durable_runs CHECK keeps verdict, timestamp and reason together.

    Example:
        A chapter export in FINALIZING reconstructs its accepted SUCCESS verdict
        and timestamp; a CANCELLING Run with SQL NULL in ``verdict`` returns
        ``None``. The durable_runs CHECK keeps the verdict/time/reason triple
        wholly absent or present.
    """
    verdict = _opt_text(row, "verdict")
    if verdict is None:
        return None
    return RunVerdict(
        verdict=Verdict(verdict),
        verdict_at_us=_int(row, "verdict_at_us"),
        terminal_reason=TerminalReason(_text(row, "terminal_reason_code")),
        result_ref=_opt_text(row, "result_ref"),
    )


def to_run(row: sqlite3.Row) -> Run:
    """Reconstruct a validated Run model from one durable_runs row.

    Args:
        row: Selected Run row from the caller's consistent database read. Shape:
            ``sqlite3.Row``.

    Returns:
        ``Run`` with typed policy, contract, retry arrangement, wait round, verdict,
        execution position and notification-delivery fields reassembled from columns.

    Raises:
        ``InvariantViolation`` when row-local fields contradict the Run model;
        invalid enum text raises ``ValueError``. Column conversion/lookup errors
        propagate rather than returning a partial Run.

    Example:
        Before claim, ``run-novel7-ch12-export`` reconstructs as READY with no current
        Attempt; after claim, the RUNNING row carries ``current_attempt_id="attempt-1"``.
        A malformed retry/verdict combination is rejected while the Run model is built.
    """
    return Run(
        run_id=_text(row, "run_id"),
        session_id=_text(row, "session_id"),
        root_run_id=_text(row, "root_run_id"),
        created_by_run_id=_opt_text(row, "created_by_run_id"),
        turn_id=_opt_text(row, "turn_id"),
        turn_origin_revision=_opt_int(row, "turn_origin_revision"),
        task_id=_opt_text(row, "task_id"),
        kind=RunKind(_text(row, "kind")),
        input_json=_text(row, "input_json"),
        input_digest=_text(row, "input_digest"),
        idempotency_scope=_text(row, "idempotency_scope"),
        idempotency_key=_opt_text(row, "idempotency_key"),
        adapter_id=_text(row, "adapter_id"),
        adapter_version=_text(row, "adapter_version"),
        capability_digest=_text(row, "capability_digest"),
        contract=_to_contract(row),
        authorization_ref=_text(row, "authorization_ref"),
        stage=RunStage(_text(row, "stage")),
        version=_int(row, "version"),
        priority=_int(row, "priority"),
        created_at_us=_int(row, "created_at_us"),
        updated_at_us=_int(row, "updated_at_us"),
        terminal_at_us=_opt_int(row, "terminal_at_us"),
        current_attempt_id=_opt_text(row, "current_attempt_id"),
        execution_epoch=_int(row, "execution_epoch"),
        checkpoint_ref=_opt_text(row, "checkpoint_ref"),
        policy=_to_policy(row),
        retry_budget_used=_int(row, "retry_budget_used"),
        retry=_to_retry(row),
        wait=_to_wait_round(row),
        completion_delivery=CompletionDelivery(_text(row, "completion_delivery")),
        completion_recipient_run_id=_opt_text(row, "completion_recipient_run_id"),
        verdict=_to_verdict(row),
    )


def to_attempt(row: sqlite3.Row) -> Attempt:
    """Reconstruct an Attempt model and nested seal/retry-origin values from its row.

    Args:
        row: Selected durable_attempts row. Shape: ``sqlite3.Row``.

    Returns:
        Validated ``Attempt`` with typed stage, worker fence epochs, timestamps,
        optional accepted seal and retry origin.

    Raises:
        ``InvariantViolation`` when stage, seal or timing fields violate Attempt
        invariants; invalid enum text raises ``ValueError``. Column conversion and
        lookup errors propagate.

    Example:
        The row for ``attempt-1`` after a successful chapter export decodes as SEALED
        with HANDLER_RETURNED seal facts; after P4, the same attempt is FINALIZED.
    """
    source = _opt_text(row, "source_attempt_id")
    origin = (
        None
        if source is None
        else RetryOrigin(source_attempt_id=source, retry_ordinal=_int(row, "retry_ordinal"))
    )
    outcome = _opt_text(row, "outcome_kind")
    if outcome is None:
        _require_absent(
            row,
            ("seal_reason", "sealed_at_us", "result_ref", "checkpoint_ref",
             "reconciliation_id"),
            f"pre-seal attempt {row['attempt_id']!r}",
        )
    seal = (
        None
        if outcome is None
        else AttemptSeal(
            outcome_kind=OutcomeKind(outcome),
            seal_reason=SealReason(_text(row, "seal_reason")),
            sealed_at_us=_int(row, "sealed_at_us"),
            result_ref=_opt_text(row, "result_ref"),
            checkpoint_ref=_opt_text(row, "checkpoint_ref"),
            error_json=_text(row, "error_json"),
            reconciliation_id=_opt_text(row, "reconciliation_id"),
        )
    )
    return Attempt(
        attempt_id=_text(row, "attempt_id"),
        run_id=_text(row, "run_id"),
        attempt_number=_int(row, "attempt_number"),
        run_execution_epoch=_int(row, "run_execution_epoch"),
        execution_reason=ExecutionReason(_text(row, "execution_reason")),
        origin=origin,
        execution_basis_json=_text(row, "execution_basis_json"),
        execution_basis_digest=_text(row, "execution_basis_digest"),
        stage=AttemptStage(_text(row, "stage")),
        claimed_at_us=_int(row, "claimed_at_us"),
        started_at_us=_opt_int(row, "started_at_us"),
        finalized_at_us=_opt_int(row, "finalized_at_us"),
        startup_deadline_at_us=_int(row, "startup_deadline_at_us"),
        worker_id=_text(row, "worker_id"),
        lease_epoch=_int(row, "lease_epoch"),
        lease_expires_at_us=_int(row, "lease_expires_at_us"),
        heartbeat_at_us=_int(row, "heartbeat_at_us"),
        first_heartbeat_at_us=_opt_int(row, "first_heartbeat_at_us"),
        seal=seal,
    )


def to_observation_evidence(raw: str) -> ObservationEvidence:
    """Rebuild typed containment observation evidence from its stored canonical JSON.

    Args:
        raw: Canonical JSON emitted by ``ObservationEvidence.canonical()``. Shape:
            ``str``.

    Returns:
        ``ObservationEvidence`` with typed evidence kind, containment identity, scope
        and diagnostic detail.

    Raises:
        ``json.JSONDecodeError`` for malformed JSON, ``KeyError`` for missing
        required payload fields, ``ValueError`` for an unknown evidence kind, or
        ``InvariantViolation`` when the decoded containment reference or scope is
        empty.

    Example:
        ``group-1``'s backend timeout JSON reconstructs BACKEND_ERROR evidence for
        its whole containment, preserving UNKNOWN rather than proving EMPTY.
    """
    payload = _payload(raw)
    return ObservationEvidence(
        kind=ObservationEvidenceKind(str(payload["kind"])),
        containment_ref=str(payload["containment_ref"]),
        scope=str(payload["scope"]),
        detail=str(payload.get("detail", "")),
    )


def _to_reaper_fence(row: sqlite3.Row) -> ReaperFence | None:
    """Rebuild a Group's Reaper fence from its owner/epoch/expiry columns.

    Args:
        row: durable_execution_groups row. Shape: ``sqlite3.Row``.

    Returns:
        ``ReaperFence`` when the Group has a claimed fence, or ``None`` when epoch is
        zero and no owner/expiry is stored.

    Raises:
        InvariantViolation if the three fence columns disagree or form a partial
        fence, which would mean the row bypassed the schema constraints.

    Example:
        After P3 claims ``group-1``, its row decodes the same owner and epoch required
        by the next observation write; a half-populated fence is rejected.
    """
    owner = _opt_text(row, "reaper_owner")
    epoch = _int(row, "reaper_epoch")
    expires = _opt_int(row, "reaper_lease_expires_at_us")
    if owner is None and epoch == 0 and expires is None:
        return None
    if owner is None or expires is None:
        raise InvariantViolation(
            f"execution group {row['execution_group_id']!r} stores half a reaper fence"
        )
    return ReaperFence(owner=owner, epoch=epoch, lease_expires_at_us=expires)


def to_execution_group(row: sqlite3.Row) -> ExecutionGroup:
    """Reconstruct an ExecutionGroup projection from its durable row.

    Args:
        row: Selected durable_execution_groups row. Shape: ``sqlite3.Row``.

    Returns:
        ``ExecutionGroup`` with stage, stop intent, observation evidence, lease/fence,
        retry instant and containment identity decoded to typed model values.

    Raises:
        ``InvariantViolation`` for inconsistent fence, observation or lifecycle
        fields. Invalid enum text raises ``ValueError``; malformed observation JSON
        or missing evidence fields propagate their decoding/key errors.

    Example:
        ``group-1`` after a stop timeout reconstructs UNKNOWN observation with its
        BACKEND_ERROR evidence and retry instant; it does not project the containment
        as empty.
    """
    evidence_json = _opt_text(row, "observation_evidence_json")
    if evidence_json is None:
        _require_absent(
            row,
            ("observation_digest", "observed_at_us"),
            f"unobserved execution group {row['execution_group_id']!r}",
        )
    observation = (
        None
        if evidence_json is None
        else GroupObservation(
            observation=Observation(_text(row, "observation")),
            evidence=to_observation_evidence(evidence_json),
            observed_at_us=_int(row, "observed_at_us"),
        )
    )
    stop_reason = _opt_text(row, "stop_reason_code")
    return ExecutionGroup(
        execution_group_id=_text(row, "execution_group_id"),
        attempt_id=_text(row, "attempt_id"),
        run_id=_text(row, "run_id"),
        host_instance_id=_text(row, "host_instance_id"),
        backend_kind=BackendKind(_text(row, "backend_kind")),
        containment_ref=_text(row, "containment_ref"),
        slot_id=_opt_text(row, "slot_id"),
        slot_generation=_int(row, "slot_generation"),
        stage=GroupStage(_text(row, "stage")),
        created_at_us=_int(row, "created_at_us"),
        tracking_at_us=_opt_int(row, "tracking_at_us"),
        reaped_at_us=_opt_int(row, "reaped_at_us"),
        desired_stop=DesiredStop(_text(row, "desired_stop")),
        grace_deadline_at_us=_opt_int(row, "grace_deadline_at_us"),
        stop_reason=None if stop_reason is None else StopReason(stop_reason),
        observation=observation,
        reaper=_to_reaper_fence(row),
        root_exit_code=_opt_int(row, "root_exit_code"),
        root_exited_at_us=_opt_int(row, "root_exited_at_us"),
        last_error_json=_text(row, "last_error_json"),
        retry_at_us=_opt_int(row, "retry_at_us"),
        updated_at_us=_int(row, "updated_at_us"),
    )


def to_wait(row: sqlite3.Row) -> Wait:
    """Reconstruct one Wait row and its optional resolution or withdrawal evidence.

    Args:
        row: Selected durable_waits row from the requested generation. Shape:
            ``sqlite3.Row``.

    Returns:
        Validated ``Wait`` with identity, condition, state, result reference and typed
        resolution/withdrawal fields.

    Raises:
        ``InvariantViolation`` when the persisted lifecycle is inconsistent, such as
        an OPEN Wait carrying a terminal resolution; invalid enum text raises
        ``ValueError``.

    Example:
        A chapter Agent's ``wait-child-a`` row decodes as OPEN before its child
        finishes and as RESOLVED with the terminal result after the child publishes.
    """
    state = WaitState(_text(row, "state"))
    resolution = None
    withdrawal = None
    if state is WaitState.OPEN:
        _require_absent(
            row,
            ("resolved_at_us", "resolution_kind", "resolution_json", "result_ref",
             "submission_source", "accepted_submission_id", "cancel_reason_code"),
            f"open wait {row['wait_id']!r}",
        )
    elif state is WaitState.CANCELLED:
        _require_absent(
            row,
            ("resolution_kind", "resolution_json", "result_ref", "submission_source",
             "accepted_submission_id"),
            f"withdrawn wait {row['wait_id']!r}",
        )
    if state is WaitState.RESOLVED:
        resolution = WaitResolution(
            kind=WaitResolutionKind(_text(row, "resolution_kind")),
            resolution_json=_text(row, "resolution_json"),
            result_ref=_text(row, "result_ref"),
            submission_source=WaitSubmissionSource(_text(row, "submission_source")),
            accepted_submission_id=_text(row, "accepted_submission_id"),
            resolved_at_us=_int(row, "resolved_at_us"),
        )
    elif state is WaitState.CANCELLED:
        withdrawal = WaitWithdrawal(
            reason=WaitCancelReason(_text(row, "cancel_reason_code")),
            resolved_at_us=_int(row, "resolved_at_us"),
        )
    return Wait(
        wait_id=_text(row, "wait_id"),
        waiter_run_id=_text(row, "waiter_run_id"),
        generation=_int(row, "generation"),
        participant_key=_text(row, "participant_key"),
        kind=WaitKind(_text(row, "kind")),
        condition_json=_text(row, "condition_json"),
        condition_digest=_text(row, "condition_digest"),
        target_run_id=_opt_text(row, "target_run_id"),
        deadline_at_us=_opt_int(row, "deadline_at_us"),
        state=state,
        created_at_us=_int(row, "created_at_us"),
        resolution=resolution,
        withdrawal=withdrawal,
    )


def to_ownership(row: sqlite3.Row) -> Ownership:
    """Reconstruct a parent-child Ownership edge and its release evidence.

    Args:
        row: Selected durable_ownership_edges row. Shape: ``sqlite3.Row``.

    Returns:
        Validated ``Ownership`` with owner/child identity and LIVE or RELEASED state.

    Raises:
        ``InvariantViolation`` when persisted release metadata conflicts with edge
        state. Malformed release JSON, missing required payload keys, and invalid
        enum text propagate as JSON, key, or value errors.

    Example:
        The ``owner-1`` to ``run-1`` edge decodes LIVE while the child is active; child
        terminalization produces a RELEASED projection while preserving the edge row.
    """
    evidence_json = _opt_text(row, "release_evidence_json")
    evidence = None
    if evidence_json is not None:
        payload = _payload(evidence_json)
        evidence = ReleaseEvidence(
            child_run_id=str(payload["child_run_id"]),
            terminal_version=int(payload["terminal_version"]),
            verdict=Verdict(str(payload["verdict"])),
            cancellation_id=(
                None
                if payload.get("cancellation_id") is None
                else str(payload["cancellation_id"])
            ),
        )
    return Ownership(
        owned_run_id=_text(row, "owned_run_id"),
        owner_run_id=_text(row, "owner_run_id"),
        state=OwnershipState(_text(row, "state")),
        created_at_us=_int(row, "created_at_us"),
        released_at_us=_opt_int(row, "released_at_us"),
        release_evidence=evidence,
    )


def to_cancellation_request(row: sqlite3.Row) -> CancellationRequest:
    """Reconstruct one caller's durable cancellation request receipt from its row.

    Args:
        row: Selected cancellation request row. Shape: ``sqlite3.Row``.

    Returns:
        ``CancellationRequest`` with requester, target, mode, requested deadline,
        cause and stable request/cancellation identities typed from storage.

    Raises:
        ``ValueError`` for unknown cancellation mode/disposition text, or
        ``InvariantViolation`` for malformed identity relationships.

    Example:
        DB08's operator request ``req-1`` decodes for target ``run-1`` with GRACEFUL
        mode and its original deadline; a replay reads the stored request unchanged.
    """
    return CancellationRequest(
        request_id=_text(row, "request_id"),
        request_digest=_text(row, "request_digest"),
        requested_by=_text(row, "requested_by"),
        target_run_id=_text(row, "target_run_id"),
        requested_mode=CancellationMode(_text(row, "requested_mode")),
        requested_deadline_at_us=_opt_int(row, "requested_deadline_at_us"),
        cause_json=_text(row, "cause_json"),
        cause_digest=_text(row, "cause_digest"),
        disposition=RequestDisposition(_text(row, "disposition")),
        cancellation_id=_opt_text(row, "cancellation_id"),
        created_at_us=_int(row, "created_at_us"),
    )


def to_cancellation(row: sqlite3.Row) -> Cancellation:
    """Reconstruct a durable Cancellation operation from its row.

    Args:
        row: Selected cancellation operation row. Shape: ``sqlite3.Row``.

    Returns:
        Typed ``Cancellation`` projection containing root target, effective stop
        requirement, lifecycle state and operation version.

    Raises:
        ``ValueError`` for unknown state/mode text, or ``InvariantViolation`` when
        operation stage, stop mode or identity fields violate the model.

    Example:
        The operation ``cancel-run-1`` created by DB08 decodes ACTIVE while its
        ``run-1`` member still needs cleanup; it is terminal only after all members
        complete.
    """
    return Cancellation(
        cancellation_id=_text(row, "cancellation_id"),
        target_run_id=_text(row, "target_run_id"),
        state=CancellationState(_text(row, "state")),
        root_mode=CancellationMode(_text(row, "root_mode")),
        root_grace_deadline_at_us=_opt_int(row, "root_grace_deadline_at_us"),
        primary_request_id=_text(row, "primary_request_id"),
        cause_json=_text(row, "cause_json"),
        cause_digest=_text(row, "cause_digest"),
        accepted_at_us=_int(row, "accepted_at_us"),
        updated_at_us=_int(row, "updated_at_us"),
        completed_at_us=_opt_int(row, "completed_at_us"),
        version=_int(row, "version"),
    )


def to_cancellation_member(row: sqlite3.Row) -> CancellationMember:
    """Reconstruct one Run's membership and cutoff execution in a cancellation scope.

    Args:
        row: Selected cancellation member row. Shape: ``sqlite3.Row``.

    Returns:
        ``CancellationMember`` with root/member ids, cutoff Attempt/Group, effective
        stop mode/deadline and member lifecycle state.

    Raises:
        ``InvariantViolation`` when cutoff identities or member state are malformed.
        Malformed completion-evidence JSON, missing required payload keys, or
        invalid enum text propagate as JSON, key, or value errors.

    Example:
        The member for ``run-1`` in ``cancel-run-1`` retains its original
        ``attempt-1``/``group-1`` cutoff even if a later execution could otherwise be
        claimed.
    """
    evidence_json = _opt_text(row, "completion_evidence_json")
    evidence = None
    if evidence_json is not None:
        payload = _payload(evidence_json)
        evidence = CompletionEvidence(
            run_id=str(payload["run_id"]),
            terminal_version=int(payload["terminal_version"]),
            verdict=Verdict(str(payload["verdict"])),
            reaped_group_ids=tuple(str(item) for item in payload.get("reaped_group_ids", [])),
        )
    return CancellationMember(
        cancellation_id=_text(row, "cancellation_id"),
        run_id=_text(row, "run_id"),
        depth=_int(row, "depth"),
        cutoff_attempt_id=_opt_text(row, "cutoff_attempt_id"),
        cutoff_execution_group_id=_opt_text(row, "cutoff_execution_group_id"),
        delegated_cancellation_id=_opt_text(row, "delegated_cancellation_id"),
        effective_mode=CancellationMode(_text(row, "effective_mode")),
        effective_grace_deadline_at_us=_opt_int(row, "effective_grace_deadline_at_us"),
        state=CancellationState(_text(row, "state")),
        completed_at_us=_opt_int(row, "completed_at_us"),
        completion_evidence=evidence,
        last_error_json=_text(row, "last_error_json"),
        last_evidence_json=_text(row, "last_evidence_json"),
        retry_at_us=_opt_int(row, "retry_at_us"),
        intervention_required=bool(_int(row, "intervention_required")),
    )


def to_reconciliation(row: sqlite3.Row) -> Reconciliation:
    """Reconstruct an uncertain-effect occurrence and optional typed resolution.

    Args:
        row: Selected row from the reconciliation query. Shape: ``sqlite3.Row``.

    Returns:
        ``Reconciliation`` with target identity, source Attempt, reason, session
        revision and resolution evidence rebuilt from its canonical JSON columns.

    Raises:
        ``InvariantViolation`` when persisted resolution fields do not satisfy the
        model. Malformed resolution JSON, missing required payload keys, and
        invalid enum text propagate as JSON, key, or value errors.

    Example:
        The DB10 ``run-1-recon`` row decodes OPEN for ``charge-42`` from
        ``attempt-1``; after a valid answer it includes EFFECT_NOT_OCCURRED evidence
        while preserving the original obligation identity.
    """
    resolution_kind = _opt_text(row, "resolution_kind")
    resolution = None
    if resolution_kind is not None:
        payload = _payload(_text(row, "resolution_json"))
        resolution = ReconciliationResolution(
            evidence=ResolutionEvidence(
                kind=ReconciliationResolutionKind(str(payload["kind"])),
                observed_target=str(payload["observed_target"]),
                detail=str(payload.get("detail", "")),
            ),
            resolution_json=_text(row, "resolution_json"),
            submitted_by=_text(row, "submitted_by"),
            resolved_at_us=_int(row, "resolved_at_us"),
        )
    return Reconciliation(
        reconciliation_id=_text(row, "reconciliation_id"),
        effect_intent_id=_text(row, "effect_intent_id"),
        run_id=_text(row, "run_id"),
        source_attempt_id=_text(row, "source_attempt_id"),
        target_kind=ReconciliationTargetKind(_text(row, "target_kind")),
        target_identity_json=_text(row, "target_identity_json"),
        target_identity_digest=_text(row, "target_identity_digest"),
        opened_at_session_revision=_int(row, "opened_at_session_revision"),
        state=ReconciliationState(_text(row, "state")),
        reason=ReconciliationReason(_text(row, "reason_code")),
        reason_ref=_text(row, "reason_ref"),
        evidence_json=_text(row, "evidence_json"),
        evidence_digest=_text(row, "evidence_digest"),
        created_at_us=_int(row, "created_at_us"),
        resolution=resolution,
        version=_int(row, "version"),
    )


def to_notification(row: sqlite3.Row) -> Notification:
    """Reconstruct one background completion notification from its durable row.

    Args:
        row: Selected durable_notifications row. Shape: ``sqlite3.Row``.

    Returns:
        ``Notification`` with source/recipient ids, terminal result reference, created
        order and PENDING/CONSUMED/SUPPRESSED state.

    Raises:
        ``InvariantViolation`` when state and consumption/suppression metadata
        disagree; unknown notification, verdict, state or suppression enum text
        raises ``ValueError``.

    Example:
        A completion notice sent by child ``run-1`` to ``owner-1`` remains PENDING
        until consumed; if the recipient is terminal first, it decodes SUPPRESSED.
    """
    reason = _opt_text(row, "suppression_reason_code")
    return Notification(
        notification_id=_text(row, "notification_id"),
        source_run_id=_text(row, "source_run_id"),
        recipient_run_id=_text(row, "recipient_run_id"),
        notification_type=NotificationType(_text(row, "notification_type")),
        source_terminal_version=_int(row, "source_terminal_version"),
        verdict=Verdict(_text(row, "verdict")),
        result_ref=_opt_text(row, "result_ref"),
        state=NotificationState(_text(row, "state")),
        created_order=_int(row, "created_order"),
        created_at_us=_int(row, "created_at_us"),
        consumed_at_us=_opt_int(row, "consumed_at_us"),
        suppressed_at_us=_opt_int(row, "suppressed_at_us"),
        suppression_reason=None if reason is None else SuppressionReason(reason),
        context_commit_ref=_opt_text(row, "context_commit_ref"),
    )


def to_event(row: sqlite3.Row) -> ControlEvent:
    """Reconstruct a typed control-plane audit event from its durable row.

    Args:
        row: Selected durable_control_events row. Shape: ``sqlite3.Row``.

    Returns:
        ``ControlEvent`` with typed event kind, aggregate ids/version, the stored
        canonical payload JSON text, and its persisted digest. This mapper does not
        decode the event payload.

    Raises:
        ``InvariantViolation`` when required event identities/digest are empty or
        aggregate version/time is not positive. Unknown event-type text raises
        ``ValueError``; a selected row missing a named column raises ``IndexError``.

    Example:
        The seal event for ``run-novel7-ch12-export`` decodes with its
        ``attempt-1`` identity and aggregate version after the same commit that stored
        the accepted outcome.
    """
    return ControlEvent(
        event_seq=_opt_int(row, "event_seq"),
        event_id=_text(row, "event_id"),
        event_type=EventType(_text(row, "event_type")),
        run_id=_text(row, "run_id"),
        attempt_id=_opt_text(row, "attempt_id"),
        execution_group_id=_opt_text(row, "execution_group_id"),
        cancellation_id=_opt_text(row, "cancellation_id"),
        aggregate_version=_int(row, "aggregate_version"),
        payload_json=_text(row, "payload_json"),
        payload_digest=_text(row, "payload_digest"),
        occurred_at_us=_int(row, "occurred_at_us"),
    )


def recovery_inputs(
    run_row: sqlite3.Row,
    *,
    outcome_kind: OutcomeKind,
    seal_reason: SealReason,
    handler_reported_uncertain_effect: bool,
    attempt_started_at_us: int | None,
    not_before_at_us: int | None,
) -> RecoveryInputs:
    """Build the recovery-policy input from the current Run row and seal facts.

    Args:
        run_row: ``durable_runs`` row supplying the creation-time policy and
            capability columns plus ``retry_budget_used``; this function does not
            read the Run's current stage or execution position.
        outcome_kind: Reported business/system outcome, for example
            ``OutcomeKind.FAILURE`` for a failed chapter Handler.
        seal_reason: Why the Attempt ended, such as
            ``SealReason.HANDLER_FAILURE`` for that Handler result.
        handler_reported_uncertain_effect: Whether the Handler itself reported an
            unknown side effect; the lost-Worker path passes ``False``.
        attempt_started_at_us: Persisted T2 start instant, or ``None`` if startup never
            completed; an accepted T2 might be ``5_000_000``.
        not_before_at_us: Proposed retry instant, such as ``5_500_000``, or ``None``
            when no retry instant was proposed.

    Returns:
        ``RecoveryInputs`` with ``policy``, ``contract``, ``retry_budget_used``,
        ``outcome_kind``, ``seal_reason``, ``handler_reported_uncertain_effect``,
        ``attempt_started_at_us`` and ``not_before_at_us`` for ``decide_recovery``;
        it is a decision input, not a decision.

    Example:
        ``recovery_inputs(run_row, outcome_kind=OutcomeKind.FAILURE,
        seal_reason=SealReason.HANDLER_FAILURE,
        handler_reported_uncertain_effect=False,
        attempt_started_at_us=5_000_000, not_before_at_us=5_500_000)`` carries
        ``run-1``'s persisted retry budget, policy and contract plus those seal facts;
        ``decide_recovery`` still decides whether ArrangeRetry is permitted.
    """
    return RecoveryInputs(
        policy=_to_policy(run_row),
        contract=_to_contract(run_row),
        retry_budget_used=_int(run_row, "retry_budget_used"),
        outcome_kind=outcome_kind,
        seal_reason=seal_reason,
        handler_reported_uncertain_effect=handler_reported_uncertain_effect,
        attempt_started_at_us=attempt_started_at_us,
        not_before_at_us=not_before_at_us,
    )
