"""Atomically admit one detached Tool child and its parent journal receipt.

The caller is a currently running parent Agent Worker.  The receipt is the
only Tool input accepted here; child identity, ownership, binding, policy and
completion delivery are reconstructed from the trusted Worker fence and
registry.  The parent journal batch is appended in the same transaction as
the owned ``TOOL`` Run creation, so a detached launch cannot be acknowledged
without an admitted child (or vice versa).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import (
    AttemptStage,
)
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.persistence import internals
from durable_control.persistence.commands import append_journal_batch as journal_command
from durable_control.persistence.commands import create_run as create_run_command
from durable_control.persistence.commands.base import (
    CommandOutcome,
    record_submission,
    replayed_envelope,
)
from durable_control.persistence.commands.seal_attempt import WorkerAuthority
from durable_control.persistence.internals import WorkerFence
from durable_control.persistence.submission import (
    ContentDigest,
    Replay,
    SubmissionIdentity,
    classify_submission,
    require_exact_keys,
    require_int,
    require_str,
)
from durable_control.ports import FaultPoints, JournalPublisher, ContextAppender

COMMAND = "publish_background_tool"

# The production Tool Adapter is deliberately selected by this trusted
# control-plane path, never by a model-provided child command.  These values
# mirror ``main_agent.durable_v2.contracts`` while keeping durable_control
# independent of main_agent.
TOOL_ADAPTER_ID = "tool"
TOOL_ADAPTER_VERSION = "1"


@dataclass(frozen=True, slots=True)
class PublishBackgroundToolRequest:
    """Receipt and journal batch submitted by one parent Worker fence.

    Args:
        authority: Current parent Attempt fence.  It is rechecked inside the
            transaction before either child or journal write is accepted.
        receipt_json: Canonical prepared Tool receipt produced by the Agent
            runtime.  Its context must name the fenced parent and one call.
        batch_json: Canonical parent Agent journal batch containing the
            background acknowledgement.
    """

    authority: WorkerAuthority
    receipt_json: str
    batch_json: str


@dataclass(frozen=True, slots=True)
class PublishBackgroundToolResult:
    """Accepted detached child and journal sequence."""

    run_id: str
    seq: int
    outcome: CommandOutcome


@dataclass(frozen=True, slots=True)
class BackgroundToolChildPlan:
    """Trusted child identity and receipt-derived fields for the Worker port.

    The compound command validates the parent fence and receipt, then passes
    this typed plan to the Worker-owned factory.  Keeping request construction
    in that port prevents the persistence participant from becoming a second
    lifecycle admission surface while retaining one transaction for the child
    and parent acknowledgement.
    """

    run_id: str
    tool_call_id: str
    session_id: str
    input_json: str
    authorization_ref: str
    parent_run_id: str
    turn_id: str | None
    task_id: str | None


class BackgroundToolChildFactory(Protocol):
    """Worker-owned translation from a validated plan to a create request."""

    def __call__(
        self, plan: BackgroundToolChildPlan
    ) -> create_run_command.CreateRunRequest:
        """Build the trusted create request without changing the plan."""
        ...


def background_tool_run_id(parent_run_id: str, tool_call_id: str) -> str:
    """Derive the stable detached Tool child identity.

    The input is intentionally only the trusted parent Run ID and original
    ToolCall ID.  Receipt arguments, model text, and arbitrary child IDs do not
    participate in the Run identity; a changed receipt therefore conflicts at
    the existing ``create_run`` receipt rather than silently creating another
    background execution.
    """

    digest = digest_of(
        canonical_json(
            {"parent_run_id": parent_run_id, "tool_call_id": tool_call_id}
        )
    )
    return f"{parent_run_id}:background-tool:{digest[:24]}"


def open_publish_background_tool(
    database: ControlDatabase,
    request: PublishBackgroundToolRequest,
    *,
    publisher: JournalPublisher,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
    context_appender: ContextAppender | None = None,
    child_factory: BackgroundToolChildFactory,
) -> PublishBackgroundToolResult:
    """Commit the detached Tool child and parent journal batch atomically.

    The transaction owns the parent fence check, child admission, journal
    participant and submission receipt.  The Worker callback supplies the
    fixed Tool binding, bounded policy and NOTIFY delivery.  A replay returns
    the original child/sequence without invoking either nested participant.
    """

    return internals.commit(
        database,
        lambda connection: publish_background_tool_participant(
            connection,
            request,
            publisher=publisher,
            now_us=now_us,
            faults=faults,
            context_appender=context_appender,
            child_factory=child_factory,
        ),
    )


def publish_background_tool_participant(
    connection: sqlite3.Connection,
    request: PublishBackgroundToolRequest,
    *,
    publisher: JournalPublisher,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
    context_appender: ContextAppender | None = None,
    child_factory: BackgroundToolChildFactory,
) -> PublishBackgroundToolResult:
    """Join the caller transaction without opening or committing one.

    ``create_run_participant`` and ``append_journal_batch_participant`` are
    deliberately composed here, not their ``open_*`` wrappers.  Any failure
    in the fence, child admission, journal publisher or receipt write rolls
    back the complete detached launch.
    """

    receipt = _receipt(request.receipt_json)
    parent_run_id, tool_call_id = _receipt_identity(receipt, request.authority.fence)
    batch = _batch(request.batch_json, parent_run_id, tool_call_id)
    identity = SubmissionIdentity.of(COMMAND, parent_run_id, tool_call_id)
    content = ContentDigest.of(
        {
            "authority": asdict(request.authority),
            "receipt": receipt,
            "batch": batch,
        }
    )
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )

    parent, _ = internals.require_worker_fence(
        connection,
        request.authority.fence,
        allowed_stages=frozenset({AttemptStage.RUNNING}),
    )
    if str(parent["session_id"]) != str(receipt["context"]["session_id"]):
        raise PreconditionFailed("background Tool receipt belongs to another session")

    child_id = background_tool_run_id(parent_run_id, tool_call_id)
    child_input = canonical_json(
        {"parent_run_id": parent_run_id, "prepared_tool": receipt}
    )
    child_plan = BackgroundToolChildPlan(
        run_id=child_id,
        tool_call_id=tool_call_id,
        session_id=str(parent["session_id"]),
        input_json=child_input,
        authorization_ref=_tool_authorization_ref(receipt),
        parent_run_id=parent_run_id,
        turn_id=parent["turn_id"],
        task_id=parent["task_id"],
    )
    child = child_factory(child_plan)
    faults.check(f"{COMMAND}.create_child")
    create_run_command.create_run_participant(
        connection, child, now_us=now_us, faults=faults
    )

    journal = journal_command.JournalSubmission(
        request.authority.fence,
        int(batch["seq"]),
        canonical_json(batch),
    )
    faults.check(f"{COMMAND}.append_journal")
    journal_command.append_journal_batch_participant(
        connection,
        publisher,
        request=journal,
        now_us=now_us,
        faults=faults,
        context_appender=context_appender,
    )

    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = PublishBackgroundToolResult(child_id, int(batch["seq"]), CommandOutcome.applied(activity))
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


def _receipt(raw: str) -> dict[str, Any]:
    """Decode and require the stable fields of a prepared Tool receipt."""

    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as error:
        raise PreconditionFailed("background Tool receipt is not valid JSON") from error
    if not isinstance(value, dict):
        raise PreconditionFailed("background Tool receipt must be an object")
    required = {
        "schema_version",
        "tool_name",
        "capability_id",
        "arguments",
        "arguments_digest",
        "approval_id",
        "assessment",
        "context",
        "delivery",
    }
    if not required <= value.keys():
        missing = sorted(required - value.keys())
        raise PreconditionFailed(f"background Tool receipt lacks fields: {missing}")
    if value["schema_version"] != 1 or not isinstance(value["context"], dict):
        raise PreconditionFailed("background Tool receipt schema is unsupported")
    if not isinstance(value["arguments"], dict) or not isinstance(value["assessment"], dict):
        raise PreconditionFailed("background Tool receipt arguments/assessment are malformed")
    if value["delivery"] != "background":
        raise PreconditionFailed("background Tool receipt must select background delivery")
    context = value["context"]
    if not isinstance(context.get("run_id"), str) or not isinstance(
        context.get("tool_call_id"), str
    ) or not isinstance(context.get("session_id"), str):
        raise PreconditionFailed("background Tool receipt context is malformed")
    return value


def _receipt_identity(receipt: Mapping[str, Any], fence: WorkerFence) -> tuple[str, str]:
    context = receipt["context"]
    parent = context.get("run_id")
    call_id = context.get("tool_call_id")
    if not isinstance(parent, str) or not parent or parent != fence.run_id:
        raise PreconditionFailed("background Tool receipt is not owned by this parent Run")
    if not isinstance(call_id, str) or not call_id:
        raise PreconditionFailed("background Tool receipt lacks its ToolCall ID")
    return parent, call_id


def _batch(raw: str, parent_run_id: str, tool_call_id: str) -> dict[str, Any]:
    """Decode and bind the parent's staged acknowledgement to this call.

    The journal state stores ``tool_calls`` as content-addressed record IDs;
    the records list carries the actual call log body.  The tool-role message
    carries the same call ID independently.  Requiring both links prevents a
    caller from pairing a valid receipt with an acknowledgement for another
    call, while still accepting the direct mapping shape used by small ports.
    """

    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as error:
        raise PreconditionFailed("background Tool journal batch is not valid JSON") from error
    if not isinstance(value, dict) or value.get("run_id") != parent_run_id:
        raise PreconditionFailed("background Tool journal batch belongs to another Run")
    seq = value.get("seq")
    if type(seq) is not int or seq <= 0:
        raise PreconditionFailed("background Tool journal batch has an invalid sequence")
    state = value.get("state")
    records = value.get("records")
    if not isinstance(state, dict) or not isinstance(records, list):
        raise PreconditionFailed("background Tool journal batch lacks durable acknowledgement state")

    expected_child = background_tool_run_id(parent_run_id, tool_call_id)
    state_calls = state.get("tool_calls")
    if not isinstance(state_calls, list) or not state_calls:
        raise PreconditionFailed("background Tool journal batch lacks its Tool call state")
    latest = state_calls[-1]
    call_record: Mapping[str, Any] | None = None
    if isinstance(latest, dict):
        call_record = latest
    elif isinstance(latest, str):
        matches = [
            item.get("body")
            for item in records
            if isinstance(item, dict)
            and item.get("record_id") == latest
            and isinstance(item.get("body"), dict)
        ]
        if len(matches) == 1:
            call_record = matches[0]
    if call_record is None or call_record.get("id") != tool_call_id:
        raise PreconditionFailed("background Tool journal state does not identify its Tool call")
    if call_record.get("background_run_id") != expected_child:
        raise PreconditionFailed("background Tool journal state names the wrong child Run")

    message_matches = [
        item
        for item in records
        if isinstance(item, dict)
        and item.get("kind") == "tool"
        and isinstance(item.get("body"), dict)
        and item["body"].get("role") == "tool"
        and item["body"].get("tool_call_id") == tool_call_id
    ]
    if len(message_matches) != 1:
        raise PreconditionFailed("background Tool journal batch lacks its matching Tool message")
    content = message_matches[0]["body"].get("content")
    if not isinstance(content, str):
        raise PreconditionFailed("background Tool message content is malformed")
    try:
        result = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise PreconditionFailed("background Tool message content is not valid JSON") from error
    if not isinstance(result, dict) or result.get("status") != "success":
        raise PreconditionFailed("background Tool acknowledgement is not successful")
    data = result.get("data")
    if (
        not isinstance(data, dict)
        or set(data) != {"status", "run_id"}
        or data.get("status") != "accepted"
        or data.get("run_id") != expected_child
    ):
        raise PreconditionFailed("background Tool acknowledgement names the wrong child Run")
    return value


def _tool_authorization_ref(receipt: Mapping[str, Any]) -> str:
    return "tool-receipt:" + digest_of(canonical_json(dict(receipt)))


def _encode_result(result: PublishBackgroundToolResult) -> dict[str, object]:
    return {
        "run_id": result.run_id,
        "seq": result.seq,
    }


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> PublishBackgroundToolResult:
    context = f"{COMMAND} receipt"
    require_exact_keys(payload, expected=frozenset({"run_id", "seq"}), context=context)
    return PublishBackgroundToolResult(
        run_id=require_str(payload, "run_id", context=context),
        seq=require_int(payload, "seq", context=context),
        outcome=outcome,
    )
