"""Runtime-agnostic core of an authorized Tool execution.

Used by the ``durable_control`` Tool Adapter (goal section 4.7). It knows nothing about
Runs, Attempts, outcomes or result stores: it restores an authorized receipt
against the owning Agent's current ToolView, marks the optional effect journal
around the call, and returns the Tool's own result.

A raised Tool handler propagates by default, so the Worker exits without an
outcome and the system seals it (core model 17.6, AD10).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Protocol

from agent.tools import PreparedToolCall, ToolResult
from main_agent.continuation_models import ExecutionState


class EffectJournal(Protocol):
    """Protocol for the durable journal operations needed around a prepared Tool effect.

    The core checks a record before execution, moves an authorized record to
    ``EXECUTION_STARTED``, then records the returned Tool outcome. A handler
    exception propagates before the finished transition, leaving a started record
    for recovery to classify as uncertain rather than replaying blindly.

    Example:
        ``ToolEffectJournal`` satisfies this protocol when a durable chapter-write receipt is authorized and executed."""

    def get(self, execution_id: str) -> Any:
        """Load the journal record associated with one approved Tool execution.

        Args:
            execution_id: Stable effect-journal ID from the prepared receipt, such as ``"exec-ch12-4"``.

        Returns:
            ``ExecutionRecord`` with current lifecycle state, version, owner IDs, and
            outcome mapping. The Tool core uses ``state`` to decide whether a start or
            finish transition applies.

        Raises:
            KeyError: No journal row exists for this execution ID.

        Example:
            ``record = journal.get("exec-ch12-4")`` returns an ``AUTHORIZED`` record before the chapter tool handler starts."""
        ...

    def mark_started(self, execution_id: str) -> Any:
        """Record the start of an already authorized Tool effect.

        Args:
            execution_id: Authorized effect record to transition, such as ``"exec-ch12-4"``.

        Returns:
            Updated ``ExecutionRecord`` in ``EXECUTION_STARTED`` with its journal
            version incremented once.

        Raises:
            KeyError: The execution ID is absent.
            RevisionConflict: The row is not ``AUTHORIZED`` or its compare-and-swap
                loses a concurrent state/version update.

        Example:
            ``started = journal.mark_started("exec-ch12-4")`` records the boundary immediately before running the approved chapter-save handler."""
        ...

    def mark_finished(
        self, execution_id: str, *, succeeded: bool, outcome: Mapping[str, Any]
    ) -> Any:
        """Persist the outcome after an execution-started Tool handler returns.

        Args:
            execution_id: Effect row currently in ``EXECUTION_STARTED``.
            succeeded: Whether the returned ToolResult status is ``"success"``.
            outcome: Diagnostic mapping containing the Tool status, optional error
                code, and owning Tool Run ID.

        Returns:
            Updated ``ExecutionRecord`` transitioned to ``COMPLETED`` when succeeded
            or ``FAILED`` otherwise, with the outcome merged into its journal data.

        Raises:
            KeyError: The execution ID is absent.
            RevisionConflict: The row is not ``EXECUTION_STARTED`` or its
                compare-and-swap loses a concurrent update.

        Example:
            ``finished = journal.mark_finished("exec-ch12-4", succeeded=True, outcome={"tool_status": "success", "error_code": None, "tool_run_id": "tool-run-ch12-4"})`` records the completed chapter write receipt."""
        ...


class EarlierToolEffects(Protocol):
    """Check overlapping effects before an authorized Tool enters its handler."""

    def check(self, prepared: PreparedToolCall, *, session_id: str,
              durable_run_id: str | None = None) -> ToolResult | None: ...


async def restore_and_execute_tool(
    agent: Any,
    raw_receipt: Mapping[str, Any],
    *,
    tool_run_id: str,
    effect_journal: EffectJournal | None = None,
    retry_gate: EarlierToolEffects | None = None,
    effect_session_id: str | None = None,
    handler_errors: Literal["capture", "raise"] = "raise",
) -> ToolResult:
    """Restore a host-authorized Tool receipt against the current view, execute it, and update its optional effect journal.

    Receipt restoration is checked against the Agent's current ToolView before
    handler execution. If the matching journal row is ``AUTHORIZED``, the core
    marks it started before the call. A returned result advances a started row to
    completed/failed; a handler exception propagates and leaves the row started so
    the durable layer can reconcile an uncertain effect instead of replaying it.

    Args:
        agent: Reconstructed owning Agent exposing ``runner_tool_view`` and its
            ``ToolRuntime``.
        raw_receipt: Serialized prepared receipt previously approved by the host.
        tool_run_id: Durable Tool child Run ID recorded in the terminal outcome.
        effect_journal: Optional journal for authorized effect lifecycle tracking.
        retry_gate: Optional check for unresolved work on the same target.
        effect_session_id: Host Session for tools delegated to a SubAgent.
        handler_errors: ``"raise"`` propagates handler exceptions (durable default);
            ``"capture"`` asks ``execute_prepared`` to return a typed failed result.

    Returns:
        The ToolRuntime's ``ToolResult`` unchanged, including status and data/error
        details. A successful chapter artifact publish remains a success result with
        its artifact information intact.

    Raises:
        Exception: Receipt restoration, view validation, journal transitions, or
            handler errors in ``"raise"`` mode propagate to the durable caller.

    Example:
        ``result = await restore_and_execute_tool(agent, authorized_receipt, tool_run_id="tool-run-ch12-4", effect_journal=journal, handler_errors="raise")`` restores the exact approved ``fs.write`` call; if its handler raises, the journal remains ``EXECUTION_STARTED`` for recovery."""
    view = agent.runner_tool_view()
    prepared = agent.tool_runtime.restore_prepared(view, raw_receipt)
    if retry_gate is not None:
        prior = retry_gate.check(prepared, session_id=effect_session_id or prepared.context.session_id,
                                 durable_run_id=tool_run_id)
        if prior is not None:
            return prior
    execution_id = prepared.approval_id
    record = _journal_record(effect_journal, execution_id)
    if effect_journal is not None and record is not None and record.state == ExecutionState.AUTHORIZED:
        effect_journal.mark_started(execution_id)
    result = await agent.tool_runtime.execute_prepared(
        prepared, offload_sync=True, handler_errors=handler_errors
    )
    record = _journal_record(effect_journal, execution_id)
    if (
        effect_journal is not None
        and record is not None
        and record.state == ExecutionState.EXECUTION_STARTED
    ):
        effect_journal.mark_finished(
            execution_id,
            succeeded=result.status == "success",
            outcome={
                "tool_status": result.status,
                "error_code": result.error_code,
                "tool_run_id": tool_run_id,
            },
        )
    return result


def _journal_record(journal: EffectJournal | None, execution_id: str) -> Any:
    """Return a journal row when the optional journal contains the requested execution.

    Args:
        journal: Effect journal, or ``None`` when this Tool execution has no
            journal tracking.
        execution_id: Execution identity from the prepared receipt.

    Returns:
        The journal's ``ExecutionRecord`` when found; otherwise ``None`` for an
        absent journal or a journal ``KeyError``.

    Example:
        ``_journal_record(journal, "exec-ch12-4")`` lets the Tool core inspect whether that chapter effect is authorized before starting it."""
    if journal is None:
        return None
    try:
        return journal.get(execution_id)
    except KeyError:
        return None
