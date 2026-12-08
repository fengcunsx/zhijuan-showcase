"""The TOOL Execution Adapter: one authorized Tool execution per Run.

Return mapping (``normalize``; AD01, AD10, R13):

=================================== ===============================================
Native result                       Outcome
=================================== ===============================================
``ToolResult(status="success")``    ``Succeeded`` — an empty result is a success
``ToolResult(status="failed")``     ``Failed`` with the result body the parent reads —
                                    only a result the runtime returned; a handler
                                    exception or an output-schema violation is
                                    raised (``handler_errors="raise"``), never
                                    folded into ``failed``
``ToolResult(status="denied")``     ``Failed`` — a typed refusal is the Tool's answer
``ToolResult(status="paused")``     ``Failed`` — an authorized execution may not ask
                                    for approval again; the parent decides
``ToolResult(status="cancelled")``  ``Cancelled``
anything else                       ``UnknownNativeResult`` (Worker exits, system seal)
``execute`` raises                  not normalized: system seal
                                    ``WORKER_EXITED_WITHOUT_OUTCOME``
=================================== ===============================================

``prepare`` checks the input digest, that the receipt is present, and that the
Run's ``authorization_ref`` is exactly the receipt's (AD07). It resolves no
Agent and touches no Tool: those happen in ``execute``, after the gate.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from agent.tools import ToolResult
from durable_control.adapters.contract import (
    AdapterPorts,
    AdapterRejected,
    Cancelled,
    ExecutionContext,
    Failed,
    NormalizedOutcome,
    OutcomeBody,
    Succeeded,
    UnknownNativeResult,
)
from durable_control.model.rejection import RejectionReason
from durable_control.model.enums import ReconciliationTargetKind, RunKind
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.ports import EffectTarget
from main_agent.durable_v2.contracts import TOOL_CONTRACT, TOOL_ID, TOOL_VERSION, tool_authorization_ref
from main_agent.handler_cores.tool import EarlierToolEffects, EffectJournal, restore_and_execute_tool


class ToolAgentResolver(Protocol):
    """Rebuild the parent Agent that owns a prepared Tool receipt.

    For the ``marker_write`` Tool child created by a chapter Run, resolving
    ``run-novel7-ch12`` restores the parent Agent's ToolView so the saved
    receipt is checked against the same Tool binding before execution.

    Example:
        A Tool child of the delegated chapter-research Run resolves its parent
        to that isolated SubAgent, preserving the Task's narrower Tool scope.
    """

    def resolve(self, parent_run_id: str) -> Any | Awaitable[Any]:
        """Return the parent Agent, rebuilt for this execution.

        Args:
            parent_run_id: Parent Agent Run that created the authorized
                receipt. Shape: ``str``; for a chapter-12 Tool child it is
                ``"run-novel7-ch12"``.

        Returns:
            Restored parent Agent directly or as an awaitable. Its current
            ToolView must contain the same binding identity captured by the
            receipt.

        Example:
            Resolving ``run-novel7-ch12`` returns the MainAgent whose
            ``marker_write`` binding issued the receipt; a child of a
            delegated Task instead resolves to that Task's isolated SubAgent.
        """
        ...


@dataclass(frozen=True, slots=True)
class PreparedTool:
    """The immutable snapshot one Tool execution runs from.

    Attributes:
        run_id: Durable Tool child Run ID. Shape: ``str``; for a child of
            chapter Run ``run-novel7-ch12`` it is the deterministic Tool Run ID.
        parent_run_id: Agent Run that owns the receipt's Tool binding. Shape:
            ``str``; example: ``"run-novel7-ch12"``.
        receipt: Durable authorization receipt produced by
            ``PreparedToolCall.to_durable_dict()``. Shape: ``Mapping[str, Any]``;
            it includes tool/capability identity, normalized arguments and
            digest, approval ID, assessment, and call context.

    Example:
        In the durable Tool path, ``prepare`` extracts this snapshot from the
        child's immutable input. For a chapter's ``marker_write`` call, the
        receipt retains the authorized marker argument and the parent Run ID;
        ``execute`` later restores that exact receipt.

    Args:
        run_id: ``str``; example: the deterministic child Run ID for the
            chapter-12 ``marker_write`` call.
        parent_run_id: ``str``; example: ``"run-novel7-ch12"``.
        receipt: ``Mapping[str, Any]``; example: the full serialized receipt
            returned by that authorized ``marker_write`` preparation.
    """

    run_id: str
    parent_run_id: str
    receipt: Mapping[str, Any]
    session_id: str = ""


class ToolAdapter:
    """Executes one authorized Tool receipt.

    Args:
        resolver: Reconstructs the Agent owning each prepared Tool receipt.
            Shape: ``ToolAgentResolver``.
        effect_journal: Optional journal that records whether a Tool effect
            started and how it finished. Shape: ``EffectJournal | None``; a
            pure/read Tool can omit it with ``None``.

    Example:
        The registered TOOL adapter uses the resolver to restore the chapter
        MainAgent before dispatching a persisted ``marker_write`` receipt. An
        effectful Tool can also receive its journal for uncertainty tracking.
    """

    kind = RunKind.TOOL
    adapter_id = TOOL_ID
    adapter_version = TOOL_VERSION
    contract = TOOL_CONTRACT
    transport_retry_limit = 0

    def __init__(self, resolver: ToolAgentResolver, effect_journal: EffectJournal | None = None,
                 *, retry_gate: EarlierToolEffects | None = None) -> None:
        """Bind the Adapter to its business dependencies.

        Args:
            resolver: Parent-Agent resolver. Shape: ``ToolAgentResolver``; it
                uses the parent Run ID stored in the Tool child input.
            effect_journal: Optional durable Tool-effect journal. Shape:
                ``EffectJournal | None``; ``None`` is appropriate when this
                Tool has no journaled external effect.
            retry_gate: Optional check of earlier writes to the same Session target.

        Returns:
            ``None``; stores the resolver and optional effect journal.

        Example:
            Production registration supplies the parent resolver; the test
            registry omits the optional effect journal, while
            ``tool_effect_target`` still identifies the marker-write effect if
            the Worker loses its outcome after the file write.
        """
        self._resolver = resolver
        self._journal = effect_journal
        self._retry_gate = retry_gate

    def prepare(self, context: ExecutionContext) -> PreparedTool:
        """Verify the fixed input and its authorization.

        Args:
            context: Claimed Tool Run's immutable basis. Shape:
                ``ExecutionContext``; its ``input_json`` contains the prepared
                receipt and ``parent_run_id="run-novel7-ch12"``.

        Returns:
            ``PreparedTool`` containing the child Run ID, parent Agent Run ID,
            and a copy of the authorized receipt mapping.

        Raises:
            AdapterRejected: If the input does not match its digest, lacks a
            receipt or parent, or the authorization reference is not the
            receipt's.

        Example:
            A chapter-12 Tool context with a mapping-valued receipt and matching
            receipt authorization returns ``PreparedTool``. Missing receipt or
            parent raises ``INPUT_MALFORMED``; a different authorization
            raises ``AUTHORIZATION_MISMATCH`` before resolving the Agent.
        """
        value = _input(context)
        receipt = value.get("prepared_tool")
        parent = value.get("parent_run_id")
        if not isinstance(receipt, Mapping) or not isinstance(parent, str) or not parent:
            raise AdapterRejected(RejectionReason.INPUT_MALFORMED, "tool input lacks its receipt or parent Run")
        if context.authorization_ref != tool_authorization_ref(receipt):
            raise AdapterRejected(RejectionReason.AUTHORIZATION_MISMATCH, "authorization does not match the prepared receipt")
        return PreparedTool(run_id=context.run_id, parent_run_id=parent, receipt=dict(receipt),
                            session_id=context.session_id)

    async def execute(self, prepared: PreparedTool, ports: AdapterPorts) -> ToolResult:
        """Rebuild the parent Agent and run the Tool once.

        Args:
            prepared: Snapshot returned by ``prepare``. Shape:
                ``PreparedTool``; its receipt is the exact authorized call to
                execute once.
            ports: Restricted adapter capabilities. Shape: ``AdapterPorts``;
                this Tool handler does not use them directly.

        Returns:
            Native ``ToolResult``. The authorized marker handler can return
            ``status="success"``; typed failure/denial remains a ToolResult
            and is mapped by ``normalize``.

        Raises:
            Exception: A handler exception or output-schema violation, so the
            Worker exits without an outcome and the host seals it (AD10).

        Example:
            Executing the prepared chapter Tool child restores its parent Agent
            and invokes ``marker_write`` from the receipt exactly once. Handler
            exceptions propagate so the Worker can seal without guessing an
            outcome.
        """
        del ports
        agent = self._resolver.resolve(prepared.parent_run_id)
        if inspect.isawaitable(agent):
            agent = await agent
        return await restore_and_execute_tool(
            agent,
            prepared.receipt,
            tool_run_id=prepared.run_id,
            effect_journal=self._journal,
            retry_gate=self._retry_gate,
            effect_session_id=prepared.session_id,
            handler_errors="raise",
        )

    def normalize(self, native: Any) -> NormalizedOutcome:
        """Map a Tool result onto the outcome union (table in the module doc).

        Args:
            native: Value returned by ``execute``. Shape: ``ToolResult``; for
                example, ``status="success"`` with the handler's result data.

        Returns:
            Closed durable outcome. A successful ToolResult becomes
            ``Succeeded``; failed, denied, or paused results become ``Failed``;
            cancellation becomes ``Cancelled``.

        Raises:
            UnknownNativeResult: For anything but a ``ToolResult``.

        Example:
            Normalizing a successful chapter marker ToolResult returns
            ``Succeeded`` with its canonical JSON body; a denied result returns
            ``Failed`` with the Tool's typed denial details.
        """
        if not isinstance(native, ToolResult):
            raise UnknownNativeResult(f"{type(native).__name__} is not a ToolResult")
        body = OutcomeBody(canonical_json(native.to_durable_dict()))
        if native.status == "success":
            return Succeeded(body)
        if native.status in ("failed", "denied", "paused"):
            return Failed(body)
        if native.status == "cancelled":
            return Cancelled("tool reported cancellation")
        raise UnknownNativeResult(f"tool status {native.status!r}")


def tool_effect_target(input_json: str) -> EffectTarget:
    """Name the Tool execution a lost Tool Run may have performed (ruling Q12).

    Args:
        input_json: Immutable Tool Run input containing the durable prepared
            receipt. Shape: JSON string; for example, the receipt identifies
            ``tool_name="marker_write"`` and its approval ID.

    Returns:
        ``EffectTarget`` of kind ``TOOL_EFFECT`` whose identity JSON contains
        the receipt's ``approval_id`` and Tool name. Reconciliation uses this
        stable identity to inspect the exact authorized Tool execution.

    Example:
        For a persisted ``marker_write`` receipt with approval ID
        ``approval-ch12-marker``, the returned target identifies that approval
        and Tool name; it does not include the Tool arguments as a new target.
    """
    receipt = dict(json.loads(input_json).get("prepared_tool") or {})
    return EffectTarget(
        target_kind=ReconciliationTargetKind.TOOL_EFFECT,
        identity_json=canonical_json(
            {
                "approval_id": receipt.get("approval_id"),
                "tool": receipt.get("tool_name") or receipt.get("name"),
            }
        ),
    )


def _input(context: ExecutionContext) -> dict[str, Any]:
    """Parse the Run input after checking it against its digest.

    Args:
        context: Fixed Tool execution basis containing the immutable child
            input and digest. Shape: ``ExecutionContext``; chapter 12's input
            names its prepared Tool receipt.

    Returns:
        Decoded input mapping. For a durable Tool child it contains
        ``prepared_tool`` as a mapping and ``parent_run_id`` as a non-empty
        string.

    Raises:
        AdapterRejected: If the digest differs or the input is not an object.

    Example:
        With the chapter-12 Tool child's matching digest, ``_input(context)``
        returns the receipt and parent Run ID. A digest mismatch or a JSON
        array raises ``AdapterRejected`` before execution.
    """
    if digest_of(context.input_json) != context.input_digest:
        raise AdapterRejected(RejectionReason.INPUT_DIGEST_MISMATCH, "input does not match its digest")
    value = json.loads(context.input_json)
    if not isinstance(value, dict):
        raise AdapterRejected(RejectionReason.INPUT_MALFORMED, "input is not an object")
    return value
