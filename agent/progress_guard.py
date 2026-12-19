"""Deterministic, run-local progress signals; no storage or product dependencies."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from typing import Any, Literal, Protocol

from agent.hooks import Directive, HookCtx, HookRegistry
from agent.tools import ToolBinding, ToolResult, ToolView
from agent.tool_arguments import normalize_arguments
from agent.decision_requests import CHAPTER_REVIEW_DECISION_ROUNDS, PENDING_DECISIONS_PREFIX, chapter_review_context
from agent.execution.errors import ErrorKind
from agent.run_state import RuntimeSuspension, content_digest


PROGRESS_STOP_OUTPUT = "progress_stop"
StrongProgressRule = Literal["repeated_call", "repeated_error", "repeated_result"]


class ProgressSignalSource(Protocol):
    """Optional host progress port, independent of Session storage.

        A changed revision means progress. The host owns reading and consistency;
        the guard neither writes storage nor opens a transaction.

    Example:
        ``item = ProgressSignalSource()``
    """

    def progress_revision(self) -> str | int:
        """Return a stable host revision that changes only after actual progress.

        Returns:
            Revision as ``str | int``, e.g. ``"tcjbf-ch12-v4"``. An unchanged
            value means no durable progress was observed.

        Example:
            The host returns ``"tcjbf-v4"`` across read-only searches, then
            ``"tcjbf-v5"`` after a committed chapter fact."""
        ...


@dataclass(frozen=True)
class ProgressGuardConfig:
    """Configure repetition detection, bounded history, and read-only hint thresholds.

    A strong notice counts completed calls only; successful polls contribute
    only to the weak hint threshold. All values must be positive and the strong
    threshold must fit inside the history window.

    Attributes:
        strong_threshold: Repeated-signal count, such as ``3`` matching searches.
        window_size: Maximum observations retained, such as ``12`` calls.
        weak_threshold: Read/poll count before a hint, such as ``12``.

    Example:
        ``ProgressGuardConfig(strong_threshold=3, window_size=12, weak_threshold=12)``
        notices three repeated calls while retaining at most twelve observations.

    Args:
        strong_threshold: Repeated-signal count, e.g. ``3``.
        window_size: Bounded observation count, e.g. ``12``.
        weak_threshold: Hint-only read/poll count, e.g. ``12``."""

    strong_threshold: int = 3
    window_size: int = 12
    weak_threshold: int = 12

    def __post_init__(self) -> None:
        """Validate positive thresholds and require the strong threshold to fit the window.

        Raises:
            ValueError: If any value is below one or ``strong_threshold`` is
                greater than ``window_size``.

        Returns:
            ``None`` when valid; no run state is changed.

        Example:
            ``ProgressGuardConfig(strong_threshold=3, window_size=12, weak_threshold=12)``
            passes; a threshold of 13 with a window of 12 raises ``ValueError``."""
        if min(self.strong_threshold, self.window_size, self.weak_threshold) < 1:
            raise ValueError("progress thresholds must be positive")
        if self.strong_threshold > self.window_size:
            raise ValueError("strong threshold must fit inside the window")


@dataclass(frozen=True)
class ProgressObservation:
    """Store a digest-only observation of one completed logical tool call.

    Raw arguments and results are intentionally excluded from this continuation
    record so story text is not persisted in repetition state.

    Attributes:
        tool: Logical binding name, e.g. ``"memory.graph.search"``.
        arguments: Canonical-argument digest, a lowercase 64-character SHA-256.
        result: Model-visible result digest in the same 64-character shape.
        error: Error code such as ``"timeout"``, or ``None`` on success.

    Example:
        ``ProgressObservation("memory.graph.search", "a" * 64, "b" * 64, None)``
        records a successful search without storing its query or result text.

    Args:
        tool: Resolved logical tool name, e.g. ``"memory.graph.search"``.
        arguments: Canonical input digest, e.g. ``"a" * 64``.
        result: Visible result digest, e.g. ``"b" * 64``.
        error: Failure code or ``None``."""

    tool: str
    arguments: str
    result: str
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the digest-only observation for a run checkpoint.

        Returns:
            Mapping with exactly ``tool``, ``arguments``, ``result``, and
            ``error``. A search observation has the shape
            ``{"tool": "memory.graph.search", "arguments": "<64-char digest>", "result": "<64-char digest>", "error": None}``.

        Example:
            ``observation.to_dict()`` creates the record stored in
            ``ProgressGuardState.history`` during checkpoint serialization."""
        return dict(tool=self.tool, arguments=self.arguments, result=self.result, error=self.error)


@dataclass(frozen=True)
class ProgressStopEvidence:
    """Describe one strong match using the triggering tool result's metadata.

    Attributes:
        rule: The first rule that matched in the guard's existing priority order.
        tool_name: The logical tool of the triggering observation. An error
            streak can span several tools.
        match_count: Matching entries in the window or the current error streak.
        tool_status: Status of the observed ToolResult. For a background launch
            this describes the acknowledgement.
        tool_domain_status: Bounded business status, such as ``"accepted"``.
        error_code: Code on the triggering ToolResult, if supplied.
        error_kind: Repair guidance on that ToolResult, if supplied.
    """

    rule: StrongProgressRule
    tool_name: str
    match_count: int
    tool_status: str
    tool_domain_status: str | None
    error_code: str | None
    error_kind: ErrorKind | None

    def notice(self) -> str:
        """Return the strategy hint's reason without exposing tool inputs or results."""
        if self.rule == "repeated_call":
            return f"Repeated call to {self.tool_name} with identical arguments"
        if self.rule == "repeated_error":
            return f"Repeated error code {self.error_code} from {self.tool_name}"
        return f"Repeated identical result from {self.tool_name}"

    def to_dict(self) -> dict[str, Any]:
        """Return the same JSON-compatible fields for recovery and failure reporting."""
        return asdict(self)


@dataclass
class ProgressGuardState:
    """Hold the bounded repetition and notice state for one Agent continuation.

    This runner-owned state is excluded from model-visible domain memory. A
    strong notice must reach a model request before a later repeated signal can
    escalate to ``no_progress``.

    Attributes:
        history: Recent digest observations, bounded by the config window.
        last_error: Last error code or ``None`` after success.
        error_streak: Consecutive occurrences of the same error.
        weak_streak: Successful reads/polls since meaningful progress.
        strong_notice: Whether a strong notice is pending or already visible.
        notice_delivered: Whether a model request carried that notice.
        fail_pending: Whether another strong signal can fail at the next boundary.
        revision: Last host revision, e.g. ``"tcjbf-v4"``.
        stop_evidence: First match that set the pending failure, if recorded.

    Example:
        ``ProgressGuardState(history=[ProgressObservation("memory.graph.search", "a" * 64, "b" * 64, None)], weak_streak=1, revision="tcjbf-v4")``
        represents one read-only search in the current run.

    Args:
        history: Bounded digest observations, e.g. one search record.
        last_error: Current error code or ``None``.
        error_streak: Matching consecutive error count, e.g. ``2``.
        weak_streak: Read/poll count, e.g. ``1``.
        strong_notice: Whether the guard has raised a repetition notice.
        notice_delivered: Whether the model has seen that notice.
        fail_pending: Whether a later repeated signal can escalate.
        revision: Last host progress revision, or ``None`` before sampling."""

    history: list[ProgressObservation] = field(default_factory=list)
    last_error: str | None = None
    error_streak: int = 0
    weak_streak: int = 0
    notice_key: str | None = None
    delivered_keys: tuple[str, ...] = ()
    strong_notice: bool = False
    notice_delivered: bool = False
    fail_pending: bool = False
    revision: str | int | None = None
    pending_request_ids: list[str] = field(default_factory=list)
    pending_rounds: int = 0
    stop_evidence: ProgressStopEvidence | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize bounded continuation fields without exposing raw call contents.

        Returns:
            JSON-compatible mapping containing history records, streaks,
            notice flags, and revision. After one search, ``history`` contains
            a record with ``tool="memory.graph.search"`` and digest fields.

        Example:
            ``checkpoint_fields = guard_state.to_dict()`` saves the continuation
            state alongside the Agent checkpoint."""
        payload: dict[str, Any] = dict(
            history=[item.to_dict() for item in self.history],
            last_error=self.last_error, error_streak=self.error_streak,
            weak_streak=self.weak_streak, strong_notice=self.strong_notice,
            notice_delivered=self.notice_delivered, fail_pending=self.fail_pending,
            revision=self.revision,
        )
        if self.notice_key:
            payload["notice_key"] = self.notice_key
            payload["delivered_keys"] = list(self.delivered_keys)
        if self.pending_request_ids:
            payload.update(pending_request_ids=list(self.pending_request_ids), pending_rounds=self.pending_rounds)
        if self.stop_evidence is not None:
            payload["stop_evidence"] = self.stop_evidence.to_dict()
        return payload

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ProgressGuardState:
        """Restore guard continuation from a serialized run checkpoint.

        Missing optional fields receive initial values for compatibility with
        checkpoints written before the guard was enabled.

        Args:
            value: Mapping produced by ``to_dict``, such as one search
                observation plus ``weak_streak=1`` and ``revision="tcjbf-v4"``.

        Returns:
            Mutable ``ProgressGuardState`` with restored observations and
            counters; an absent ``strong_notice`` defaults to ``False``.

        Example:
            ``restored = ProgressGuardState.from_dict(checkpoint_fields)``
            resumes tracking with the same bounded search history."""
        evidence = value.get("stop_evidence")
        return cls(history=[ProgressObservation(**item) for item in value.get("history", ())],
                   last_error=value.get("last_error"), error_streak=int(value.get("error_streak", 0)),
                   weak_streak=int(value.get("weak_streak", 0)),
                   notice_key=value.get("notice_key"),
                   delivered_keys=tuple(value.get("delivered_keys", ())),
                   strong_notice=bool(value.get("strong_notice", False)),
                   notice_delivered=bool(value.get("notice_delivered", False)),
                   fail_pending=bool(value.get("fail_pending", False)), revision=value.get("revision"),
                   pending_request_ids=list(value.get('pending_request_ids', [])), pending_rounds=int(value.get('pending_rounds', 0)),
                   stop_evidence=ProgressStopEvidence(**evidence) if evidence is not None else None)


def _digest(value: Any) -> str:
    """Hash deterministic JSON for canonical tool arguments or visible results.

    Args:
        value: JSON-compatible input such as ``{"query": "林弦", "limit": 3}``.

    Returns:
        Lowercase 64-character SHA-256 ``str``; dictionary key order does not
        change the digest.

    Example:
        ``argument_hash = _digest({"query": "林弦", "limit": 3})`` gives a
        stable identity for repeated searches with the same filters."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"),
                             default=lambda item: dict(item) if isinstance(item, Mapping) else str(item)).encode()).hexdigest()


def _logical_call(name: str, arguments: Any) -> tuple[str, Any]:
    """Unwrap a gateway envelope into the capability name and nested arguments.

    Args:
        name: Surface tool name, e.g. ``"tool.invoke"``.
        arguments: Decoded or JSON gateway payload, e.g.
            ``{"capability_id": "memory.graph.search", "arguments": {"query": "林弦"}}``.

    Returns:
        ``(logical_name, arguments)``; the gateway sample becomes
        ``("memory.graph.search", {"query": "林弦"})``.

    Example:
        ``logical = _logical_call("tool.invoke", {"capability_id": "memory.graph.search", "arguments": {"query": "林弦"}})``
        removes wrapper-only fields before repetition comparison."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass
    if name == "tool.invoke" and isinstance(arguments, Mapping):
        inner = arguments
        # Observe the same uniquely recoverable wrapper shapes the gateway
        # repairs, without duplicating its validation or authorization.
        nested = inner.get("arguments")
        if (
            "capability_id" not in inner
            and isinstance(nested, Mapping)
            and "capability_id" in nested
        ):
            inner = nested
        return str(inner.get("capability_id", name)), inner.get("arguments", {})
    return name, dict(arguments) if isinstance(arguments, Mapping) else arguments


def _logical_binding(name: str, logical_name: str, view: ToolView | None) -> ToolBinding | None:
    """Find the active ToolBinding for a resolved logical capability.

    Args:
        name: Surface tool name, e.g. ``"tool.invoke"``.
        logical_name: Inner capability ID, e.g. ``"memory.graph.search"``.
        view: Active ``ToolView``, or ``None`` when tool metadata is unavailable.

    Returns:
        Matching ``ToolBinding`` or ``None`` if the view/binding is absent.

    Example:
        ``binding = _logical_binding("tool.invoke", "memory.graph.search", tool_view)``
        finds the schema and policy for the delegated search."""
    if view is None:
        return None
    if name == "tool.invoke":
        return next((item for item in view.bindings_by_name.values()
                     if item.capability_id == logical_name), None)
    return view.binding(logical_name)


def _canonical_arguments(name: str, logical_name: str, arguments: Any,
                         view: ToolView | None) -> Any:
    """Normalize logical arguments with the exposed binding schema when possible.

    Input is not mutated. A missing binding or schema validation failure keeps
    the original value so observing a tool call cannot create a second failure.

    Args:
        name: Surface call name, e.g. ``"tool.invoke"``.
        logical_name: Resolved capability ID, e.g. ``"memory.graph.search"``.
        arguments: Search arguments, e.g. ``{"query": "林弦", "limit": "3"}``.
        view: Active tool view carrying the search input schema.

    Returns:
        Schema-normalized arguments, e.g. ``{"query": "林弦", "limit": 3}``,
        or the original value when no safe normalization applies.

    Example:
        ``canonical = _canonical_arguments("tool.invoke", "memory.graph.search", {"query": "林弦", "limit": "3"}, tool_view)``
        aligns gateway input with the direct capability's repetition key."""
    binding = _logical_binding(name, logical_name, view)
    if binding is None or not isinstance(arguments, Mapping):
        return arguments
    try:
        return normalize_arguments(dict(arguments), binding.definition.input_schema).arguments
    except ValueError:
        # A broken definition is already a classified Tool failure. Preserve its
        # raw identity instead of turning observation into a second host failure.
        return arguments


def is_successful_poll(name: str, arguments: Any, result: ToolResult, view: ToolView) -> bool:
    """Check whether a completed success belongs to a policy-declared poll binding.

    Args:
        name: Surface call name, e.g. ``"wait_for_child"`` or ``"tool.invoke"``.
        arguments: Tool payload used to resolve a gateway capability.
        result: Completed ``ToolResult`` from the Agent runner.
        view: Current ``ToolView`` with binding policy metadata.

    Returns:
        ``True`` only for status ``"success"`` and ``progress_role="poll"``;
        failed, denied, and cancelled calls return ``False``.

    Example:
        A successful child-status poll increments only the weak hint counter;
        a timed-out poll remains strong-signal evidence."""
    logical_name, _ = _logical_call(name, arguments)
    binding = _logical_binding(name, logical_name, view)
    return result.status == "success" and binding is not None and binding.policy.progress_role == "poll"


def classify_call(name: str, arguments: Any, result: ToolResult,
                  view: ToolView | None = None) -> ProgressObservation:
    """Project one direct or gateway result into a digest-only observation.

    Args:
        name: Surface name, such as ``"tool.invoke"``.
        arguments: Payload, e.g. ``{"capability_id": "memory.graph.search", "arguments": {"query": "林弦"}}``.
        result: Completed ``ToolResult`` whose visible content is hashed.
        view: Optional current tool view for schema normalization.

    Returns:
        ``ProgressObservation`` with logical tool name, argument/result digests,
        and error code; a successful nested search has tool
        ``"memory.graph.search"`` and error ``None``.

    Example:
        ``observation = classify_call("tool.invoke", gateway_payload, search_result, tool_view)``
        stores the logical identity without storing the query or response."""
    logical_name, arguments = _logical_call(name, arguments)
    canonical = _canonical_arguments(name, logical_name, arguments, view)
    return ProgressObservation(logical_name, _digest(canonical), _digest(result.to_dict()), result.error_code)


def has_progress(result: ToolResult) -> bool:
    """Check whether a result includes an applied effect beyond read/metadata.

    Args:
        result: Completed tool result, e.g. an entity rename with
            ``effects_applied={"graph"}``.

    Returns:
        ``True`` when any effect is neither ``"metadata"`` nor ``"read"``;
        otherwise ``False``.

    Example:
        ``has_progress(rename_result)`` is true for the ``林玄`` to ``林弦``
        graph update and false for a successful read-only search."""
    return bool(set(result.effects_applied) - {"metadata", "read"})


def _strong_signal(
    state: ProgressGuardState, config: ProgressGuardConfig, result: ToolResult,
) -> ProgressStopEvidence | None:
    """Find the highest-priority strong rule for the latest ordinary observation.

    Args:
        state: State with the triggering observation already appended and the
            error streak updated.
        config: Threshold for a strong match in the bounded history or error streak.
        result: ToolResult that produced the latest observation.

    Returns:
        Evidence only when the complete observation recurs in the bounded history.
    """
    current = state.history[-1]
    rule: StrongProgressRule
    count = sum(item == current for item in state.history)
    if count < config.strong_threshold:
        return None
    rule = "repeated_error" if current.error else "repeated_call"
    domain_status = result.data.get("status") if isinstance(result.data, Mapping) else None
    return ProgressStopEvidence(
        rule=rule, tool_name=current.tool, match_count=count, tool_status=result.status,
        tool_domain_status=domain_status[:64] if isinstance(domain_status, str) else None,
        error_code=result.error_code, error_kind=result.error_kind,
    )


class ProgressGuard:
    """Hook controller that detects repeated no-progress calls in a ReAct run.

    The guard observes completed tool calls and host progress revisions, then adds
    an advisory notice before the next model request or raises ``AgentError`` after
    a configured strong-signal threshold. It is opt-in: ``ReactAgent`` installs it
    only when ``progress_guard_config`` is supplied. A provided progress source
    lets host-owned state changes reset pending escalation; the guard itself does
    not persist control state.

    Args:
        config: Thresholds and identity-window settings. ``None`` disables neither
            behavior nor thresholds when constructing directly; it selects
            ``ProgressGuardConfig`` defaults. Shape: ``ProgressGuardConfig | None``;
            example: ``ProgressGuardConfig(strong_threshold=2, window_size=2,
            weak_threshold=2)`` for a short repeated-call test.
        source: Optional host adapter exposing a monotonically changing progress
            revision. Shape: ``ProgressSignalSource | None``; example: pass the
            application adapter that increments its revision after a chapter or
            graph mutation, or ``None`` when no host revision is available.

    Example:
        In a ReAct test where repeated entity searches should stop after the
        second unchanged result, configure the agent with
        ``progress_guard_config=ProgressGuardConfig(strong_threshold=2,
        window_size=2, weak_threshold=2)``; ``ReactAgent`` creates this guard and
        installs it into the agent's ``HookRegistry``.
    """

    def __init__(self, config: ProgressGuardConfig | None = None,
                 source: ProgressSignalSource | None = None) -> None:
        """Create the hook controller with optional thresholds and host revision source.

        Args:
            config: Guard thresholds, defaulting to ``ProgressGuardConfig()``
                with three-call strong and twelve-call weak thresholds.
            source: Optional host port whose revision changes after durable
                progress, such as a chapter commit revision provider.

        Returns:
            ``None``; the resolved config and revision source are stored on the
            controller but no hook is registered yet.

        Example:
            ``guard = ProgressGuard(ProgressGuardConfig(), chapter_revision_source)``
            prepares run-local observation before composition."""
        self.config = config or ProgressGuardConfig()
        self.source = source

    def install(self, hooks: HookRegistry) -> None:
        """Register start, completed-tool, and pre-model guard hooks.

        Args:
            hooks: Mutable Agent ``HookRegistry`` used during composition.

        Returns:
            ``None``; ``before_agent``, ``after_tool``, and ``before_model``
            callbacks are added. A frozen registry raises ``RuntimeError``.

        Example:
            ``guard.install(hooks)`` installs the guard before the ReAct run
            begins processing chapter ``ch.00012``."""
        hooks.on("before_agent", self._start)
        hooks.on("after_tool", self.after_tool)
        hooks.on("before_model", self.before_model)

    async def _start(self, ctx: HookCtx) -> None:
        """Clear stale notice text and sample the current host revision at run start.

        Args:
            ctx: Active ``HookCtx`` containing run state and model-visible state.

        Returns:
            ``None``; removes the old ``progress_notice`` and records/reset
            state against the current revision.

        Example:
            Starting a resumed ``ch.00012`` run with a changed host revision
            clears the previous no-progress notice before the next model turn."""
        ctx.state.pop("progress_notice", None)
        self._check_revision(ctx)

    def _reset(self, ctx: HookCtx) -> None:
        """Clear repetition counters and remove the visible progress notice.

        Args:
            ctx: Active context whose run-local progress state is reset.

        Returns:
            ``None``; history/streak/notice flags reset while the sampled host
            revision is retained.

        Example:
            After a successful entity rename applies a graph effect,
            ``guard._reset(ctx)`` prevents earlier repeated searches from causing escalation."""
        previous = ctx.run_state.progress_guard
        ctx.run_state.progress_guard = ProgressGuardState(revision=previous.revision,
            pending_request_ids=previous.pending_request_ids, pending_rounds=previous.pending_rounds)
        ctx.state.pop("progress_notice", None)
        ctx.agent.state.pop("progress_notice", None)

    def _check_revision(self, ctx: HookCtx) -> bool:
        """Sample the host revision and reset pending signals when it changed.

        Args:
            ctx: Active context carrying ``ProgressGuardState``.

        Returns:
            ``True`` when a previously sampled revision changed, otherwise
            ``False``; with no source it returns ``False``.

        Example:
            Revision ``"tcjbf-v4"`` changing to ``"tcjbf-v5"`` after a commit
            clears the repeated-search history and returns ``True``."""
        if self.source is None:
            return False
        state = ctx.run_state.progress_guard
        revision = self.source.progress_revision()
        changed = state.revision is not None and state.revision != revision
        state.revision = revision
        if changed:
            self._reset(ctx)
        return changed

    async def after_tool(self, ctx: HookCtx) -> None:
        """Observe one completed tool result, reset for real effects, or count a poll.

        Args:
            ctx: Completed tool context with call, result, policy view, and run state.

        Returns:
            ``None``; real progress resets state, successful declared polls add
            only a weak observation, and other completed calls update repetition
            signals. Paused approval resolutions are excluded.

        Example:
            A successful ``memory.graph.search`` adds a digest observation;
            an entity graph write resets that history."""
        advanced = self._check_revision(ctx)
        if has_progress(ctx.tool_result):
            self._reset(ctx)
            return
        if advanced or ctx.tool_result.status == "paused" or ctx.get("progress_approval_resolution", False):
            return
        if is_successful_poll(ctx.tool_call.name, ctx.tool_call.arguments, ctx.tool_result, ctx.tool_view):
            self._observe_poll(ctx)
            return
        self._observe(ctx)

    def _observe_poll(self, ctx: HookCtx) -> None:
        """Count a successful policy-declared poll toward weak hints only.

        Args:
            ctx: Completed successful poll context, such as a child-status check.

        Returns:
            ``None``; clears the error streak, increments ``weak_streak``, and
            may publish a hint once its threshold is reached.

        Example:
            The twelfth successful status poll sets a weak notice but never a
            strong no-progress failure."""
        state = ctx.run_state.progress_guard
        state.last_error = None
        state.error_streak = 0
        state.weak_streak += 1
        self._weak_notice(ctx)

    def _weak_notice(self, ctx: HookCtx) -> None:
        """Publish a hint when read/poll observations reach the weak threshold.

        Args:
            ctx: Active context where ``progress_notice`` can be exposed to the model.

        Returns:
            ``None``; writes the hint only when the configured count is met and
            no strong notice already exists.

        Example:
            With ``weak_threshold=12``, the twelfth read-only chapter search
            adds a strategy hint to the next model-visible state."""
        state = ctx.run_state.progress_guard
        if state.weak_streak >= self.config.weak_threshold and not state.strong_notice:
            ctx.state["progress_notice"] = "Only read/metadata effects observed; consider whether more evidence is needed."

    def _observe(self, ctx: HookCtx) -> None:
        """Record a completed ordinary call and update repetition/error notices.

        Args:
            ctx: Completed tool context used to form a canonical digest observation.

        Returns:
            ``None``; appends one bounded record, updates error/weak streaks,
            and may add a strong or weak notice to ``ctx.state``.

        Example:
            The third identical successful search adds a strong notice before
            the next model request; its first delivery does not fail the run."""
        state = ctx.run_state.progress_guard
        item = classify_call(ctx.tool_call.name, ctx.tool_call.arguments, ctx.tool_result, ctx.tool_view)
        state.history.append(item)
        state.history = state.history[-self.config.window_size:]
        state.error_streak = state.error_streak + 1 if item.error and item.error == state.last_error else int(bool(item.error))
        state.last_error = item.error
        state.weak_streak += 1
        signal = _strong_signal(state, self.config, ctx.tool_result)
        if signal is None:
            self._weak_notice(ctx)
            return
        key = _digest(item.to_dict())
        if key != state.notice_key:
            state.notice_delivered = False
            state.notice_key = key
        state.fail_pending = state.fail_pending or key in state.delivered_keys or (state.strong_notice and state.notice_delivered)
        if state.fail_pending and state.stop_evidence is None:
            state.stop_evidence = signal
        state.strong_notice = True
        ctx.state["progress_notice"] = signal.notice() + "; change strategy or finish."

    async def before_model(self, ctx: HookCtx) -> Directive | None:
        """Escalate only when a strong notice was delivered and a later strong signal recurred.

        Args:
            ctx: Context immediately before a model request, after runner state
                and any notice have been rendered.

        Returns:
            Non-retryable ``no_progress`` ``Directive`` when escalation is
            pending; otherwise ``None`` to allow inference. A changed host
            revision cancels escalation.

        Example:
            The first model turn receives the repeated-search notice; if another
            identical search follows, the next boundary returns ``no_progress``."""
        from agent.agent_types import AgentError

        pending = ctx.agent.state.get('pending_decisions', [])
        if pending:
            pause = self._pending_decisions(ctx, pending)
            if pause is not None:
                return pause
        else:
            ctx.run_state.progress_guard.pending_request_ids = []
            ctx.run_state.progress_guard.pending_rounds = 0

        self._check_revision(ctx)
        state = ctx.run_state.progress_guard
        if state.fail_pending:
            return Directive.fail(AgentError(code="no_progress", message="Repeated strong progress signal without progress", retryable=False))
        if state.strong_notice:
            state.notice_delivered = True
            if state.notice_key and state.notice_key not in state.delivered_keys:
                state.delivered_keys = (*state.delivered_keys, state.notice_key)[-self.config.window_size:]
        return None

    def _pending_decisions(self, ctx, pending):
        """Bound unanswered decision rounds even when unrelated tools make progress.

        Counters live in serializable guard state. Prepared prompt replay does
        not fire this hook again, so recovery cannot spend another model chance.
        """
        ids = sorted(item['request_id'] for item in pending)
        state = ctx.run_state.progress_guard
        rounds = state.pending_rounds + 1 if state.pending_request_ids == ids else 1
        state.pending_request_ids, state.pending_rounds = ids, rounds
        chapter_only = all(chapter_review_context(item) is not None for item in pending)
        threshold = CHAPTER_REVIEW_DECISION_ROUNDS if chapter_only else self.config.strong_threshold
        if rounds <= threshold and not state.fail_pending:
            return None
        state.fail_pending = state.strong_notice = state.notice_delivered = False
        state.stop_evidence = state.notice_key = None
        state.delivered_keys = ()
        state.history.clear()
        # Preserve the triggering round in the checkpoint. Resume resets this counter.
        suspension_id = f'{PENDING_DECISIONS_PREFIX}{ctx.run_state.run_id}:{ctx.run_state.checkpoint_version + 1}'
        label = '审阅请求' if chapter_only else '决策请求'
        guidance = ('MainAgent 没有处理' + label + '（' + ', '.join(ids) + '），已暂停。请用户补充每个请求的决定；在宿主恢复入口对 Run '
            + ctx.run_state.run_id + '、挂起 ' + suspension_id + ' 提交 approve（reason 写入具体决定）以继续父任务，或 cancel 放弃。'
            '恢复后父任务按 pending_decisions 中的 allowed 调用 agent.reply；send 不能回答等待。')
        return Directive.suspend(RuntimeSuspension(suspension_id=suspension_id,
            kind='user_input', owner_run_id=ctx.run_state.run_id, root_run_id=ctx.run_state.root_run_id,
            subject_digest=content_digest(ids), reason=guidance, allowed_decisions=('approve', 'reject', 'cancel'),
            payload={'request_ids': ids, 'instructions': guidance}))
