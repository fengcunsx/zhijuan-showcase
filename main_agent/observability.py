"""Structured, redacted execution traces for MainAgent and delegated Agents."""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Mapping
from uuid import uuid4

from main_agent.session_store import SessionStore, utc_now


_SECRET_KEY = re.compile(
    r"(?:password|passwd|secret|api[_-]?key|authorization|cookie|access[_-]?token|refresh[_-]?token)",
    re.IGNORECASE,
)
_LARGE_TEXT_KEY = re.compile(
    r"(?:content|chapter[_-]?text|prompt|response[_-]?body|document[_-]?text)",
    re.IGNORECASE,
)
_SECRET_TEXT_PATTERNS = (
    re.compile(
        r"(?i)((?:api[_-]?key|password|passwd|secret|access[_-]?token|refresh[_-]?token)\s*[:=]\s*)[^\s,;]+"
    ),
    re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer\s+)?)[^\s,;]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
)


def _canonical(value: Any) -> str:
    """Serialize a diagnostic value as deterministic compact JSON before hashing or storing it.

    Mapping keys are sorted, Unicode remains readable, and non-JSON values use
    their string representation.

    Args:
        value: Diagnostic value. Shape: JSON-compatible data; e.g.,
            ``{"chapter": 50, "events": ["方源突破至元婴期"]}``.

    Returns:
        Compact deterministic JSON text. Shape: ``str``; for the example,
        ``'{"chapter":50,"events":["方源突破至元婴期"]}'``.

    Example:
        ``serialized = _canonical({"chapter": 50, "events": ["方源突破至元婴期"]})``
        The text is used as stable input to a content digest.
    """

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def content_identity(value: Any) -> dict[str, Any]:
    """Return a SHA-256 identity and character count without retaining source prose.

    Args:
        value: Text or a value that can be canonically serialized. Shape: ``str | Any``;
            e.g., ``"方源在第五十章突破至元婴期"`` from the chapter-50 outline analysis.

    Returns:
        Mapping with digest and character count. Shape: ``dict[str, Any]``; for
        the example, ``{"sha256": "2fe69f3a81f56325189aa3afbd08e7a358c29be1c9b582aa7876249ba300932a", "chars": 13}``.

    Example:
        ``identity = content_identity("方源在第五十章突破至元婴期")``
        Store the digest and length in traces instead of copying the full prose.
    """

    text = value if isinstance(value, str) else _canonical(value)
    return {
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "chars": len(text),
    }


def _redact_text(value: str) -> str:
    """Scrub common inline credential assignments and token strings from diagnostic text.

    Args:
        value: Text that may include an accidentally echoed credential. Shape:
            ``str``; e.g., ``"request failed: api_key=sk-example"``.

    Returns:
        Text with matched credential values replaced by ``<redacted>``. Shape:
        ``str``; the example becomes
        ``"request failed: api_key=<redacted>"``.

    Example:
        ``safe = _redact_text("request failed: api_key=sk-example")``
        This removes the token before any diagnostic string is persisted.
    """

    result = value
    for pattern in _SECRET_TEXT_PATTERNS:
        if pattern.groups:
            result = pattern.sub(r"\1<redacted>", result)
        else:
            result = pattern.sub("<redacted>", result)
    return result


def redact_payload(
    value: Any,
    *,
    max_depth: int = 5,
    max_items: int = 50,
    max_string: int = 500,
    _depth: int = 0,
) -> Any:
    """Return bounded diagnostic data with credentials redacted and large prose represented by identity.

    Mappings are traversed recursively; secret-like keys receive a redaction
    marker, large-text keys become a digest/length mapping, strings are scrubbed
    and truncated, and containers obey depth/item limits.

    Args:
        value: Structured diagnostic payload. Shape: nested mapping/list/scalar;
            e.g., ``{"capability": "fs.write", "chapter_text": "方源在第五十章突破至元婴期", "authorization": "Bearer secret-token"}``.
        max_depth: Maximum recursive depth. Shape: ``int``; e.g., ``5``.
        max_items: Maximum entries retained per container. Shape: ``int``; e.g., ``50``.
        max_string: Maximum ordinary string length. Shape: ``int``; e.g., ``500``.
        _depth: Internal recursion depth. Shape: ``int``; callers should use the default ``0``.

    Returns:
        Bounded JSON-compatible structure. Shape: nested ``dict/list/scalar``;
        the example keeps ``capability``, maps ``authorization`` to
        ``"<redacted>"``, and represents ``chapter_text`` as
        ``{"sha256": "2fe69f3a81f56325189aa3afbd08e7a358c29be1c9b582aa7876249ba300932a", "chars": 13}``.

    Example:
        ``safe = redact_payload({"capability": "fs.write", "chapter_text": "方源在第五十章突破至元婴期", "authorization": "Bearer secret-token"})``
        Trace persistence stores ``safe`` rather than raw chapter text or credentials.
    """

    if _depth >= max_depth:
        return "<max-depth>"
    if isinstance(value, Mapping):
        result = {}
        for index, (raw_key, item) in enumerate(value.items()):
            if index >= max_items:
                result["<truncated-items>"] = len(value) - max_items
                break
            key = str(raw_key)
            if _SECRET_KEY.search(key):
                result[key] = "<redacted>"
            elif _LARGE_TEXT_KEY.fullmatch(key) and isinstance(item, str):
                result[key] = content_identity(item)
            else:
                result[key] = redact_payload(
                    item,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_string=max_string,
                    _depth=_depth + 1,
                )
        return result
    if isinstance(value, (list, tuple)):
        items = [
            redact_payload(
                item,
                max_depth=max_depth,
                max_items=max_items,
                max_string=max_string,
                _depth=_depth + 1,
            )
            for item in value[:max_items]
        ]
        if len(value) > max_items:
            items.append({"<truncated-items>": len(value) - max_items})
        return items
    if isinstance(value, bytes):
        return {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
    if isinstance(value, str):
        value = _redact_text(value)
    if isinstance(value, str) and len(value) > max_string:
        return {
            "prefix": value[:max_string],
            "truncated_chars": len(value) - max_string,
            **content_identity(value),
        }
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


@dataclass(frozen=True)
class TraceEvent:
    """Immutable diagnostic event correlated to one session, turn, task, run, or tool call.

    Payload data is redacted only by ``to_dict`` at serialization time. The
    persisted trace remains bounded and diagnostic; it does not replace a
    control-plane lifecycle event.

    Attributes:
        trace_id: Unique trace identity. Shape: ``str``; e.g., ``"trace-outline-write-50"``.
        session_id: Owning session. Shape: ``str``; e.g., ``"session-novel-17"``.
        event_type: Diagnostic event name. Shape: ``str``; e.g., ``"tool.completed"``.
        occurred_at: Event timestamp. Shape: ``str``; e.g., ``"2026-10-08T09:04:00+08:00"``.
        payload: Diagnostic fields. Shape: ``Mapping[str, Any]``; e.g., ``{"capability": "fs.write", "resource": "outline.md", "status": "success"}``.
        turn_id: Optional turn correlation. Shape: ``str | None``; e.g., ``"turn-outline-50"``.
        task_id: Optional task correlation. Shape: ``str | None``; e.g., ``"task-outline-50"``.
        agent_run_id: Optional run correlation. Shape: ``str | None``; e.g., ``"agent-run-outline-50"``.
        tool_call_id: Optional tool-call correlation. Shape: ``str | None``; e.g., ``"call-outline-write-50"``.
        correlation_id: Optional cross-system correlation. Shape: ``str | None``; e.g., ``"outline:tcjbf:ch.00050"``.
        phase: Optional execution phase. Shape: ``str | None``; e.g., ``"tool"``.
        status: Optional diagnostic outcome. Shape: ``str | None``; e.g., ``"completed"``.

    Example:
        ``event = TraceEvent(trace_id="trace-outline-write-50", session_id="session-novel-17", event_type="tool.completed", occurred_at="2026-10-08T09:04:00+08:00", payload={"capability": "fs.write", "resource": "outline.md", "status": "success"}, turn_id="turn-outline-50", task_id="task-outline-50", tool_call_id="call-outline-write-50", correlation_id="outline:tcjbf:ch.00050", phase="tool", status="completed")```

    Args:
        trace_id: Unique trace identity; e.g., ``trace_id="trace-outline-write-50"``.
        session_id: Owning session; e.g., ``session_id="session-novel-17"``.
        event_type: Diagnostic event name; e.g., ``event_type="tool.completed"``.
        occurred_at: Timestamp; e.g., ``occurred_at="2026-10-08T09:04:00+08:00"``.
        payload: Diagnostic mapping; e.g., ``payload={"capability": "fs.write", "resource": "outline.md", "status": "success"}``.
        turn_id: Correlated turn; e.g., ``turn_id="turn-outline-50"``.
        task_id: Correlated task; e.g., ``task_id="task-outline-50"``.
        agent_run_id: Correlated worker; e.g., ``agent_run_id="agent-run-outline-50"``.
        tool_call_id: Correlated call; e.g., ``tool_call_id="call-outline-write-50"``.
        correlation_id: Workflow key; e.g., ``correlation_id="outline:tcjbf:ch.00050"``.
        phase: Execution phase; e.g., ``phase="tool"``.
        status: Diagnostic outcome; e.g., ``status="completed"``.
    """

    trace_id: str
    session_id: str
    event_type: str
    occurred_at: str
    payload: Mapping[str, Any]
    turn_id: str | None = None
    task_id: str | None = None
    agent_run_id: str | None = None
    tool_call_id: str | None = None
    correlation_id: str | None = None
    phase: str | None = None
    status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the event to its redacted JSON-compatible persistence mapping.

        Returns:
            Mapping of trace identity, session/correlation IDs, timestamp, phase,
            status, and payload. Shape: ``dict[str, Any]``; large prose in the
            payload is replaced by a digest and character count.

        Example:
            Serializing the chapter-50 outline write event returns a mapping with
            ``trace_id="trace-outline-write-50"`` and payload
            ``{"capability": "fs.write", "resource": "outline.md", "status": "success"}``.
            Any secret-like fields or large-text values are redacted by
            ``redact_payload`` before persistence.
        """

        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "occurred_at": self.occurred_at,
            "payload": redact_payload(dict(self.payload)),
            "turn_id": self.turn_id,
            "task_id": self.task_id,
            "agent_run_id": self.agent_run_id,
            "tool_call_id": self.tool_call_id,
            "correlation_id": self.correlation_id,
            "phase": self.phase,
            "status": self.status,
        }


class AgentTraceObserver:
    """Attach non-routing Hook observers that write diagnostic traces for one MainAgent session.

    Trace calls are best effort by default: logging errors are collected without
    changing Agent routing or tool side effects. Control-plane state changes remain
    explicit writes by their owning services.

    Args:
        store: Session store used to append trace rows. Shape: ``SessionStore``;
            e.g., the store for ``session-novel-17``.
        turn_id: Optional default turn correlation. Shape: ``str | None``; e.g.,
            ``"turn-outline-50"``.
        task_id: Optional default task correlation. Shape: ``str | None``; e.g.,
            ``"task-outline-50"``.
        fail_closed: Whether persistence failure should abort the observed call.
            Shape: ``bool``; e.g., ``False`` for diagnostic-only tracing.

    Example:
        ``observer = AgentTraceObserver(store, turn_id="turn-outline-50", task_id="task-outline-50")``
        Install it on the Agent Hook registry to record model/tool lifecycle metadata.
    """

    def __init__(
        self,
        store: SessionStore,
        *,
        turn_id: str | None = None,
        task_id: str | None = None,
        fail_closed: bool = False,
        metadata_only: bool = False,
        host_session_id: str | None = None,
    ):
        """Store trace correlation defaults and initialize best-effort error tracking.

        Args:
            store: Session store that owns the trace database. Shape:
                ``SessionStore``; e.g., the store for ``session-novel-17``.
            turn_id: Default turn ID when Hook context has none. Shape:
                ``str | None``; e.g., ``"turn-outline-50"``.
            task_id: Default task ID when Hook context has none. Shape:
                ``str | None``; e.g., ``"task-outline-50"``.
            fail_closed: Re-raise trace-write errors instead of recording them.
                Shape: ``bool``; e.g., ``False`` to keep logging from changing tool execution.
            metadata_only: Omit tool argument and result values while retaining
                their identities and error codes. Use this for delegated Runs.
            host_session_id: Persist child traces under the owning session rather
                than the child's synthetic session ID; Run and Task IDs remain intact.

        Returns:
            ``None``; initializes ``errors`` and the set of Hook registries already installed.

        Example:
            ``observer = AgentTraceObserver(store, turn_id="turn-outline-50", task_id="task-outline-50", fail_closed=False)``
        """
        self.store = store
        self.default_turn_id = turn_id
        self.default_task_id = task_id
        self.fail_closed = fail_closed
        self.metadata_only = metadata_only
        self.host_session_id = host_session_id
        self.errors: list[str] = []
        self._installed: set[int] = set()

    def install(self, hooks) -> None:
        """Register Agent, model, and tool observers once on a Hook registry.

        Args:
            hooks: Hook registry exposing ``on`` and ``wrap``. Shape: hook registry;
                e.g., the registry used by the outline Agent for ``session-novel-17``.

        Returns:
            ``None``; future Agent/model/tool callbacks append correlated traces.

        Raises:
            ValueError: If this observer was already installed on the same registry.

        Example:
            ``observer.install(outline_agent.hooks)``
            The observer wraps model/tool calls and subscribes to before/after Agent events.
        """

        identity = id(hooks)
        if identity in self._installed:
            raise ValueError("trace observer is already installed on this HookRegistry")
        hooks.on("before_agent", self._before_agent)
        hooks.wrap("around_model", self._around_model)
        hooks.wrap("around_tool", self._around_tool)
        hooks.on("after_agent", self._after_agent)
        self._installed.add(identity)

    @staticmethod
    def _ids(ctx) -> dict[str, str | None]:
        """Extract stable session, turn, task, run, and tool-call IDs from Hook context.

        Args:
            ctx: Hook context containing invocation, run state, Agent, and optional
                tool-call context. Shape: ``Mapping[str, Any]``; for example, an
                outline run context with session ``session-novel-17`` and turn
                ``turn-outline-50``.

        Returns:
            Correlation mapping with session ID plus optional turn/task/run/tool
            and cross-system IDs. Shape: ``dict[str, str | None]``; e.g.,
            ``{"session_id": "session-novel-17", "turn_id": "turn-outline-50", "task_id": "task-outline-50", "agent_run_id": "agent-run-outline-50", "tool_call_id": None, "correlation_id": "outline:tcjbf:ch.00050"}``.

        Example:
            ``ids = observer._ids(hook_context)``
            Turn/task metadata from the invocation takes precedence over observer defaults.
        """

        invocation = ctx.get("invocation")
        run_state = ctx.get("run_state")
        metadata = dict(getattr(invocation, "metadata", {}) or {})
        call_context = ctx.get("tool_call_context")
        return {
            "session_id": str(
                getattr(invocation, "session_id", "")
                or getattr(ctx.get("agent"), "session_id", "")
            ),
            "turn_id": metadata.get("turn_id"),
            "task_id": metadata.get("task_id"),
            "agent_run_id": str(
                getattr(run_state, "run_id", "")
                or getattr(invocation, "invocation_id", "")
            ) or None,
            "tool_call_id": str(
                getattr(call_context, "tool_call_id", "")
                or getattr(ctx.get("tool_call"), "id", "")
            ) or None,
            "correlation_id": str(
                metadata.get("correlation_id")
                or getattr(run_state, "run_id", "")
                or getattr(invocation, "invocation_id", "")
            ) or None,
        }

    def _event(self, ctx, event_type: str, payload: Mapping[str, Any], **values) -> TraceEvent:
        """Build a timestamped trace event with inherited execution correlation IDs.

        Args:
            ctx: Hook context used by ``_ids``. Shape: ``Mapping[str, Any]``; e.g.,
                the model call context for ``task-outline-50``.
            event_type: Diagnostic event name. Shape: ``str``; e.g.,
                ``"ModelCallCompleted"``.
            payload: Diagnostic event data. Shape: ``Mapping[str, Any]``; e.g.,
                ``{"iteration": 3, "finish_reason": "tool_calls", "tool_names": ["fs.write"]}``.
            **values: Optional trace overrides such as phase/status and IDs. Shape:
                keyword mapping; e.g., ``phase="model", status="completed"``.

        Returns:
            New ``TraceEvent`` with generated trace ID, current timestamp, inherited
            IDs, and supplied payload. Shape: ``TraceEvent``.

        Example:
            ``event = observer._event(hook_context, "ModelCallCompleted", {"iteration": 3, "tool_names": ["fs.write"]}, phase="model", status="completed")``
        """

        ids = self._ids(ctx)
        ids["session_id"] = self.host_session_id or ids["session_id"]
        ids["turn_id"] = ids["turn_id"] or self.default_turn_id
        ids["task_id"] = ids["task_id"] or self.default_task_id
        ids.update({key: value for key, value in values.items() if value is not None})
        return TraceEvent(
            trace_id=uuid4().hex,
            session_id=str(ids["session_id"]),
            event_type=event_type,
            occurred_at=utc_now(),
            payload=payload,
            turn_id=ids.get("turn_id"),
            task_id=ids.get("task_id"),
            agent_run_id=ids.get("agent_run_id"),
            tool_call_id=ids.get("tool_call_id"),
            correlation_id=ids.get("correlation_id"),
            phase=values.get("phase"),
            status=values.get("status"),
        )

    def _record(self, event: TraceEvent) -> None:
        """Append a trace event and either collect or propagate persistence failures.

        Args:
            event: Diagnostic event to persist. Shape: ``TraceEvent``; e.g., the
                ``ToolCallFinished`` event for writing ``outline.md``.

        Returns:
            ``None``; on best-effort failure, an error summary is appended to
            ``self.errors``; in fail-closed mode, the original exception is raised.

        Example:
            ``observer._record(tool_finished_event)``
            The default mode keeps trace-storage outages from changing tool results.
        """

        try:
            self.store.append_trace(event)
        except Exception as exc:
            if self.fail_closed:
                raise
            self.errors.append(f"{type(exc).__name__}: {exc}")

    async def _before_agent(self, ctx):
        """Record an Agent start using a digest of input prose rather than storing that prose.

        Args:
            ctx: Hook context with invocation message, Agent profile, and run IDs.
                Shape: Hook context mapping/object; e.g., the chapter-50 outline
                invocation for ``session-novel-17``.

        Returns:
            ``None`` after emitting an ``AgentRunStarted`` trace with input digest,
            Agent ID, mode, and correlated session/turn/task IDs.

        Example:
            ``await observer._before_agent(outline_before_agent_context)``
            The raw user request is represented by its SHA-256 and character count.
        """

        invocation = ctx.get("invocation")
        message = getattr(invocation, "message", None)
        content = str(getattr(message, "content", ""))
        self._record(self._event(
            ctx,
            "AgentRunStarted",
            {
                "agent_id": str(getattr(getattr(ctx.agent, "profile", None), "agent_id", "")),
                "mode": str(getattr(invocation, "mode", "")),
                "input": content_identity(content),
            },
            phase="before_agent",
            status="running",
        ))
        return None

    def _record_reprojection_diagnostics(self, ctx) -> None:
        """Emit one warning trace for each context-reprojection diagnostic in Hook context.

        Args:
            ctx: Hook context whose ``reprojection_diagnostics`` entries expose
                ``to_dict``. Shape: Hook context mapping; e.g., the outline run
                context containing a stale tool-view diagnostic.

        Returns:
            ``None``; each diagnostic is recorded as a
            ``ContextReprojectionDiagnostic`` in the ``before_model`` phase.

        Example:
            ``observer._record_reprojection_diagnostics(outline_model_context)``
            No trace is written when the diagnostic sequence is empty.
        """
        for diagnostic in ctx.get("reprojection_diagnostics", ()):
            self._record(self._event(
                ctx, "ContextReprojectionDiagnostic", diagnostic.to_dict(),
                phase="before_model", status="warning",
            ))

    async def _around_model(self, ctx, next_call):
        """Trace a model call's start and completion/failure while returning or re-raising its outcome.

        Args:
            ctx: Hook context with iteration and correlation IDs. Shape: Hook
                context mapping; e.g., iteration 3 of ``task-outline-50``.
            next_call: Async continuation that performs the model request. Shape:
                zero-argument async callable; e.g., the provider call returning the
                model response that requested ``fs.write``.

        Returns:
            The exact response returned by ``next_call``. Shape: provider response
            object; usage, finish reason, tool names, and output digest are recorded.

        Raises:
            Any exception raised by ``next_call`` is traced as ``ModelCallFailed``
            and re-raised unchanged.

        Example:
            ``response = await observer._around_model(model_hook_context, next_model_call)``
            The output text itself is not copied into the persisted trace.
        """

        self._record_reprojection_diagnostics(ctx)
        started = time.perf_counter()
        self._record(self._event(
            ctx,
            "ModelCallStarted",
            {"iteration": int(ctx.get("iteration", 0) or 0)},
            phase="model",
            status="running",
        ))
        try:
            response = await next_call()
        except BaseException as exc:
            self._record(self._event(
                ctx,
                "ModelCallFailed",
                {
                    "iteration": int(ctx.get("iteration", 0) or 0),
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    "error_type": type(exc).__name__,
                    "error_code": str(getattr(exc, "code", "") or ""),
                    "error": content_identity(str(exc)),
                },
                phase="model",
                status="failed",
            ))
            raise
        message = getattr(response, "message", None)
        content = str(getattr(message, "content", ""))
        usage = getattr(response, "usage", None)
        usage_data = usage.to_dict() if usage is not None and hasattr(usage, "to_dict") else {}
        self._record(self._event(
            ctx,
            "ModelCallCompleted",
            {
                "iteration": int(ctx.get("iteration", 0) or 0),
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                "finish_reason": str(getattr(response, "finish_reason", "") or ""),
                "provider_request_id": str(getattr(response, "provider_request_id", "") or ""),
                "output": content_identity(content),
                "tool_names": [str(getattr(call, "name", "")) for call in (getattr(message, "tool_calls", ()) or ())],
                "usage": usage_data,
            },
            phase="model",
            status="completed",
        ))
        return response

    async def _around_tool(self, ctx, next_call):
        """Trace a tool call with redacted arguments/result and return its original result.

        Args:
            ctx: Hook context containing the selected tool call and correlation IDs.
                Shape: Hook context mapping; e.g., ``fs.write`` for
                ``task-outline-50``.
            next_call: Async continuation that executes the tool. Shape:
                zero-argument async callable; e.g., the ToolRuntime invocation for
                ``outline.md``.

        Returns:
            Exact tool result returned by ``next_call``. Shape: Tool result object;
            its name, runtime status, error code, result digest, and bounded result
            mapping are traced.

        Raises:
            Any exception raised by ``next_call`` is traced as ``ToolCallFailed``
            and re-raised unchanged.

        Example:
            ``tool_result = await observer._around_tool(write_hook_context, execute_outline_write)``
            Argument and result content fields are reduced/redacted before persistence.
        """

        started = time.perf_counter()
        tool_call = ctx.get("tool_call")
        arguments = getattr(tool_call, "arguments", {})
        self._record(self._event(
            ctx,
            "ToolCallStarted",
            {
                "name": str(getattr(tool_call, "name", "")),
                "arguments_digest": content_identity(arguments)["sha256"],
                **({} if self.metadata_only else {"arguments": redact_payload(arguments)}),
            },
            phase="tool",
            status="running",
        ))
        try:
            result = await next_call()
        except BaseException as exc:
            self._record(self._event(
                ctx,
                "ToolCallFailed",
                {
                    "name": str(getattr(tool_call, "name", "")),
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    "error_type": type(exc).__name__,
                    "error_code": str(getattr(exc, "code", "") or ""),
                    "error": content_identity(str(exc)),
                },
                phase="tool",
                status="failed",
            ))
            raise
        data = getattr(result, "data", None)
        self._record(self._event(
            ctx,
            "ToolCallFinished",
            {
                "name": str(getattr(tool_call, "name", "")),
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                "runtime_status": str(getattr(result, "status", "")),
                "error_code": str(getattr(result, "error_code", "") or ""),
                "result_digest": content_identity(data)["sha256"],
                **({} if self.metadata_only else {"result": redact_payload(data)}),
            },
            phase="tool",
            status=str(getattr(result, "status", "")),
        ))
        return result

    async def _after_agent(self, ctx):
        """Record the terminal Agent result status, iteration count, error code, and usage summary.

        Args:
            ctx: Hook context containing the completed Agent result and IDs. Shape:
                Hook context mapping; e.g., completion of ``task-outline-50``.

        Returns:
            ``None`` after emitting an ``AgentRunFinished`` trace.

        Example:
            ``await observer._after_agent(outline_after_agent_context)``
            The trace captures usage metadata without retaining the generated outline body.
        """

        result = ctx.get("result")
        error = getattr(result, "error", None)
        usage = getattr(result, "usage", None)
        self._record(self._event(
            ctx,
            "AgentRunFinished",
            {
                "iterations": int(getattr(result, "iterations", 0) or 0),
                "error_code": str(getattr(error, "code", "") or ""),
                "usage": usage.to_dict() if usage is not None and hasattr(usage, "to_dict") else {},
            },
            phase="after_agent",
            status=str(getattr(result, "status", "unknown")),
        ))
        return None
