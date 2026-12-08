"""Core Agent contracts introduced in R1 without changing run behavior."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping

from agent.model import Message, Usage
from agent.progress_guard import ProgressGuardState
from agent.tools import AgentProfile


AgentStatus = Literal[
    "running", "suspended", "completed", "aborted", "failed", "max_iterations"
]


@dataclass(frozen=True)
class AgentError:
    """Stable error envelope exposed by an Agent run.

    Attributes:
        code: Non-empty machine-readable error code. Shape: ``str``; e.g.
            ``"model_timeout"`` when a provider request times out.
        message: Non-empty safe summary. Shape: ``str``; e.g.
            ``"request timed out"``.
        phase: Agent lifecycle phase that encountered the error. Shape:
            ``str``; e.g. ``"before_model"``.
        retryable: Whether the run policy may retry this failure. Shape:
            ``bool``; e.g. ``True`` for a transient provider timeout.
        cause_type: Exception class name without exception contents. Shape:
            ``str``; e.g. ``"TimeoutError"``.

    Example:
        ``error = AgentError("model_failed", "provider unavailable", retryable=True)``.

    Args:
        code: Stable error category; e.g. ``code="model_timeout"``.
        message: Safe failure summary; e.g. ``message="request timed out"``.
        phase: Lifecycle phase; e.g. ``phase="before_model"``.
        retryable: Retry-policy hint; e.g. ``retryable=True`` for a timeout.
        cause_type: Exception type name; e.g. ``cause_type="TimeoutError"``.
    """
    code: str
    message: str
    phase: str = ""
    retryable: bool = False
    cause_type: str = ""

    def __post_init__(self) -> None:
        """Reject error values without stable code and message fields.

            Returns:
                Returns ``None`` after validation; immutable types also replace metadata with a read-only shallow copy.

                None when the instance satisfies its invariants.

            Raises:
                ValueError: If ``code`` or ``message`` is empty.

            Example:
                ``AgentError("tool_failed", "handler failed")``.
        """
        if not self.code:
            raise ValueError("agent error code must not be empty")
        if not self.message:
            raise ValueError("agent error message must not be empty")


@dataclass(frozen=True)
class AgentSpec:
    """Immutable configuration and identity for one Agent implementation.

    Example:
        The chapter-extraction agent can be configured with ID ``"memory-extract"``,
        a matching profile, an extraction system prompt, and model
        ``"gpt-4o-mini"``; the profile's ``agent_id`` must also be
        ``"memory-extract"``.

    Attributes:
        agent_id: Stable identity shared with the profile. Shape: ``str``;
            e.g. ``"memory-extract"``.
        name: User-facing name. Shape: ``str``; e.g. ``"Chapter memory extractor"``.
        system_prompt: Agent's task instructions. Shape: ``str``; e.g.
            instructions to search before creating entities.
        profile: Capability and policy profile for this agent. Shape:
            ``AgentProfile`` whose ``agent_id`` is ``"memory-extract"``.
        model: Model routed through the configured gateway. Shape: ``str``;
            e.g. ``"gpt-4o-mini"``.
        max_iterations: Positive loop limit. Shape: ``int``; e.g. ``12`` for a
            bounded chapter extraction.
        metadata: Immutable descriptive configuration. Shape:
            ``Mapping[str, Any]``; e.g. ``{"workflow": "chapter-extraction"}``.

    Args:
        agent_id: Profile-matching identity; e.g. ``agent_id="memory-extract"``.
        name: Display name; e.g. ``name="Chapter memory extractor"``.
        system_prompt: Extraction instructions; e.g.
            ``system_prompt="Search existing entities before creating new ones."``.
        profile: Matching capability profile; e.g. the configured profile whose
            ``agent_id`` is ``"memory-extract"``.
        model: Gateway model ID; e.g. ``model="gpt-4o-mini"``.
        max_iterations: Positive turn ceiling; e.g. ``max_iterations=12``.
        metadata: Workflow metadata; e.g.
            ``metadata={"workflow": "chapter-extraction"}``.
    """
    agent_id: str
    name: str
    system_prompt: str
    profile: AgentProfile
    model: str
    max_iterations: int = 30
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate identity/profile consistency and freeze metadata.

            Returns:
                Returns ``None`` after validation; immutable types also replace metadata with a read-only shallow copy.

                None; replaces metadata with a read-only shallow mapping copy.

            Raises:
                ValueError: If required IDs/prompt/model are blank, profile ID differs,
                or the iteration limit is not positive.

            Example:
                ``AgentSpec("memory-extract", "Chapter memory extractor", "Search existing entities before creating new ones.", memory_profile, "gpt-4o-mini", max_iterations=12, metadata={"workflow": "chapter-extraction"})`` is accepted when ``memory_profile.agent_id`` is ``"memory-extract"``.
        """
        if not self.agent_id or not self.name:
            raise ValueError("agent_id and name must not be empty")
        if self.profile.agent_id != self.agent_id:
            raise ValueError("AgentSpec agent_id must match AgentProfile")
        if not self.system_prompt or not self.model:
            raise ValueError("system_prompt and model must not be empty")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(dict(self.metadata)),
        )


@dataclass(frozen=True)
class AgentInvocation:
    """One user message and mode submitted to a particular Agent session.

    Example:
        To extract facts from a new chapter, submit
        ``AgentInvocation("invoke-novel7-ch12", "novel7-session", Message("user", "Extract entities and events from ch.00012."), mode="extract", metadata={"chapter_id": "ch.00012"})``.

    Attributes:
        invocation_id: Unique submission identity. Shape: ``str``; e.g.
            ``"invoke-novel7-ch12"``.
        session_id: Conversation/session identity. Shape: ``str``; e.g.
            ``"novel7-session"``.
        message: User-role input message. Shape: ``Message``; e.g.
            ``Message(role="user", content="Extract entities and events from ch.00012.")``.
        mode: Agent operation mode. Shape: ``str``; e.g. ``"extract"``.
        metadata: Workflow-specific input metadata. Shape: ``Mapping[str, Any]``;
            e.g. ``{"chapter_id": "ch.00012"}``.

    Args:
        invocation_id: Unique request ID; e.g. ``invocation_id="invoke-novel7-ch12"``.
        session_id: Owning conversation ID; e.g. ``session_id="novel7-session"``.
        message: User's chapter task; e.g. ``message=Message(role="user", content="Extract entities and events from ch.00012.")``.
        mode: Requested operation; e.g. ``mode="extract"``.
        metadata: Chapter routing metadata; e.g.
            ``metadata={"chapter_id": "ch.00012"}``.
    """
    invocation_id: str
    session_id: str
    message: Message
    mode: str = "run"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate invocation identity and user-message role, then freeze metadata.

            Returns:
                Returns ``None`` after validation; immutable types also replace metadata with a read-only shallow copy.

                None; stores metadata as a read-only shallow mapping copy.

            Raises:
                ValueError: If an identity/mode is blank or the message role is not user.

            Example:
            ``AgentInvocation("invoke-novel7-ch12", "novel7-session", Message("user", "Extract entities and events from ch.00012."), mode="extract", metadata={"chapter_id": "ch.00012"})`` passes validation and stores metadata as a read-only mapping.
        """
        if not self.invocation_id or not self.session_id or not self.mode:
            raise ValueError("invocation_id, session_id, and mode must not be empty")
        if self.message.role != "user":
            raise ValueError("AgentInvocation input message must have role='user'")
        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(dict(self.metadata)),
        )


@dataclass
class RunState:
    """Mutable counters and continuation state for one active Agent run.

    Example:
        When invocation ``invoke-novel7-ch12`` starts, ``RunState(run_id="run-novel7-ch12", invocation=invocation)`` begins in ``"running"`` at phase ``"before_agent"`` and defaults ``root_run_id`` to its own run ID.

    Attributes:
        run_id: Identity of this Agent run. Shape: ``str``; e.g.
            ``"run-novel7-ch12"``.
        invocation: Input that started the run. Shape: ``AgentInvocation``;
            e.g. the extraction invocation for ``ch.00012``.
        root_run_id: Root run identity shared with descendants. Shape: ``str``;
            defaults to ``run_id`` for a root extraction.
        parent_run_id: Parent run identity for a child Agent, or ``None`` for a
            root run. Shape: ``str | None``; e.g. ``None`` here.
        iteration: Current model-loop iteration. Shape: non-negative ``int``;
            e.g. ``2`` after two model turns.
        status: Lifecycle state. Shape: ``AgentStatus``; starts as
            ``"running"``.
        phase: Current lifecycle phase. Shape: ``str``; starts as
            ``"before_agent"``.
        usage: Accumulated model token usage. Shape: ``Usage``; e.g.
            ``Usage(prompt_tokens=1200, completion_tokens=180)``.
        model_calls: Number of gateway calls made. Shape: non-negative ``int``;
            e.g. ``2`` after two model requests.
        model_turns: Model-turn trace records. Shape: ``list[dict[str, Any]]``;
            e.g. ``[{"iteration": 1, "finish_reason": "tool_calls"}]``.
        tool_calls: Tool calls issued during this run. Shape:
            ``list[dict[str, Any]]``; e.g. ``[{"name": "search_entities",
            "status": "success"}]``.
        pending_tool_calls: Calls awaiting resolution. Shape:
            ``list[dict[str, Any]]``; e.g. one permission-pending
            ``search_entities`` call.
        domain_state: Agent-owned workflow state. Shape: ``dict[str, Any]``;
            e.g. ``{"chapter_id": "ch.00012"}``.
        conversation: Runtime conversation object, when the host has attached
            one. Shape: implementation-owned object or ``None``.
        context_budget_report: Latest context budget report, when measured.
            Shape: report object or ``None``.
        final_candidate: Candidate assistant response, or ``None`` before one
            exists. Shape: ``Message | None``.
        terminal_result: Final/suspended result once produced. Shape:
            ``AgentResult | None``.
        truncation_retries: Number of provider truncation retries. Shape:
            non-negative ``int``; e.g. ``0`` before any retry.
        suspension: Permission or durable-wait suspension details, if present.
            Shape: implementation-owned suspension value or ``None``.
        checkpoint_version: Persisted checkpoint version. Shape: non-negative
            ``int``; e.g. ``0`` before the first checkpoint.
        progress_guard: Repeated-progress counters for this run. Shape:
            ``ProgressGuardState`` initialized with zeroed counters.

    Args:
        run_id: This run's durable identity; e.g. ``run_id="run-novel7-ch12"``.
        invocation: Submitted chapter extraction request; e.g.
            ``invocation=chapter_invocation`` for ``ch.00012``.
        root_run_id: Root of the run tree; defaults to this ``run_id``.
        parent_run_id: Parent ID for a child run; ``None`` for the root.
        iteration: Current model-loop count; e.g. ``iteration=0`` at creation.
        status: Lifecycle state; e.g. ``status="running"`` at creation.
        phase: Initial lifecycle phase; e.g. ``phase="before_agent"``.
        usage: Accumulated token counts; e.g. ``usage=Usage()`` initially.
        model_calls: Gateway call count; e.g. ``model_calls=0`` initially.
        model_turns: Ordered model trace; e.g. ``model_turns=[]`` initially.
        tool_calls: Issued tool trace; e.g. ``tool_calls=[]`` initially.
        pending_tool_calls: Unresolved call list; e.g.
            ``pending_tool_calls=[]`` initially.
        domain_state: Workflow checkpoint data; e.g.
            ``domain_state={"chapter_id": "ch.00012"}``.
        conversation: Attached transcript object or ``None`` before host setup.
        context_budget_report: Latest report or ``None`` before measurement.
        final_candidate: Candidate assistant message or ``None`` before a reply.
        terminal_result: Terminal/suspended result or ``None`` while running.
        truncation_retries: Retry count; e.g. ``truncation_retries=0`` initially.
        suspension: Suspension details or ``None`` while the run is active.
        checkpoint_version: Checkpoint number; e.g. ``checkpoint_version=0`` initially.
        progress_guard: Run-local guard state; defaults to a fresh state.
    """
    run_id: str
    invocation: AgentInvocation
    root_run_id: str = ""
    parent_run_id: str | None = None
    iteration: int = 0
    status: AgentStatus = "running"
    phase: str = "before_agent"
    usage: Usage = field(default_factory=Usage)
    model_calls: int = 0
    model_turns: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    pending_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    domain_state: dict[str, Any] = field(default_factory=dict)
    conversation: Any = None
    context_budget_report: Any = None
    final_candidate: Message | None = None
    terminal_result: AgentResult | None = None
    after_tool_pending: bool = False
    approval_resolution: bool = False
    truncation_retries: int = 0
    suspension: Any = None
    checkpoint_version: int = 0
    progress_guard: ProgressGuardState = field(default_factory=ProgressGuardState)

    def __post_init__(self) -> None:
        """Fill the root run identity and validate initial run counters.

            Returns:
                Returns ``None`` after validation; immutable types also replace metadata with a read-only shallow copy.

                None; sets ``root_run_id`` to ``run_id`` when omitted.

            Raises:
                ValueError: If run ID or phase is empty, or counters are negative.

            Example:
                Given ``chapter_invocation`` for ``ch.00012``, ``RunState(run_id="run-novel7-ch12", invocation=chapter_invocation)`` starts with ``root_run_id == "run-novel7-ch12"``, ``status == "running"``, and ``phase == "before_agent"``.
        """
        if not self.run_id:
            raise ValueError("run_id must not be empty")
        if not self.root_run_id:
            self.root_run_id = self.run_id
        if self.iteration < 0:
            raise ValueError("iteration must be non-negative")
        if self.model_calls < 0:
            raise ValueError("model_calls must be non-negative")
        if not self.phase:
            raise ValueError("run phase must not be empty")


@dataclass(frozen=True)
class AgentResult:
    """Immutable terminal or suspended result returned by ``Agent.invoke``.

        ``output`` is copied into a read-only mapping. Failed results must include an
        ``AgentError``; ``running`` is an internal state and is never a result status.

    Example:
        A chapter extraction run that finishes after two model turns can return
        ``AgentResult("completed", answer="chapter facts saved", iterations=2,
        output={"entities_created": 3})``. The result exposes three created
        entities through ``result.output["entities_created"]``.

    Attributes:
        status: Terminal lifecycle status. Shape: ``AgentStatus``; for a
            successful extraction use ``"completed"``.
        answer: Human-readable result summary. Shape: ``str``; e.g.
            ``"chapter facts saved"``.
        usage: Normalized token usage. Shape: ``Usage``; e.g.
            ``Usage(prompt_tokens=1200, completion_tokens=180)`` for the run.
        iterations: Number of model-loop iterations. Shape: non-negative
            ``int``; e.g. ``2`` for a two-turn extraction.
        error: Failure details, absent on success. Shape: ``AgentError | None``;
            e.g. ``None`` for the successful extraction above.
        output: Structured domain output. Shape: read-only
            ``Mapping[str, Any]``; e.g. ``{"entities_created": 3}``.

    Args:
        status: Terminal lifecycle status; e.g. ``status="completed"`` after
            successful chapter extraction.
        answer: Human-readable outcome; e.g. ``answer="chapter facts saved"``.
        usage: Token counters for the run; e.g.
            ``usage=Usage(prompt_tokens=1200, completion_tokens=180)``.
        iterations: Completed model-loop iterations; e.g. ``iterations=2``.
        error: Failure details or ``None``; e.g. ``error=None`` on success.
        output: Structured result fields; e.g.
            ``output={"entities_created": 3}``.
    """
    status: AgentStatus
    answer: str = ""
    usage: Usage = field(default_factory=Usage)
    iterations: int = 0
    error: AgentError | None = None
    output: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate terminal status/counters and freeze the output mapping.

            Returns:
                Returns ``None`` after validation; immutable types also replace metadata with a read-only shallow copy.

                None; stores a read-only shallow copy of ``output``.

            Raises:
                ValueError: If status is unsupported/running, iterations are negative,
                or a failed result has no error.

            Example:
                ``AgentResult("failed", error=AgentError("model_timeout", "request timed out"))``
                is accepted, while a failed result without ``error`` raises
                ``ValueError``.
        """
        if self.status not in {
            "suspended", "completed", "aborted", "failed", "max_iterations"
        }:
            raise ValueError(f"invalid AgentResult status: {self.status!r}")
        if self.status == "running":
            raise ValueError("AgentResult cannot have running status")
        if self.iterations < 0:
            raise ValueError("iterations must be non-negative")
        if self.status == "failed" and self.error is None:
            raise ValueError("failed AgentResult requires AgentError")
        object.__setattr__(self, "output", MappingProxyType(dict(self.output)))
