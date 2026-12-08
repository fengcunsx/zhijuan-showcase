"""Provider-neutral model contracts used by the Agent kernel."""

from __future__ import annotations

import json
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping, Protocol, runtime_checkable


MessageRole = Literal["system", "user", "assistant", "tool"]


def _frozen_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Deep-copy a mapping into a read-only proxy.

    Args:
        value: Model options or tool arguments to copy into an immutable proxy.
            Shape: ``Mapping[str, Any] | None``; e.g.
            ``{"temperature": 0.2}`` when configuring sampling.

    Returns:
        Shape: read-only mapping proxy; for sampling configuration it exposes
        ``{"temperature": 0.2}``.

        Immutable mapping proxy containing a deep copy of supplied settings.

    Example:
        ``_frozen_mapping({"temperature": 0.2})`` exposes a read-only setting;
        assigning ``frozen["temperature"]`` raises ``TypeError``.
    """
    return MappingProxyType(deepcopy(dict(value or {})))


@dataclass(frozen=True)
class ToolCall:
    """One provider-neutral model-requested tool call.

    Attributes:
        id: Provider call identifier. Shape: ``str``; e.g. ``"call-17"``.
        name: Registered tool requested by the model. Shape: ``str``; e.g.
            ``"search_chapter"``.
        arguments: JSON text or mapping for that tool's schema. Shape:
            ``str | Mapping[str, Any]``; e.g.
            ``{"chapter_id": "ch.00012", "query": "brass key"}``.

    Example:
        When the model requests a chapter search, construct
        ``ToolCall(id="call-17", name="search_chapter", arguments={"chapter_id": "ch.00012", "query": "brass key"})``. Its arguments are frozen at construction and later serialized for the provider.

    Args:
        id: Provider call ID; e.g. ``id="call-17"``.
        name: Requested tool; e.g. ``name="search_chapter"``.
        arguments: Schema-shaped input; e.g.
            ``arguments={"chapter_id": "ch.00012", "query": "brass key"}``.
    """

    id: str
    name: str
    arguments: str | Mapping[str, Any]

    def __post_init__(self) -> None:
        """Validate required identity fields and freeze mapping arguments.

            Raises:
                ValueError: If the identifier or tool name is empty.
                TypeError: If arguments are neither JSON text nor a mapping.

            Returns:
                Returns ``None`` after validating the ID/name and replacing mapping arguments with an immutable snapshot.

                Provider serialization still preserves the frozen arguments as a plain JSON-compatible mapping.

            Example:
                ``ToolCall("call-17", "search_chapter", {"chapter": "ch.00012"})``
                is valid and freezes its argument mapping. An empty tool name raises
                ``ValueError``.
        """
        if not self.id:
            raise ValueError("tool call id must not be empty")
        if not self.name:
            raise ValueError("tool call name must not be empty")
        if not isinstance(self.arguments, (str, Mapping)):
            raise TypeError("tool call arguments must be JSON text or a mapping")
        if isinstance(self.arguments, Mapping):
            object.__setattr__(self, "arguments", _frozen_mapping(self.arguments))

    def to_provider_dict(self) -> dict[str, Any]:
        """Serialize this call into the OpenAI-compatible function-call shape.

        Returns:
            Shape: provider function-call envelope containing the call ID and
            JSON-encoded function arguments.

            For the chapter search, returns a provider call with ID
            ``"call-17"`` and nested function name ``"search_chapter"``;
            arguments are JSON-encoded as a string.

        Example:
            ``ToolCall("call-17", "search_chapter", {"chapter": "ch.00012"}).to_provider_dict()``
            returns ``{"id": "call-17", "type": "function", "function": {"name": "search_chapter", "arguments": "{\\\"chapter\\\":\\\"ch.00012\\\"}"}}``.
        """
        arguments = self.arguments
        if isinstance(arguments, Mapping):
            arguments = json.dumps(
                dict(arguments),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": arguments,
            },
        }


@dataclass(frozen=True)
class Message:
    """A chat message independent of provider SDK types.

    Attributes:
        role: Provider-neutral message role. Shape: ``MessageRole``; e.g.
            ``"user"`` for a chapter question.
        content: Text content, defaulting to empty. Shape: ``str``; e.g.
            ``"Find the clue in ch.00012."``.
        tool_calls: Assistant-requested tool calls. Shape: ``tuple[ToolCall, ...]``;
            e.g. a tuple containing the ``search_chapter`` call.
        tool_call_id: Provider call ID required for a tool-role result. Shape:
            ``str | None``; e.g. ``"call-17"`` on that result.

    Example:
        ``Message(role="user", content="Find the clue in ch.00012.")``
        represents the caller's chapter question; the model's reply uses role
        ``"assistant"``.

    Args:
        role: Message role; e.g. ``role="user"`` for chapter input.
        content: Message text; e.g. ``content="Find the clue in ch.00012."``.
        tool_calls: Assistant tool requests; e.g. ``tool_calls=(search_call,)``.
        tool_call_id: Matching provider call ID on tool results; e.g.
            ``tool_call_id="call-17"``.
    """

    role: MessageRole
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        """Validate role/content and role-specific tool fields.

            Raises:
                ValueError: If role or tool-call placement is invalid.
                TypeError: If content is not text.

            Returns:
                Returns ``None`` after checking role/content and tool-call placement.

                Invalid tool-role or assistant-call combinations raise ``ValueError`` before provider serialization.

            Example:
                ``Message(role="tool", content="Found two matching passages.",
                tool_call_id="call-17")`` passes validation. A tool-role message
                without ``tool_call_id`` raises ``ValueError``.
        """
        if self.role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"unsupported message role: {self.role!r}")
        if not isinstance(self.content, str):
            raise TypeError("message content must be text")
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))
        if self.role != "assistant" and self.tool_calls:
            raise ValueError("only assistant messages may contain tool calls")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("tool messages require tool_call_id")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("only tool messages may contain tool_call_id")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Message":
        """Normalize one provider-style message mapping.

        Args:
            value: Provider-style message mapping. Shape:
                ``Mapping[str, Any]``; e.g. ``{"role": "user", "content":
                "Find the clue in ch.00012."}``.

        Returns:
            Shape: validated ``Message`` carrying the mapped role, content,
            and any tool metadata.

            For the example input, returns a user-role message with content
            ``"Find the clue in ch.00012."``.

        Example:
            ``Message.from_dict({"role": "user", "content": "Find the clue in ch.00012."})`` returns a user-role ``Message`` with that content.
        """
        tool_calls = []
        for item in value.get("tool_calls") or ():
            function = item.get("function") or {}
            tool_calls.append(ToolCall(
                id=str(item.get("id") or ""),
                name=str(function.get("name") or ""),
                arguments=function.get("arguments", "{}"),
            ))
        return cls(
            role=value.get("role", "user"),
            content=value.get("content") or "",
            tool_calls=tuple(tool_calls),
            tool_call_id=value.get("tool_call_id"),
        )

    def to_provider_dict(self) -> dict[str, Any]:
        """Serialize the message and optional tool metadata for a provider.

        Returns:
            Shape: provider-style message dictionary with ``role`` and
            ``content``, plus tool fields only when present.

            A tool result for call ``call-17`` becomes ``{"role": "tool",
            "content": "Found two matching passages.", "tool_call_id":
            "call-17"}``.

        Example:
            A tool result message with call ID ``call-17`` serializes to
            ``{"role": "tool", "content": "Found two matching passages.",
            "tool_call_id": "call-17"}``.
        """
        value: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            value["tool_calls"] = [call.to_provider_dict() for call in self.tool_calls]
        if self.tool_call_id is not None:
            value["tool_call_id"] = self.tool_call_id
        return value


@dataclass(frozen=True)
class Usage:
    """Normalized token usage for one model request.

    Attributes:
        prompt_tokens: Tokens sent to the provider. Shape: non-negative ``int``;
            e.g. ``1200`` for a chapter extraction prompt.
        completion_tokens: Tokens generated by the provider. Shape:
            non-negative ``int``; e.g. ``180`` for the extracted facts.
        cache_hit_tokens: Provider-reported cached input count. Shape:
            non-negative ``int``; e.g. ``900`` when the prompt prefix is reused.
        cache_miss_tokens: Provider-reported uncached input count. Shape:
            non-negative ``int``; e.g. ``300`` for newly added chapter text.

    Example:
        For a chapter extraction request with 1,200 input tokens and 180 output
        tokens, ``Usage(prompt_tokens=1200, completion_tokens=180)`` reports
        ``total_tokens == 1380``.

    Args:
        prompt_tokens: Input token count; e.g. ``prompt_tokens=1200``.
        completion_tokens: Generated token count; e.g.
            ``completion_tokens=180``.
        cache_hit_tokens: Cached input count; e.g. ``cache_hit_tokens=900``.
        cache_miss_tokens: Uncached input count; e.g.
            ``cache_miss_tokens=300``.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0

    def __post_init__(self) -> None:
        """Require every usage field to be a non-negative integer, excluding bool.

            Returns:
                Returns ``None`` after confirming every supplied token count is a non-negative integer (``bool`` is rejected).

                The normalized counts remain available through the immutable usage fields.

            Example:
                ``Usage(prompt_tokens=1200, completion_tokens=180)`` is valid and
                reports 1,380 total tokens; ``Usage(prompt_tokens=-1)`` raises
                ``ValueError``.
        """
        for name in (
            "prompt_tokens",
            "completion_tokens",
            "cache_hit_tokens",
            "cache_miss_tokens",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    @property
    def total_tokens(self) -> int:
        """Return prompt plus completion tokens.

        Returns:
            Shape: integer token count; for the usage above, ``1380``.

            Sum of input and generated tokens; for the usage above, ``1380``.

        Example:
            ``Usage(prompt_tokens=1200, completion_tokens=180).total_tokens``
            evaluates to ``1380``.
        """
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, int]:
        """Return all usage counters as a plain integer mapping.

        Returns:
            Shape: ``dict[str, int]`` containing the four usage counters.

            For that request, ``{"prompt_tokens": 1200, "completion_tokens":
            180, "cache_hit_tokens": 0, "cache_miss_tokens": 0}``.

        Example:
            ``Usage(prompt_tokens=1200, completion_tokens=180).to_dict()``
            returns ``{"prompt_tokens": 1200, "completion_tokens": 180,
            "cache_hit_tokens": 0, "cache_miss_tokens": 0}``.
        """
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
        }


_RESERVED_MODEL_OPTIONS = frozenset({
    "model", "messages", "tools", "tool_choice", "max_tokens",
})


@dataclass(frozen=True)
class ModelRequest:
    """Normalized request sent by AgentRunner through a ModelGateway.

    Attributes:
        messages: Non-empty provider-neutral conversation. Shape:
            ``tuple[Message, ...]``; e.g. one user message asking to find a
            clue in ``ch.00012``.
        model: Non-empty gateway model ID. Shape: ``str``; e.g.
            ``"gpt-4o-mini"``.
        tools: Immutable function-schema tuple. Shape:
            ``tuple[Mapping[str, Any], ...]``; e.g. the registered
            ``search_chapter`` function schema.
        max_output_tokens: Positive response ceiling. Shape: ``int``; e.g.
            ``512`` for a concise extraction step.
        run_id: Owning Agent run ID. Shape: ``str``; e.g.
            ``"run-novel7-ch12"``.
        iteration: Non-negative model-loop count. Shape: ``int``; e.g. ``1``
            for the first model request.
        options: Immutable provider settings excluding reserved request keys.
            Shape: ``Mapping[str, Any]``; e.g. ``{"temperature": 0.2}``.

    Example:
        A first extraction turn can be represented as
        ``ModelRequest.from_dicts([{"role": "user", "content": "Find the clue in ch.00012."}], model="gpt-4o-mini", max_output_tokens=512, run_id="run-novel7-ch12", iteration=1, options={"temperature": 0.2})``.

    Args:
        messages: Provider-style conversation mappings; e.g.
            ``({"role": "user", "content": "Find the clue in ch.00012."},)``.
        model: Gateway model ID; e.g. ``"gpt-4o-mini"``.
        tools: Function schemas available to the model; e.g. the registered
            ``search_chapter`` schema, or ``()`` when no tools are enabled.
        max_output_tokens: Positive generation ceiling; e.g. ``512``.
        run_id: Agent run identity; e.g. ``"run-novel7-ch12"``.
        iteration: Model-loop iteration; e.g. ``1`` for the initial request.
        options: Provider-specific settings; e.g. ``{"temperature": 0.2}``.
    """

    messages: tuple[Message, ...]
    model: str
    tools: tuple[Mapping[str, Any], ...] = ()
    max_output_tokens: int = 4096
    run_id: str = ""
    iteration: int = 0
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Freeze collections and validate request invariants.

            Raises:
                ValueError: If messages/model are absent, limits invalid, or reserved
                request fields appear in ``options``.
                TypeError: If any message is not a ``Message`` instance.

            Returns:
                Returns ``None`` after tuple-normalizing messages, freezing options, and validating model and token limits.

                Invalid requests fail before a gateway receives the request.

            Example:
                A request containing the user message ``"Find the clue in ch.00012."``
                is accepted; passing an empty ``messages`` sequence raises
                ``ValueError``.
        """
        object.__setattr__(self, "messages", tuple(self.messages))
        if not self.messages:
            raise ValueError("model request requires at least one message")
        if not all(isinstance(message, Message) for message in self.messages):
            raise TypeError("model request messages must be Message instances")
        if not self.model:
            raise ValueError("model request model must not be empty")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if self.iteration < 0:
            raise ValueError("iteration must be non-negative")
        object.__setattr__(
            self,
            "tools",
            tuple(_frozen_mapping(tool) for tool in self.tools),
        )
        options = dict(self.options)
        overlap = _RESERVED_MODEL_OPTIONS & options.keys()
        if overlap:
            raise ValueError(
                f"model options cannot override request fields: {sorted(overlap)}"
            )
        object.__setattr__(self, "options", _frozen_mapping(options))

    @classmethod
    def from_dicts(
        cls,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        tools: Sequence[Mapping[str, Any]] | None = None,
        max_output_tokens: int = 4096,
        run_id: str = "",
        iteration: int = 0,
        options: Mapping[str, Any] | None = None,
    ) -> "ModelRequest":
        """Build a request from provider-style message dictionaries.

        Args:
            messages: Provider-style role/content mappings. Shape:
                ``Sequence[Mapping[str, Any]]``; e.g.
                ``[{"role": "user", "content": "Find the clue in ch.00012."}]``.
            model: Non-empty gateway model ID; e.g. ``"gpt-4o-mini"``.
            tools: Optional provider tool schemas; e.g. the registered
                ``search_chapter`` function definition or ``None`` when tools
                are disabled.
            max_output_tokens: Positive output ceiling; e.g. ``512``.
            run_id: Owning run identity; e.g. ``"run-novel7-ch12"``.
            iteration: Non-negative model-loop count; e.g. ``1`` on the first
                request.
            options: Provider options not overriding request fields; e.g.
                ``{"temperature": 0.2}``.

        Returns:
            Shape: immutable ``ModelRequest`` whose message mappings have been
            converted to ``Message`` instances.

            Validated immutable request instance.

        Raises:
            ValueError: If the resulting request violates a value invariant.

        Example:
            ``ModelRequest.from_dicts([{"role": "user", "content": "Find the clue in ch.00012."}], model="gpt-4o-mini", tools=(), max_output_tokens=512, run_id="run-novel7-ch12", iteration=1)`` returns an immutable request whose one message is a ``Message`` instance and whose iteration is ``1``.
        """
        return cls(
            messages=tuple(Message.from_dict(message) for message in messages),
            model=model,
            tools=tuple(tools or ()),
            max_output_tokens=max_output_tokens,
            run_id=run_id,
            iteration=iteration,
            options=options or {},
        )


@dataclass(frozen=True)
class ModelResponse:
    """Normalized model response without provider SDK objects.

    Attributes:
        message: Assistant reply to the model request. Shape: ``Message``;
            e.g. ``Message(role="assistant", content="The clue is in the cellar.")``.
        usage: Provider token counts, when reported. Shape: ``Usage | None``;
            e.g. ``Usage(prompt_tokens=1200, completion_tokens=24)``.
        finish_reason: Provider completion reason, when present. Shape:
            ``str | None``; e.g. ``"stop"`` after a text response.
        provider_request_id: Provider-assigned request ID, when present. Shape:
            ``str | None``; e.g. ``"req-7f3a"`` for the logged request.

    Example:
        ``ModelResponse(message=Message(role="assistant", content="Hi"))``

    Args:
        message: Assistant-role reply; e.g.
            ``message=Message(role="assistant", content="The clue is in the cellar.")``.
        usage: Optional normalized counters; e.g.
            ``usage=Usage(prompt_tokens=1200, completion_tokens=24)``.
        finish_reason: Optional provider stop reason; e.g.
            ``finish_reason="stop"``.
        provider_request_id: Optional provider ID; e.g.
            ``provider_request_id="req-7f3a"``.
    """

    message: Message
    usage: Usage | None = None
    finish_reason: str | None = None
    provider_request_id: str | None = None

    def __post_init__(self) -> None:
        """Require the response message to have assistant role.

            Raises:
                ValueError: If ``message.role`` is not ``"assistant"``.

            Returns:
                Returns ``None`` when the response message has assistant role.

                A non-assistant message is rejected before the response enters AgentRunner.

            Example:
                ``ModelResponse(message=Message(role="assistant", content="The clue is in the cellar."), usage=Usage(prompt_tokens=1200, completion_tokens=24), finish_reason="stop")``
                passes validation. Supplying a user-role message raises
                ``ValueError``.
        """
        if self.message.role != "assistant":
            raise ValueError("model response message must have role='assistant'")


class ModelError(RuntimeError):
    """Stable provider-boundary failure used by Agent code and retry policy.

    Args:
        code: Stable failure category; e.g. ``"rate_limited"``.
        message: Safe summary shown to the caller; e.g.
            ``"Request was throttled"``.
        retryable: Whether policy may retry this provider failure; e.g.
            ``True`` for a transient throttle.
        provider: Provider adapter name; e.g. ``"openai-compatible"``.
        status_code: HTTP-like status if available; e.g. ``429``.

    Example:
        A throttled request can be represented as ``ModelError("rate_limited", "Request was throttled", retryable=True, provider="openai-compatible", status_code=429)``.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        provider: str = "",
        status_code: int | None = None,
    ):
        """Create a provider-neutral model failure with retry metadata.

            Args:
                code: Stable machine-readable failure code; e.g.
                    ``"rate_limited"``.
                message: Safe failure description; e.g.
                    ``"Request was throttled"``.
                retryable: Whether caller policy may retry; example: ``True``. Shape: ``bool``; example: ``retryable=True``.
                provider: Provider adapter name; e.g. ``"openai-compatible"``.
                status_code: Optional HTTP-like response code; e.g. ``429``.

            Returns:
                Returns ``None`` after storing the normalized failure code, provider, status code, and retryability as exception attributes.

                Raising the exception preserves these attributes for the runner retry policy.

            Example:
                A throttled provider request can be represented as
                ``ModelError("rate_limited", "Request was throttled", retryable=True, provider="openai-compatible", status_code=429)``.
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.provider = provider
        self.status_code = status_code

    def to_dict(self) -> dict[str, Any]:
        """Return stable model-error metadata without traceback details.

        Returns:
            Shape: ``dict[str, Any]`` containing ``code``, ``message``,
            ``retryable``, ``provider``, and ``status_code``.

            Mapping with code, message, retryable, provider, and status code;
            For that throttled request, the mapping is ``{"code": "rate_limited", "message": "Request was throttled", "retryable": True, "provider": "openai-compatible", "status_code": 429}``.

        Example:
            ``ModelError("rate_limited", "Request was throttled", retryable=True, provider="openai-compatible", status_code=429).to_dict()``
            returns ``{"code": "rate_limited", "message": "Request was throttled", "retryable": True, "provider": "openai-compatible", "status_code": 429}``.
        """
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "provider": self.provider,
            "status_code": self.status_code,
        }


@runtime_checkable
class ModelGateway(Protocol):
    """The Agent kernel's only model execution dependency.

    Attributes:
        model: Configured model ID used to route requests. Shape: ``str``;
            e.g. ``"gpt-4o-mini"`` for chapter extraction.

    Example:
        The AgentRunner receives an implementation configured for
        ``"gpt-4o-mini"`` and calls ``complete(request)`` with a
        ``ModelRequest``; the gateway returns a provider-neutral
        ``ModelResponse`` containing the assistant's chapter answer.
    """

    model: str

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Complete one normalized model request.

        Args:
            request: Provider-neutral model request. Shape: ``ModelRequest``;
                e.g. a request whose user message asks to find a clue in
                ``ch.00012`` and whose ``run_id`` is ``"run-novel7-ch12"``.

        Returns:
            Shape: ``ModelResponse`` containing an assistant-role message and
            optional normalized usage.

            For the chapter lookup, a response may contain assistant text
            ``"The clue is in the cellar."`` and usage of 1,200 prompt plus 24
            completion tokens.

        Raises:
            ModelError: On a provider-boundary failure.

        Example:
            Awaiting ``gateway.complete(request)`` for the chapter lookup yields a ``ModelResponse``; a provider outage is exposed as ``ModelError`` so the Agent retry policy can classify it.
        """
        ...
