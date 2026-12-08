"""OpenAI-compatible SDK adapters for provider-neutral model contracts."""

from __future__ import annotations

import asyncio
import inspect
from copy import deepcopy
from typing import Any, Mapping

from agent.model import (
    Message,
    ModelError,
    ModelGateway,
    ModelRequest,
    ModelResponse,
    ToolCall,
    Usage,
)


def _value(source: Any, name: str, default=None):
    """Read a field from a mapping or attribute-based provider object.

        Args:
            source: Mapping or SDK response object. Example: ``{"id": "req-1"}``. Shape: ``Any``; example: ``source={"id": "req-ch12", "status": "ok"}``.
            name: Field name. Example: ``"id"``. Shape: ``str``; example: ``name="id"``.
            default: Value returned when absent; example: ``None``. Shape: ``Any (unannotated)``; example: ``default=None``.

        Returns:
            Returns the mapping value or object attribute named by ``name``; returns ``default`` when neither exists.

            Mapping value, object attribute, or default; example: ``"req-1"``.

        Example:
            ``result = _value(source={"id": "req-ch12", "status": "ok"}, name="id", default=None)``
    """
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _non_negative_int(value: Any) -> int:
    """Convert provider usage to a non-negative integer, defaulting invalid values to zero.

        Args:
            value: Numeric-like provider field. Example: ``"12"``. Shape: ``Any``; example: ``value="12"``.

        Returns:
            Returns ``12`` for this numeric string; negative, non-integer, or boolean inputs become ``0``.

            Non-negative integer; example: ``12``.

        Example:
            ``result = _non_negative_int(value="12")``
    """
    if value is None:
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def model_response_from_openai(raw: Any) -> ModelResponse:
    """Normalize an OpenAI-compatible response without leaking SDK objects.

        Args:
            raw: Mapping or SDK response with ``choices[0].message`` and optional usage. Shape: ``Any``; example: ``raw={"id": "req-ch12", "choices": [{"message": {"role": "assistant", "content": "Lin finds the brass key."}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1200, "completion_tokens": 24}}``.
            Example: ``{"choices": [{"message": {"role": "assistant", "content": "Hi"}}]}``.

        Returns:
            Returns a provider-neutral ``ModelResponse`` whose assistant content is ``"Lin finds the brass key."`` and whose usage is ``1200/24`` tokens.

            Provider-neutral ModelResponse with assistant Message, optional Usage,
            finish reason, and request ID.

        Raises:
            ModelError: If provider payload lacks required response fields or cannot be normalized.

        Example:
            ``result = model_response_from_openai(raw={"id": "req-ch12", "choices": [{"message": {"role": "assistant", "content": "Lin finds the brass key."}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1200, "completion_tokens": 24}})``
    """

    try:
        choices = _value(raw, "choices") or ()
        if not choices:
            raise ValueError("provider response has no choices")
        choice = choices[0]
        raw_message = _value(choice, "message")
        if raw_message is None:
            raise ValueError("provider response choice has no message")
        calls = []
        for raw_call in _value(raw_message, "tool_calls", ()) or ():
            function = _value(raw_call, "function")
            if function is None:
                raise ValueError("provider tool call has no function")
            calls.append(ToolCall(
                id=str(_value(raw_call, "id", "")),
                name=str(_value(function, "name", "")),
                arguments=_value(function, "arguments", "{}"),
            ))
        message = Message(
            role="assistant",
            content=_value(raw_message, "content", "") or "",
            tool_calls=tuple(calls),
        )
        raw_usage = _value(raw, "usage")
        usage = None
        if raw_usage is not None:
            usage = Usage(
                prompt_tokens=_non_negative_int(
                    _value(raw_usage, "prompt_tokens")
                ),
                completion_tokens=_non_negative_int(
                    _value(raw_usage, "completion_tokens")
                ),
                cache_hit_tokens=_non_negative_int(
                    _value(
                        raw_usage,
                        "prompt_cache_hit_tokens",
                        _value(raw_usage, "cache_read_tokens"),
                    )
                ),
                cache_miss_tokens=_non_negative_int(
                    _value(raw_usage, "prompt_cache_miss_tokens")
                ),
            )
        return ModelResponse(
            message=message,
            usage=usage,
            finish_reason=_value(choice, "finish_reason"),
            provider_request_id=_value(raw, "id"),
        )
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError(
            "invalid_model_response",
            f"Invalid OpenAI-compatible response: {type(exc).__name__}: {exc}",
            provider="openai-compatible",
        ) from exc


def _provider_error(exc: Exception) -> ModelError:
    """Classify an SDK exception into a stable provider-neutral error.

        Args:
            exc: Exception raised by an SDK client. Shape: ``Exception``; example: ``exc=TimeoutError("provider timed out")``.

        Returns:
            Returns a ``ModelError`` with a stable transport failure code and retry metadata derived from the SDK exception.

            ModelError with stable code, retryability, provider name, and status code;
            example: ``ModelError("rate_limited", "HTTP 429: rate limit exceeded", retryable=True, provider="openai-compatible")``.

        Example:
            ``result = _provider_error(exc=TimeoutError("provider timed out"))``
    """
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__.lower()
    if status == 429 or "ratelimit" in name:
        code, retryable = "rate_limited", True
    elif status in {401, 403} or "authentication" in name or "permission" in name:
        code, retryable = "provider_auth_error", False
    elif status is not None and status >= 500:
        code, retryable = "provider_unavailable", True
    elif "timeout" in name or "connection" in name:
        code, retryable = "provider_unavailable", True
    elif status == 400:
        code, retryable = "invalid_model_request", False
    else:
        code, retryable = "provider_error", False
    return ModelError(
        code,
        f"{type(exc).__name__}: {exc}",
        retryable=retryable,
        provider="openai-compatible",
        status_code=status,
    )


class OpenAICompatibleGateway:
    """Translate normalized model calls to injected OpenAI-compatible clients.

        Example:
            ``OpenAICompatibleGateway(model="model-a", async_client=client)``

        Args:
            model: ``str``; Shape: ``str``; example: ``model="gpt-4o-mini"``.
            async_client: ``Any (unannotated)``; Shape: ``Any (unannotated)``; example: ``async_client=async_client``.
            sync_client: ``Any (unannotated)``; Shape: ``Any (unannotated)``; example: ``sync_client=sync_client``.
            max_concurrent: ``int``; Shape: ``int``; example: ``max_concurrent=3``.
    """

    def __init__(
        self,
        *,
        model: str,
        async_client=None,
        sync_client=None,
        max_concurrent: int = 3,
    ):
        """Bind model clients and configure concurrent async request capacity.

            Args:
                model: Non-empty model identifier. Example: ``"model-a"``. Shape: ``str``; example: ``model="gpt-4o-mini"``.
                async_client: Optional async SDK-compatible client. Shape: ``Any (unannotated)``; example: ``async_client=async_client``.
                sync_client: Optional synchronous SDK-compatible client. Shape: ``Any (unannotated)``; example: ``sync_client=sync_client``.
                max_concurrent: Positive semaphore capacity. Example: ``3``. Shape: ``int``; example: ``max_concurrent=3``.

            Raises:
                ValueError: If model is empty or concurrency limit is not positive.

            Returns:
                Returns ``None`` after storing the configured model and clients and creating the bounded async semaphore.

                The gateway does not make a provider request during construction.

            Example:
                ``gateway = OpenAICompatibleGateway(model="gpt-4o-mini", async_client=async_client, sync_client=sync_client, max_concurrent=3)``
        """
        if not model:
            raise ValueError("gateway model must not be empty")
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be positive")
        self.model = model
        self.async_client = async_client
        self.sync_client = sync_client
        self._semaphore = asyncio.Semaphore(max_concurrent)

    @staticmethod
    def request_kwargs(request: ModelRequest) -> dict[str, Any]:
        """Convert normalized request fields to SDK completion keyword arguments.

            Args:
                request: Provider-neutral request carrying the chapter-drafting model, messages, output-token limit, and optional tool declarations.

            Returns:
                Returns new provider keyword arguments containing model, serialized messages, max output tokens, and any allowed options or tools.

                New SDK kwargs dictionary. For a chapter draft request it contains ``{"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Draft chapter 12 from this outline."}], "max_tokens": 1200}``; permitted request options and serialized tools are included only when present.

            Example:
                ``kwargs = gateway.request_kwargs(request=chapter_request)``
        """
        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": [message.to_provider_dict() for message in request.messages],
            "max_tokens": request.max_output_tokens,
        }
        if request.tools:
            kwargs["tools"] = [deepcopy(dict(tool)) for tool in request.tools]
            kwargs["tool_choice"] = "auto"
        kwargs.update(deepcopy(dict(request.options)))
        return kwargs

    async def invoke_raw(self, request: ModelRequest):
        """Invoke the injected async SDK and return its unnormalized response.

            Args:
                request: Normalized model request. Shape: ``ModelRequest``; example: ``request=chapter_request``.

            Returns:
                Returns the raw async SDK completion response; normalization is performed by ``complete``.

                Raw provider SDK response object.

            Raises:
                ModelError: If the client is unavailable or provider invocation fails.

            Example:
                ``raw = await gateway.invoke_raw(request=chapter_request)``
        """
        if self.async_client is None:
            raise ModelError(
                "async_model_client_unavailable",
                "No async OpenAI-compatible client is configured",
                provider="openai-compatible",
            )
        try:
            async with self._semaphore:
                return await self.async_client.chat.completions.create(
                    **self.request_kwargs(request)
                )
        except ModelError:
            raise
        except Exception as exc:
            raise _provider_error(exc) from exc

    def invoke_raw_sync(self, request: ModelRequest):
        """Invoke the injected synchronous SDK and return its raw response.

            Args:
                request: Normalized model request. Shape: ``ModelRequest``; example: ``request=chapter_request``.

            Returns:
                Returns the raw sync SDK completion response; normalization is performed by ``complete_sync``.

                Raw provider SDK response object.

            Raises:
                ModelError: If the client is unavailable or provider invocation fails.

            Example:
                ``raw = gateway.invoke_raw_sync(request=chapter_request)``
        """
        if self.sync_client is None:
            raise ModelError(
                "sync_model_client_unavailable",
                "No sync OpenAI-compatible client is configured",
                provider="openai-compatible",
            )
        try:
            return self.sync_client.chat.completions.create(
                **self.request_kwargs(request)
            )
        except ModelError:
            raise
        except Exception as exc:
            raise _provider_error(exc) from exc

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Invoke the async provider and normalize its response.

            Args:
                request: Normalized model request. Shape: ``ModelRequest``; example: ``request=chapter_request``.

            Returns:
                Returns a normalized assistant ``ModelResponse`` with provider SDK objects removed.

                Provider-neutral ModelResponse.

            Raises:
                ModelError: If provider invocation or normalization fails.

            Example:
                ``response = await gateway.complete(request=chapter_request)``
        """
        return model_response_from_openai(await self.invoke_raw(request))

    def complete_sync(self, request: ModelRequest) -> ModelResponse:
        """Invoke the sync provider and normalize its response.

            Args:
                request: Normalized model request. Shape: ``ModelRequest``; example: ``request=chapter_request``.

            Returns:
                Returns the normalized assistant ``ModelResponse`` produced by the synchronous client.

                Provider-neutral ModelResponse.

            Raises:
                ModelError: If provider invocation or normalization fails.

            Example:
                ``response = gateway.complete_sync(request=chapter_request)``
        """
        return model_response_from_openai(self.invoke_raw_sync(request))


class LegacyInvokeGateway:
    """Adapt existing ``invoke_async(messages, tools)`` test/host clients.

        Args:
            client: ``Any (unannotated)``; Shape: ``Any (unannotated)``; example: ``client=legacy_client``.
            model: ``str``; Shape: ``str``; example: ``model="gpt-4o-mini"``.

        Example:
            ``item = LegacyInvokeGateway(client=legacy_client, model="gpt-4o-mini")``
    """

    def __init__(self, client, *, model: str):
        """Adapt a legacy client using its own model name or the supplied fallback.

            Args:
                client: Existing client exposing ``invoke_async(messages, tools=None)``;
                    the gateway passes provider-neutral message dictionaries and the
                    projected tool schema list.
                model: Fallback model identifier used when the client does not expose
                    its own model name, such as ``"gpt-4o-mini"``.

            Returns:
                Returns ``None`` after retaining the client and fallback model; the client is not invoked yet.

                ``None``.

            Example:
                ``legacy_gateway = LegacyInvokeGateway(client=legacy_client, model="gpt-4o-mini")``
        """
        self.client = client
        self.model = getattr(client, "model", None) or model

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Call the legacy raw-response API and normalize its response.

            Args:
                request: Normalized model request. Shape: ``ModelRequest``; example: ``request=chapter_request``.

            Returns:
                Returns the provider-neutral assistant ``ModelResponse`` normalized from the legacy client response.

                Provider-neutral ModelResponse.

            Raises:
                ModelError: If the client lacks ``invoke_async`` or invocation fails.

            Example:
                ``response = await legacy_gateway.complete(request=chapter_request)``
        """
        invoke = getattr(self.client, "invoke_async", None)
        if invoke is None:
            raise ModelError(
                "legacy_model_client_invalid",
                "Legacy model client does not implement invoke_async",
            )
        kwargs = {
            "tools": [deepcopy(dict(tool)) for tool in request.tools] or None,
        }
        parameters = inspect.signature(invoke).parameters.values()
        if any(parameter.kind == inspect.Parameter.VAR_KEYWORD
               for parameter in parameters) or "max_tokens" in {
                   parameter.name for parameter in parameters
               }:
            kwargs["max_tokens"] = request.max_output_tokens
        raw = await invoke(
            [message.to_provider_dict() for message in request.messages],
            **kwargs,
        )
        return model_response_from_openai(raw)


def ensure_model_gateway(value, *, model: str) -> ModelGateway:
    """Return an existing gateway or wrap a legacy invoke client.

        Args:
            value: ModelGateway implementation or legacy client. Shape: ``Any (unannotated)``; example: ``value=legacy_client``.
            model: Fallback model name used by the compatibility adapter. Shape: ``str``; example: ``model="gpt-4o-mini"``.

        Returns:
            Returns ``value`` unchanged when it already satisfies ``ModelGateway``; otherwise returns a ``LegacyInvokeGateway`` using the fallback model.

            ModelGateway-compatible object.

        Example:
            ``result = ensure_model_gateway(value=legacy_client, model="gpt-4o-mini")``
    """
    if isinstance(value, ModelGateway):
        return value
    return LegacyInvokeGateway(value, model=model)
