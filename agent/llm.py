"""DeepSeek/OpenAI-compatible model facade.

Agent code consumes the provider-neutral ``ModelGateway`` contract.  The legacy
``invoke*`` methods remain available for graph-memory callers while they migrate.
"""
from __future__ import annotations

from openai import AsyncOpenAI, OpenAI

from graphMemory import config

from agent.model import ModelRequest, ModelResponse
from agent.providers.openai_compatible import OpenAICompatibleGateway


PRO = config.DEEPSEEK_MODEL_OPUS
FLASH = config.DEEPSEEK_MODEL


class LLM:
    """Provide the provider-neutral ModelGateway facade over OpenAI-compatible clients.

    AgentRunner should use ``complete`` and receive a normalized ``ModelResponse``.
    The legacy ``invoke*`` methods preserve raw-response behavior for existing
    graph-memory callers. Inject clients to keep deterministic tests offline.

    Args:
        model: Provider model ID, such as ``"deepseek-chat"`` for a chapter
            extraction request.
        max_concurrent: Maximum concurrent provider requests, such as ``3``.
        async_client: Optional OpenAI-compatible async client; tests inject the
            fake completion client used by ``test_model_gateway``.
        sync_client: Optional matching synchronous client for ``complete_sync``
            and legacy calls.

    Example:
        ``llm = LLM(model="fake", async_client=fake_async_client, sync_client=fake_sync_client)``
        uses deterministic clients while checking normalized and legacy paths."""

    def __init__(
        self,
        model=PRO,
        max_concurrent=3,
        *,
        async_client=None,
        sync_client=None,
    ):
        """Build the gateway with injected clients or clients configured from graphMemory settings.

        When either client is omitted, the matching OpenAI SDK client is created
        with the configured DeepSeek endpoint and API key.

        Args:
            model: Model name forwarded to chat completions, for example
                ``"deepseek-chat"``.
            max_concurrent: Positive async request limit, such as ``3``.
            async_client: Optional injected async client exposing chat
                completions; a test double can return a known assistant reply.
            sync_client: Optional injected sync client exposing chat
                completions; for example, the fixture client returning
                ``"sync"`` in ``test_model_gateway``.

        Returns:
            ``None``; the instance stores the model and a configured
            ``OpenAICompatibleGateway``. Missing SDK configuration errors
            propagate from the underlying client construction.

        Example:
            ``llm = LLM(model="fake", async_client=async_test_client, sync_client=sync_test_client)``
            exercises the adapter without sending a request to DeepSeek."""
        self.model = model
        if async_client is None:
            async_client = AsyncOpenAI(
                api_key=config.DEEPSEEK_API_KEY,
                base_url=config.DEEPSEEK_BASE_URL,
            )
        if sync_client is None:
            sync_client = OpenAI(
                api_key=config.DEEPSEEK_API_KEY,
                base_url=config.DEEPSEEK_BASE_URL,
            )
        self._gateway = OpenAICompatibleGateway(
            model=model,
            async_client=async_client,
            sync_client=sync_client,
            max_concurrent=max_concurrent,
        )

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Send a normalized request asynchronously and normalize the provider response.

        Args:
            request: Validated ``ModelRequest`` with provider-neutral messages,
                model, tools, and output limit. For example, one user message
                asks ``"Find the clue in ch.00012."`` with model
                ``"gpt-4o-mini"`` and run ID ``"run-novel7-ch12"``.

        Returns:
            ``ModelResponse`` containing an assistant ``Message``, optional
            normalized ``Usage``, finish reason, and provider request ID. A
            test response with text ``"The clue is in the cellar."`` becomes
            ``ModelResponse(message=Message(role="assistant", content="The clue is in the cellar."), finish_reason="stop")``.

        Raises:
            ModelError: If the provider boundary reports a request failure.

        Example:
            ``response = await llm.complete(request)`` returns the normalized
            reply that AgentRunner can inspect for text or tool calls."""
        return await self._gateway.complete(request)

    def complete_sync(self, request: ModelRequest) -> ModelResponse:
        """Send a normalized request synchronously through the same gateway boundary.

        Args:
            request: Validated provider-neutral ``ModelRequest``, such as the
                legacy graph-memory prompt converted by ``_request``.

        Returns:
            ``ModelResponse`` with an assistant message and any provider usage
            or finish metadata. A fake sync client returning ``"sync"`` yields
            ``response.message.content == "sync"``.

        Raises:
            ModelError: If the synchronous provider call fails.

        Example:
            ``response = llm.complete_sync(request)`` gives a normalized
            response to a synchronous Agent caller."""
        return self._gateway.complete_sync(request)

    @staticmethod
    def _request(messages, *, model, tools=None, max_tokens=4096, options=None):
        """Convert legacy message/tool arguments into a validated ModelRequest.

        Args:
            messages: Provider-style conversation list, for example
                ``[{"role": "system", "content": "Extract chapter facts."}, {"role": "user", "content": "秦始皇三十四年，李斯上书焚书。"}]``.
            model: Model identifier such as ``"deepseek-chat"``.
            tools: Optional OpenAI function schemas; for example, a
                ``search_entity`` schema requiring a string ``name``.
            max_tokens: Positive response cap, such as ``4096`` for the legacy
                extraction call.
            options: Optional provider options, such as
                ``{"extra_body": {"thinking": {"type": "enabled"}}}``.

        Returns:
            Validated immutable ``ModelRequest`` with normalized ``Message``
            records, ``max_output_tokens=max_tokens``, and frozen options.

        Example:
            ``request = LLM._request([{"role": "user", "content": "林弦现在是什么修为？"}], model="deepseek-chat", max_tokens=512)``
            creates the request used by the legacy memory-query path."""
        return ModelRequest.from_dicts(
            messages,
            model=model,
            tools=tools,
            max_output_tokens=max_tokens,
            options=options,
        )

    async def invoke_async(self, messages, tools=None, max_tokens=4096):
        """Call the legacy raw-response async endpoint for a message list.

        Args:
            messages: OpenAI-style roles/content mappings, for example
                ``[{"role": "user", "content": "林弦现在是什么修为？"}]``.
            tools: Optional provider function schemas, such as the
                ``search_entity`` function schema used by the old agent path.
            max_tokens: Maximum generated tokens, such as ``512`` for a short
                entity lookup answer.

        Returns:
            The raw OpenAI-compatible SDK response, preserving fields such as
            ``choices[0].message.content`` for compatibility. The fake gateway
            response in ``test_model_gateway`` exposes content ``"async"``.

        Example:
            ``raw = await llm.invoke_async([{"role": "user", "content": "林弦现在是什么修为？"}])``
            keeps the response envelope expected by existing graph-memory code."""
        request = self._request(
            messages,
            model=self.model,
            tools=tools,
            max_tokens=max_tokens,
        )
        return await self._gateway.invoke_raw(request)

    def invoke(self, messages, tools=None, max_tokens=4096):
        """Call the legacy raw-response synchronous endpoint.

        Args:
            messages: OpenAI-style messages, for example
                ``[{"role": "user", "content": "查找 ch.00012 中的线索。"}]``.
            tools: Optional provider function schemas; for example, the
                registered chapter-search schema.
            max_tokens: Output token limit, such as ``512`` for the search
                summary.

        Returns:
            Raw provider response object; callers read
            ``response.choices[0].message.content``. The gateway test's fake
            sync response contains ``"sync"``.

        Example:
            ``raw = llm.invoke([{"role": "user", "content": "查找 ch.00012 中的线索。"}])``
            preserves the raw response contract for a synchronous legacy caller."""
        request = self._request(
            messages,
            model=self.model,
            tools=tools,
            max_tokens=max_tokens,
        )
        return self._gateway.invoke_raw_sync(request)

    def invoke_text(self, prompt, max_tokens=8192):
        """Send one prompt synchronously with DeepSeek thinking enabled and return text.

        Args:
            prompt: User prompt, such as ``"Summarize the evidence about 林弦 in ch.00012."``.
            max_tokens: Maximum response length, such as ``1024`` for a short
                evidence summary.

        Returns:
            Assistant message content as ``str``. If the provider message has
            no content, the normalized response supplies an empty string.

        Example:
            ``summary = llm.invoke_text("Summarize the evidence about 林弦 in ch.00012.", max_tokens=1024)``
            returns only the text portion of the provider response."""
        request = self._request(
            [{"role": "user", "content": prompt}],
            model=self.model,
            max_tokens=max_tokens,
            options={"extra_body": {"thinking": {"type": "enabled"}}},
        )
        return self.complete_sync(request).message.content


class LangchainShim:
    """Adapt the legacy LLM text method to callers expecting a LangChain-style result.

    The shim does not create another model client; it delegates prompt
    execution to the supplied ``LLM`` instance.

    Args:
        llm: Configured ``LLM`` facade, such as one using injected fake clients
            in ``test_model_gateway``.

    Example:
        ``shim = LangchainShim(llm)`` lets a compatibility caller use
        ``shim.invoke(prompt).content`` while sharing the same gateway."""

    def __init__(self, llm):
        """Store the LLM facade used to answer compatibility prompts.

        Args:
            llm: ``LLM`` instance exposing ``invoke_text``, such as the fake
                client-backed facade used in the model-gateway contract test.

        Returns:
            ``None``; the facade is stored as ``self._llm`` and is not invoked
            until ``invoke`` receives a prompt.

        Example:
            ``shim = LangchainShim(llm)`` wraps the test facade whose
            ``invoke_text("shim")`` response is ``"sync"``."""
        self._llm = llm

    def invoke(self, prompt):
        """Return a LangChain-shaped object containing the prompt's model text.

        Args:
            prompt: Text sent through ``LLM.invoke_text``, such as
                ``"Summarize the clue in ch.00012."``.

        Returns:
            ``types.SimpleNamespace`` with one ``content`` attribute holding
            the returned string. If the fake LLM returns ``"sync"``, the
            result is ``SimpleNamespace(content="sync")``.

        Example:
            ``result = shim.invoke("Summarize the clue in ch.00012.")`` lets a
            LangChain-shaped caller read ``result.content``."""
        from types import SimpleNamespace
        return SimpleNamespace(content=self._llm.invoke_text(prompt))
