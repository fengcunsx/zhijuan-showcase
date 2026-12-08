"""ReactAgent 通用上下文 middleware。

只迁移调用时机；ContextManager 继续拥有压缩、pin 和消息组装语义。
"""
from agent.middleware import Middleware


class ContextMiddleware:
    """Run context budgeting before assembling each ReactAgent model request.

    The middleware delegates prompt ownership to ``ContextManager``. Its first
    hook measures the current prompt and compresses if needed; its second hook
    assembles the post-compression messages for the provider.

    Example:
        Register both operations in their required order before a chapter
        extraction request reaches the model::

            from agent.hooks import HookRegistry

            hooks = HookRegistry()
            middleware = ContextMiddleware()
            middleware.install(hooks)
    """

    def install(self, hooks):
        """Register compression then assembly before each model invocation.

        Args:
            hooks: ``HookRegistry`` that owns this Agent's lifecycle callbacks.
                Both callbacks are registered on its ``"before_model"`` phase.

        Returns:
            ``None``. The registry is mutated in place: ``compress`` is
            registered before ``assemble`` so compression sees the current
            prompt and assembly observes any updated context.

        Example:
            ``middleware.install(hooks)``
        """
        hooks.on("before_model", self.compress)
        hooks.on("before_model", self.assemble)

    async def compress(self, ctx):
        """Measure the pending prompt and let ContextManager compress if needed.

        Args:
            ctx: ``HookCtx`` populated by the Agent runner with ``agent.cm``
                and the current state mapping. For a chapter turn, state can
                include ``{"chapter_id": "ch.00012", "world_id": "W0"}``.

        Returns:
            ``None``. The context receives ``precompression_budget_report``,
            ``compression_prompt_tokens``, ``compression_status``, and
            ``reprojection_diagnostics`` for the later request/logging stages.

        Example:
            The model hook measures the prompt after a large chapter tool
            result was appended, then keeps the report and compression result
            on the shared hook context::

                from agent.hooks import HookCtx

                middleware = ContextMiddleware()
                ctx = HookCtx(agent=agent, state={"chapter_id": "ch.00012", "world_id": "W0"})
                await middleware.compress(ctx)
                assert ctx.compression_prompt_tokens == ctx.precompression_budget_report.prompt_token_count.tokens
                assert ctx.compression_status is not None
        """
        # Measure the prompt that is about to be sent, rather than using the
        # previous provider response.  This catches growth added after that
        # response, especially large tool results.  Tool schemas are included in
        # ReactAgent's final hard-budget preflight after all before_model hooks.
        report = ctx.agent.cm.budget_report(ctx.state)
        ctx.precompression_budget_report = report
        ctx.compression_prompt_tokens = report.prompt_token_count.tokens
        ctx.compression_status = await ctx.agent.cm.maybe_compress(
            ctx.state,
            current_prompt_tokens=ctx.compression_prompt_tokens,
        )
        ctx.reprojection_diagnostics = ctx.agent.cm.drain_reprojection_diagnostics()

    async def assemble(self, ctx):
        """Place the current assembled message sequence on the request context.

        Args:
            ctx: ``HookCtx`` populated by the Agent runner with ``agent.cm``
                and the chapter/session state used to render the transient
                ``<state>`` request message.

        Returns:
            ``None``. The provider-ready ``list[dict[str, Any]]`` is stored on
            ``ctx.invoke_messages`` for the model invocation.

        Example:
            After the earlier compression hook updates the context, assembly
            places the current chapter state at the end of the provider
            messages without adding it to durable conversation history::

                from agent.hooks import HookCtx

                middleware = ContextMiddleware()
                ctx = HookCtx(agent=agent, state={"chapter_id": "ch.00012", "world_id": "W0"})
                await middleware.assemble(ctx)
                assert ctx.invoke_messages[-1]["role"] == "user"
                assert "<state>" in ctx.invoke_messages[-1]["content"]
        """
        ctx.invoke_messages = ctx.agent.cm.assemble(ctx.state)
