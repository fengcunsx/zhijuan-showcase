"""Agent 的独立 Hook 运行时。

HookRegistry 负责 lifecycle phase、注册顺序、wrapper、共享 HookCtx 和显式
Directive；它不依赖 middleware、LLM、图谱或具体 Agent。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping

if TYPE_CHECKING:
    from agent.agent_types import AgentInvocation, AgentResult, RunState
    from agent.context_budget import ContextBudgetReport
    from agent.model import Message, ModelRequest, ModelResponse, ToolCall
    from agent.tools import ToolCallContext, ToolResult, ToolView

HOOK_PHASES = (
    "before_batch", "before_chapter", "before_agent", "before_model",
    "after_model", "before_tool", "after_tool", "after_agent",
    "after_chapter", "after_batch",
)
WRAPPER_PHASES = ("around_model", "around_tool")
_AFTER_PHASES = frozenset({"after_model", "after_tool", "after_agent", "after_chapter", "after_batch"})


class HookCtx:
    """一次 Agent 生命周期回调共享的可变上下文。Runner 按 phase 填入运行值；hooks 可增补字段，所有同一阶段的 callbacks 读取同一个对象。

    Attributes:
        agent: 当前 Agent；例如正在抽取 ``tcjbf`` 第 12 章的 ``memory_agent``。
        state: 领域状态映射；例如 ``{"chapter_id": "ch.00012", "world_id": "W0"}``。
        user_msg: 本次用户输入；例如 ``"Extract entities and events from ch.00012."``。
        invocation: 当前 ``AgentInvocation``；例如 ID 为 ``"invoke-tcjbf-ch12"``、mode 为 ``"extract"`` 的请求。
        run_state: 当前 ``RunState``；例如 ``run_id="run-tcjbf-ch12"`` 且 phase 为 ``"before_model"``。
        phase: 当前生命周期阶段；例如 ``"before_model"``。
        iteration: 模型循环轮次；例如第 2 次模型请求时为 ``2``。
        tool_call: 当前 ``ToolCall``；例如查询第 12 章铜钥匙线索的 ``search_chapter`` 调用。
        tool_view: 当前可用工具视图；例如暴露 ``search_chapter`` 与 ``create_entity`` 的 ``ToolView``。
        tool_call_context: 宿主为当前派发创建的 ``ToolCallContext``；例如带当前 run、W0 和 call ID 的上下文。
        tool_result: 当前工具结果；例如搜索找到“林弦在旧钟楼发现铜钥匙”的记录。
        message: 当前对话 ``Message``；例如 assistant 对铜钥匙线索的说明。
        response: 当前 ``ModelResponse``；例如 assistant 发出 ``search_chapter`` 工具调用。
        model_request: 当前 ``ModelRequest``；例如 run ``run-tcjbf-ch12`` 的第 2 轮请求。
        result: 已生成的 ``AgentResult``；例如 output 含 ``{"entities_created": 1}`` 的 completed 结果。
        error: 阶段异常或错误 envelope；例如 ``TimeoutError("provider timed out")``。
        invoke_messages: 发送给模型的映射列表；例如 ``[{"role": "user", "content": "Extract facts from ch.00012."}]``。
        context_budget_report: 当前压缩后上下文的预算报告；例如报告 1420 prompt tokens 的 ``ContextBudgetReport``。
        precompression_budget_report: 压缩前预算报告；例如章节草稿压缩前报告 2800 prompt tokens。
        compression_status: 上下文处理状态；例如 ``"compressed"``。
        compression_prompt_tokens: 当前 prompt token 数或 ``None``；例如 ``1420``。

    Example:
        第 12 章首次请求前，Runner 可创建 ``HookCtx(agent=memory_agent, state={"chapter_id": "ch.00012", "world_id": "W0"}, user_msg="Extract entities and events from ch.00012.", invocation=invocation, run_state=run_state, phase="before_model", iteration=1)``；middleware 随后在这个对象上写入预算报告和整理后的消息。
    """

    # HookCtx deliberately remains extensible for domain hooks. These
    # annotations document the kernel-owned fields so runtime code no longer
    # relies on an entirely opaque bag of attributes.
    agent: Any
    state: dict[str, Any]
    user_msg: str
    invocation: AgentInvocation
    run_state: RunState
    phase: str
    iteration: int
    tool_call: ToolCall
    tool_view: ToolView
    tool_call_context: ToolCallContext
    tool_result: ToolResult
    message: Message
    response: ModelResponse
    model_request: ModelRequest
    result: AgentResult
    error: Any
    invoke_messages: list[dict[str, Any]]
    context_budget_report: ContextBudgetReport
    precompression_budget_report: ContextBudgetReport
    compression_status: str
    compression_prompt_tokens: int | None

    def __init__(self, **values: Any) -> None:
        """用关键字字段创建可扩展的生命周期上下文。

        Args:
            **values: 关键字到上下文值的映射；例如第 12 章模型调用前传入 ``phase="before_model"``、``iteration=1`` 和 ``state={"chapter_id": "ch.00012", "world_id": "W0"}``。

        Returns:
            ``None``；字段会写入新对象的属性映射中。

        Example:
            ``ctx = HookCtx(phase="before_model", iteration=1, state={"chapter_id": "ch.00012", "world_id": "W0"})`` 后，``ctx.phase`` 为 ``"before_model"``，``ctx.state["world_id"]`` 为 ``"W0"``。
        """
        self.__dict__.update(values)

    def update(self, values: Mapping[str, Any]) -> HookCtx:
        """合并属性并返回被修改的同一 context。

        Args:
            values: 待合并的 ``Mapping[str, Any]``；例如模型请求准备后传 ``{"phase": "after_model", "response": response}``。

        Returns:
            ``HookCtx`` 原实例；不会创建副本。

        Example:
            ``updated = ctx.update({"phase": "after_model", "response": response})`` 后 ``updated is ctx`` 为 ``True``，同一阶段的后续 hook 可读取该响应。
        """
        self.__dict__.update(values)
        return self

    def get(self, key: str, default: Any = None) -> Any:
        """安全读取动态属性；缺少时返回调用方的默认值。

        Args:
            key: 属性名，形状为 ``str``；例如 ``"chapter_id"``。
            default: 字段缺失时使用的任意值；例如诊断时传 ``"unknown-chapter"``。

        Returns:
            已存属性或 default。例如 state 含 ``chapter_id="ch.00012"`` 时返回 ``"ch.00012"``。

        Example:
            ``ctx.get("chapter_id", "unknown-chapter")`` 在第 12 章 hook context 中返回 ``"ch.00012"``。
        """
        return self.__dict__.get(key, default)


@dataclass(frozen=True)
class Directive:
    """Hook 返回给 AgentRunner 的路由决定。``kind`` 表示继续、重试模型、完成、中止、失败或挂起；``value`` 携带相应反馈或结果。

    Attributes:
        kind: 路由标签，形状为 ``str``；例如 ``"reinvoke"``。
        value: 路由负载，形状为任意对象；例如缺少铜钥匙检索时保存反馈字符串。

    Example:
        ``Directive.reinvoke("先搜索林弦的既有实体，再创建新实体。")`` 的字段是 ``kind="reinvoke"``、``value="先搜索林弦的既有实体，再创建新实体。"``；Runner 会将反馈加入下一轮上下文。

    Args:
        kind: 路由标签；例如 ``kind="finish"``。
        value: 路由负载；例如 ``value={"chapter_id": "ch.00012", "entities_created": 1}``。
    """

    kind: str
    value: Any = None

    @classmethod
    def continue_(cls):
        """允许当前生命周期继续。

        Returns:
            ``Directive(kind="continue", value=None)``；hook 返回 ``None`` 时 Registry 也视为继续。

        Example:
            第 12 章 ``after_model`` 只记录响应、不改变路由时返回 ``Directive.continue_()``。
        """
        return cls("continue")

    @classmethod
    def reinvoke(cls, feedback):
        """要求 Runner 把反馈加入对话后再次请求模型。

        Args:
            feedback: 给下一轮模型的文本或结构化反馈；例如 ``"确认铜钥匙由林弦拾取，并先搜索既有实体。"``。

        Returns:
            ``Directive``，``kind`` 为 ``"reinvoke"``，``value`` 保存原 feedback。

        Example:
            ``decision = Directive.reinvoke("确认铜钥匙由林弦拾取，并先搜索既有实体。")`` 后 Runner 将该字符串加入对话并开始下一轮模型请求。
        """
        return cls("reinvoke", feedback)

    @classmethod
    def finish(cls, result=None):
        """请求结束当前运行并携带可选结果。

        Args:
            result: 交给 Runner 的终止负载；例如 ``{"chapter_id": "ch.00012", "entities_created": 1, "events_created": 2}``。

        Returns:
            ``Directive``，``kind="finish"`` 且 ``value`` 等于 result；省略时 value 为 ``None``。

        Example:
            ``Directive.finish({"chapter_id": "ch.00012", "entities_created": 1, "events_created": 2})`` 为第 12 章抽取完成提供结构化摘要。
        """
        return cls("finish", result)

    @classmethod
    def abort(cls, reason=""):
        """请求以指定原因中止运行。

        Args:
            reason: 给运行方的中止说明；例如 ``"用户取消本章抽取"``。

        Returns:
            ``Directive``，``kind="abort"``，``value`` 是 reason。

        Example:
            ``Directive.abort("用户取消本章抽取")`` 使 Runner 生成带该原因的 aborted 结果。
        """
        return cls("abort", reason)

    @classmethod
    def fail(cls, error):
        """请求将运行标为失败并携带错误。

        Args:
            error: 异常或错误 envelope；例如 ``AgentError(code="graph_write_denied", message="W0 chapter write was rejected", phase="after_tool", retryable=False)``。

        Returns:
            ``Directive``，``kind="fail"``，``value`` 保存同一错误对象。

        Example:
            图写入在 ``after_tool`` 阶段被拒绝时，``Directive.fail(AgentError(code="graph_write_denied", message="W0 chapter write was rejected", phase="after_tool", retryable=False))`` 让 Runner 生成 failed 结果。
        """
        return cls("fail", error)

    @classmethod
    def suspend(cls, suspension):
        """把控制权交还宿主并携带可持久化的 suspension。

        Args:
            suspension: Runtime 接受的 suspension 记录；例如 ``RuntimeSuspension(suspension_id="candidate-approval-ch12", kind="candidate_acceptance", owner_run_id="run-tcjbf-ch12", root_run_id="run-tcjbf-ch12", subject_digest=content_digest({"candidate": "林弦", "chapter_id": "ch.00012"}), reason="approve the new 林弦 alias", allowed_decisions=("approve", "reject"))``。

        Returns:
            ``Directive``，``kind="suspend"``，``value`` 保存 suspension，Runner 将其放入可恢复 checkpoint。

        Example:
            用上述第 12 章候选审核记录调用 ``Directive.suspend(suspension)``，宿主得到 ``("approve", "reject")`` 两种允许决定的挂起运行。
        """

        return cls("suspend", suspension)


CONTINUE = Directive.continue_()


class HookRegistry:
    """确定性调度 lifecycle callbacks 和 around wrappers。Callbacks 只在组合阶段注册；Agent 首次运行前调用 ``freeze()``，冻结后 ``on()``/``wrap()`` 会抛出 ``RuntimeError``。``after_*`` callbacks 逆序运行。

    Example:
        组合第 12 章抽取 Agent 时注册 ``audit_chapter`` 到 ``after_chapter``，再调用 ``hooks.freeze()``；后续每次运行都使用同一组回调。
    """

    def __init__(self):
        """创建每个已知 phase 都有空 callback 列表的开放注册表。

        Returns:
            ``None``；新实例 ``frozen`` 为 ``False``，还没有注册任何 callback。

        Example:
            ``hooks = HookRegistry()`` 后可继续注册第 12 章 ``before_model`` 检查；此时 ``hooks.frozen`` 为 ``False``。
        """
        self._hooks: dict[str, list[Callable]] = {phase: [] for phase in HOOK_PHASES}
        self._wrappers: dict[str, list[Callable]] = {phase: [] for phase in WRAPPER_PHASES}
        self._frozen = False

    @property
    def frozen(self):
        """报告是否已关闭 callback 注册。

        Returns:
            ``bool``；注册期间为 ``False``，调用 ``freeze()`` 后为 ``True``。

        Example:
            新建 ``hooks`` 后 ``hooks.frozen`` 是 ``False``；组合 Agent 并调用 ``hooks.freeze()`` 后变为 ``True``。
        """
        return self._frozen

    def freeze(self):
        """关闭注册，使运行时 hook 结构保持稳定。

        Returns:
            ``None``；副作用是把 ``frozen`` 设为 ``True``。

        Example:
            第 12 章 Agent 注册完 ``before_model`` 和 ``after_tool`` hooks 后调用 ``hooks.freeze()``；之后再注册 hook 会报 ``RuntimeError``。
        """
        self._frozen = True

    def _ensure_mutable(self):
        """确认仍在组合阶段，才允许改变注册表。

        Returns:
            ``None``；注册表未冻结时正常返回。

        Raises:
            RuntimeError: 已调用 ``freeze()``。

        Example:
            组合阶段 ``hooks._ensure_mutable()`` 正常返回；首次 run 前冻结后再次调用会抛出 ``RuntimeError``。
        """
        if self._frozen:
            raise RuntimeError("hooks are frozen for execution; register hooks during agent composition")

    def on(self, phase: str, callback: Callable | None = None):
        """注册 lifecycle callback；不传 callback 时返回 decorator。

        Args:
            phase: ``HOOK_PHASES`` 中的字符串；例如模型请求前检查抽取覆盖率时用 ``"before_model"``。
            callback: 接收 ``HookCtx``、返回 ``Directive`` 或 ``None`` 的 callable；例如 ``require_key_search``，也可为 ``None`` 以取得 decorator。

        Returns:
            传入 callback 时返回同一函数；省略时返回注册该 callback 的 decorator。

        Raises:
            RuntimeError: Registry 已冻结。
            ValueError: phase 未知。

        Example:
            ``hooks.on("before_model", require_key_search)`` 将检查器排入模型调用前队列；检查器发现铜钥匙尚未搜索时返回 ``Directive.reinvoke("先搜索铜钥匙的既有记录。")``。
        """
        self._ensure_mutable()
        if phase not in self._hooks:
            raise ValueError(f"unknown hook phase: {phase!r}; must be one of {HOOK_PHASES}")
        def register(fn: Callable) -> Callable:
            """把 callback 追加到指定 phase 并返回原函数。

            Args:
                fn: 接收 ``HookCtx`` 的 callback；例如检查 ``ctx.state["chapter_id"] == "ch.00012"`` 的 ``require_key_search``。

            Returns:
                原 callback 对象，使 decorator 不会替换用户函数。

            Example:
                ``registered = hooks.on("before_model")(require_key_search)`` 后 ``registered is require_key_search`` 为 ``True``，函数会在该 phase 执行。
            """
            self._hooks[phase].append(fn)
            return fn
        return register if callback is None else register(callback)

    def wrap(self, phase: str, callback: Callable | None = None):
        """注册 ``around_model`` 或 ``around_tool`` wrapper；不传 callback 时返回 decorator。

        Args:
            phase: wrapper phase 字符串，只能是 ``"around_model"`` 或 ``"around_tool"``；模型调用计数使用 ``"around_model"``。
            callback: 接收 ``HookCtx`` 和 async next-call 的 callable；例如 ``count_model_calls``，也可为 ``None`` 以取得 decorator。

        Returns:
            原 wrapper，或用于注册 wrapper 的 decorator。

        Raises:
            RuntimeError: Registry 已冻结。
            ValueError: phase 不是 wrapper phase。

        Example:
            ``hooks.wrap("around_model", count_model_calls)`` 会在 gateway 前后运行计数器；中心调用仍返回第 12 章的 ``ModelResponse``。
        """
        self._ensure_mutable()
        if phase not in self._wrappers:
            raise ValueError(f"unknown wrapper phase: {phase!r}; must be one of {WRAPPER_PHASES}")
        def register(fn: Callable) -> Callable:
            """把 wrapper 追加到指定 wrapper phase 并返回原函数。

            Args:
                fn: 接收 ``HookCtx`` 与零参数 async ``next_call`` 的 wrapper；例如在调用前后更新 ``ctx.state["model_calls"]`` 的 ``count_model_calls``。

            Returns:
                原 wrapper callable。

            Example:
                ``registered = hooks.wrap("around_model")(count_model_calls)`` 后 ``registered is count_model_calls`` 为 ``True``，每次模型调用经过该 wrapper。
            """
            self._wrappers[phase].append(fn)
            return fn
        return register if callback is None else register(callback)

    async def fire(self, phase: str, ctx: HookCtx) -> Directive:
        """运行指定 phase 的 callbacks；常规阶段按注册顺序，``after_*`` 阶段逆序；遇到首个非 continue 决定立即停止。

        Args:
            phase: ``HOOK_PHASES`` 中的阶段；例如模型返回后用 ``"after_model"``。
            ctx: 该阶段共享的 ``HookCtx``；例如 ``HookCtx(phase="after_model", iteration=2, state={"chapter_id": "ch.00012", "world_id": "W0"}, response=response)``。

        Returns:
            ``Directive``；全部回调返回 ``None``/continue 时是 ``CONTINUE``；coverage hook 要求重试时返回对应的 ``Directive.reinvoke``。

        Raises:
            ValueError: phase 未知。
            TypeError: callback 返回非 ``Directive``、非 ``None`` 值。
            Exception: callback 的异常原样传播给 Runner。

        Example:
            ``await hooks.fire("after_model", ctx)`` 在两个 hook 都返回 ``None`` 时得到 ``CONTINUE``；若 coverage hook 返回 ``Directive.reinvoke("搜索铜钥匙既有实体后再写入。")``，它立即返回该决定，不再执行更早注册的 hook。
        """
        if phase not in self._hooks:
            raise ValueError(f"unknown hook phase: {phase!r}; must be one of {HOOK_PHASES}")
        callbacks = self._hooks[phase]
        if phase in _AFTER_PHASES:
            callbacks = reversed(callbacks)
        for callback in callbacks:
            result = await callback(ctx)
            directive = CONTINUE if result is None else result
            if not isinstance(directive, Directive):
                raise TypeError(f"hook {callback!r} returned {directive!r}; expected Directive or None")
            if directive.kind != "continue":
                return directive
        return CONTINUE

    async def invoke_wrapped(self, phase: str, ctx: HookCtx, invoke: Callable[[], Awaitable[Any]]) -> Any:
        """通过 phase 中注册的 wrappers 调用中心 async 操作；最先注册的 wrapper 位于最外层。

        Args:
            phase: wrapper phase 字符串；例如 ``"around_model"``。
            ctx: wrappers 共用的 ``HookCtx``；例如第 12 章第二轮请求的 ``phase="before_model"``、``iteration=2`` context。
            invoke: 无参数 async callable；例如调用 gateway 并返回 ``ModelResponse(message=Message(role="assistant", content="已找到铜钥匙线索。"))`` 的 ``call_model``。

        Returns:
            中心操作经 wrappers 处理后的值；此处为 ``call_model`` 返回的 assistant ``ModelResponse``，本方法不改写它。

        Raises:
            ValueError: phase 未知。
            Exception: wrapper 或中心调用的异常原样传播。

        Example:
            ``response = await hooks.invoke_wrapped("around_model", ctx, call_model)`` 先通过计数 wrapper，再调用 gateway，最终 ``response.message.content`` 为 ``"已找到铜钥匙线索。"``。
        """
        if phase not in self._wrappers:
            raise ValueError(f"unknown wrapper phase: {phase!r}; must be one of {WRAPPER_PHASES}")
        call = invoke
        for wrapper in reversed(self._wrappers[phase]):
            next_call = call

            async def call(wrapper=wrapper, next_call=next_call):
                """执行 wrapper 链中的一层，并将剩余链绑定为其 next-call。

                Args:
                    wrapper: 当前 async wrapper；例如 ``count_model_calls``。
                    next_call: 内层 wrapper 或中心调用，形状为零参数 async callable；例如返回第 12 章 ``ModelResponse`` 的 ``call_model``。

                Returns:
                    内层调用的 ``Any`` 结果，除非 wrapper 明确转换它。

                Example:
                    ``await call(wrapper=count_model_calls, next_call=call_model)`` 让 wrapper 把 ``ctx.state["model_calls"]`` 从 ``1`` 更新为 ``2``，然后返回 ``call_model()`` 产生的同一个 assistant response。
                """
                return await wrapper(ctx, next_call)

        return await call()


def bind_state(ctx: HookCtx, agent) -> HookCtx:
    """若 context 尚无 ``state`` 属性，则绑定 Agent 的可变 state；已有 state 不覆盖。

    Args:
        ctx: lifecycle 的 ``HookCtx``；例如 ``HookCtx(phase="before_model")``。
        agent: 暴露可变 ``state`` 字典的 Agent；例如 ``memory_agent.state == {"chapter_id": "ch.00012", "world_id": "W0"}``。

    Returns:
        同一个 ``HookCtx``。新绑定时 ``ctx.state is agent.state``；已有 context state 时返回原映射。

    Example:
        ``ctx = bind_state(HookCtx(phase="before_model"), memory_agent)`` 后，hook 可从 ``ctx.state`` 读取章节 ``ch.00012`` 和世界 ``W0``；若 context 已带阶段专用 state，该字典保持不变。
    """
    if "state" not in ctx.__dict__:
        ctx.state = agent.state
    return ctx
