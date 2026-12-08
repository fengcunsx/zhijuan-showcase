"""Structured generic ReAct state machine for configured Agent hosts."""

from __future__ import annotations

from agent.output_recovery import EmptyOutputRecovery

import asyncio
import inspect
import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast
from uuid import uuid4

from agent.agent_types import (
    AgentError,
    AgentInvocation,
    AgentResult,
    AgentStatus,
    RunState,
)
from agent.hooks import Directive, HookCtx
from agent.journal import JournalAction
from agent.conversation import ConversationRecord
from agent.model import Message, ModelError, ModelRequest, ModelResponse, ToolCall, Usage
from agent.progress_guard import PROGRESS_STOP_OUTPUT
from agent.run_state import (
    RunCheckpoint,
    RuntimeSuspension,
    SuspensionDecision,
    content_digest,
)
from agent.runner_checkpoint import RunCheckpointBuilder, RunCheckpointRestorer
from agent.runner_host import AgentRunnerHost
from agent.suspension_policies import SuspensionResumeRoute, suspension_policy
from agent.tools import PreparedToolCall, ToolCallContext, ToolResult, ToolView
from agent.user_question import USER_QUESTION_KIND, USER_QUESTION_PREFIX, USER_QUESTION_TOOL

from agent.journal import BackgroundToolLaunch, BackgroundToolPublisher, RunJournal
from agent.runner_recovery import recover_runner
from agent.children import ChildrenBoundary
from agent.recovery import ToolEffectUncertain


def _asks_user(call: ToolCall) -> bool:
    """Recognize the author tool in either direct or deferred dispatch."""
    if call.name == USER_QUESTION_TOOL:
        return True
    if call.name != "tool.invoke":
        return False
    arguments = call.arguments
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return False
    return isinstance(arguments, Mapping) and arguments.get("capability_id") == USER_QUESTION_TOOL


def _agent_error(value: Any, *, phase: str, default_code: str) -> AgentError:
    """把模型错误、异常或普通失败文本转换为稳定的 ``AgentError`` envelope。

    Args:
        value: 原始失败值，形状为 ``AgentError | ModelError | BaseException | Any``；例如 gateway 请求第 12 章超时产生的 ``TimeoutError("provider timed out")``。
        phase: 失败发生的生命周期阶段，形状为 ``str``；例如 ``"before_model"``。
        default_code: 普通异常或文本缺少专用错误码时使用的代码，形状为 ``str``；例如 ``"model_request_failed"``。

    Returns:
        ``AgentError``；保留 ``ModelError`` 的 code/retryable 信息，普通异常则记录异常类型和消息。

    Example:
        ``_agent_error(TimeoutError("provider timed out"), phase="before_model", default_code="model_request_failed")`` 返回 ``AgentError(code="model_request_failed", message="TimeoutError: provider timed out", phase="before_model", retryable=False, cause_type="TimeoutError")``。
    """
    if isinstance(value, AgentError):
        return value
    if isinstance(value, ModelError):
        return AgentError(
            code=value.code,
            message=value.message,
            phase=phase,
            retryable=value.retryable,
            cause_type=type(value).__name__,
        )
    if isinstance(value, BaseException):
        return AgentError(
            code=default_code,
            message=f"{type(value).__name__}: {value}",
            phase=phase,
            retryable=False,
            cause_type=type(value).__name__,
        )
    message = str(value) if value not in (None, "") else default_code
    return AgentError(code=default_code, message=message, phase=phase)


def _usage_add(current: Usage, addition: Usage | None) -> Usage:
    """累计两次模型调用的 token 使用量，不修改输入对象。

    Args:
        current: 当前 run 已累计的 ``Usage``；例如第一轮 chapter prompt 计 ``Usage(prompt_tokens=1200, completion_tokens=80, cache_hit_tokens=900, cache_miss_tokens=300)``。
        addition: 新一轮 usage 或 ``None``；例如第二轮返回 ``Usage(prompt_tokens=500, completion_tokens=45, cache_hit_tokens=300, cache_miss_tokens=200)``。

    Returns:
        新 ``Usage``，各计数器逐字段相加；``addition is None`` 时返回 current。

    Example:
        ``_usage_add(Usage(prompt_tokens=1200, completion_tokens=80), Usage(prompt_tokens=500, completion_tokens=45))`` 返回 ``Usage(prompt_tokens=1700, completion_tokens=125)``，表示 ``tcjbf`` 第 12 章两轮模型交互的累计量。
    """
    if addition is None:
        return current
    return Usage(
        prompt_tokens=current.prompt_tokens + addition.prompt_tokens,
        completion_tokens=current.completion_tokens + addition.completion_tokens,
        cache_hit_tokens=current.cache_hit_tokens + addition.cache_hit_tokens,
        cache_miss_tokens=current.cache_miss_tokens + addition.cache_miss_tokens,
    )


class AgentRunner:
    """针对一个配置完成的 Agent host 执行通用 ReAct 生命周期，并产出结构化终态结果。Host 持有模型、上下文、Tool Runtime、hooks 和领域 state；Runner 负责循环、checkpoint 恢复与收尾，不包含章节抽取或图写入规则。

    Example:
        ``runner = AgentRunner(memory_agent)`` 后，``await runner.run(AgentInvocation("invoke-tcjbf-ch12", "session-tcjbf", Message("user", "Extract entities and events from ch.00012."), mode="extract", metadata={"chapter_id": "ch.00012", "world_id": "W0", "run_id": "run-tcjbf-ch12"}), verbose=False)`` 返回该章节调用的 ``AgentResult``。

    Args:
        agent: 实现 ``AgentRunnerHost`` 的已配置 host；例如 ``memory_agent`` 提供 ``hooks``、conversation/context、工具运行时和 ``state``。
    """

    def __init__(self, agent: AgentRunnerHost) -> None:
        """绑定已配置的 Agent host，并创建该 host 专属的 checkpoint builder/restorer。

        Args:
            agent: 实现 ``AgentRunnerHost`` 的对象；例如 ``memory_agent``，其 model gateway、Tool Runtime、hooks 和 context manager 已完成组合。

        Returns:
            ``None``；设置 ``self.agent`` 并创建 ``RunCheckpointBuilder(agent)`` 与 ``RunCheckpointRestorer(agent)``。

        Example:
            ``runner = AgentRunner(memory_agent)`` 绑定 ``tcjbf`` 章节抽取 Agent；后续 ``runner.run(invocation)`` 使用同一 host 的模型、工具和会话状态。
        """

        self.agent = agent
        self._checkpoint_builder = RunCheckpointBuilder(agent)
        self._checkpoint_restorer = RunCheckpointRestorer(agent)

    def _journal_commit(
        self, state: RunState, next_step: JournalAction, checkpoint=None, *,
        tool_view_id: str | None = None, background: BackgroundToolLaunch | None = None,
    ) -> None:
        """Persist an accepted boundary directly; hooks cannot suppress it.

        Journal failures propagate before the next model or tool dispatch. A
        standalone Agent has no durable RunJournal and retains its usual flow.
        """

        journal = self.agent.cm.conversation.journal
        if isinstance(journal, RunJournal):
            if tool_view_id is not None:
                journal.request_tool_view_id = tool_view_id
            journal.commit(self.agent, state, next_step, checkpoint, background=background)

    async def run(
        self,
        invocation: AgentInvocation,
        *,
        verbose: bool = True,
    ) -> AgentResult:
        """从新 invocation 开始执行一次 Agent run。初始化 ``RunState``、运行 before-agent hook 和模型/Tool 循环，并统一生成终态 ``AgentResult``。若 run 挂起，先返回包含 checkpoint 的 suspended result，让宿主负责持久化后再调用 ``resume``。

        Args:
            invocation: 用户消息、session 身份和工作流 metadata 组成的 ``AgentInvocation``；例如 ``AgentInvocation("invoke-tcjbf-ch12", "session-tcjbf", Message("user", "Extract entities and events from ch.00012."), mode="extract", metadata={"chapter_id": "ch.00012", "world_id": "W0", "run_id": "run-tcjbf-ch12"})``。
            verbose: 是否输出模型/Tool 进度，形状为 ``bool``；后台抽取通常传 ``False``。

        Returns:
            ``AgentResult``，状态为 completed、failed、aborted、suspended 或 max_iterations。成功时包含 answer、usage、iterations 和输出映射；挂起时 output 带供宿主保存的 checkpoint。

        Example:
            ``result = await runner.run(invocation, verbose=False)`` 对上述 invocation 执行章节抽取；若两轮后完成，结果可为 ``AgentResult(status="completed", answer="Chapter facts saved", iterations=2, output={"run_id": "run-tcjbf-ch12", "chapter_id": "ch.00012", "entities_created": 1})``。
        """

        agent = self.agent
        agent.hooks.freeze()
        agent.cm.add_user(invocation.message.content)
        run_id = str(invocation.metadata.get("run_id") or uuid4().hex)
        root_run_id = str(invocation.metadata.get("root_run_id") or run_id)
        parent_run_id = invocation.metadata.get("parent_run_id")
        run_state = RunState(
            run_id=run_id,
            root_run_id=root_run_id,
            parent_run_id=(str(parent_run_id) if parent_run_id else None),
            invocation=invocation,
            domain_state=agent.state,
            conversation=agent.cm.conversation,
        )
        agent.last_run_usage = {
            "prompt": 0,
            "completion": 0,
            "calls": 0,
            "cache_hit": 0,
            "cache_miss": 0,
        }
        last_ctx = HookCtx(
            agent=agent,
            state=agent.state,
            user_msg=invocation.message.content,
            invocation=invocation,
            run_state=run_state,
        )
        result: AgentResult
        try:
            self._journal_commit(run_state, "run_started")
            start = await agent.hooks.fire("before_agent", last_ctx)
            terminal = self._directive_result(
                start,
                run_state,
                phase=run_state.phase,
            )
            if terminal is not None:
                result = terminal
            else:
                result, last_ctx = await self._run_loop(
                    run_state,
                    last_ctx,
                    verbose=verbose,
                )
        except asyncio.CancelledError:
            run_state.status = "aborted"
            cancelled = AgentResult(
                status="aborted",
                usage=run_state.usage,
                iterations=run_state.iteration,
                error=None,
                output=self._output(run_state, reason="cancelled"),
            )
            self._close_pending_tool_calls(run_state, status="aborted")
            cancelled = self._refresh_output(cancelled, run_state)
            run_state.terminal_result = cancelled
            self._journal_commit(run_state, "cancelled")
            await self._cleanup(last_ctx, run_state, cancelled)
            self._journal_commit(run_state, "end")
            raise
        except Exception as exc:
            run_state.status = "failed"
            result = AgentResult(
                status="failed",
                usage=run_state.usage,
                iterations=run_state.iteration,
                error=_agent_error(
                    exc,
                    phase=run_state.phase,
                    default_code="agent_execution_failed",
                ),
                output=self._output(run_state),
            )

        return await self._finalize_result(run_state, last_ctx, result)

    async def recover(self, snapshot, *, verbose: bool = True) -> AgentResult:
        """Continue the exact accepted journal action without fabricating a pause.

        Verification and persistence failures propagate to the durable caller;
        unlike resume this entry never consumes a SuspensionDecision.
        """
        return await recover_runner(self, snapshot, verbose=verbose)

    async def resume(
        self,
        checkpoint: RunCheckpoint | Mapping[str, Any],
        decision: SuspensionDecision | Mapping[str, Any],
        *,
        verbose: bool = True,
    ) -> AgentResult:
        """解析一个已挂起的 run 并从 checkpoint 中指定的确切位置继续；此路径不重放原模型请求。先校验 decision、Agent/session 身份和 ToolView 身份，再恢复 Agent-local state。持久化 Session/Run 仍由调用方负责。

        Args:
            checkpoint: ``RunCheckpoint`` 或其映射序列化结果；例如宿主刚保存的 ``run-tcjbf-ch12`` 候选审核 checkpoint，包含 suspension ID ``"candidate-approval-ch12"`` 和原 Tool/剩余 ToolCalls。
            decision: ``SuspensionDecision`` 或映射；例如针对同一 suspension 的 ``approve`` 决定，批准把第 12 章“林弦”作为既有实体别名写入。
            verbose: 是否输出恢复后的模型/Tool 进度，形状为 ``bool``；后台恢复传 ``False``。

        Returns:
            原 run 继续后的 ``AgentResult``；例如候选写入和剩余 ToolCalls 完成后为 completed，usage/iteration 继承 checkpoint 中的原 run 累计值。

        Raises:
            ValueError: checkpoint 或 decision 的身份不匹配、决定不允许或 ToolView 已变更时拒绝恢复。

        Example:
            ``result = await runner.resume(saved_checkpoint, approve_decision, verbose=False)`` 恢复宿主为 ``run-tcjbf-ch12`` 保存的候选审核，不重新调用产生候选的模型轮次。
        """

        agent = self.agent
        checkpoint = (
            checkpoint
            if isinstance(checkpoint, RunCheckpoint)
            else RunCheckpoint.from_dict(checkpoint)
        )
        decision = (
            decision
            if isinstance(decision, SuspensionDecision)
            else SuspensionDecision.from_dict(decision)
        )
        self._validate_resume(checkpoint, decision)
        invocation = self._checkpoint_restorer.invocation(checkpoint)
        agent.hooks.freeze()
        run_state = self._checkpoint_restorer.restore(checkpoint, invocation)
        last_ctx = HookCtx(
            agent=agent,
            state=agent.state,
            user_msg=invocation.message.content,
            invocation=invocation,
            run_state=run_state,
            phase="resume_tool",
        )

        try:
            agent.runner_sync_context(run_state.iteration)
            tool_view = agent.runner_tool_view()
            if tool_view.id != checkpoint.tool_view_id:
                raise ValueError("ToolView changed while the Agent run was suspended")
            terminal = await self._resume_suspended_sequence(
                run_state,
                last_ctx,
                tool_view,
                checkpoint,
                decision,
                verbose=verbose,
            )
            if terminal is not None:
                result = terminal
            else:
                result, last_ctx = await self._run_loop(
                    run_state,
                    last_ctx,
                    verbose=verbose,
                    start_iteration=checkpoint.iteration + 1,
                )
        except asyncio.CancelledError:
            run_state.status = "aborted"
            cancelled = AgentResult(
                status="aborted",
                usage=run_state.usage,
                iterations=run_state.iteration,
                output=self._output(run_state, reason="cancelled"),
            )
            self._close_pending_tool_calls(run_state, status="aborted")
            cancelled = self._refresh_output(cancelled, run_state)
            self._journal_commit(run_state, "cancelled")
            await self._cleanup(last_ctx, run_state, cancelled)
            self._journal_commit(run_state, "end")
            raise
        except Exception as exc:
            run_state.status = "failed"
            result = AgentResult(
                status="failed",
                usage=run_state.usage,
                iterations=run_state.iteration,
                error=_agent_error(
                    exc,
                    phase=run_state.phase,
                    default_code="agent_resume_failed",
                ),
                output=self._output(run_state),
            )

        return await self._finalize_result(run_state, last_ctx, result)

    async def _resume_suspended_sequence(
        self,
        run_state: RunState,
        last_ctx: HookCtx,
        tool_view,
        checkpoint: RunCheckpoint,
        decision: SuspensionDecision,
        *,
        verbose: bool,
    ) -> AgentResult | None:
        """根据 suspension kind 分派到 permission、durable Tool 或外部业务决定的恢复路径；不从头重跑 Agent。

        Args:
            run_state: 已由 checkpoint restorer 恢复的 ``RunState``；例如 run ID ``run-tcjbf-ch12``。
            last_ctx: 从 checkpoint 恢复的最后一个 ``HookCtx``；例如含原模型响应与 ``ch.00012`` state 的 context。
            tool_view: ``resume`` 已校验的当前 immutable ToolView；必须匹配 checkpoint 的 view ID。
            checkpoint: 当前精确 suspension 的 ``RunCheckpoint``；例如等待 ``call-17 fs.write`` approval 的记录。
            decision: 针对 checkpoint version 的宿主 ``SuspensionDecision``；例如批准原草稿写入。
            verbose: 是否输出进度，形状为 ``bool``。

        Returns:
            ``AgentResult | None``；立即终止或再次挂起时返回结果，正常恢复并继续模型 loop 时返回 ``None``。

        Example:
            恢复 ``run-tcjbf-ch12`` 的 ``call-17`` permission checkpoint 时，方法根据 suspension policy 转给 ``_resume_tool_sequence``；完成审批与剩余 ToolCalls 后返回终态结果或 ``None``，不重复调用原模型轮次。
        """

        route = suspension_policy(checkpoint.suspension.kind).resume_route
        if checkpoint.suspension.kind == 'children_active':
            if decision.kind == 'cancel':
                return self._result(run_state, status='aborted')
            run_state.suspension = None
            return None
        if (
            checkpoint.suspension.kind in {'agent_decision', USER_QUESTION_KIND}
            or checkpoint.suspension.payload.get('human_review')
        ):
            return await self._resume_question(run_state, last_ctx, tool_view, checkpoint, decision, verbose=verbose)
        if route is SuspensionResumeRoute.PERMISSION:
            return await self._resume_tool_sequence(
                run_state,
                last_ctx,
                tool_view,
                checkpoint,
                decision,
                verbose=verbose,
            )
        if route is SuspensionResumeRoute.TOOL_EXECUTION:
            return await self._resume_durable_tool_sequence(
                run_state,
                last_ctx,
                tool_view,
                checkpoint,
                decision,
                verbose=verbose,
            )
        return await self._resume_external_sequence(
            run_state,
            last_ctx,
            tool_view,
            checkpoint,
            decision,
            verbose=verbose,
        )

    async def _finalize_result(
        self,
        run_state: RunState,
        last_ctx: HookCtx,
        result: AgentResult,
    ) -> AgentResult:
        """在 run 或 resume 的终态路径共用 lifecycle 收尾。Suspended result 保持可恢复状态；其他结果执行 cleanup、刷新 runtime-owned output 并发布兼容 usage。

        Args:
            run_state: 当前已确定状态的 ``RunState``；例如 ``run_id="run-tcjbf-ch12"``、status 为 ``"completed"`` 且 iterations 为 ``2``。
            last_ctx: 最后一个 lifecycle ``HookCtx``；例如 phase ``"after_agent"``，并持有本次章节 invocation。
            result: 循环产生的 ``AgentResult``；例如 completed answer ``"Chapter facts saved"`` 的结果。

        Returns:
            最终 ``AgentResult``；清理失败可能把成功结果转为 failed，已 suspended 的结果按设计原样返回。

        Example:
            ``final = await runner._finalize_result(run_state, last_ctx, result)`` 在 ``after_agent`` 清理成功时返回 completed 章节结果，并把 ``agent.last_run_usage`` 同步为 run 的累计计数。
        """


        journal = self.agent.cm.conversation.journal
        if isinstance(journal, RunJournal) and journal.failed:
            self._publish_compatibility_usage(run_state)
            self.agent.last_result = result
            return result
        if result.status == "suspended":
            if result.output.get('internal_suspend_committed'):
                self._publish_compatibility_usage(run_state)
                self.agent.last_result = result
                return result
            suspension = run_state.suspension
            if isinstance(journal, RunJournal) and suspension is not None and (
                suspension.kind in {'agent_decision', USER_QUESTION_KIND}
                or suspension.payload.get('human_review')
            ):
                batch = journal.stage_suspension(self.agent, run_state, result.output['checkpoint'])
                result = replace(result, output={**result.output, 'journal_seq': batch['seq'], 'journal_batch': batch})
                result = self._refresh_output(result, run_state)
                self._publish_compatibility_usage(run_state)
                self.agent.last_result = result
                return result
            self._journal_commit(run_state, "suspend", result.output.get("checkpoint"))
            journal = self.agent.cm.conversation.journal
            if isinstance(journal, RunJournal):
                result = replace(result, output={**result.output, "journal_seq": journal.seq})
            result = self._refresh_output(result, run_state)
            self._publish_compatibility_usage(run_state)
            self.agent.last_result = result
            return result

        self._close_pending_tool_calls(run_state, status=result.status)
        run_state.terminal_result = result
        self._journal_commit(run_state, "finalizing")
        result = self._refresh_output(result, run_state)
        run_state.terminal_result = result
        result = await self._cleanup(last_ctx, run_state, result)
        run_state.status = result.status
        run_state.terminal_result = result
        self._journal_commit(run_state, "end")
        self._publish_compatibility_usage(run_state)
        self.agent.last_result = result
        return result

    async def _run_loop(
        self,
        run_state: RunState,
        initial_ctx: HookCtx,
        *,
        verbose: bool,
        start_iteration: int = 1,
    ) -> tuple[AgentResult, HookCtx]:
        """重复执行模型与工具，直到终态或预算耗尽；可注入有界纠正额度。

        普通轮数耗尽后，只有宿主 extension 根据 checkpoint domain state
        允许时才能进入额外轮次；extension 的工具边界负责限制用途。没有
        extension 的 Agent 保持原有上限，Run 终态与 checkpoint 所有权不变。

        Args:
            run_state: 当前 invocation 的可变 ``RunState``；例如 ``run_id="run-tcjbf-ch12"``、iteration 从 ``0`` 开始。
            initial_ctx: 首轮之前使用的 ``HookCtx``；例如包含第 12 章 invocation、``world_id="W0"`` 和用户消息的 ``before_agent`` context。
            verbose: 是否记录模型/Tool 进度；后台章节处理传 ``False``。
            start_iteration: 首轮编号，形状为 ``int``；新 run 从 ``1`` 开始，恢复点可从 checkpoint 指定的下一轮开始。

        Returns:
            ``tuple[AgentResult, HookCtx]``；第一项是终态结果，第二项是最后一次模型/Tool lifecycle context。

        Example:
            对第 12 章 run 调用 ``await runner._run_loop(run_state, initial_ctx, verbose=False, start_iteration=1)``，若模型完成两轮，返回 ``(AgentResult(status="completed", answer="Chapter facts saved", iterations=2, output={"chapter_id": "ch.00012"}), last_ctx)``，其中 ``last_ctx.iteration == 2``。
        """

        last_ctx = initial_ctx
        extension = self.agent.iteration_extension
        ceiling = self.agent.max_iterations + (extension.max_extra_iterations if extension else 0)
        for iteration in range(start_iteration, ceiling + 1):
            if iteration > self.agent.max_iterations and (extension is None or not extension.permits(self.agent.state)):
                break
            run_state.iteration = iteration
            ctx, terminal, reinvoke = await self._before_model_iteration(
                run_state,
                iteration,
            )
            last_ctx = ctx
            if reinvoke:
                continue
            if terminal is not None:
                return terminal, ctx

            tool_view, _, request = self._prepare_model_request(
                run_state,
                ctx,
                iteration,
                verbose=verbose,
            )
            response = await self._invoke_model_iteration(
                run_state,
                ctx,
                request,
                iteration,
                verbose=verbose,
            )
            terminal, reinvoke = await self._process_model_response(
                run_state,
                ctx,
                tool_view,
                response,
                verbose=verbose,
            )
            if reinvoke:
                continue
            if terminal is not None:
                return terminal, ctx

        return self._result(run_state, status="max_iterations"), last_ctx

    async def _before_model_iteration(
        self,
        run_state: RunState,
        iteration: int,
    ) -> tuple[HookCtx, AgentResult | None, bool]:
        """执行本轮 ``before_model`` hooks，并把继续、终态或 reinvoke 决定转换成 Runner 使用的三元组。

        Args:
            run_state: 当前 mutable ``RunState``；例如第 12 章 run 已记录 ``run_id="run-tcjbf-ch12"``。
            iteration: 正在准备的 1-based 模型轮次；例如首次请求为 ``1``，第二次为 ``2``。

        Returns:
            ``tuple[HookCtx, AgentResult | None, bool]``：context、可选的终态结果、是否要求再次调用模型。continue 示例为 ``(ctx, None, False)``；reinvoke 为 ``(ctx, None, True)``。

        Example:
            ``ctx, terminal, reinvoke = await runner._before_model_iteration(run_state, 1)`` 在第 12 章 hooks 都继续时返回 ``(ctx, None, False)``，其中 ``ctx.phase == "before_model"`` 且 ``ctx.iteration == 1``。
        """

        agent = self.agent
        run_state.phase = "before_model"
        agent.runner_sync_context(iteration)
        journal = agent.cm.conversation.journal
        if isinstance(journal, RunJournal):
            journal.receive_mail(agent, run_state)
        self._journal_commit(run_state, "context_synchronized", tool_view_id=agent.runner_tool_view().id)
        state = agent.runner_state(iteration)
        ctx = HookCtx(
            agent=agent,
            state=state,
            iteration=iteration,
            invocation=run_state.invocation,
            run_state=run_state,
            phase="before_model",
        )
        before = await agent.hooks.fire("before_model", ctx)
        if before.kind == 'suspend':
            return ctx, self._external_suspension_result(run_state, agent.runner_tool_view(), before.value, ()), False
        if before.kind == "reinvoke":
            agent.cm.add_user(str(before.value or ""))
            return ctx, None, True
        terminal = self._directive_result(
            before,
            run_state,
            phase="before_model",
        )
        if terminal is None:
            self._journal_commit(run_state, "context_prepared", tool_view_id=agent.runner_tool_view().id)
        return ctx, terminal, False

    def _prepare_model_request(
        self,
        run_state: RunState,
        ctx: HookCtx,
        iteration: int,
        *,
        verbose: bool,
    ) -> tuple[Any, list[dict[str, Any]] | None, ModelRequest]:
        """基于当前 Agent state 组装工具视图、provider-facing function schema、上下文预算和标准化 ``ModelRequest``。

        Args:
            run_state: 当前 run 的 ``RunState``；例如 ``run_id="run-tcjbf-ch12"``、当前 iteration 为 ``1``。
            ctx: 本轮 ``before_model`` 的 ``HookCtx``；例如带 ``chapter_id="ch.00012"``、``world_id="W0"`` 和整理后消息的 context。
            iteration: 本次请求的 1-based 轮次；例如 ``1``。
            verbose: 是否输出 prompt 尾部诊断；后台执行传 ``False``。

        Returns:
            三元组 ``(tool_view, provider_tools, request)``：当前 immutable ``ToolView``、provider 工具 schema 列表（无工具时为 ``None``）、以及含本轮 messages/model/run ID/iteration 的 ``ModelRequest``。

        Raises:
            RuntimeError: 组装后的 prompt 超出模型上下文预算。

        Example:
            为第 12 章首次请求调用 ``runner._prepare_model_request(run_state, ctx, iteration=1, verbose=False)``；返回的 ``request.run_id`` 为 ``"run-tcjbf-ch12"``，``request.iteration`` 为 ``1``，``request.messages`` 包含当前章节任务，provider_tools 只列当前 ToolView 允许的工具。
        """

        agent = self.agent
        tool_view = agent.runner_tool_view()
        presented_tools = agent.runner_present_tools(tool_view)
        ctx.tool_view = tool_view
        ctx.context_budget_report = agent.cm.budget_report(
            ctx.state,
            tools=presented_tools,
        )
        run_state.context_budget_report = ctx.context_budget_report
        if ctx.context_budget_report.over_budget:
            raise RuntimeError(
                "assembled prompt exceeds the configured model context budget"
            )
        self._log_compression(ctx, verbose=verbose)

        invoke_messages = ctx.invoke_messages
        if verbose:
            agent.runner_log_tail(invoke_messages, iteration)
        request = ModelRequest.from_dicts(
            invoke_messages,
            model=agent.model_gateway.model,
            tools=presented_tools,
            max_output_tokens=self._output_budget(agent, run_state),
            run_id=run_state.run_id,
            iteration=iteration,
        )
        ctx.model_request = request
        self._journal_commit(run_state, "model", tool_view_id=tool_view.id)
        return tool_view, presented_tools, request

    async def _invoke_model_iteration(
        self,
        run_state: RunState,
        ctx: HookCtx,
        request: ModelRequest,
        iteration: int,
        *,
        verbose: bool,
    ) -> ModelResponse:
        """通过 around-model hooks 调用配置的 gateway，并把 response、usage、model-turn 记录写入当前 RunState 和 transcript。

        Args:
            run_state: 当前 ``RunState``；例如 ``run-tcjbf-ch12`` 的第二轮。
            ctx: 包装该调用的 ``HookCtx``；例如 ``phase="before_model"``、``iteration=2`` 且包含 W0/第 12 章上下文。
            request: 标准化 ``ModelRequest``；例如 ``model="gpt-4o-mini"``、run ID 为 ``run-tcjbf-ch12``、iteration 为 ``2``。
            iteration: 本次 1-based 轮次；例如 ``2``。
            verbose: 是否打印 provider usage diagnostics，形状为 ``bool``。

        Returns:
            Gateway 的 ``ModelResponse``；message、usage、finish reason 保持 provider-neutral。

        Example:
            当 gateway 返回 ``ModelResponse(Message("assistant", "林弦在旧钟楼找到铜钥匙。"), Usage(prompt_tokens=500, completion_tokens=24), finish_reason="stop")``，本方法返回该 response，并将 iteration ``2`` 的文本和 token 数记入 ``run_state``。
        """

        agent = self.agent
        run_state.phase = "model"
        ctx.phase = "model"
        response = await agent.hooks.invoke_wrapped(
            "around_model",
            ctx,
            lambda: agent.model_gateway.complete(request),
        )
        message = response.message
        run_state.final_candidate = message
        usage = response.usage
        content_limit = 6000
        run_state.model_turns.append({
            "iteration": iteration,
            "content": message.content[:content_limit],
            "content_truncated": len(message.content) > content_limit,
            "tool_calls": [
                {
                    "id": tool_call.id,
                    "name": tool_call.name,
                    "arguments": (
                        dict(tool_call.arguments)
                        if isinstance(tool_call.arguments, Mapping)
                        else tool_call.arguments
                    ),
                }
                for tool_call in message.tool_calls
            ],
            "finish_reason": response.finish_reason,
            "provider_request_id": response.provider_request_id,
            "usage": usage.to_dict() if usage is not None else None,
        })
        agent.cm.record_usage(usage.prompt_tokens if usage else None)
        run_state.usage = _usage_add(run_state.usage, usage)
        run_state.model_calls += 1
        agent.last_run_usage["calls"] = run_state.model_calls
        agent.cm.add_assistant(agent.runner_serialize_assistant(message))
        run_state.pending_tool_calls = [
            {
                "id": tool_call.id,
                "name": tool_call.name,
                "arguments": (
                    dict(tool_call.arguments)
                    if isinstance(tool_call.arguments, Mapping)
                    else tool_call.arguments
                ),
            }
            for tool_call in message.tool_calls
        ]
        if verbose:
            agent.runner_log_usage(response, iteration)
        journal = agent.cm.conversation.journal
        if message.tool_calls or not (isinstance(journal, RunJournal) and isinstance(journal.sink, ChildrenBoundary)):
            self._journal_commit(run_state, "tool" if message.tool_calls else "final_reply")
        return response

    async def _process_model_response(
        self,
        run_state: RunState,
        ctx: HookCtx,
        tool_view,
        response: ModelResponse,
        *,
        verbose: bool,
    ) -> tuple[AgentResult | None, bool]:
        """按空响应、after-model hook、最终文本答案或 ToolCall 分支处理模型响应。

        Args:
            run_state: 当前 ``RunState``；例如 run ``run-tcjbf-ch12`` 已记录第 2 次模型请求。
            ctx: 对应模型请求的 ``HookCtx``；例如 phase ``"model"`` 且 iteration ``2``。
            tool_view: 生成该响应时提供给模型的 immutable ToolView；响应中的工具调用只能在该视图中解析。
            response: provider-neutral ``ModelResponse``；例如 assistant 文本“林弦在旧钟楼找到铜钥匙。”，或带 ``search_chapter`` 的 ToolCall。
            verbose: 是否打印 Tool 进度，形状为 ``bool``。

        Returns:
            ``tuple[AgentResult | None, bool]``：可选终态结果和 reinvocation 标志。接受最终答案时结果为 completed AgentResult 且标志 ``False``；Tool 序列继续时为 ``(None, False)``。

        Example:
            第 12 章 coverage hook 接受 assistant 最终事实文本时，结果为 ``(AgentResult(status="completed", answer="林弦在旧钟楼找到铜钥匙。", iterations=2), False)``，Runner 不再请求模型。
        """

        agent = self.agent
        message = response.message
        if not message.tool_calls and not message.content.strip():
            truncated = response.finish_reason == "length"
            recovery = self._truncation_recovery(agent, run_state, truncated)
            if recovery is not None:
                run_state.truncation_retries += 1
                agent.cm.add_user(recovery)
                if verbose:
                    print(f"  [runner] output truncated; retry "
                          f"{run_state.truncation_retries} with a narrower request")
                return None, True
            if not truncated:
                policy = getattr(agent, "empty_response_recovery", None)
                if isinstance(policy, EmptyOutputRecovery):
                    recovery = policy.recover(agent.state)
                    if recovery is not None:
                        agent.cm.add_user(recovery)
                        return None, True
            return self._result(
                run_state,
                status="failed",
                error=AgentError(
                    code=(
                        "model_output_truncated"
                        if truncated
                        else "empty_model_response"
                    ),
                    message=(
                        "model exhausted the output budget without a final "
                        "content or ToolCall"
                        if truncated
                        else "model returned neither content nor ToolCalls"
                    ),
                    phase="model",
                    retryable=truncated,
                ),
            ), False

        ctx.update({
            "phase": "after_model",
            "response": response,
            "message": message,
        })
        if not message.tool_calls and agent.state.get('pending_decisions'):
            agent.cm.add_user('<runtime_notice>有子任务仍在等待决定，本轮不能结束。请先用 agent.reply 回答状态区中的 pending_decisions；不能决定时交给用户。</runtime_notice>')
            return None, True
        run_state.phase = "after_model"
        after = await agent.hooks.fire("after_model", ctx)
        if after.kind == "reinvoke":
            if message.tool_calls:
                return self._result(
                    run_state,
                    status="failed",
                    error=AgentError(
                        code="invalid_model_directive",
                        message=(
                            "reinvoke is not valid while model ToolCalls "
                            "are pending"
                        ),
                        phase="after_model",
                    ),
                ), False
            agent.cm.add_user(str(after.value or ""))
            return None, True
        terminal = self._directive_result(
            after,
            run_state,
            phase="after_model",
            default_answer=message.content,
        )
        if terminal is not None:
            if terminal.status == 'completed' and not message.tool_calls:
                boundary, retry = self._children_boundary(run_state, tool_view)
                if boundary is not None or retry:
                    return boundary, retry
            return terminal, False
        if not message.tool_calls:
            boundary, retry = self._children_boundary(run_state, tool_view)
            if boundary is not None or retry:
                return boundary, retry
            return self._result(
                run_state,
                status="completed",
                answer=message.content,
            ), False

        terminal = await self._run_tools(
            run_state,
            ctx,
            tool_view,
            message.tool_calls,
            verbose=verbose,
        )
        return terminal, False

    async def _run_tools(
        self,
        run_state: RunState,
        model_ctx: HookCtx,
        tool_view,
        tool_calls,
        *,
        verbose: bool,
    ) -> AgentResult | None:
        """按 provider 返回顺序执行 ToolCalls。权限暂停在 Tool 消息写入前生成 checkpoint；普通结果写入 conversation/run state 后触发 ``after_tool`` hooks。

        Args:
            run_state: 当前 Agent run 的 ``RunState``；例如 ``run-tcjbf-ch12``。
            model_ctx: 包含原 assistant ToolCalls 的 ``HookCtx``。
            tool_view: 生成该响应时的 immutable ToolView；例如包含 ``search_chapter`` 和 ``create_entity``。
            tool_calls: provider-neutral ToolCall 序列；例如 ``(ToolCall("call-17", "search_chapter", {"chapter_id": "ch.00012", "query": "铜钥匙"}),)``。
            verbose: 是否输出每个 Tool 的进度，形状为 ``bool``。

        Returns:
            ``AgentResult | None``；Tool/hook 结束或暂停 run 时返回终态/挂起结果；全部调用正常完成时返回 ``None``。

        Example:
            传入上述 ``call-17`` 后，成功搜索会写入对应 tool-role transcript 和 ``run_state.tool_calls``，随后返回 ``None`` 让模型循环继续；若该 capability 需要审批，则返回带 checkpoint 的 suspended ``AgentResult``。
        """

        tool_calls = tuple(tool_calls)
        if len(tool_calls) > 1 and any(map(_asks_user, tool_calls)):
            self._reject_question_batch(run_state, model_ctx, tool_view, tool_calls)
            return None
        for call_index, tool_call in enumerate(tool_calls):
            tool_ctx, call_context, arguments = self._prepare_tool_call(
                run_state,
                model_ctx,
                tool_view,
                tool_call,
            )
            before = await self.agent.hooks.fire("before_tool", tool_ctx)
            if before.kind == "reinvoke":
                return self._result(
                    run_state,
                    status="failed",
                    error=AgentError(
                        code="invalid_tool_directive",
                        message="reinvoke is not valid during a Tool sequence",
                        phase="before_tool",
                    ),
                )
            terminal = self._directive_result(
                before,
                run_state,
                phase="before_tool",
            )
            if terminal is not None:
                return terminal

            result = await self._invoke_tool_call(
                run_state,
                model_ctx,
                tool_ctx,
                tool_view,
                tool_call,
                arguments,
                call_context,
            )
            background = None
            if isinstance(result, PreparedToolCall) and result.delivery == "background":
                result, background = self._background_tool_acknowledgement(result)
            suspended = self._tool_suspension_after_dispatch(
                run_state,
                tool_view,
                tool_call,
                arguments,
                call_context,
                result,
                tool_calls[call_index + 1 :],
            )
            if suspended is not None:
                await self._publish_suspension(suspended)
                return suspended
            result = cast(ToolResult, result)
            effect_unknown = self._is_effect_unknown(result)
            model_content = self._record_tool_result(
                run_state,
                tool_ctx,
                tool_call,
                arguments,
                result,
                background=background,
            )
            terminal = await self._finish_tool_call(
                run_state,
                model_ctx,
                tool_ctx,
                tool_view,
                tool_call,
                arguments,
                model_content,
                result,
                () if effect_unknown else tool_calls[call_index + 1 :],
                verbose=verbose,
            )
            if terminal is not None:
                return terminal
            if effect_unknown:
                return None
        return None

    def _reject_question_batch(self, state, model_ctx, view, calls) -> None:
        """Close every call in a mixed question batch without executing any handler."""
        result = ToolResult(
            status="failed", error_code="user_question_requires_single_call",
            message="请在单独的工具轮调用 user.ask；本批工具均未执行。",
        )
        for call in calls:
            ctx, _, arguments = self._prepare_tool_call(state, model_ctx, view, call)
            self._record_tool_result(state, ctx, call, arguments, result)
        self._journal_commit(state, "model")

    def _background_tool_acknowledgement(
        self, prepared: PreparedToolCall,
    ) -> tuple[ToolResult, BackgroundToolLaunch | None]:
        """Stage an acknowledgement whose journal commit publishes the child.

        Args:
            prepared: Exact authorized background call from ToolRuntime.

        Returns:
            The tool-facing acknowledgement and its publication data, or a
            typed failure when the Agent has no fenced launch port.
        """
        journal = self.agent.cm.conversation.journal
        if not isinstance(journal, RunJournal) or not isinstance(journal.sink, BackgroundToolPublisher):
            return ToolResult(
                status="failed", error_code="background_tool_unavailable",
                message="This Agent host cannot publish background Tool Runs.",
            ), None
        parent = prepared.context.run_id
        call_id = prepared.context.tool_call_id
        digest = content_digest({"parent_run_id": parent, "tool_call_id": call_id})
        child = f"{parent}:background-tool:{digest[:24]}"
        launch = BackgroundToolLaunch(child, prepared.to_durable_dict())
        return ToolResult(status="success", data={"status": "accepted", "run_id": child}), launch

    def _prepare_tool_call(
        self,
        run_state: RunState,
        model_ctx: HookCtx,
        tool_view,
        tool_call: ToolCall,
    ) -> tuple[HookCtx, ToolCallContext, Any]:
        """为一个模型 ToolCall 复制规范化参数，并创建传给 hooks 和 Tool Runtime 的两个上下文。

        Args:
            run_state: 当前 ``RunState``；例如持有 ``run-tcjbf-ch12`` 与 iteration ``2``。
            model_ctx: 外层模型响应的 ``HookCtx``，其中包含章节和世界范围。
            tool_view: 本轮请求使用的 immutable ToolView；例如包含 ``search_chapter`` 的视图。
            tool_call: provider-neutral 调用；例如 ``ToolCall("call-17", "search_chapter", {"chapter_id": "ch.00012", "query": "铜钥匙"})``。

        Returns:
            ``tuple[HookCtx, ToolCallContext, Any]``：依次为 tool hook context、host 创建的 dispatch identity、独立的规范化参数映射。

        Example:
            为上述 ``call-17`` 调用后，返回的 hook context ``phase`` 为 ``"before_tool"``，dispatch context 绑定 ``run-tcjbf-ch12``/``call-17``/当前 ToolView，arguments 为 ``{"chapter_id": "ch.00012", "query": "铜钥匙"}``。
        """

        agent = self.agent
        run_state.phase = "before_tool"
        model_ctx.phase = "before_tool"
        binding = tool_view.binding(tool_call.name)
        arguments = (
            dict(tool_call.arguments)
            if isinstance(tool_call.arguments, Mapping)
            else tool_call.arguments
        )
        call_context = ToolCallContext(
            run_id=run_state.run_id,
            tool_call_id=tool_call.id,
            agent_id=agent.profile.agent_id,
            session_id=agent.session_id,
            iteration=run_state.iteration,
            capability_id=binding.capability_id if binding else "",
            tool_view_id=tool_view.id,
            active_skill_id=binding.owner_skill_id if binding else None,
            active_skill_digest=(
                binding.owner_skill_digest if binding else None
            ),
            world_id=agent.world_id,
        )
        tool_ctx = HookCtx(
            agent=agent,
            state=agent.state,
            iteration=run_state.iteration,
            invocation=run_state.invocation,
            run_state=run_state,
            tool_call=tool_call,
            tool_view=tool_view,
            tool_call_context=call_context,
            phase="before_tool",
        )
        return tool_ctx, call_context, arguments

    async def _invoke_tool_call(
        self,
        run_state: RunState,
        model_ctx: HookCtx,
        tool_ctx: HookCtx,
        tool_view,
        tool_call: ToolCall,
        arguments: Any,
        call_context: ToolCallContext,
    ) -> PreparedToolCall | ToolResult | AgentResult:
        """通过 around-tool hook 边界分派一个已准备的 ToolCall。

        Args:
            run_state: 当前 ``RunState``；例如 ``run-tcjbf-ch12`` 第 2 轮。
            model_ctx: 外层模型响应 context；保持该 ToolCall 所属轮次。
            tool_ctx: ``before_tool`` hook context；例如含 ``call-17`` 和规范化参数。
            tool_view: 本轮 immutable ToolView，用于解析 binding。
            tool_call: provider-neutral ToolCall；例如查询 ``ch.00012`` 铜钥匙的 ``search_chapter`` 调用。
            arguments: 通过 schema 校验的参数映射；例如 ``{"chapter_id": "ch.00012", "query": "铜钥匙"}``。
            call_context: host 创建的 ``ToolCallContext``；绑定 run、session、call、capability 和 ToolView identity。

        Returns:
            ``PreparedToolCall | ToolResult``；前者表示已授权的 durable 执行交接，后者表示普通 inline dispatch 结果。

        Example:
            ``search_chapter`` 在 W0 范围搜索成功时返回带匹配段落的 success ``ToolResult``；若同一调用是要求 approval 的 ``fs.write``，则返回 ``PreparedToolCall``，交给对应 suspension 分支处理。
        """

        run_state.phase = "tool"
        model_ctx.phase = "tool"
        tool_ctx.phase = "tool"
        self._journal_commit(run_state, "tool", tool_view_id=tool_view.id)
        try:
            return await self.agent.hooks.invoke_wrapped(
                "around_tool", tool_ctx,
                lambda: self.agent.runner_dispatch_tool(tool_view, tool_call, arguments, call_context),
            )
        except ToolEffectUncertain as error:
            return self._uncertain_effect_result(
                run_state, tool_view, tool_call, arguments, call_context, error,
            )

    def _uncertain_effect_result(
        self, state, view, call, arguments, context, error: ToolEffectUncertain,
    ) -> ToolResult:
        """Return an Agent-visible unknown-effect result without opening a HUMAN wait.

        The effect coordinator has already fenced the unresolved execution.  The
        Runner closes only this ToolCall and lets the next model iteration inspect
        the target; silently replaying the call would risk duplicating the effect.
        """
        execution_id = str(getattr(error, "execution_id", "") or "unknown")
        reason = str(
            getattr(error, "reason", "")
            or "工具执行中断，未取得可核实的执行结果。"
        )[:300]
        reconciliations = tuple(
            item for item in (getattr(error, "reconciliations", ()) or ())
            if isinstance(item, Mapping)
        )
        return ToolResult(
            status="failed",
            data={
                "status": "effect_unknown",
                "effect_state": "unknown",
                "reason": reason,
                "execution_id": execution_id,
                "run_id": str(context.run_id),
                "tool_call_id": str(call.id),
                "tool_name": str(call.name),
                "reconciliations": [dict(item) for item in reconciliations],
            },
            message=f"工具 {call.name}（{call.id}）中断，原操作可能已经生效。请先检查目标。",
            error_code="tool_effect_unknown",
            reconciliations=reconciliations,
        )

    @staticmethod
    def _is_effect_unknown(result: ToolResult) -> bool:
        """Recognize only an unresolved effect, not ordinary failure or cancel."""
        data = result.data if isinstance(result.data, Mapping) else {}
        return bool(
            data.get("effect_state") == "unknown"
            or data.get("status") == "effect_unknown"
            or result.error_code in {"tool_effect_unknown", "tool_outcome_unknown"}
        )

    def _recover_effect_unknown_batch(
        self,
        state: RunState,
        current: ToolCall,
        result: ToolResult,
        arguments: Any,
        *,
        source: str,
    ) -> None:
        """Close the unknown-effect batch and persist a bounded host notice.

        Pending calls have not been launched.  They receive explicit
        skipped Tool messages, then one host-generated message tells the next
        model request which exact call needs inspection.  No HUMAN suspension is
        created here; real approval suspensions still use their existing paths.
        """
        for pending in state.pending_tool_calls:
            skipped = {
                "status": "cancelled",
                "domain_status": "skipped",
                "effect_state": "not_started",
                "error_code": "tool_skipped_after_effect_unknown",
                "blocked_by_tool_call_id": current.id,
                "message": (
                    "未执行：同一批次前一个工具的效果未知；请先核验该效果，再重新规划。"
                ),
            }
            self.agent.cm.add_tool(pending["id"], json.dumps(skipped, ensure_ascii=False, separators=(",", ":")))
            state.tool_calls.append({**pending, **skipped})
        state.pending_tool_calls.clear()

        data = result.data if isinstance(result.data, Mapping) else {}
        fields = ("path", "chapter", "chapter_id", "novel_id", "world_id", "uid", "entity_uid", "fact_uid")
        target = {}
        if isinstance(arguments, Mapping):
            target = {key: value[:180] if isinstance(value, str) else value for key in fields
                      if type(value := arguments.get(key)) in {str, int}}
        for reconciliation in result.reconciliations:
            projected = reconciliation.get("target", {})
            if isinstance(projected, Mapping):
                target.update({key: value[:180] for key in (*fields, "resource")
                               if isinstance(value := projected.get(key), str)})
        notice = {
            "run_id": state.run_id,
            "tool_call_id": current.id,
            "tool_name": current.name,
            "execution_id": str(data.get("execution_id") or "")[:160],
            "child_run_id": str(data.get("child_run_id") or "")[:160],
            "target": target,
            "effect_state": "unknown",
            "reason": str(
                data.get("reason")
                or result.message
                or "工具中断，未取得可核实的执行结果。"
            )[:300],
            "source": source,
            "reconciliation_count": len(result.reconciliations),
            "next_step": "先核验受影响目标，再决定是否重试；本批次后续调用未执行。",
        }
        self.agent.cm.add_user(
            "<runtime_recovery host_generated=\"true\" kind=\"tool_effect_unknown\">\n"
            + json.dumps(notice, ensure_ascii=False, separators=(",", ":"))
            + "\n</runtime_recovery>"
        )
        state.phase = "after_tool"

    def _tool_suspension_after_dispatch(
        self,
        run_state: RunState,
        tool_view,
        tool_call: ToolCall,
        arguments: Any,
        call_context: ToolCallContext,
        result: PreparedToolCall | ToolResult | AgentResult,
        remaining_tool_calls: tuple[ToolCall, ...],
    ) -> AgentResult | None:
        """对 dispatch 返回的 PreparedToolCall 或 paused ToolResult 选择对应的 durable/permission checkpoint 创建路径；普通结果不在这里处理。

        Args:
            run_state: 当前 ``RunState``；例如 ``run-tcjbf-ch12`` 第 2 轮。
            tool_view: 此 ToolCall 使用的 immutable ToolView。
            tool_call: 当前模型调用；例如 ``ToolCall("call-17", "fs.write", arguments)``。
            arguments: schema-normalized 调用参数；例如目标为 ``drafts/ch.00012.md`` 的映射。
            call_context: 绑定 run、session、call、capability 和 view ID 的 ``ToolCallContext``。
            result: ``PreparedToolCall | ToolResult``；例如普通写权限暂停返回 ``status="paused"`` 的 ToolResult，durable child handoff 则返回 PreparedToolCall。
            remaining_tool_calls: 当前调用后尚未执行的 tuple；例如 ``(ToolCall("call-18", "search_chapter", {"chapter_id": "ch.00012", "query": "铜钥匙"}),)``。

        Returns:
            ``AgentResult | None``；paused/durable dispatch 返回包含 checkpoint 的 suspended AgentResult；普通 ToolResult 返回 ``None``。

        Example:
            ``fs.write`` 对第 12 章草稿返回 ``ToolResult(status="paused", error_code="approval_required")`` 时，本方法返回 permission checkpoint，保存 ``call-17`` 的参数和上面的 ``call-18``；若 dispatch 已普通成功则返回 ``None``。
        """

        if isinstance(result, AgentResult):
            return result
        if isinstance(result, PreparedToolCall):
            return self._durable_tool_suspension_result(
                run_state,
                tool_view,
                tool_call,
                arguments,
                call_context,
                result,
                remaining_tool_calls,
            )
        if result.status == "paused":
            if isinstance(result.data, Mapping) and 'human_review' in result.data:
                return self._human_review_suspension(run_state, tool_view, tool_call, arguments,
                    call_context, result.data['human_review'], remaining_tool_calls)
            if isinstance(result.data, Mapping) and 'agent_question' in result.data:
                return self._question_suspension(run_state, tool_view, tool_call, arguments,
                    call_context, result.data['agent_question'], remaining_tool_calls)
            if isinstance(result.data, Mapping) and USER_QUESTION_KIND in result.data:
                return self._user_question_suspension(run_state, tool_view, tool_call, arguments,
                    call_context, result.data[USER_QUESTION_KIND], remaining_tool_calls)
            return self._tool_suspension_result(
                run_state,
                tool_view,
                tool_call,
                arguments,
                call_context,
                result,
                remaining_tool_calls,
            )
        return None

    def _human_review_suspension(self, state, view, call, arguments, context, review, remaining):
        """Park the original tool call without publishing an executor request."""
        suspension = RuntimeSuspension(
            suspension_id='review:' + content_digest([state.run_id, call.id]),
            kind='candidate_acceptance', owner_run_id=state.run_id,
            root_run_id=state.root_run_id, subject_digest=review['candidate_digest'],
            reason='Waiting for the user to review this exact candidate',
            allowed_decisions=suspension_policy('candidate_acceptance').allowed_decisions,
            payload={**review, 'human_review': True})
        return self._tool_question_checkpoint(state, view, call, arguments, context, suspension, remaining)

    def _question_suspension(self, state, view, call, arguments, context, question, remaining):
        """Checkpoint the exact ask call; the application publisher owns its writes."""
        suspension = RuntimeSuspension(suspension_id=question['request_id'], kind='agent_decision',
            owner_run_id=state.run_id, root_run_id=state.root_run_id,
            subject_digest=content_digest(question), reason=question['question'],
            allowed_decisions=tuple(question['allowed']), payload={key: question[key] for key in ('question', 'allowed', 'context')})
        return self._tool_question_checkpoint(state, view, call, arguments, context, suspension, remaining)

    def _tool_question_checkpoint(self, state, view, call, arguments, context, suspension, remaining):
        """Capture one pending ToolCall; its policy chooses HUMAN or mailbox wait."""
        current = {'id': call.id, 'name': call.name, 'arguments': arguments,
                   'tool_call_context': context.__dict__}
        state.status, state.phase, state.suspension = 'suspended', 'suspended_agent_decision', suspension
        checkpoint = self._checkpoint_builder.build(state, tool_view=view, suspension=suspension,
            current_tool_call=current, remaining_tool_calls=remaining)
        state.checkpoint_version = checkpoint.version
        return self._result(state, status='suspended', output={'suspension': suspension.to_dict(), 'checkpoint': checkpoint.to_dict()})

    def _user_question_suspension(self, state, view, call, arguments, context, question, remaining):
        """Park the exact question call for the host's author-only response."""
        suspension = RuntimeSuspension(
            suspension_id=USER_QUESTION_PREFIX + content_digest([state.run_id, call.id]),
            kind=USER_QUESTION_KIND,
            owner_run_id=state.run_id,
            root_run_id=state.root_run_id,
            subject_digest=content_digest(question),
            reason='等待作者回答',
            allowed_decisions=suspension_policy(USER_QUESTION_KIND).allowed_decisions,
            payload=question,
        )
        return self._tool_question_checkpoint(state, view, call, arguments, context, suspension, remaining)

    def _children_boundary(
        self, state: RunState, view: ToolView,
    ) -> tuple[AgentResult | None, bool]:
        """Keep a parent alive, or retry its safe point after a transactional race.

        The injected port owns the fenced suspension transaction. No SQL or
        durable command is available to the generic runner. Failed attempts to
        suspend leave its staged transcript pending for the next safe point.
        """
        journal = self.agent.cm.conversation.journal
        if not isinstance(journal, RunJournal) or not isinstance(journal.sink, ChildrenBoundary):
            return None, False
        status = journal.sink.children_status()
        if status.pending_decisions or status.pending_completions:
            return None, True
        if not status.children:
            self._journal_commit(state, 'final_reply')
            return None, False
        previous_version = state.checkpoint_version
        result = self._stage_children_boundary(state, view, journal, status.children)
        if journal.sink.try_suspend_children(result):
            return self._committed_children_boundary(result), False
        self._restore_children_race(state, previous_version)
        return None, True

    def _stage_children_boundary(
        self, state: RunState, view: ToolView, journal: RunJournal,
        children: tuple[str, ...],
    ) -> AgentResult:
        """Build the staged batch/checkpoint; leave atomic publication to the port."""
        payload = {'children': list(children)}
        suspension = RuntimeSuspension(
            suspension_id='children:' + content_digest([state.run_id, state.iteration, payload]),
            kind='children_active', owner_run_id=state.run_id, root_run_id=state.root_run_id,
            subject_digest=content_digest(payload), reason='等待子任务：' + ', '.join(children),
            allowed_decisions=('respond', 'cancel'), payload=payload)
        state.status = 'suspended'
        state.phase = 'suspended_children_active'
        state.suspension = suspension
        checkpoint = self._checkpoint_builder.build(
            state, tool_view=view, suspension=suspension,
            current_tool_call={}, remaining_tool_calls=(),
        )
        state.checkpoint_version = checkpoint.version
        batch = journal.stage_suspension(self.agent, state, checkpoint.to_dict())
        return self._result(state, status='suspended', output={
            'checkpoint': checkpoint.to_dict(), 'suspension': suspension.to_dict(),
            'journal_seq': batch['seq'], 'journal_batch': batch,
        })

    @staticmethod
    def _committed_children_boundary(result: AgentResult) -> AgentResult:
        """Mark an already committed boundary so finalization cannot write again."""
        return replace(result, output={**result.output, 'internal_suspend_committed': True})

    @staticmethod
    def _restore_children_race(state: RunState, previous_version: int) -> None:
        """Undo only provisional suspension state after the port rolls back."""
        state.status, state.phase, state.suspension = 'running', 'after_model', None
        state.checkpoint_version = previous_version

    async def _resume_question(self, state, ctx, view, checkpoint, decision, *, verbose):
        """Pair the parent's accepted decision with the original ask ToolCall only."""
        current = checkpoint.current_tool_call
        call = ToolCall(str(current['id']), str(current['name']), current['arguments'])
        context = ToolCallContext(**dict(current['tool_call_context']))
        result = ToolResult(status='success', data={'request_id': checkpoint.suspension.suspension_id,
            'decision': decision.kind, **dict(decision.payload)})
        terminal = await self._finish_resumed_tool(state, view, call, current['arguments'], context, result, verbose=verbose)
        if terminal is not None:
            return terminal
        if (current['name'] == 'subagent.submit_result'
                and checkpoint.suspension.payload.get('context', {}).get('chapter_review')):
            if decision.kind == 'approve':
                return self._result(state, status='completed', output={'review_approved': True})
            if decision.kind == 'close':
                return self._result(state, status='aborted', output={'review_closed': True})
        return await self._continue_resumed_tools(state, ctx, view, checkpoint, verbose=verbose)

    def _record_tool_result(
        self,
        run_state: RunState,
        tool_ctx: HookCtx,
        tool_call: ToolCall,
        arguments: Any,
        result: ToolResult,
        *,
        background: BackgroundToolLaunch | None = None,
    ) -> str:
        """将普通 ToolResult 编码成模型可读内容并写入 tool-role transcript；同时更新 RunState、移除 pending 记录并填充 after-tool context。

        Args:
            run_state: 当前 ``RunState``；例如含待关闭 ``call-17`` 的 ``run-tcjbf-ch12``。
            tool_ctx: 当前 Tool 的 ``HookCtx``；调用后 phase 为 ``"after_tool"``。
            tool_call: 对应 assistant ToolCall；例如 ``ToolCall("call-17", "search_chapter", {"chapter_id": "ch.00012", "query": "铜钥匙"})``。
            arguments: 实际分派参数，形状为 mapping；例如 ``{"chapter_id": "ch.00012", "query": "铜钥匙"}``。
            result: 已完成的 ``ToolResult``；例如 success data 包含两条第 12 章匹配段落。
            background: 和该派发回执在同一事务中提交的后台子 Run。

        Returns:
            ``str``；写入对应 tool-role ``Message.content`` 的 provider-neutral 序列化内容。

        Example:
            记录 ``call-17`` 搜索 success 结果后，返回字符串包含匹配的章节片段，``run_state.tool_calls[-1]["id"]`` 为 ``"call-17"``，并且 ``tool_ctx.tool_result is result``。
        """

        model_content = result.to_model_content()
        self.agent.cm.add_tool(tool_call.id, model_content)
        record = {
            "id": tool_call.id,
            "name": tool_call.name,
            "arguments": arguments,
            "status": result.status,
            "domain_status": (
                str(
                    result.data.get("status")
                    or result.data.get("decision")
                    or ("ok" if result.data.get("ok") is True else "")
                )
                if isinstance(result.data, Mapping)
                else ""
            ),
            "error_code": result.error_code,
            # The code alone cannot explain a loop: diagnosing one re-plan cycle
            # already required re-deriving the message from the resolver source.
            # Bounded, and only present on failure.
            "message": (str(result.message or "")[:300] if result.status != "success" else ""),
        }
        run_state.tool_calls.append(record)
        run_state.pending_tool_calls = [
            pending
            for pending in run_state.pending_tool_calls
            if pending["id"] != tool_call.id
        ]
        tool_ctx.update({
            "phase": "after_tool",
            "tool_result": result,
        })
        run_state.after_tool_pending = True
        run_state.approval_resolution = False
        if self._is_effect_unknown(result):
            self._recover_effect_unknown_batch(run_state, tool_call, result, arguments, source="inline")
        self._commit_tool_result(
            run_state, tool_ctx.tool_view.id if tool_ctx.tool_view is not None else None, background,
        )
        return model_content

    def _commit_tool_result(
        self, state: RunState, tool_view_id: str | None, background: BackgroundToolLaunch | None,
    ) -> None:
        if background is not None:
            state.tool_calls[-1]["background_run_id"] = background.run_id
            state.phase = "tool"
        self._journal_commit(
            state, "tool" if state.pending_tool_calls else "model",
            tool_view_id=tool_view_id, background=background,
        )

    async def _finish_tool_call(
        self,
        run_state: RunState,
        model_ctx: HookCtx,
        tool_ctx: HookCtx,
        tool_view,
        tool_call: ToolCall,
        arguments: Any,
        model_content: str,
        result: ToolResult,
        remaining_tool_calls: tuple[ToolCall, ...],
        *,
        verbose: bool,
    ) -> AgentResult | None:
        """运行当前 Tool 的 after-tool hook，并分类后续动作：继续剩余 ToolCalls、完成/失败、重新请求模型或挂起。

        Args:
            run_state: 当前 ``RunState``；例如第 12 章第 2 轮的 ``run-tcjbf-ch12``。
            model_ctx: 原模型 response 的 ``HookCtx``。
            tool_ctx: 已更新为 ``after_tool`` 的当前 Tool context。
            tool_view: 当前 Tool 序列对应的 immutable ToolView。
            tool_call: 已记录结果的 ToolCall；例如 ``call-17 search_chapter``。
            arguments: 该调用的参数映射；例如章节 ID 和铜钥匙 query。
            model_content: 已追加到 transcript 的 Tool 消息字符串。
            result: 提供给 after-tool hooks 的普通 ``ToolResult``。
            remaining_tool_calls: 排在当前调用后面的 ``tuple[ToolCall, ...]``；例如尚待审核的 ``call-18 create_entity``。
            verbose: 是否打印 Tool 进度，形状为 ``bool``。

        Returns:
            ``AgentResult | None``；hook 产生终态或 suspension 时返回结果；当前调用和后续序列可继续时返回 ``None``。

        Example:
            ``call-17`` 搜索找到铜钥匙而 after-tool hook 无路由决定时，若还剩 ``call-18``，Runner 返回 ``None`` 继续执行；若 coverage hook 请求 reinvoke，则返回 failed/terminal 结果，不会把遗留调用错当成已完成。
        """

        run_state.phase = "after_tool"
        model_ctx.phase = "after_tool"
        after = await self.agent.hooks.fire("after_tool", tool_ctx)
        run_state.after_tool_pending = False
        if verbose:
            print(
                f"  [tool] {tool_call.name}({arguments}) -> "
                f"{model_content[:80]}"
            )
        if after.kind == "reinvoke":
            return self._result(
                run_state,
                status="failed",
                error=AgentError(
                    code="invalid_tool_directive",
                    message="reinvoke is not valid during a Tool sequence",
                    phase="after_tool",
                ),
            )
        if after.kind == "suspend":
            suspended = self._external_suspension_result(
                run_state,
                tool_view,
                after.value,
                remaining_tool_calls,
            )
            await self._publish_suspension(suspended)
            return suspended
        return self._directive_result(
            after,
            run_state,
            phase="after_tool",
        )

    async def _publish_suspension(self, result: AgentResult) -> None:
        """在把 suspended AgentResult 返回给调用方前通知 host 发布 suspension/checkpoint，缩小内存状态和宿主持久化之间的交接窗口。

        Args:
            result: ``AgentResult``；必须是含 suspension/checkpoint 输出的 suspended 结果，例如 ``run-tcjbf-ch12`` 的候选审核 checkpoint。

        Returns:
            ``None``；把该结果交给 host 的 suspension 发布端口。

        Example:
            在返回等待林弦 alias 审批的 suspended result 前调用 ``await runner._publish_suspension(result)``；host 可在 run result 向调用方返回前持久化 checkpoint。
        """

        sink = getattr(self.agent, "suspension_sink", None)
        if sink is None:
            return
        value = sink(result)
        if inspect.isawaitable(value):
            await value

    def _external_suspension_result(
        self,
        run_state: RunState,
        tool_view,
        suspension: RuntimeSuspension | Mapping[str, Any],
        remaining_tool_calls: tuple[ToolCall, ...],
    ) -> AgentResult:
        """为 Tool 已完成、但必须等待宿主/业务决定后才能继续的路径创建 checkpoint。模型不会先重调；当前决定处理后 checkpoint 中的剩余 ToolCalls 原序保留。

        Args:
            run_state: 当前 ``RunState``；例如 ``run-tcjbf-ch12`` 已完成候选匹配 Tool。
            tool_view: 创建原模型 ToolCalls 时的 immutable ToolView。
            suspension: ``RuntimeSuspension`` 或其 mapping；例如 ``kind="candidate_acceptance"``、reason ``"approve the new 林弦 alias"`` 的宿主审核请求。
            remaining_tool_calls: 需要决定完成后继续的 ToolCall tuple；例如 ``(ToolCall("call-18", "create_entity", {"name": "林弦", "world_id": "W0"}),)``。

        Returns:
            ``AgentResult``，status 为 suspended，output 包含 suspension 和序列化 checkpoint。

        Example:
            ``await runner._external_suspension_result(state, tool_view, approval_suspension, (create_entity_call,))`` 为林弦候选生成 checkpoint；待宿主批准后继续 ``create_entity_call``，不会重调模型。
        """

        suspension = (
            suspension
            if isinstance(suspension, RuntimeSuspension)
            else RuntimeSuspension.from_dict(suspension)
        )
        if suspension.owner_run_id != run_state.run_id:
            raise ValueError("RuntimeSuspension belongs to another Agent run")
        if suspension.root_run_id != run_state.root_run_id:
            raise ValueError("RuntimeSuspension belongs to another root run")
        run_state.status = "suspended"
        run_state.phase = f"suspended_{suspension.kind}"
        run_state.suspension = suspension
        checkpoint = self._checkpoint_builder.build(
            run_state,
            tool_view=tool_view,
            suspension=suspension,
            remaining_tool_calls=remaining_tool_calls,
        )
        run_state.checkpoint_version = checkpoint.version
        return self._result(
            run_state,
            status="suspended",
            output={
                "suspension": suspension.to_dict(),
                "checkpoint": checkpoint.to_dict(),
            },
        )

    def _tool_suspension_result(
        self,
        run_state: RunState,
        tool_view,
        tool_call: ToolCall,
        arguments: Any,
        call_context: ToolCallContext,
        result: ToolResult,
        remaining_tool_calls: tuple[ToolCall, ...],
    ) -> AgentResult:
        """当 Tool Runtime 返回 paused 时，在生成对应 tool-role 消息之前构造 permission checkpoint，并交还宿主等待决策。

        Args:
            run_state: 当前 ``RunState``；例如 ``run-tcjbf-ch12`` 第 2 轮。
            tool_view: 该模型响应使用的 immutable ToolView。
            tool_call: 暂停的 provider-neutral ToolCall；例如 ``call-17 fs.write``。
            arguments: 规范化写入参数；例如 ``{"path": "drafts/ch.00012.md", "content": "林弦找到铜钥匙。"}``。
            call_context: 绑定当前 run/call/capability/view 的 ``ToolCallContext``。
            result: Runtime 返回的 paused ``ToolResult``，包含 approval assessment。
            remaining_tool_calls: 同一模型响应中尚未执行的后续 ToolCalls tuple。

        Returns:
            suspended ``AgentResult``；checkpoint 保留精确参数、approval 和剩余调用，暂停的 call 尚未作为普通结果写入 transcript。

        Example:
            ``fs.write`` 对 ``drafts/ch.00012.md`` 返回 paused 时，本方法返回含 ``call-17`` 和其精确内容 digest 的 suspension；若另有 ``call-18``，它保存在 checkpoint，等宿主决定后再继续。
        """

        if not isinstance(result.data, Mapping):
            raise RuntimeError("paused ToolResult requires approval identity data")
        approval_id = str(result.data.get("approval_id") or "")
        pending = self.agent.tool_runtime.pending_approval_snapshot(approval_id)
        if pending is None:
            raise RuntimeError("paused ToolResult has no matching pending approval")
        current = {
            "id": tool_call.id,
            "name": tool_call.name,
            "arguments": arguments,
            "tool_call_context": {
                "run_id": call_context.run_id,
                "tool_call_id": call_context.tool_call_id,
                "agent_id": call_context.agent_id,
                "session_id": call_context.session_id,
                "iteration": call_context.iteration,
                "capability_id": call_context.capability_id,
                "tool_view_id": call_context.tool_view_id,
                "active_skill_id": call_context.active_skill_id,
                "active_skill_digest": call_context.active_skill_digest,
                "world_id": call_context.world_id,
            },
            "pending_approval": pending,
            "idempotency": (
                tool_view.binding(tool_call.name).policy.idempotency
                if tool_view.binding(tool_call.name) is not None
                else "unknown"
            ),
        }
        suspension = RuntimeSuspension(
            suspension_id=approval_id,
            kind="tool_permission",
            owner_run_id=run_state.run_id,
            root_run_id=run_state.root_run_id,
            subject_digest=content_digest({
                key: pending.get(key)
                for key in (
                    "approval_id",
                    "session_id",
                    "tool_view_id",
                    "capability_id",
                    "assessment_fingerprint",
                    "arguments_digest",
                    "owner_skill_id",
                    "owner_skill_digest",
                )
            }),
            reason=result.message or "Tool execution requires host approval",
            allowed_decisions=suspension_policy("tool_permission").allowed_decisions,
            payload={
                "approval_id": approval_id,
                "tool_name": tool_call.name,
                "summary": result.data.get("summary") or "",
                "risk_level": result.data.get("risk_level") or "",
                "effects": list(result.data.get("effects") or ()),
                "resolved_resources": list(
                    result.data.get("resolved_resources") or ()
                ),
            },
        )
        run_state.status = "suspended"
        run_state.phase = "suspended_tool_permission"
        run_state.suspension = suspension
        checkpoint = self._checkpoint_builder.build(
            run_state,
            tool_view=tool_view,
            suspension=suspension,
            current_tool_call=current,
            remaining_tool_calls=remaining_tool_calls,
        )
        run_state.checkpoint_version = checkpoint.version
        return self._result(
            run_state,
            status="suspended",
            output={
                "suspension": suspension.to_dict(),
                "checkpoint": checkpoint.to_dict(),
            },
        )

    def _durable_tool_suspension_result(
        self,
        run_state: RunState,
        tool_view,
        tool_call: ToolCall,
        arguments: Any,
        call_context: ToolCallContext,
        prepared: PreparedToolCall,
        remaining_tool_calls: tuple[ToolCall, ...],
    ) -> AgentResult:
        """为已经准备并授权、但要由 durable Tool child Run 执行的调用创建 checkpoint；child 完成前不写普通 Tool 结果消息。

        Args:
            run_state: 当前 ``RunState``；例如 ``run-tcjbf-ch12``。
            tool_view: child 调用使用的 immutable ToolView。
            tool_call: 已授权调用；例如 ``call-17 fs.write``。
            arguments: 已校验参数；例如目标 ``drafts/ch.00012.md`` 和铜钥匙线索正文。
            call_context: host 生成并绑定原 run/session/call/view 的 ``ToolCallContext``。
            prepared: 当前 Tool Runtime 的 ``PreparedToolCall``，包含 binding、assessment、authorization reason 和稳定 digest。
            remaining_tool_calls: child 完成后仍需按序处理的 ToolCall tuple。

        Returns:
            suspended ``AgentResult``，checkpoint 标记 durable Tool handoff 并保留原 call、prepared receipt 和剩余调用。

        Example:
            对 ``call-17 fs.write`` 的 ``PreparedToolCall.execution_mode`` 为 durable 时，返回值把写入转交 child run，并把后续 ``call-18 search_chapter`` 存入 checkpoint；恢复时从 child result 继续而不是再次写文件。
        """

        receipt = prepared.to_durable_dict()
        current = {
            "id": tool_call.id,
            "name": tool_call.name,
            "arguments": arguments,
            "tool_call_context": dict(receipt["context"]),
            "prepared_tool": receipt,
            "idempotency": prepared.binding.policy.idempotency,
            "execution_mode": "durable",
        }
        subject_digest = content_digest(receipt)
        suspension = RuntimeSuspension(
            suspension_id=f"tool-{subject_digest[:32]}",
            kind="tool_execution",
            owner_run_id=run_state.run_id,
            root_run_id=run_state.root_run_id,
            subject_digest=subject_digest,
            reason="authorized Tool call is delegated to a durable child Run",
            allowed_decisions=suspension_policy("tool_execution").allowed_decisions,
            payload={"prepared_tool": receipt},
        )
        run_state.status = "suspended"
        run_state.phase = "suspended_tool_execution"
        run_state.suspension = suspension
        checkpoint = self._checkpoint_builder.build(
            run_state,
            tool_view=tool_view,
            suspension=suspension,
            current_tool_call=current,
            remaining_tool_calls=remaining_tool_calls,
        )
        run_state.checkpoint_version = checkpoint.version
        return self._result(
            run_state,
            status="suspended",
            output={
                "suspension": suspension.to_dict(),
                "checkpoint": checkpoint.to_dict(),
            },
        )

    async def _resume_tool_sequence(
        self,
        run_state: RunState,
        model_ctx: HookCtx,
        tool_view,
        checkpoint: RunCheckpoint,
        decision: SuspensionDecision,
        *,
        verbose: bool,
    ) -> AgentResult | None:
        """解析 Tool permission checkpoint 的宿主决定并继续原 Tool 序列。approve 会重验并执行原调用；edit 只替换参数后重新走正常 Tool 管线；reject/cancel 合成结果，不调用 handler。

        Args:
            run_state: 从 checkpoint 恢复的 ``RunState``；例如 ``run_id="run-tcjbf-ch12"``、pending 中有 ``call-17``。
            model_ctx: 原模型响应的 ``HookCtx``；例如包含第 12 章 assistant ToolCalls 的上下文。
            tool_view: 由 checkpoint 身份校验过的 immutable ToolView；例如提供 ``fs.write`` 的原视图。
            checkpoint: 该暂停点的 ``RunCheckpoint``；例如等待宿主批准 ``drafts/ch.00012.md`` 写入、并保留后续 ``call-18`` 的 checkpoint。
            decision: 针对该 checkpoint 的宿主 ``SuspensionDecision``；例如对写入批准的 ``approve`` 决定。
            verbose: 是否打印恢复后的 Tool 进度，形状为 ``bool``；后台恢复传 ``False``。

        Returns:
            ``AgentResult | None``；若运行挂起/终止返回结果；若 pending Tool 和剩余 Tool 都完成则返回 ``None``，允许模型循环继续。

        Raises:
            ValueError: decision payload 或 checkpoint 无法解析。

        Example:
            ``await runner._resume_tool_sequence(state, model_ctx, tool_view, saved_checkpoint, approve_decision, verbose=False)`` 从保存的第 12 章 ``fs.write`` 审批点执行原始写入，再按 checkpoint 顺序处理 ``call-18``；不会重放生成这些 ToolCalls 的模型请求。
        """

        tool_call, arguments, call_context, pending = (
            await self._restore_permission_call(checkpoint, tool_view)
        )

        if decision.kind == "edit":
            return await self._resume_edited_permission(
                run_state,
                model_ctx,
                tool_view,
                checkpoint,
                tool_call,
                pending,
                decision,
                verbose=verbose,
            )

        if decision.kind == "approve":
            result = await self._approve_permission_call(
                run_state,
                tool_view,
                tool_call,
                arguments,
                call_context,
                pending,
                checkpoint,
            )
        else:
            result = self._synthetic_permission_result(
                decision,
                pending_id=pending.id,
            )

        if isinstance(result, AgentResult):
            return result
        background = None
        if isinstance(result, PreparedToolCall):
            result, background = self._background_tool_acknowledgement(result)
        terminal = await self._finish_resumed_tool(
            run_state,
            tool_view,
            tool_call,
            arguments,
            call_context,
            result,
            verbose=verbose,
            background=background,
            recovery_source="approved_inline",
        )
        if terminal is not None:
            return terminal
        if self._is_effect_unknown(result):
            return None
        return await self._continue_resumed_tools(
            run_state,
            model_ctx,
            tool_view,
            checkpoint,
            verbose=verbose,
        )

    async def _restore_permission_call(
        self,
        checkpoint: RunCheckpoint,
        tool_view,
    ) -> tuple[ToolCall, Any, ToolCallContext, Any]:
        """从 permission checkpoint 还原精确 ToolCall、参数、宿主调用身份和 pending approval，并让当前 Tool Runtime 重新校验该 pending 身份。

        Args:
            checkpoint: 保存原 Tool 身份和 approval identity 的 ``RunCheckpoint``；例如第 12 章 ``call-17`` 的暂停点。
            tool_view: resume 前校验通过且与 checkpoint 对应的 ToolView；例如包含原 ``fs.write`` binding 的视图。

        Returns:
            ``tuple[ToolCall, Any, ToolCallContext, Any]``，依次为原 call、冻结/恢复的参数、宿主构造的调用上下文和恢复后的 pending approval。

        Example:
            checkpoint 记录 ``call-17`` 为 ``fs.write``，参数 ``{"path": "drafts/ch.00012.md", "content": "林弦在旧钟楼找到铜钥匙。"}``；恢复结果的首项保留 ``id="call-17"``，第二项是同一参数映射，第三项绑定 ``run-tcjbf-ch12`` 和原 ToolView，第四项是 Runtime 重建的 pending approval。
        """

        current = dict(checkpoint.current_tool_call)
        pending_identity = dict(current["pending_approval"])
        arguments = current["arguments"]
        tool_call = ToolCall(
            id=str(current["id"]),
            name=str(current["name"]),
            arguments=arguments,
        )
        call_context = ToolCallContext(**dict(current["tool_call_context"]))
        pending = await self.agent.tool_runtime.restore_pending_approval(
            tool_view,
            tool_call.name,
            arguments,
            call_context,
            pending_identity,
            dispatch=lambda: self.agent.runner_dispatch_tool(
                tool_view, tool_call, arguments, call_context
            ),
        )
        return tool_call, arguments, call_context, pending

    async def _resume_edited_permission(
        self,
        run_state: RunState,
        model_ctx: HookCtx,
        tool_view,
        checkpoint: RunCheckpoint,
        tool_call: ToolCall,
        pending,
        decision: SuspensionDecision,
        *,
        verbose: bool,
    ) -> AgentResult | None:
        """处理宿主批准的参数编辑：先关闭旧 approval、替换 transcript 中原 assistant ToolCall 参数，然后将编辑后的 call 与 checkpoint 保留调用一起送回正常 Tool 管线。

        Args:
            run_state: 恢复出的 ``RunState``；例如属于 ``run-tcjbf-ch12`` 的原模型轮次。
            model_ctx: 原 assistant response 的 ``HookCtx``；例如仍保存 ``call-17`` 和第 12 章 state。
            tool_view: 原 checkpoint 对应的 ToolView；编辑仍受该视图的 schema/policy 校验。
            checkpoint: 版本绑定的 permission checkpoint；例如还保存了排在 ``call-17`` 后面的 ``call-18``。
            tool_call: 原始 pending ``ToolCall``；例如 ``ToolCall("call-17", "fs.write", old_arguments)``。
            pending: Runtime 恢复的 approval 记录；例如 ``call-17`` 的一次性待决授权。
            decision: 宿主 edit 决定；其 payload 的 ``arguments`` 是新映射，例如 ``{"path": "drafts/ch.00012.md", "content": "林弦找到铜钥匙。"}``。
            verbose: 是否打印 Tool 进度，形状为 ``bool``；例如后台恢复传 ``False``。

        Returns:
            ``AgentResult | None``；正常工具序列继续时为 ``None``，遇到终态或再次挂起时返回结构化结果。

        Raises:
            ValueError: edit payload 的 ``arguments`` 不是 mapping。

        Example:
            宿主把 ``call-17`` 的草稿内容改成已核准句子后，``decision.payload["arguments"]`` 带上述 path/content；本方法用新参数重跑 ``fs.write`` 的 schema、权限和 handler，并保留 checkpoint 中的后续 ToolCall 顺序。
        """

        edited = decision.payload.get("arguments")
        if not isinstance(edited, Mapping):
            raise ValueError("edit decision requires an arguments object")
        self.agent.tool_runtime.reject(pending.id)
        self._replace_pending_call_arguments(tool_call.id, dict(edited))
        edited_call = ToolCall(tool_call.id, tool_call.name, dict(edited))
        remaining = self._remaining_tool_calls(checkpoint)
        run_state.pending_tool_calls = [
            {"id": edited_call.id, "name": edited_call.name, "arguments": dict(edited)},
            *(dict(item) for item in checkpoint.remaining_tool_calls),
        ]
        return await self._run_tools(
            run_state,
            model_ctx,
            tool_view,
            (edited_call, *remaining),
            verbose=verbose,
        )

    async def _approve_permission_call(
        self,
        run_state: RunState,
        tool_view,
        tool_call: ToolCall,
        arguments: Any,
        call_context: ToolCallContext,
        pending,
        checkpoint: RunCheckpoint,
    ) -> ToolResult | AgentResult | PreparedToolCall:
        """执行已批准的精确 Tool 调用；若执行模式要求 durable child，则发布新的挂起 checkpoint 交还宿主。

        Args:
            run_state: 恢复出的 ``RunState``；例如 ``run-tcjbf-ch12`` 的 iteration ``2``。
            tool_view: 校验过的原 ToolView；例如含 ``fs.write`` capability 的视图。
            tool_call: 要执行的 provider-neutral 调用；例如 ``ToolCall("call-17", "fs.write", arguments)``。
            arguments: checkpoint 中恢复并通过原绑定验证的参数；例如 ``{"path": "drafts/ch.00012.md", "content": "林弦在旧钟楼找到铜钥匙。"}``。
            call_context: 宿主生成的 ``ToolCallContext``；绑定 ``run-tcjbf-ch12``、``call-17``、session 和 ToolView ID。
            pending: 对应的一次性 approval 记录；由 Runtime 在执行前消费。
            checkpoint: 保存剩余 ToolCalls 的原 checkpoint；例如 pending call 后还有 ``call-18``。

        Returns:
            Inline result, published waiting-child suspension, or an exact
            background call ready to publish with its receipt.

        Raises:
            RuntimeError: 已 approve 的精确调用仍意外返回 paused。

        Example:
            宿主批准第 12 章的 ``fs.write`` 后，本方法消费 ``call-17`` 的 approval 并派发该 path/content；inline 写入返回 success ToolResult，durable 模式则返回带 child handoff checkpoint 的 suspended AgentResult。
        """

        # Until the background acknowledgement commits, recovery must still be
        # able to resume the accepted decision from the original wait.
        if pending.delivery != "background":
            self._journal_commit(run_state, "approved_tool", tool_view_id=tool_view.id)
        self.agent.tool_runtime.approve(pending.id, duration="once")
        try:
            result = await self.agent.hooks.invoke_wrapped(
                "around_tool",
                HookCtx(
                    agent=self.agent,
                    state=self.agent.state,
                    iteration=run_state.iteration,
                    invocation=run_state.invocation,
                    run_state=run_state,
                    tool_call=tool_call,
                    tool_view=tool_view,
                    tool_call_context=call_context,
                    phase="tool",
                ),
                lambda: self.agent.runner_dispatch_tool(
                    tool_view, tool_call, arguments, call_context
                ),
            )
        except ToolEffectUncertain as error:
            # Approval authorizes dispatch; it does not make an interrupted
            # effect safe to replay.  Convert it to the same structured result
            # used by the first inline attempt so the resume path can close the
            # batch and re-plan without duplicating the side effect.
            result = self._uncertain_effect_result(
                run_state, tool_view, tool_call, arguments, call_context, error,
            )
        if isinstance(result, PreparedToolCall):
            if result.delivery == "background":
                return result
            suspended = self._durable_tool_suspension_result(
                run_state,
                tool_view,
                tool_call,
                arguments,
                call_context,
                result,
                self._remaining_tool_calls(checkpoint),
            )
            await self._publish_suspension(suspended)
            return suspended
        if result.status == "paused":
            raise RuntimeError("approved exact Tool call remained paused")
        return result

    def _synthetic_permission_result(
        self,
        decision: SuspensionDecision,
        *,
        pending_id: str,
    ) -> ToolResult:
        """对 reject/cancel 决定生成 ToolResult 并关闭 pending approval；不会调用工具 handler 或产生目标副作用。

        Args:
            decision: 解决 permission suspension 的宿主决定；例如 ``kind="reject"`` 且 payload 含 ``{"reason": "草稿覆盖尚未确认"}``。
            pending_id: Tool Runtime 中待关闭的 approval ID；例如与 ``call-17`` 对应的 ``"approval-call-17"``。

        Returns:
            ``ToolResult``；reject 返回 ``status="denied"``、``error_code="approval_rejected"``；cancel 返回 ``status="cancelled"``、``error_code="approval_cancelled"``。

        Raises:
            ValueError: decision kind 不是 reject 或 cancel。

        Example:
            拒绝覆盖 ``drafts/ch.00012.md`` 时，``runner._synthetic_permission_result(reject_decision, pending_id="approval-call-17")`` 返回 denied 结果，message 为 ``"草稿覆盖尚未确认"``，文件 handler 不会执行。
        """

        if decision.kind == "reject":
            self.agent.tool_runtime.reject(pending_id)
            return ToolResult(
                status="denied",
                error_code="approval_rejected",
                message=str(decision.payload.get("reason") or "host rejected Tool execution"),
            )
        if decision.kind == "cancel":
            self.agent.tool_runtime.reject(pending_id)
            return ToolResult(
                status="cancelled",
                error_code="approval_cancelled",
                message=str(decision.payload.get("reason") or "host cancelled Tool execution"),
            )
        raise ValueError(
            f"decision {decision.kind!r} cannot resolve a Tool permission suspension"
        )

    @staticmethod
    def _remaining_tool_calls(checkpoint: RunCheckpoint) -> tuple[ToolCall, ...]:
        """把 checkpoint 中当前暂停调用之后保存的 provider mappings 解码为 ToolCall，并保留原顺序。

        Args:
            checkpoint: 含 ``remaining_tool_calls`` 的 ``RunCheckpoint``；例如当前 ``call-17`` 被暂停，剩余映射依次是 ``call-18 search_chapter``、``call-19 create_entity``。

        Returns:
            ``tuple[ToolCall, ...]``；保留每个 call 的 id、name 和 arguments。

        Example:
            对上述第 12 章 checkpoint 调用 ``AgentRunner._remaining_tool_calls(checkpoint)`` 返回 ``(ToolCall("call-18", "search_chapter", {"chapter_id": "ch.00012", "query": "铜钥匙"}), ToolCall("call-19", "create_entity", {"name": "铜钥匙", "world_id": "W0"}))``，顺序与模型原始序列一致。
        """

        return tuple(
            AgentRunner._tool_call_from_checkpoint(item)
            for item in checkpoint.remaining_tool_calls
        )

    async def _continue_resumed_tools(
        self,
        run_state: RunState,
        model_ctx: HookCtx,
        tool_view,
        checkpoint: RunCheckpoint,
        *,
        verbose: bool,
    ) -> AgentResult | None:
        """在当前挂起的 Tool 已处理后，执行 checkpoint 中剩余的 ToolCalls；无剩余调用时让主循环恢复模型阶段。

        Args:
            run_state: 恢复后的 ``RunState``；例如已经记录 ``call-17`` approval outcome 的第 12 章 run。
            model_ctx: 原 assistant ToolCall 序列所属的 ``HookCtx``。
            tool_view: checkpoint 捕获且已校验的 ToolView；继续调用都在该视图下解释。
            checkpoint: 保存剩余 ToolCall mappings 的 ``RunCheckpoint``；例如剩余 ``call-18`` search 和 ``call-19`` create。
            verbose: 是否输出恢复后的 Tool 进度，形状为 ``bool``。

        Returns:
            ``AgentResult | None``；剩余调用触发终止或挂起时返回结果；全部成功时返回 ``None``；checkpoint 无剩余调用也返回 ``None``。

        Example:
            ``call-17`` 获批后若 checkpoint 仅剩 ``call-18 search_chapter``，本方法执行搜索并更新同一 run；Tool 完成且没有终态 hook 时返回 ``None``，调用方随后恢复模型循环。
        """

        remaining = self._remaining_tool_calls(checkpoint)
        if not remaining:
            return None
        return await self._run_tools(
            run_state,
            model_ctx,
            tool_view,
            remaining,
            verbose=verbose,
        )

    async def _resume_durable_tool_sequence(
        self,
        run_state: RunState,
        model_ctx: HookCtx,
        tool_view,
        checkpoint: RunCheckpoint,
        decision: SuspensionDecision,
        *,
        verbose: bool,
    ) -> AgentResult | None:
        """把 durable Tool child 的宿主 decision 转换成 ToolResult，关闭原调用并按原 checkpoint 顺序继续剩余 ToolCalls。

        Args:
            run_state: 从 durable Tool checkpoint 恢复的 ``RunState``；例如 ``run-tcjbf-ch12``。
            model_ctx: 挂起前原 assistant response 的 context。
            tool_view: 原 ToolView；恢复时必须与 checkpoint 身份一致。
            checkpoint: 当前 durable child Tool 的 version-bound ``RunCheckpoint``；例如 ``call-17`` 已交给 child run 执行。
            decision: child completion/cancel 的 ``SuspensionDecision``；完成时 payload 的 ``tool_result`` 是 durable ToolResult mapping。
            verbose: 是否打印 Tool 进度，形状为 ``bool``。

        Returns:
            ``AgentResult | None``；Tool/hook 决定终止或再次挂起时返回结果；否则处理完剩余 ToolCalls 后返回 ``None``。

        Raises:
            ValueError: durable decision kind 或其 ToolResult payload 无效。

        Example:
            child run 完成 ``call-17 fs.write`` 后，宿主以 ``kind="respond"`` 并在 payload 中带其 durable ToolResult 恢复；Runner 将结果送给 ``after_tool`` hooks，再继续原 checkpoint 里的 ``call-18``，不会重新执行 child 写入。
        """

        current = dict(checkpoint.current_tool_call)
        tool_call = ToolCall(
            id=str(current["id"]),
            name=str(current["name"]),
            arguments=current["arguments"],
        )
        call_context = ToolCallContext(**dict(current["tool_call_context"]))
        result = self._durable_tool_result(decision)

        terminal = await self._finish_resumed_tool(
            run_state,
            tool_view,
            tool_call,
            current["arguments"],
            call_context,
            result,
            verbose=verbose,
            recovery_source="waiting_tool",
        )
        if terminal is not None:
            return terminal
        if self._is_effect_unknown(result):
            return None
        return await self._continue_resumed_tools(
            run_state,
            model_ctx,
            tool_view,
            checkpoint,
            verbose=verbose,
        )

    @staticmethod
    def _durable_tool_result(decision: SuspensionDecision) -> ToolResult:
        """把宿主对 durable child run 的 respond/cancel 决定还原成供 Tool hooks 消费的 ToolResult。

        Args:
            decision: ``SuspensionDecision``；cancel 示例的 payload 有 ``{"reason": "章节任务已取消"}``；respond 示例的 ``tool_result`` 是 ``ToolResult.to_durable_dict()`` 产生的 mapping。

        Returns:
            ``ToolResult``；cancel 生成 ``status="cancelled"`` 与 ``durable_tool_cancelled``；respond 反序列化并返回 child 的 durable 结果。

        Raises:
            ValueError: respond 缺少 mapping 形状的 tool_result，或 decision kind 不是 respond/cancel。

        Example:
            host 取消 ``run-tcjbf-ch12`` 的 durable ``fs.write`` child 时，``AgentRunner._durable_tool_result(cancel_decision)`` 返回 ``ToolResult(status="cancelled", error_code="durable_tool_cancelled", message="章节任务已取消")``；没有重放写操作。
        """

        if decision.kind == "cancel":
            return ToolResult(
                status="cancelled",
                error_code="durable_tool_cancelled",
                message=str(
                    decision.payload.get("reason")
                    or "durable Tool execution was cancelled"
                ),
            )
        if decision.kind == "respond":
            raw_result = decision.payload.get("tool_result")
            if not isinstance(raw_result, Mapping):
                raise ValueError("durable Tool decision lacks a ToolResult")
            return ToolResult.from_durable_dict(raw_result)
        raise ValueError(
            f"decision {decision.kind!r} cannot resolve durable Tool execution"
        )

    async def _resume_external_sequence(
        self,
        run_state: RunState,
        model_ctx: HookCtx,
        tool_view,
        checkpoint: RunCheckpoint,
        decision: SuspensionDecision,
        *,
        verbose: bool,
    ) -> AgentResult | None:
        """应用宿主/业务侧 suspension 决定并继续同一 Tool/模型流程，不重放产生该决定点的模型请求。

        Args:
            run_state: 从 external suspension checkpoint 恢复的 ``RunState``；例如等待章节候选确认的 ``run-tcjbf-ch12``。
            model_ctx: 保存原模型响应和其 Tool sequence 的 ``HookCtx``。
            tool_view: checkpoint 捕获并通过身份校验的 ToolView。
            checkpoint: version-bound external suspension checkpoint；例如 ``after_tool`` 发现林弦 alias 需要宿主确认。
            decision: 解决当前业务 suspension 的 ``SuspensionDecision``；例如批准该 alias 候选。
            verbose: 是否输出恢复后的进度，形状为 ``bool``。

        Returns:
            ``AgentResult | None``；终止/再次挂起返回结果；正常恢复原流程则返回 ``None``。

        Example:
            宿主批准第 12 章的林弦别名候选后，本方法记录宿主决定并从 checkpoint 的 after-tool 位置继续；不会再次请求模型生成同一候选。
        """

        if (
            suspension_policy(
                checkpoint.suspension.kind
            ).reconciles_uncertain_effect
            and checkpoint.current_tool_call
        ):
            self._reconcile_uncertain_effect(
                run_state,
                checkpoint,
                decision,
            )
            self._skip_reconciliation_remainder(run_state)
            self._record_runtime_decision(checkpoint, decision)
            return None
        self._record_runtime_decision(checkpoint, decision)
        if checkpoint.suspension.payload.get('request_ids'):
            run_state.progress_guard.pending_rounds = 0
        return await self._continue_resumed_tools(
            run_state,
            model_ctx,
            tool_view,
            checkpoint,
            verbose=verbose,
        )

    def _record_runtime_decision(
        self,
        checkpoint: RunCheckpoint,
        decision: SuspensionDecision,
    ) -> None:
        """把宿主解决 suspension 的决定作为 runtime-owned 消息写入 ReAct conversation，供恢复后的上下文看见决策来源。

        Args:
            checkpoint: 保存 suspension 与当前 run 的 ``RunCheckpoint``；例如 ``run-tcjbf-ch12`` 的候选确认点。
            decision: 对该 checkpoint 作出的 ``SuspensionDecision``；例如 ``kind="approve"``、payload 标记批准林弦 alias。

        Returns:
            ``None``；向 conversation 追加 runtime decision marker。

        Example:
            ``runner._record_runtime_decision(checkpoint, approve_alias_decision)`` 后，第 12 章 transcript 会记录这是宿主对候选 alias 的批准，模型可在恢复后的后续上下文中区分宿主决定与模型发言。
        """

        guidance = {}
        if checkpoint.suspension.kind == "uncertain_effect":
            guidance["next_step"] = (
                "Check the affected target before any dependent write or retry. Replan the skipped calls."
                if decision.kind in {"effect_unknown", "cancel"}
                else "Replan the skipped calls using the confirmed effect state."
            )
        self.agent.cm.add_user(
            "<runtime_decision host_generated=\"true\">\n"
            + json.dumps(
                {
                    "suspension_id": decision.suspension_id,
                    "kind": checkpoint.suspension.kind,
                    "decision": decision.kind,
                    "payload": dict(decision.payload),
                    **guidance,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n</runtime_decision>"
        )

    def _reconcile_uncertain_effect(
        self,
        run_state: RunState,
        checkpoint: RunCheckpoint,
        decision: SuspensionDecision,
    ) -> None:
        """在宿主已经核实 uncertain Tool effect 后关闭当前 Tool transcript 项，并把确认决定写入 run 历史；该路径不再次执行外部副作用。

        Args:
            run_state: 恢复后的 ``RunState``；例如含已发出 ``call-17 fs.write`` 记录的 ``run-tcjbf-ch12``。
            checkpoint: 保存 uncertain-effect Tool call 的 ``RunCheckpoint``，包括原 call ID/name/arguments。
            decision: 宿主 reconciliation ``SuspensionDecision``；例如 ``confirm_effect`` 说明已检查草稿文件确实包含“林弦在旧钟楼找到铜钥匙。”。

        Returns:
            ``None``；更新 transcript 和该 Tool call 的完成/确认状态。

        Example:
            文件系统响应在写入后丢失时，宿主先核对 ``drafts/ch.00012.md`` 内容，再提交 ``confirm_effect``；本方法关闭 ``call-17`` 的不确定记录，不会再次写文件。
        """

        current = checkpoint.current_tool_call
        conclusion = {
            "confirm_effect": "effect_confirmed",
            "confirm_no_effect": "effect_not_occurred",
            "effect_unknown": "effect_unknown",
            "cancel": "effect_unknown",
        }[decision.kind]
        status = "success" if decision.kind == "confirm_effect" else "cancelled"
        self.agent.cm.add_tool(
            str(current["id"]),
            json.dumps(
                {
                    "status": status,
                    "domain_status": conclusion,
                    "original_result_available": False,
                    "message": str(
                        decision.payload.get("reason")
                        or "Human assessed the effect; the original tool output is unavailable."
                    ),
                    "reconciliation": decision.kind,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        )
        run_state.tool_calls.append({
            "id": str(current["id"]),
            "name": str(current.get("name") or ""),
            "arguments": current.get("arguments"),
            "status": "reconciled",
            "domain_status": decision.kind,
            "error_code": None,
            "message": "",
        })
        run_state.pending_tool_calls = [
            item for item in run_state.pending_tool_calls
            if item.get("id") != current["id"]
        ]

    def _skip_reconciliation_remainder(self, state: RunState) -> None:
        """Close the unexecuted calls from the recovered tool batch before replanning."""
        for call in state.pending_tool_calls:
            result = {
                "status": "cancelled",
                "domain_status": "skipped",
                "error_code": "tool_skipped_after_reconciliation",
                "message": "Not executed. Replan this call using the human effect assessment.",
            }
            self.agent.cm.add_tool(call["id"], json.dumps(result, ensure_ascii=False))
            state.tool_calls.append({**call, **result})
        state.pending_tool_calls.clear()

    async def _finish_resumed_tool(
        self,
        run_state: RunState,
        tool_view,
        tool_call: ToolCall,
        arguments: Any,
        call_context: ToolCallContext,
        result: ToolResult,
        *,
        verbose: bool,
        background: BackgroundToolLaunch | None = None,
        recovery_source: str = "resumed_tool",
    ) -> AgentResult | None:
        """把恢复时取得的 ToolResult 写入原 transcript/RunState，并运行该调用的 after-tool hook。

        Args:
            run_state: 恢复后的 ``RunState``；例如刚从宿主决定恢复的 ``run-tcjbf-ch12``。
            tool_view: checkpoint 已绑定的 ToolView。
            tool_call: 被恢复并关闭的原调用；例如 ``call-17 fs.write``。
            arguments: 该调用执行所用的参数 mapping。
            call_context: 原调用的宿主 identity/scope。
            result: approval 后 inline 执行或 child run 返回的 ``ToolResult``；例如写入成功的 result。
            background: 已批准的后台子 Run，与该派发回执一起发布。
            recovery_source: 发生效果不明时用于标明原调用的交付路径。
            verbose: 是否打印 Tool 进度，形状为 ``bool``。

        Returns:
            ``AgentResult | None``；after-tool hook 形成终态/挂起时返回结果；正常继续时为 ``None``。

        Example:
            durable child 成功写入第 12 章草稿后，本方法把 ``call-17`` 的 success 结果补进 transcript 并运行 after-tool hook；若 hook 继续，返回 ``None``，让恢复路径处理剩余调用。
        """

        model_content = result.to_model_content()
        self.agent.cm.add_tool(tool_call.id, model_content)
        run_state.tool_calls.append({
            "id": tool_call.id,
            "name": tool_call.name,
            "arguments": arguments,
            "status": result.status,
            "domain_status": (
                str(result.data.get("status") or result.data.get("decision") or "")
                if isinstance(result.data, Mapping)
                else ""
            ),
            "error_code": result.error_code,
            "message": str(result.message or "")[:300]
                if result.status != "success" else "",
        })
        run_state.pending_tool_calls = [
            item for item in run_state.pending_tool_calls if item["id"] != tool_call.id
        ]
        tool_ctx = HookCtx(
            agent=self.agent,
            state=self.agent.state,
            iteration=run_state.iteration,
            invocation=run_state.invocation,
            run_state=run_state,
            tool_call=tool_call,
            tool_view=tool_view,
            tool_call_context=call_context,
            tool_result=result,
            progress_approval_resolution=(run_state.suspension.kind in {"tool_permission", "candidate_acceptance"}),
            phase="after_tool",
        )
        run_state.after_tool_pending = True
        run_state.approval_resolution = run_state.suspension.kind == "tool_permission"
        if self._is_effect_unknown(result):
            self._recover_effect_unknown_batch(run_state, tool_call, result, arguments, source=recovery_source)
        self._commit_tool_result(run_state, tool_view.id, background)
        run_state.phase = "after_tool"
        after = await self.agent.hooks.fire("after_tool", tool_ctx)
        run_state.after_tool_pending = False
        if verbose:
            print(f"  [tool/resume] {tool_call.name}({arguments}) -> {model_content[:80]}")
        if after.kind == "reinvoke":
            return self._result(
                run_state,
                status="failed",
                error=AgentError(
                    code="invalid_tool_directive",
                    message="reinvoke is not valid during a Tool sequence",
                    phase="after_tool",
                ),
            )
        return self._directive_result(after, run_state, phase="after_tool")

    @staticmethod
    def _tool_call_from_checkpoint(value: Mapping[str, Any]) -> ToolCall:
        """从 checkpoint 中一个 assistant ToolCall mapping 重建 provider-neutral ``ToolCall``。

        Args:
            value: 含 ``id``、``name``、``arguments`` 的 ``Mapping[str, Any]``；例如 ``{"id": "call-18", "name": "search_chapter", "arguments": {"chapter_id": "ch.00012", "query": "铜钥匙"}}``。

        Returns:
            ``ToolCall``；字段保留该 ID、工具名和参数。

        Raises:
            KeyError: 任一必填字段不存在。

        Example:
            ``AgentRunner._tool_call_from_checkpoint({"id": "call-18", "name": "search_chapter", "arguments": {"chapter_id": "ch.00012", "query": "铜钥匙"}})`` 返回 ``ToolCall("call-18", "search_chapter", {"chapter_id": "ch.00012", "query": "铜钥匙"})``，供 checkpoint 恢复后按原顺序执行。
        """
        return ToolCall(
            id=str(value["id"]),
            name=str(value["name"]),
            arguments=value["arguments"],
        )

    def _replace_pending_call_arguments(
        self,
        tool_call_id: str,
        arguments: Mapping[str, Any],
    ) -> None:
        """更新对话中尚未闭合的 assistant ToolCall 参数；用于宿主批准对参数的编辑后，使 transcript 与实际重放参数一致。

        Args:
            tool_call_id: checkpoint 中待恢复的 provider call ID，形状为 ``str``；例如 ``"call-17"``。
            arguments: 已批准并重新校验的参数映射，形状为 ``Mapping[str, Any]``；例如 ``{"chapter_id": "ch.00012", "query": "铜钥匙"}``。

        Returns:
            ``None``；匹配的 assistant ToolCall 会以紧凑 JSON arguments 替换。

        Raises:
            ValueError: 当前 conversation 中找不到该待处理 call ID。

        Example:
            宿主批准把 ``call-17`` 的搜索 query 改为“铜钥匙”后，``runner._replace_pending_call_arguments("call-17", {"chapter_id": "ch.00012", "query": "铜钥匙"})`` 更新 checkpoint 恢复后的 assistant 消息；Tool 消息 ID 仍对应 ``call-17``。
        """

        records = []
        replaced = False
        for record in self.agent.cm.conversation.records:
            message = dict(record.message)
            calls = []
            for call in message.get("tool_calls") or ():
                call = dict(call)
                function = dict(call.get("function") or {})
                if call.get("id") == tool_call_id:
                    function["arguments"] = json.dumps(
                        dict(arguments), ensure_ascii=False, separators=(",", ":")
                    )
                    replaced = True
                call["function"] = function
                calls.append(call)
            if calls:
                message["tool_calls"] = calls
            records.append(ConversationRecord(
                message,
                pinned=record.pinned,
                kind=record.kind,
            ))
        if not replaced:
            raise ValueError("pending assistant Tool call is missing from checkpoint")
        self.agent.cm.conversation.replace(records)

    @staticmethod
    def _validate_resume(
        checkpoint: RunCheckpoint,
        decision: SuspensionDecision,
    ) -> None:
        """验证宿主 decision 是否针对当前 checkpoint 的同一个 suspension/version，且其 kind 被该 suspension 允许。

        Args:
            checkpoint: 恢复目标 ``RunCheckpoint``；例如 ``run-tcjbf-ch12`` 中 suspension ID 为 ``"candidate-approval-ch12"``、version 为 ``3`` 的 checkpoint。
            decision: 宿主给出的 ``SuspensionDecision``；例如带相同 suspension ID、checkpoint ID 和 version ``3`` 的 ``approve`` 决定。

        Returns:
            ``None``；匹配且允许时可以继续恢复。

        Raises:
            ValueError: suspension ID、checkpoint ID/version 不匹配，或决定不在 ``allowed_decisions`` 中。

        Example:
            宿主为第 12 章候选审核提交 version ``3`` 的 ``approve`` decision 时，``AgentRunner._validate_resume(checkpoint, decision)`` 返回 ``None``；若宿主仍提交 version ``2`` 的旧 decision，则抛出 ``ValueError("stale suspension decision")``。
        """

        if decision.suspension_id != checkpoint.suspension.suspension_id:
            raise ValueError("decision targets another suspension")
        if decision.expected_checkpoint_id != checkpoint.checkpoint_id:
            raise ValueError("decision targets another checkpoint")
        if decision.expected_checkpoint_version != checkpoint.version:
            raise ValueError("stale suspension decision")
        if decision.kind not in checkpoint.suspension.allowed_decisions:
            raise ValueError("decision is not allowed for this suspension")

    async def _cleanup(
        self,
        ctx: HookCtx,
        run_state: RunState,
        result: AgentResult,
    ) -> AgentResult:
        """运行 ``after_agent`` 清理 hook，并尽可能保留原终态。清理 hook 只能继续；异常会使成功结果转为 failed，原结果已 failed 时则附加 cleanup error 而不覆盖原错误。

        Args:
            ctx: 最后一个 ``HookCtx``；例如携带 ``phase="after_agent"`` 和 ``run-tcjbf-ch12`` 的结果。
            run_state: 本次 run 的 ``RunState``；例如 status ``"completed"``、iteration ``2``。
            result: 清理前的 ``AgentResult``；例如 completed 的第 12 章抽取结果。

        Returns:
            清理成功或原结果已失败时返回原 ``AgentResult``；清理异常发生在成功路径时返回带 ``after_agent_failed`` 的 failed 结果；cleanup hook 试图路由时返回 ``invalid_cleanup_directive`` failed 结果。

        Example:
            ``await runner._cleanup(ctx, run_state, completed_result)`` 在 ``after_agent`` hook 正常返回 continue 时返回同一 ``completed_result``；若 hook 抛 ``OSError("close failed")``，结果状态变为 ``failed``、错误阶段为 ``"after_agent"``。
        """

        ctx.update({
            "phase": "after_agent",
            "run_state": run_state,
            "result": result,
            "error": result.error,
        })
        run_state.phase = "after_agent"
        try:
            directive = await self.agent.hooks.fire("after_agent", ctx)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            cleanup_error = _agent_error(
                exc,
                phase="after_agent",
                default_code="after_agent_failed",
            )
            if result.status == "failed":
                output = dict(result.output)
                output["cleanup_error"] = {
                    "code": cleanup_error.code,
                    "message": cleanup_error.message,
                }
                return replace(result, output=output)
            return AgentResult(
                status="failed",
                answer=result.answer,
                usage=result.usage,
                iterations=result.iterations,
                error=cleanup_error,
                output=dict(result.output),
            )
        if directive.kind != "continue":
            return AgentResult(
                status="failed",
                answer=result.answer,
                usage=result.usage,
                iterations=result.iterations,
                error=AgentError(
                    code="invalid_cleanup_directive",
                    message="after_agent cleanup hooks must not route execution",
                    phase="after_agent",
                ),
                output=dict(result.output),
            )
        return result

    @staticmethod
    def _output_budget(agent, run_state: RunState) -> int:
        """计算当前模型调用的输出 token 预算；发生截断恢复时按配置因子增加，但不超过 Agent ceiling。

        Args:
            agent: 具有 ``max_output_tokens`` 等运行配置的 host；例如基础预算 ``512``、ceiling ``1024``、factor ``2`` 的章节抽取 Agent。
            run_state: 当前 ``RunState``；例如第 12 章 run 的 ``truncation_retries`` 为 ``1``。

        Returns:
            ``int``；无截断重试时返回基础预算；重试时返回按 factor 扩大并受 ceiling 限制的预算。

        Example:
            基础预算为 ``512``、ceiling 为 ``1024``、factor 为 ``2`` 且 ``truncation_retries=1`` 时，``AgentRunner._output_budget(agent, run_state)`` 返回 ``1024``，避免第 12 章再次被相同输出上限截断。
        """

        budget = int(agent.max_output_tokens)
        if not run_state.truncation_retries:
            return budget
        ceiling = int(getattr(agent, "max_output_tokens_ceiling", 0) or 0)
        if ceiling <= budget:
            return budget
        factor = int(getattr(agent, "truncation_budget_factor", 2) or 2)
        return min(ceiling, budget * (factor ** run_state.truncation_retries))

    @staticmethod
    def _truncation_recovery(agent, run_state: RunState, truncated: bool) -> str | None:
        """在被截断、预算允许且 Agent 提供恢复提示时，取得下一轮使用的窄化提示；Runner 只控制重试次数，不编写领域提示。

        Args:
            agent: 可选提供 ``max_truncation_retries`` 和 ``truncation_recovery_prompt`` 的 host；例如章节 Agent 允许 1 次恢复并提示“先返回已确认事实”。
            run_state: 当前 run 的 ``RunState``；例如 ``truncation_retries=0``。
            truncated: 当前响应是否耗尽预算但没有可用答案/ToolCall，形状为 ``bool``；例如本轮被 provider 标记为 length truncation 时为 ``True``。

        Returns:
            ``str | None``；返回 Agent 产生的恢复提示，或在未截断、预算耗尽/无提示配置时返回 ``None``。

        Example:
            第 12 章首次输出被截断且尚有一次恢复额度时，Agent 的 prompt builder 返回 ``"只报告已从 ch.00012 确认的实体和事件；暂缓推断。"``，本方法返回该文本；第二次也被截断后返回 ``None``，不会无限重试。
        """

        if not truncated:
            return None
        budget = int(getattr(agent, "max_truncation_retries", 0) or 0)
        if run_state.truncation_retries >= budget:
            return None
        build = getattr(agent, "truncation_recovery_prompt", None)
        if build is None:
            return None
        recovery = build(run_state.truncation_retries + 1)
        return str(recovery) if recovery else None

    def _directive_result(
        self,
        directive: Directive,
        run_state: RunState,
        *,
        phase: str,
        default_answer: str = "",
    ) -> AgentResult | None:
        """把 lifecycle hook 的终止 directive 转换为 ``AgentResult``；continue/reinvoke 留给主循环处理。

        Args:
            directive: hook 的 ``Directive``；例如用户取消本章时返回 ``Directive.abort("用户取消本章抽取")``。
            run_state: 当前 ``RunState``；例如 ``run_id="run-tcjbf-ch12"``。
            phase: 产生决定的生命周期 phase；例如 ``"before_agent"``。
            default_answer: finish directive 未带 value 时使用的文本；例如 ``"章节事实已保存"``。

        Returns:
            ``AgentResult | None``；finish/abort/fail 返回对应终态结果；continue/reinvoke 返回 ``None``。

        Example:
            ``runner._directive_result(Directive.abort("用户取消本章抽取"), run_state, phase="before_agent")`` 返回 status ``"aborted"`` 且 output 含 ``{"reason": "用户取消本章抽取"}`` 的 ``AgentResult``。
        """

        if directive.kind == "continue" or directive.kind == "reinvoke":
            return None
        if directive.kind == "finish":
            value = default_answer if directive.value is None else directive.value
            return self._result(
                run_state,
                status="completed",
                answer=str(value or ""),
            )
        if directive.kind == "abort":
            return self._result(
                run_state,
                status="aborted",
                output={"reason": str(directive.value or "")},
            )
        if directive.kind == "fail":
            error = _agent_error(directive.value, phase=phase, default_code="hook_failed")
            evidence = run_state.progress_guard.stop_evidence
            output = None
            if error.code == "no_progress" and evidence is not None:
                output = {PROGRESS_STOP_OUTPUT: evidence.to_dict()}
            return self._result(
                run_state,
                status="failed",
                error=error,
                output=output,
            )
        raise ValueError(f"unsupported directive kind: {directive.kind!r}")

    def _result(
        self,
        run_state: RunState,
        *,
        status: AgentStatus,
        answer: str = "",
        error: AgentError | None = None,
        output: Mapping[str, Any] | None = None,
    ) -> AgentResult:
        """设置 RunState 的终态并组装统一 ``AgentResult`` envelope；标准运行字段来自当前 RunState，调用方字段合并到 output。

        Args:
            run_state: 本次 run 状态；例如 ``run_id="run-tcjbf-ch12"``、iteration ``2`` 且 usage 已累计。
            status: 终态 ``AgentStatus``；例如 ``"completed"``。
            answer: 面向调用方的摘要文本；例如 ``"Chapter facts saved"``。
            error: 失败详情 ``AgentError`` 或 ``None``；成功时为 ``None``。
            output: 附加领域字段的 mapping 或 ``None``；例如 ``{"chapter_id": "ch.00012", "entities_created": 1}``。

        Returns:
            ``AgentResult``，usage/iterations 取自 run_state，output 含 run ID、invocation ID、模型/工具记录及附加字段。

        Example:
            ``runner._result(state, status="completed", answer="Chapter facts saved", output={"chapter_id": "ch.00012", "entities_created": 1})`` 返回 completed 结果，``result.output["run_id"] == "run-tcjbf-ch12"`` 且 ``result.output["entities_created"] == 1``。
        """

        run_state.status = status
        payload = self._output(run_state)
        payload.update(dict(output or {}))
        return AgentResult(
            status=status,
            answer=answer or "",
            usage=run_state.usage,
            iterations=run_state.iteration,
            error=error,
            output=payload,
        )

    @staticmethod
    def _output(run_state: RunState, **extra) -> dict[str, Any]:
        """把 RunState 的 runtime-owned 运行记录投影成普通字典，并合并调用方提供的额外字段。

        Args:
            run_state: 当前 run 及其 invocation、模型轮次和工具记录；例如 ``run_id="run-tcjbf-ch12"``、``invocation_id="invoke-tcjbf-ch12"``、``model_calls=2``。
            **extra: 合并到输出的额外字段；例如 ``chapter_id="ch.00012"`` 和 ``entities_created=1``。

        Returns:
            ``dict[str, Any]``，含 run/invocation IDs、模型调用次数、model turns、tool calls、可选 final candidate 和 extra 字段。

        Example:
            若 state 有一轮内容为“林弦在旧钟楼找到铜钥匙”的最终回答，调用 ``AgentRunner._output(state, chapter_id="ch.00012", entities_created=1)`` 返回 ``{"run_id": "run-tcjbf-ch12", "invocation_id": "invoke-tcjbf-ch12", "model_calls": 2, "model_turns": [{"iteration": 2, "content": "林弦在旧钟楼找到铜钥匙", "content_truncated": False, "tool_calls": [], "finish_reason": "stop"}], "tool_calls": [], "final_candidate": "林弦在旧钟楼找到铜钥匙", "chapter_id": "ch.00012", "entities_created": 1}``。
        """
        output = {
            "run_id": run_state.run_id,
            "invocation_id": run_state.invocation.invocation_id,
            "model_calls": run_state.model_calls,
            "model_turns": list(run_state.model_turns),
            "tool_calls": list(run_state.tool_calls),
            **extra,
        }
        if run_state.final_candidate is not None:
            output["final_candidate"] = run_state.final_candidate.content
        return output

    def _close_pending_tool_calls(
        self,
        run_state: RunState,
        *,
        status: AgentStatus,
    ) -> None:
        """在 run 于多 Tool 序列中途终止时，为所有尚未执行的 ToolCall 写入失败 Tool 消息并关闭 RunState 记录，保证 transcript 结构完整。

        Args:
            run_state: 存有 pending ToolCalls 的当前 run；例如模型已请求 ``call-18`` 的 ``create_entity``，但前一个 Tool 后 Agent 被取消。
            status: 结束状态，形状为 ``AgentStatus``；例如用户取消时 ``"aborted"``。

        Returns:
            ``None``；每个 pending call 会在 conversation 中收到 ``agent_run_terminated`` 消息，在 ``run_state.tool_calls`` 中记录 failed，随后 pending 列表清空。

        Example:
            若第 12 章 run 被取消且 pending 中有 ``call-18``，调用 ``runner._close_pending_tool_calls(state, status="aborted")`` 后该调用有对应 tool-role 失败消息，``state.pending_tool_calls == []``。
        """

        for pending in run_state.pending_tool_calls:
            content = json.dumps(
                {
                    "status": "failed",
                    "error_code": "agent_run_terminated",
                    "message": (
                        "tool call was not executed because the Agent run "
                        f"terminated with status {status}"
                    ),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            self.agent.cm.add_tool(pending["id"], content)
            run_state.tool_calls.append({
                **pending,
                "status": "failed",
                "error_code": "agent_run_terminated",
            })
        run_state.pending_tool_calls.clear()

    def _refresh_output(
        self,
        result: AgentResult,
        run_state: RunState,
    ) -> AgentResult:
        """用最终 RunState 重建 runtime-owned 输出字段，同时保留原 AgentResult 中由领域 Agent 添加的字段。

        Args:
            result: 可能含领域输出的 ``AgentResult``；例如 output 同时含 ``chapter_id="ch.00012"`` 和过期的 ``model_calls``。
            run_state: 最终运行状态；例如 cleanup 后 ``model_calls=2`` 且工具调用已关闭。

        Returns:
            新 ``AgentResult``；status、answer、usage 等保持不变，run/invocation ID、model/tool records 从 run_state 刷新。

        Example:
            ``updated = runner._refresh_output(result, state)`` 后 ``updated.output["model_calls"] == 2``，同时保留原 ``updated.output["chapter_id"] == "ch.00012"``。
        """

        runtime_keys = {
            "run_id",
            "invocation_id",
            "model_calls",
            "model_turns",
            "tool_calls",
            "final_candidate",
        }
        extras = {
            key: value
            for key, value in result.output.items()
            if key not in runtime_keys
        }
        output = self._output(run_state)
        output.update(extras)
        return replace(result, output=output)

    def _publish_compatibility_usage(self, run_state: RunState) -> None:
        """把标准 Usage 与模型调用次数复制到旧 host API 使用的 ``last_run_usage`` 字典。

        Args:
            run_state: 已累计使用量的 ``RunState``；例如两轮 chapter extraction 的 usage 为 prompt 1700、completion 125、cache hit 1200、cache miss 500，模型调用数为 2。

        Returns:
            ``None``；host 字典会得到 ``prompt``、``completion``、``calls``、``cache_hit``、``cache_miss`` 五个整数键。

        Example:
            ``runner._publish_compatibility_usage(state)`` 后 ``agent.last_run_usage`` 为 ``{"prompt": 1700, "completion": 125, "calls": 2, "cache_hit": 1200, "cache_miss": 500}``。
        """
        usage = run_state.usage
        self.agent.last_run_usage = {
            "prompt": usage.prompt_tokens,
            "completion": usage.completion_tokens,
            "calls": run_state.model_calls,
            "cache_hit": usage.cache_hit_tokens,
            "cache_miss": usage.cache_miss_tokens,
        }

    def _log_compression(self, ctx: HookCtx, *, verbose: bool) -> None:
        """仅在 verbose 模式下输出本轮上下文压缩状态和相关计数。

        Args:
            ctx: 带 iteration、compression_status 和 token 计数的 ``HookCtx``；例如 iteration ``2``、status ``"compressed"``。
            verbose: 是否输出日志，形状为 ``bool``；后台批处理为 ``False``。

        Returns:
            ``None``；verbose 为 False 时不打印；为 True 时按 ``compressed``、``no_evict`` 或 ``suppressed`` 状态打印诊断。

        Example:
            对第 12 章第二轮产生的 ``ctx.compression_status="compressed"`` 调用 ``runner._log_compression(ctx, verbose=True)``，会打印 compressed 计数、summary 长度和保留消息数；传 ``False`` 时静默返回。
        """
        if not verbose:
            return
        agent = self.agent
        status = ctx.compression_status
        iteration = ctx.iteration
        if status == "compressed":
            print(
                f"[iter {iteration}] >>> COMPRESSED "
                f"(count={agent.cm.compress_count}), "
                f"summary now {len(agent.cm.summary)} chars, "
                f"window={len(agent.cm.msgs)} msgs"
            )
        elif status == "no_evict":
            print(
                f"[iter {iteration}] >>> over trigger "
                f"({ctx.compression_prompt_tokens}t) but window under keep "
                "budget — nothing to evict (raise trigger)"
            )
        elif status == "suppressed":
            print(
                f"[iter {iteration}] >>> over trigger "
                f"({ctx.compression_prompt_tokens}t) but within hysteresis "
                "gap of last compress — suppressed"
            )
