"""Implementation of journal-position dispatch; runner owns shared primitives."""

import json

from agent.agent_types import AgentError
from agent.hooks import HookCtx
from agent.model import Message, ModelRequest, ModelResponse, ToolCall, Usage
from agent.recovery import RecoverySnapshot
from agent.tools import ToolResult


async def recover_runner(runner, snapshot: RecoverySnapshot, *, verbose: bool):
    """Validate ownership, hydrate state and dispatch without advancing its turn.

    No old approval runs. Before-agent only repeats at the run-start boundary.
    A prepared model request bypasses compression/sync; incomplete preparation repeats in the same turn.
    Exceptions deliberately escape to the uncertain-effect Adapter guard.
    """
    if not isinstance(snapshot, RecoverySnapshot):
        raise ValueError("recover requires a materialized journal snapshot")
    agent = runner.agent
    invocation = runner._checkpoint_restorer.invocation(snapshot)
    agent.hooks.freeze()
    state = runner._checkpoint_restorer.restore(snapshot, invocation)
    ctx = HookCtx(agent=agent, state=agent.runner_state(state.iteration), invocation=invocation,
                  user_msg=invocation.message.content, run_state=state, iteration=state.iteration, phase=state.phase)
    view = agent.runner_tool_view()
    if view.id != snapshot.tool_view_id:
        raise ValueError("ToolView changed during journal recovery")
    action = snapshot.next_step["action"]
    if action == "suspend":
        checkpoint = snapshot.checkpoint
        if checkpoint is None:
            raise ValueError("accepted suspension checkpoint is missing")
        result = runner._result(state, status="suspended", output={"checkpoint": checkpoint.to_dict(),
            "suspension": checkpoint.suspension.to_dict()})
        return await runner._finalize_result(state, ctx, result)
    terminal = snapshot.runtime_state.get("terminal_result")
    if action in {"end", "finalizing", "cancelled"}:
        if terminal is None:
            raise ValueError("terminal journal result is missing")
        error = AgentError(**terminal["error"]) if terminal.get("error") else None
        result = runner._result(state, status=terminal["status"], answer=terminal["answer"],
                                error=error, output=terminal.get("output"))
        if action == "end":
            runner._publish_compatibility_usage(state)
            agent.last_result = result
            return result
        return await runner._finalize_result(state, ctx, result)
    result = await _dispatch_position(runner, snapshot, state, ctx, view, verbose)
    if result is None:
        start = (max(1, state.iteration) if action in {"run_started", "context_synchronized"}
                 else state.iteration + 1)
        result, ctx = await runner._run_loop(state, ctx, verbose=verbose, start_iteration=start)
    return await runner._finalize_result(state, ctx, result)


async def _dispatch_position(runner, snapshot, state, ctx, view, verbose):
    action = snapshot.next_step["action"]
    if action == "run_started":
        start = await runner.agent.hooks.fire("before_agent", ctx)
        return runner._directive_result(start, state, phase="before_agent")
    if action == "context_synchronized":
        return None
    if action in {"tool", "approved_tool", "final_reply"} and state.phase in {"model", "after_model"}:
        message = next(Message.from_dict(dict(record["message"])) for record in reversed(snapshot.conversation)
                       if record["message"].get("role") == "assistant")
        state.final_candidate = message
        turn = state.model_turns[-1]
        response = ModelResponse(message, usage=Usage(**turn["usage"]) if turn.get("usage") else None,
            finish_reason=turn.get("finish_reason"), provider_request_id=turn.get("provider_request_id"))
        result, _ = await runner._process_model_response(state, ctx, view, response, verbose=verbose)
        return result
    if state.after_tool_pending:
        terminal = await _finish_accepted_tool(runner, snapshot, state, ctx, view, verbose)
        if terminal is not None:
            return terminal
        if not state.pending_tool_calls:
            return None
    if state.pending_tool_calls:
        calls = tuple(ToolCall(str(call["id"]), str(call["name"]), call["arguments"]) for call in state.pending_tool_calls)
        return await runner._run_tools(state, ctx, view, calls, verbose=verbose)
    if action in {"model", "context_prepared"}:
        agent = runner.agent
        ctx.invoke_messages = agent.cm.assemble(agent.runner_state(state.iteration))
        request = ModelRequest.from_dicts(ctx.invoke_messages, model=agent.model_gateway.model,
            tools=agent.runner_present_tools(view), max_output_tokens=runner._output_budget(agent, state),
            run_id=state.run_id, iteration=state.iteration)
        ctx.tool_view = view
        response = await runner._invoke_model_iteration(state, ctx, request, state.iteration, verbose=verbose)
        result, _ = await runner._process_model_response(state, ctx, view, response, verbose=verbose)
        return result
    raise ValueError("unsupported recovery dispatch position")


async def _finish_accepted_tool(runner, snapshot, state, ctx, view, verbose):
    call = next(item for item in reversed(state.tool_calls)
                if item.get("error_code") != "tool_skipped_after_effect_unknown")
    tool = ToolCall(call["id"], call["name"], call["arguments"])
    record = next(record for record in reversed(snapshot.conversation)
                  if record["message"].get("tool_call_id") == call["id"])
    result = ToolResult.from_durable_dict(json.loads(record["message"]["content"]))
    tool_ctx, _, arguments = runner._prepare_tool_call(state, ctx, view, tool)
    tool_ctx.update({"phase": "after_tool", "tool_result": result,
                     "progress_approval_resolution": state.approval_resolution})
    remaining = tuple(ToolCall(item["id"], item["name"], item["arguments"]) for item in state.pending_tool_calls)
    return await runner._finish_tool_call(state, ctx, tool_ctx, view, tool, arguments,
        record["message"]["content"], result, remaining, verbose=verbose)
