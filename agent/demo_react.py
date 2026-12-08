"""Demo — verify the shared ReAct loop against real DeepSeek with mock tools.

Verifies (per first-increment goals):
- the loop dispatches a tool, then terminates when the model returns no tool_calls
- <state> sits at the tail on every invoke (asserted in ReactAgent._log_tail)
- prefix cache engages across iterations (eyeball cache_hit in the usage log)

Run:  python agent/demo_react.py      (or: python -m agent.demo_react)
"""
import os
import sys
import asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.tools import (
    AgentProfile,
    CapabilityRegistry,
    ToolBinding,
    ToolDefinition,
    ToolPolicy,
)
from agent.react_agent import ReactAgent

SYSTEM = """你是一个测试用 agent。回答前必须先用工具查证，不要凭空回答。
每步在 content 里先输出：
State: <当前进度一句话>
Pending: <剩余待做>
Thought: <下一步做什么>
然后再发起工具调用；当信息足够时直接给出最终回答（不再调用任何工具）。
"""

_ENTITIES = {
    "林弦": "金丹期，重伤中，隐居青丘山。",
    "珂珂": "练气三层，林弦的记名弟子。",
}


def mock_search_entity(name: str) -> str:
    """Return the demo's canned character status for one entity lookup.

    Args:
        name: Character surface name requested through the ``search_entity``
            tool, such as ``"林弦"`` in the demo prompt.

    Returns:
        The stored current-status paragraph as ``str``. ``"林弦"`` returns
        ``"金丹期，重伤中，隐居青丘山。"``; an unknown name returns
        ``"查无此人：<name>"``.

    Example:
        ``status = mock_search_entity("珂珂")`` returns her current level and
        relationship so the model can answer the demo question from evidence."""
    return _ENTITIES.get(name, f"查无此人：{name}")


def build_capabilities():
    """Register the mock ``search_entity`` tool for the ReAct demo.

    Returns:
        A ``CapabilityRegistry`` with the read-only ``demo.entity.search``
        binding. Its schema requires a string ``name`` and dispatches to
        ``mock_search_entity`` over the two canned characters.

    Example:
        ``capabilities = build_capabilities()`` exposes ``search_entity`` so
        the demo Agent can verify 林弦 and 珂珂 before answering."""
    capabilities = CapabilityRegistry()
    capabilities.register(ToolBinding(
        capability_id="demo.entity.search",
        definition=ToolDefinition(
            name="search_entity",
            description="按角色名查询其当前修为与状态",
            input_schema={
                "type": "object",
                "properties": {"name": {"type": "string", "description": "角色名"}},
                "required": ["name"],
            },
        ),
        handler=mock_search_entity,
        policy=ToolPolicy(
            possible_effects=frozenset({"read"}),
            resource_domains=frozenset({"demo_data"}),
            default_risk="low",
            reversibility="not_applicable",
        ),
        provider="demo",
    ))
    return capabilities


async def main():
    """Run the ReAct demo with the two-character mock entity tool.

    The model is asked to look up 林弦's cultivation and 珂珂's level before
    answering. The capability itself is local and deterministic, while model
    requests use the configured provider.

    Returns:
        ``None``; the demo prints the final answer and whether any transient
        ``<state>`` marker was accidentally stored in durable message history.

    Example:
        ``asyncio.run(main())`` runs the prompt about 林弦 and his disciple
        珂珂 through one shared ReAct loop."""
    capabilities = build_capabilities()
    profile = AgentProfile(
        agent_id="demo",
        default_capabilities=frozenset(capabilities.capability_ids()),
    )
    agent = ReactAgent(
        system_prompt=SYSTEM,
        capabilities=capabilities,
        profile=profile,
        name="demo",
    )
    print("=== ReAct loop demo (real DeepSeek + mock tool) ===")
    result = await agent.invoke(agent.create_invocation(
        "林弦现在什么修为？他的弟子珂珂又是什么水平？"
    ))
    print("\n=== final answer ===")
    print(result.answer)
    print(f"\n[durable msgs total] {len(agent.msgs)}  (no <state> stored: "
          f"{all('<state>' not in m.get('content', '') for m in agent.msgs)})")


if __name__ == "__main__":
    asyncio.run(main())
