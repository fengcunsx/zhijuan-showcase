"""Demo — verify anchor-summary + sliding-window compression against real DeepSeek.

Forces compression by lowering the trigger, then checks:
- summary is empty before, populated after the first compression
- the compression turn spikes cache_miss (prefix invalidated — expected, the one
  unavoidable cache-miss event), and the window shrinks
- pinned system/state survive; durable window never holds <state>
- the loop still terminates on no tool_calls with a correct final answer

Run:  python agent/demo_compress.py     (or: python -m agent.demo_compress)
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
from agent.context import ConversationSummarizer
from agent.llm import LLM, FLASH

SYSTEM = """你是一个门派资料查询助手。回答前必须逐个用 lookup_sect 工具查证，一次只查一个门派，不要凭空回答。
每步在 content 里先输出：
State: <当前进度一句话>
Pending: <还剩哪些门派没查>
Thought: <下一步查哪个>
然后发起一次工具调用；当五个门派全部查完后，直接给出综述（不再调用任何工具）。
"""

# FAT canned lore so the sliding WINDOW dominates the prompt (not fixed overhead):
# each entry ~300 chars, so a few turns push the window well past the keep budget
# and eviction actually fires (trigger currency = whole-prompt API tokens; keep
# currency = window char estimate — window must dominate for compression to help).
_LORE = {
    "青云门": "青云门坐落于东胜神洲的青云山脉，立派三千年，以御剑术闻名天下。历代掌门皆为剑道大宗师，门下弟子逾万，分内门、外门、记名三等森严有序。镇派之宝为诛仙古剑，剑气纵横三万里，据传曾斩过上古凶兽饕餮。青云门以正道领袖自居，历代与南疆焚香谷势不两立，两派门人一旦相遇往往刀剑相向，积怨已深入骨髓，江湖人称正邪第一世仇。",
    "焚香谷": "焚香谷居于南疆瘴林深处，四面毒沼环绕，专精炼丹与蛊术，乃旁门左道之翘楚。谷主玄天宗心思深沉、手段狠辣，座下十二香主各掌一味剧毒，或化骨或噬心，防不胜防。谷中终年香雾缭绕，外人误入者十死无生。焚香谷与青云门世代不睦，屡次遣蛊师潜入青云山脉下毒，两派仇怨绵延千载，早已成不死不休之局。",
    "天音寺": "天音寺立于西境雪山之巅，红墙金瓦，佛法昌盛冠绝天下，以大梵般若神功与舍利金身度化世人。住持普智神僧慈悲为怀，然寺中亦有降魔金刚阵镇守山门，邪魔外道近之即被佛焰焚身。天音寺与青云门同气连枝，结为正道联盟，共抗北海鬼王宗之邪祟，每逢正邪大战必并肩而立，是名震天下的正道砥柱。",
    "鬼王宗": "鬼王宗藏于北海孤岛，四周终年海雾弥漫、暗礁密布，聚天下邪修于一堂，专行摄魂夺魄、炼尸驭鬼之术。宗主鬼王阴鸷可怖，手握合欢铃一件，铃声一响便能乱人心智、颠倒神魂。正道视鬼王宗为心腹大患，青云门与天音寺曾联手数度跨海围剿，皆因海雾迷障与孤岛天险而无功而返，反折损精锐无数。",
    "合欢派": "合欢派游走于中州繁华富庶之地，门中男女弟子皆修双修采补之法，广结善缘亦广树敌。掌门金瓶儿容颜绝美、不老之躯已逾百岁，门中秘术能悄然采补他人修为为己用，阴狠难测。合欢派行事亦正亦邪、见风使舵，正道不齿其手段，邪道亦忌惮其秘术，故正邪两道皆对其戒备三分。其掌门所持之物据传与鬼王宗的合欢铃同出一源。",
}


def lookup_sect(name: str) -> str:
    """Look up the demo's canned sect background for one ReAct tool call.

    Args:
        name: Sect name requested by the model, such as ``"青云门"`` during
            the five-sect compression scenario.

    Returns:
        The matching lore paragraph as ``str``. ``"青云门"`` returns the
        description beginning ``"青云门坐落于东胜神洲的青云山脉"``; an
        unknown name returns ``"查无此门派：<name>"``.

    Example:
        ``lore = lookup_sect("焚香谷")`` supplies its canned background to
        the model while the demo grows the conversation window."""
    return _LORE.get(name, f"查无此门派：{name}")


def build_capabilities():
    """Register the read-only ``lookup_sect`` capability used by the compression demo.

    Returns:
        A ``CapabilityRegistry`` containing the ``demo.sect.lookup`` binding,
        whose model-visible tool name is ``lookup_sect`` and whose handler is
        ``lookup_sect``. Its policy declares a low-risk read of ``demo_data``.

    Example:
        ``capabilities = build_capabilities()`` gives ``ReactAgent`` the one
        lookup tool it must call for each of the five sects."""
    capabilities = CapabilityRegistry()
    capabilities.register(ToolBinding(
        capability_id="demo.sect.lookup",
        definition=ToolDefinition(
            name="lookup_sect",
            description="按门派名查询其详细背景资料",
            input_schema={"type": "object",
                          "properties": {"name": {"type": "string", "description": "门派名"}},
                          "required": ["name"]},
        ),
        handler=lookup_sect,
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
    """Run the live compression demo over the five canned sect lookups.

    The Agent uses a low compression trigger so the conversation window grows
    past its retention budget; the summarizer then compacts older turns while
    preserving the pinned system/state messages. This entry point requires
    configured provider credentials and makes real model requests.

    Returns:
        ``None``; it prints compression/cache observations and the final
        summary to stdout after the ReAct run completes.

    Example:
        ``asyncio.run(main())`` runs the ``lookup_sect`` scenario for 青云门,
        焚香谷, 天音寺, 鬼王宗, and 合欢派."""
    summarizer = ConversationSummarizer(LLM(model=FLASH))
    capabilities = build_capabilities()
    profile = AgentProfile(
        agent_id="compress-demo",
        default_capabilities=frozenset(capabilities.capability_ids()),
    )
    agent = ReactAgent(
        system_prompt=SYSTEM,
        capabilities=capabilities,
        profile=profile,
        summarizer=summarizer,
        trigger_tokens=900,       # above fixed overhead; fires once window grows
        keep_recent_tokens=250,   # retain ~500 chars of window → evict older turns
        compress_gap_tokens=150,  # small so hysteresis suppression is observable
        name="compress-demo",
    )
    print("=== compression demo (real DeepSeek + Flash summarizer) ===")
    print(f"[before] summary empty: {agent.cm.summary == ''}")

    result = await agent.invoke(agent.create_invocation(
        "依次查询这五个门派并综述它们的立场与恩怨：青云门、焚香谷、天音寺、鬼王宗、合欢派。"
    ))

    print("\n=== final answer ===")
    print(result.answer)
    print("\n=== post-run checks ===")
    print(f"compress_count      : {agent.cm.compress_count}")
    print(f"summary non-empty   : {bool(agent.cm.summary)}")
    print(f"window msgs remaining: {len(agent.cm.msgs)}")
    print(f"no <state> in durable: {all('<state>' not in (m.get('content') or '') for m in agent.cm.msgs)}")
    print("\n=== anchor summary ===")
    print(agent.cm.summary)


if __name__ == "__main__":
    asyncio.run(main())
