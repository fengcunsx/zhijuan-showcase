"""Bounded graph context over injected declared-read bindings, without writes."""
import asyncio
import json
from typing import Any, Mapping

from agent.tools import ToolBinding


class BindingGraphFacts:
    """Select related identities and read properties in the confirmed chapter worlds.

    Bindings own connection lifecycle and credential redaction. This adapter only
    receives declared-read handlers; it neither creates a database connection nor
    accepts a novel/world override from model output.
    """

    def __init__(self, bindings: tuple[ToolBinding, ...]) -> None:
        self.bindings = {binding.capability_id: binding for binding in bindings
                         if binding.policy.possible_effects == frozenset({"read"})}

    async def facts(self, brief: Mapping[str, Any], payload: Mapping[str, Any]) -> str:
        """Read at most three matching entities and bounded property evidence.

        Raises:
            RuntimeError: Production graph reads are unavailable; absence is not
                represented as an empty, successful fact check.
        """
        search = self.bindings.get("memory.graph.search")
        properties = self.bindings.get("memory.graph.property.list")
        if search is None or properties is None:
            raise RuntimeError("chapter_review_graph_unavailable")
        query = " ".join(brief.get("consult_characters", ())) or str(payload.get("summary", ""))[:200]
        primary = brief.get("primary_world_id", "W0")
        worlds = brief.get("active_world_ids", [primary])
        found = await asyncio.to_thread(search.handler, query=query, limit=3, world_id=primary)
        identities = _identities(found)[:3]
        facts = []
        for world_id in worlds:
            for identity in identities:
                facts.append({
                    "entity_uid": identity, "world_id": world_id,
                    "properties": await asyncio.to_thread(properties.handler, entity=identity, world_id=world_id),
                })
        text = json.dumps({"search": found, "facts": facts}, ensure_ascii=False, default=str)
        if len(text) > 12000:
            raise RuntimeError("chapter_review_graph_evidence_exceeds_budget: narrow the query; original quotes cannot be truncated")
        return text


def _identities(value: Any) -> list[str]:
    """Extract explicit UID fields only; fuzzy matches remain labelled search data."""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            return []
        return _identities(decoded) if isinstance(decoded, (dict, list)) else []
    if isinstance(value, dict):
        if "result" in value and "assertions" in value:
            return _identities(value["result"])
        result = [value["uid"]] if isinstance(value.get("uid"), str) else []
        for child in value.values():
            if isinstance(child, (dict, list)):
                result.extend(_identities(child))
        return list(dict.fromkeys(result))
    if isinstance(value, list):
        return list(dict.fromkeys(uid for child in value for uid in _identities(child)))
    return []
