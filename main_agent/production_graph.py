"""Lazy, novel-bound production adapters for declared-read GraphToolLayer tools."""

from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from typing import Any, Callable, Protocol
import re

from agent.graph_tools import GraphToolLayer
from agent.tools import ToolBinding
from graphMemory.models.dataclasses import EntityInfo
from main_agent.chat_security import SecretRedactor
from main_agent.production_read_audit import AuditedRead, ReadAudit
from agent.evidence_ports import EvidenceEnricher, OriginalEvidence


class GraphMemoryPort(Protocol):
    """Reader session owner, acquired and released for a single Tool call."""

    def session(self) -> AbstractContextManager[Any]: ...


class GraphMemoryFactory(Protocol):
    """Open process-local graph resources; credentials stay in the implementation."""

    def __call__(self) -> AbstractContextManager[GraphMemoryPort]: ...


class ExactIdentityReader(Protocol):
    """Read-only identity lookup that never promotes semantic similarity to identity."""

    def search_exact(self, query: str, *, novel_id: str, world_id: str = "") -> list[EntityInfo]: ...


class ReadGraphToolLayer(GraphToolLayer):
    """MainAgent-only resolution; extraction/write layers retain their existing rules."""

    def _world(self, world_id=None):
        """Keep W0 as the read default, with explicit selection for other worlds."""
        return super()._world(self.primary_world_id if world_id is None else world_id)

    def _list_worlds(self) -> dict:
        return {
            "primary_world_id": self.primary_world_id,
            "worlds": [
                {"world_id": item["world_id"], "label": item.get("label", "")}
                for item in self.reader.list_worlds(novel_id=self.novel_id)
            ],
        }

    def resolve_ref(self, ref, world_id=None, *, chapter=None):
        """Resolve exact name/alias candidates or preserve an explicit raw UID.

        Returns:
            A UID/error pair expected by GraphToolLayer's five entity-read tools.
            No exact identity yields entity_not_found, without fuzzy candidates;
            multiple exact identities yield entity_ambiguous with candidate UIDs.
            search remains the original exploratory API with match/candidates.
        """
        if not isinstance(ref, str) or not ref:
            return None, "entity_not_found: 空引用"
        if re.fullmatch(r"[0-9a-fA-F]{32}", ref):
            return ref, None
        reader: ExactIdentityReader = self.reader
        candidates = reader.search_exact(
            ref, novel_id=self.novel_id, world_id=self._world(world_id),
            **({"chapter": chapter} if chapter and hasattr(type(reader), "resolve_entity_uid") else {}),
        )
        if len(candidates) == 1:
            return candidates[0].uid, None
        if not candidates:
            return None, f"entity_not_found: 图中未找到「{ref}」的名称或别名"
        listing = "; ".join(f"{item.name}[uid:{item.uid}]" for item in candidates[:5])
        return None, f"entity_ambiguous: 「{ref}」不唯一，请指定候选 uid：{listing}"


@dataclass(frozen=True)
class GraphReadCall:
    """Invoke only one declared-read handler inside a fresh, scoped reader session."""

    open_memory: GraphMemoryFactory
    novel_id: str
    capability_id: str
    originals: OriginalEvidence | None = None

    def __call__(self, **arguments):
        """Read under the manifest novel and release resources before returning.

        Returns:
            Original read result, using MainAgent's exact identity resolution.

        Raises:
            ValueError: The capability is absent or no longer declared read-only.
            Exception: Existing graph read fails; the outer audited read boundary
                redacts diagnostics. Driver/session cleanup still runs.
        """
        if self.capability_id == "memory.graph.originals.read":
            layer = ReadGraphToolLayer(None, None, novel_id=self.novel_id)
            layer.read_chapter_body = getattr(self.originals, "read_chapter", None)
            chapter_binding = layer.capabilities.get(self.capability_id)
            if chapter_binding is None:
                raise ValueError("chapter read capability is unavailable")
            return chapter_binding.handler(**arguments)
        with self.open_memory() as memory, memory.session() as graph:
            active = ("W0",)
            if arguments.get("world_id") not in (None, "W0"):
                active = tuple(dict.fromkeys((
                    "W0", *(item["world_id"] for item in graph.reader.list_worlds(novel_id=self.novel_id)),
                )))
            layer = ReadGraphToolLayer(graph.reader, None, novel_id=self.novel_id, active_world_ids=active)
            if callable(getattr(graph.reader, "read_assertions", None)):
                layer.evidence_enricher = EvidenceEnricher(graph.reader, None, self.novel_id)
            layer.read_chapter_body = getattr(self.originals, "read_chapter", None)
            binding = layer.capabilities.get(self.capability_id)
            if binding is None or binding.policy.possible_effects != frozenset({"read"}):
                raise ValueError("capability is not a declared graph read")
            return binding.handler(**arguments)

def graph_read_bindings(novel_id: str, open_memory: GraphMemoryFactory,
                        redactor: SecretRedactor, audit: ReadAudit,
                        clock: Callable[[], float], originals: OriginalEvidence | None = None) -> tuple[ToolBinding, ...]:
    """Select effects={read} from the original registry without opening Neo4j.

    Returns:
        Original definitions/policies with lifecycle-owning handlers. The novel
        is constructor-bound, with explicit selection of a registered world. Models cannot change novel_id.
        Write bindings remain absent, including when rebuilding inside a Worker.
    """
    layer = GraphToolLayer(None, None, novel_id=novel_id)
    return tuple(replace(binding, handler=AuditedRead(GraphReadCall(open_memory, novel_id, capability, originals),
                         novel_id, capability, redactor, audit, clock))
                 for capability in layer.capabilities.capability_ids()
                 if (binding := layer.capabilities.get(capability)) is not None
                 and binding.policy.possible_effects == frozenset({"read"}))
