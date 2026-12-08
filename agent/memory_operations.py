"""Authoritative contracts for supported Memory Edit operations."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

from graphMemory.tools.memory_writer import MemoryWriter


class MemoryOperationScope(str, Enum):
    """Identify which runtime scope fields a correction writer operation receives.

    ``PROJECTION`` bypasses graph writes; ``NOVEL`` injects only the novel ID;
    ``WORLD`` injects both novel and world IDs into the declared writer call.

    Example:
        ``scope = MemoryOperationScope.NOVEL`` selects the scope used by the
        ``entity.set_name`` correction operation."""

    PROJECTION = "projection"
    NOVEL = "novel"
    WORLD = "world"


@dataclass(frozen=True)
class MemoryOperationSpec:
    """Describe how one correction operation is validated and dispatched to MemoryWriter.

    The registry binds serialized operation names to writer methods, scope
    injection, creation/projection behavior, and fields that the writer can
    directly change. A spec is immutable and is shared by planning and apply.

    Attributes:
        name: Serialized correction name, such as ``"entity.set_name"``.
        writer_method: MemoryWriter method, such as ``"set_entity_name"``;
            ``None`` is used for projection-only operations.
        scope: Scope policy, such as ``MemoryOperationScope.NOVEL``.
        creates: Whether the write creates a graph identity; for example,
            ``True`` for ``entity.add``.
        auto_project: Whether emitted records update the correction projection.
        declared_effect_fields: Directly writable audit fields, such as
            ``frozenset({"story_from", "story_until"})`` for ``entity.set_story``.

    Example:
        ``MemoryOperationSpec("entity.set_name", "set_entity_name", MemoryOperationScope.NOVEL)``
        describes the ``林玄`` to ``林弦`` rename without adding a second entity.

    Args:
        name: Stable name serialized in ``CorrectionOperation``, for example
            ``"entity.set_name"``.
        writer_method: Registered ``MemoryWriter`` method, for example
            ``"set_entity_name"``.
        scope: Runtime identity injection, here ``MemoryOperationScope.NOVEL``.
        creates: True only for operations such as ``"entity.add"``.
        auto_project: True when this operation's emitted changes replace the
            effective read projection.
        declared_effect_fields: Audit fields the writer can change directly,
            for example ``frozenset({"story_from", "story_until"})``."""

    name: str
    writer_method: str | None
    scope: MemoryOperationScope
    creates: bool = False
    auto_project: bool = False
    declared_effect_fields: frozenset[str] = frozenset()

    def writer_argument_contract(self) -> tuple[frozenset[str], frozenset[str]]:
        """Return the writer method's accepted argument names and caller-required subset.

        Runtime-injected ``novel_id``/``world_id`` remain accepted but are not
        reported as required correction payload fields. Projection-only specs
        return two empty sets.

        Returns:
            ``(allowed, required)`` as two ``frozenset[str]`` values. For the
            ``entity.set_name`` spec, the result is
            ``(frozenset({"uid", "name", "novel_id", "world_id"}),
            frozenset({"uid", "name"}))``.

        Example:
            ``allowed, required = memory_operation_spec("entity.set_name").writer_argument_contract()``
            tells the correction validator to require a UID and replacement
            name while allowing the writer adapter to inject tenant scope."""

        if self.writer_method is None:
            return frozenset(), frozenset()
        signature = inspect.signature(getattr(MemoryWriter, self.writer_method))
        parameters = {
            name: parameter
            for name, parameter in signature.parameters.items()
            if name not in {"self", "novel_id", "world_id"}
        }
        allowed = frozenset(parameters) | {"novel_id", "world_id"}
        required = frozenset(
            name
            for name, parameter in parameters.items()
            if parameter.default is inspect.Parameter.empty
        )
        if self.name == "entity.merge":
            return (allowed - {"authorized_world_ids"}) | {"inspection_revision"}, (
                required - {"chapter"}
            ) | {"inspection_revision"}
        return allowed, required

    def invoke(
        self,
        writer: MemoryWriter,
        arguments: Mapping[str, Any],
        *,
        novel_id: str,
        world_id: str,
    ) -> dict:
        """Apply a correction operation through its declared MemoryWriter method.

        Caller arguments are forwarded unchanged, then the spec injects the
        tenant identity required by its scope. Projection-only operations
        return ``{"changes": []}`` and do not call a graph writer.

        Args:
            writer: Writer already bound to the correction's graph transaction.
            arguments: Validated writer arguments, such as
                ``{"uid": "entity-linxuan-001", "name": "林弦"}`` for
                ``entity.set_name``.
            novel_id: Novel whose extracted entity is being corrected, for
                example ``"novel-a"``.
            world_id: World scope for world-level operations, for example
                ``"W0"`` in a single-line novel.

        Returns:
            The underlying writer result mapping, including its ``ok``,
            ``status``, ``data``, and ``changes`` fields. A projection operation
            returns exactly ``{"changes": []}``.

        Example:
            ``memory_operation_spec("entity.set_name").invoke(writer, {"uid": "entity-linxuan-001", "name": "林弦"}, novel_id="novel-a", world_id="W0")``
            renames the existing entity within its novel transaction."""

        if self.scope is MemoryOperationScope.PROJECTION:
            return self._projection_result()
        if self.scope is MemoryOperationScope.NOVEL:
            return self._invoke_novel(writer, arguments, novel_id)
        return self._invoke_world(writer, arguments, novel_id, world_id)

    @staticmethod
    def _projection_result() -> dict:
        """Build the no-graph-write result shared by projection-only corrections.

        Returns:
            The result mapping ``{"changes": []}``, with an empty list because
            this operation changes the effective projection without emitting
            graph change records.

        Example:
            ``MemoryOperationSpec._projection_result()`` returns
            ``{"changes": []}`` for a projection removal."""

        return {"changes": []}

    def _invoke_novel(
        self,
        writer: MemoryWriter,
        arguments: Mapping[str, Any],
        novel_id: str,
    ) -> dict:
        """Call the declared writer method with the novel ID injected.

        Args:
            writer: Writer participating in the correction's graph transaction.
            arguments: Validated arguments for the operation; for example,
                ``{"uid": "entity-linxuan-001", "name": "林弦"}``.
            novel_id: Owning novel identifier, such as ``"novel-a"``.

        Returns:
            The writer method's result mapping; ``set_entity_name`` returns
            its structured ``ok/status/data/changes`` result for the rename.

        Example:
            ``spec = memory_operation_spec("entity.set_name")`` followed by
            ``spec._invoke_novel(writer, {"uid": "entity-linxuan-001", "name": "林弦"}, "novel-a")``
            invokes ``MemoryWriter.set_entity_name`` with the novel scope."""

        method = self._writer(writer)
        return method(**dict(arguments), novel_id=novel_id)

    def _invoke_world(
        self,
        writer: MemoryWriter,
        arguments: Mapping[str, Any],
        novel_id: str,
        world_id: str,
    ) -> dict:
        """Call the declared writer method with novel and world IDs injected.

        Args:
            writer: Writer participating in the correction's graph transaction.
            arguments: Validated method inputs, such as the ``name``, ``type``,
                and optional properties for ``entity.add``.
            novel_id: Owning novel identifier, such as ``"novel-a"``.
            world_id: World owning the new or updated graph record, such as
                ``"W0"``.

        Returns:
            The writer's structured mutation result, including any emitted
            change records for the selected world.

        Example:
            ``spec = memory_operation_spec("entity.add")`` followed by
            ``spec._invoke_world(writer, {"name": "郡县制", "type": "概念"}, "novel-a", "W0")``
            calls the entity writer with both tenant IDs injected."""

        method = self._writer(writer)
        return method(**dict(arguments), novel_id=novel_id, world_id=world_id)

    def _writer(self, writer: MemoryWriter):
        """Resolve the registered MemoryWriter method for this graph-backed spec.

        Args:
            writer: Transaction-scoped writer passed to the correction apply
                phase, for example the writer used for ``entity.set_name``.

        Returns:
            A bound method such as ``writer.set_entity_name``. A projection
            spec with no writer method raises ``RuntimeError``.

        Example:
            ``method = memory_operation_spec("entity.set_name")._writer(writer)``
            returns the bound rename method without invoking it."""

        if self.writer_method is None:
            raise RuntimeError(f"operation {self.name} has no writer method")
        return getattr(writer, self.writer_method)


def _spec(
    name: str,
    writer_method: str | None,
    scope: MemoryOperationScope,
    *,
    creates: bool = False,
    auto_project: bool = False,
    declared_effect_fields: frozenset[str] = frozenset(),
) -> MemoryOperationSpec:
    """Create one immutable entry for the correction-operation registry.

    Args:
        name: Serialized operation name, such as ``"entity.set_name"``.
        writer_method: Writer method name, such as ``"set_entity_name"``, or
            ``None`` for a projection-only change.
        scope: Injection policy, such as ``MemoryOperationScope.NOVEL``.
        creates: Whether the operation creates an identity; ``True`` for
            ``entity.add``.
        auto_project: Whether emitted changes automatically update projection.
        declared_effect_fields: Directly changed audit fields, for example
            ``frozenset({"story_from", "story_until"})``.

    Returns:
        An immutable ``MemoryOperationSpec`` containing those exact registry
        values.

    Example:
        ``_spec("entity.set_name", "set_entity_name", MemoryOperationScope.NOVEL)``
        declares the safe writer route for correcting 林玄's name to 林弦."""

    return MemoryOperationSpec(
        name=name,
        writer_method=writer_method,
        scope=scope,
        creates=creates,
        auto_project=auto_project,
        declared_effect_fields=declared_effect_fields,
    )


_N = MemoryOperationScope.NOVEL
_W = MemoryOperationScope.WORLD
_P = MemoryOperationScope.PROJECTION
_SPECS = (
    _spec("entity.merge", "merge_entities", _W),
    _spec("entity.add", "add_entity", _W, creates=True, auto_project=True),
    _spec("entity.update", "update_entity", _W, auto_project=True),
    _spec("entity.set_name", "set_entity_name", _N),
    _spec("entity.set_type", "set_entity_type", _N),
    _spec("entity.set_summary", "set_entity_summary", _N),
    _spec(
        "entity.set_story",
        "set_entity_story",
        _N,
        declared_effect_fields=frozenset({"story_from", "story_until"}),
    ),
    _spec("entity.invalidate", "invalidate_entity", _N),
    _spec("fact.add", "add_fact", _W, auto_project=True),
    _spec("fact.update", "update_fact", _W),
    _spec("fact.invalidate", "invalidate_fact", _W),
    _spec("event.create", "create_event", _W, creates=True, auto_project=True),
    _spec(
        "event.update",
        "update_event",
        _W,
        declared_effect_fields=frozenset({"valid_from", "valid_until", "story_from", "story_until"}),
    ),
    _spec("edge.set_story", "set_edge_story", _W),
    _spec(
        "edge.set_time",
        "set_edge_time",
        _W,
        declared_effect_fields=frozenset({"valid_from", "story_from", "revealed_at"}),
    ),
    _spec("alias.set", "set_alias", _N),
    _spec("alias.delete", "delete_alias", _N),
    _spec("property.set", "set_property", _W),
    _spec("property.delete", "delete_property", _W),
    _spec("property.set_reveal", "set_property_reveal", _W),
    _spec(
        "property.set_story",
        "set_property_story",
        _W,
        declared_effect_fields=frozenset({"story_from", "story_until"}),
    ),
    _spec("property.alias_add", "add_property_alias", _W),
    _spec("property.alias_deprecate", "deprecate_property_alias", _W),
    _spec("property.rename_canonical", "rename_property_canonical", _W),
    _spec("projection.replace", None, _P),
    _spec("projection.remove", None, _P),
)

MEMORY_OPERATION_SPECS: Mapping[str, MemoryOperationSpec] = MappingProxyType(
    {spec.name: spec for spec in _SPECS}
)
MEMORY_OPERATION_NAMES = frozenset(MEMORY_OPERATION_SPECS)


def memory_operation_spec(name: str) -> MemoryOperationSpec | None:
    """Look up the immutable correction contract by its serialized operation name.

    Args:
        name: Operation identifier from a correction record, for example
            ``"entity.set_name"`` or ``"projection.remove"``.

    Returns:
        The registered ``MemoryOperationSpec`` or ``None`` when the operation
        is unsupported. ``"entity.set_name"`` resolves to a novel-scoped
        ``set_entity_name`` spec; ``"graph.drop_all"`` returns ``None``.

    Example:
        ``spec = memory_operation_spec("entity.set_name")`` lets the planner
        validate that the correction supplies a UID and a replacement name."""

    return MEMORY_OPERATION_SPECS.get(name)


__all__ = [
    "MEMORY_OPERATION_NAMES",
    "MEMORY_OPERATION_SPECS",
    "MemoryOperationScope",
    "MemoryOperationSpec",
    "memory_operation_spec",
]
