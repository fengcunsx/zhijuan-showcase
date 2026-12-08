from __future__ import annotations

from collections.abc import Iterable

from .errors import DefinitionConflict, SubAgentError
from .models import SubAgentDefinition


class SubAgentRegistry:
    """Store immutable, versioned SubAgent definitions for composition and recovery.

        A definition's ``(id, version, digest)`` is part of a durable Run's identity.
        Therefore an existing version can be registered again only when its content is
        byte-for-byte equivalent by digest; silently replacing it would make replay use
        different instructions or permissions.

    Args:
        definitions: Initial immutable role definitions to publish; an application may seed a versioned ``planner`` role here.

    Example:
        The MainAgent composition seeds ``SubAgentRegistry([planner_v1])`` so a Task can resolve the exact role version used by its durable Run.
    """

    def __init__(self, definitions: Iterable[SubAgentDefinition] = ()) -> None:
        """Create a registry and register the supplied definitions in order.

        Args:
            definitions: Initial versioned SubAgent definitions; each entry is registered in iteration order.

        Returns:
            ``None`` after all supplied definitions are registered. A conflicting
            digest for an existing ``(id, version)`` propagates as
            ``DefinitionConflict`` and stops initialization.

        Example:
            Creating ``SubAgentRegistry([planner_v1])`` publishes that planner definition for later Task resolution.
        """
        self._definitions: dict[tuple[str, str], SubAgentDefinition] = {}
        for definition in definitions:
            self.register(definition)

    def register(self, definition: SubAgentDefinition) -> SubAgentDefinition:
        """Add one definition, preserving the first equivalent object for its version.

        Args:
            definition: Immutable role definition, such as the ``planner@1.0.0`` profile selected for a planning Task.

        Returns:
            The registered definition. Re-registering the same ``(id, version, digest)`` returns the original stored object.

        Example:
            ``registry.register(planner_v1)`` returns the stored ``planner@1.0.0`` definition; a different digest for that version raises ``DefinitionConflict``.
        """
        if not isinstance(definition, SubAgentDefinition):
            raise TypeError("definition must be SubAgentDefinition")
        key = (definition.id, definition.version)
        current = self._definitions.get(key)
        if current is not None and current.digest != definition.digest:
            # A version is immutable after publication; recovery must not drift.
            raise DefinitionConflict(
                "definition_version_conflict",
                f"{definition.id}@{definition.version} already has different content",
            )
        self._definitions[key] = current or definition
        return self._definitions[key]

    def resolve(
        self, definition_id: str, version: str | None = None
    ) -> SubAgentDefinition:
        """Resolve a definition by ``id[@version]`` and reject ambiguous short IDs.

        Args:
            definition_id: Stable role ID such as ``"planner"`` or the explicit form ``"planner@1.0.0"``.
            version: Optional exact version; omit it only when the ID has exactly one registered version.

        Returns:
            The registered definition. Re-registering the same ``(id, version, digest)`` returns the original stored object.

        Example:
            With only ``planner@1.0.0`` registered, ``registry.resolve("planner")`` returns that version; after another version is registered, callers must specify one.
        """
        if version is None and "@" in definition_id:
            definition_id, version = definition_id.rsplit("@", 1)
        matches = [value for (item_id, _), value in self._definitions.items() if item_id == definition_id]
        if version is not None:
            found = self._definitions.get((definition_id, version))
            if found is None:
                raise SubAgentError("definition_not_found", f"unknown SubAgent definition: {definition_id}@{version}")
            return found
        # An unversioned ID is safe only while exactly one version exists.
        if len(matches) != 1:
            code = "definition_not_found" if not matches else "definition_version_required"
            raise SubAgentError(code, f"cannot uniquely resolve SubAgent definition: {definition_id}")
        return matches[0]

    def resolve_exact(self, definition_id: str, version: str, digest: str) -> SubAgentDefinition:
        """Resolve a durable identity and fail closed if its content digest changed.

        Args:
            definition_id: Stable role ID such as ``"planner"`` or the explicit form ``"planner@1.0.0"``.
            version: Exact version stored in the durable Run identity, such as ``"1.0.0"``.
            digest: Content digest captured when the durable Run was created; use ``planner_v1.digest``.

        Returns:
            The registered definition. Re-registering the same ``(id, version, digest)`` returns the original stored object.

        Example:
            ``registry.resolve_exact("planner", "1.0.0", planner_v1.digest)`` returns the definition only if its saved content digest still matches.
        """
        definition = self.resolve(definition_id, version)
        if definition.digest != digest:
            raise SubAgentError("definition_drift", "SubAgent definition digest changed")
        return definition

    def list(self) -> tuple[SubAgentDefinition, ...]:
        """Return all definitions in deterministic ``(id, version)`` order.

        Returns:
            Tuple of registered definitions in deterministic ``(id, version)`` order; with one planner version the result is ``(planner_v1,)``.

        Example:
            ``registry.list()`` returns ``(planner_v1,)`` when that is the only registered definition.
        """
        return tuple(self._definitions[key] for key in sorted(self._definitions))
