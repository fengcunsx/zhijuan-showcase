"""Novel/world scope helpers for the shared Neo4j database.

The existing temporal graph algorithms key ranks and history by one ``world_id``
string.  ARCH-002 preserves those algorithms by storing a collision-free internal
world key while the production API continues to expose local IDs such as ``W0``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


_SCOPE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
_SEPARATOR = "::"


def validate_scope_id(value: str, *, field: str) -> str:
    """Validate one novel/world identifier against the storage-safe alphabet.

    Args:
        value: Identifier string containing letters, digits, underscore, dot, or; e.g. ``value="巡夜人"``.
        hyphen; e.g. ``"novel-1"``.
        field: Field name used in the validation error, e.g. ``"novel_id"``.

    Returns:

        The original validated identifier string.

    Raises:
        ValueError: If value is empty, not a string, or contains other characters.

    Example:
        ``novel_id = validate_scope_id("novel-1", field="novel_id")``"""
    if not isinstance(value, str) or not value or not _SCOPE_ID.fullmatch(value):
        raise ValueError(
            f"{field} must contain only letters, digits, underscore, dot, or hyphen"
        )
    return value


def storage_world_id(novel_id: str, world_id: str) -> str:
    """Return the internal per-novel world key used by temporal graph code.

    Args:
        novel_id: Novel tenant ID string, e.g. ``"novel-1"``.
        world_id: Caller-visible local world ID, e.g. ``"W0"``.

    Returns:

        Collision-free storage key in ``<novel_id>::<world_id>`` form; e.g.
        ``"novel-1::W0"``.

    Example:
        ``key = storage_world_id("novel-1", "W0")``"""

    novel = validate_scope_id(novel_id, field="novel_id")
    world = validate_scope_id(world_id, field="world_id")
    return f"{novel}{_SEPARATOR}{world}"


def local_world_id(novel_id: str, stored_world_id: str) -> str:
    """Convert one internal key back to the caller-visible local world ID.

    Args:
        novel_id: Expected novel tenant ID string; e.g. ``novel_id="tcjbf"``.
        stored_world_id: Internal ``<novel_id>::<world_id>`` key.

    Returns:

        Local world ID suffix, e.g. ``"W0"``.

    Raises:
        ValueError: If stored key is malformed or belongs to another novel.

    Example:
        ``world_id = local_world_id("novel-1", "novel-1::W0")``"""

    prefix = f"{validate_scope_id(novel_id, field='novel_id')}{_SEPARATOR}"
    if not isinstance(stored_world_id, str) or not stored_world_id.startswith(prefix):
        raise ValueError("stored world does not belong to novel")
    return stored_world_id[len(prefix):]


@dataclass(frozen=True)
class NovelWorldScope:
    """Validated novel tenant plus the active local worlds for one operation.

    Attributes:
        novel_id: Novel tenant identifier string.
        primary_world_id: Default local world ID string.
        active_world_ids: Nonempty tuple of unique local world IDs containing
        the primary world.

    Example:
        ``scope = NovelWorldScope("novel-1", "W0", ("W0", "W1"))``

    Args:
        novel_id: ``str``
        primary_world_id: ``str``
        active_world_ids: ``tuple[str, ...]``"""
    novel_id: str
    primary_world_id: str
    active_world_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate identifiers and require the primary world to be active.

        Args:
            self: Scope record with novel ID, primary world, and active-world tuple.

        Returns:

            ``None`` after validation.

        Raises:
            ValueError: If IDs are invalid, worlds are empty/duplicated, or the
            primary world is absent from the active set.

        Example:
            ``NovelWorldScope("novel-1", "W0", ("W0",))``"""
        validate_scope_id(self.novel_id, field="novel_id")
        validate_scope_id(self.primary_world_id, field="primary_world_id")
        if not self.active_world_ids:
            raise ValueError("active_world_ids must not be empty")
        if len(set(self.active_world_ids)) != len(self.active_world_ids):
            raise ValueError("active_world_ids must not contain duplicates")
        for world_id in self.active_world_ids:
            validate_scope_id(world_id, field="active_world_ids item")
        if self.primary_world_id not in self.active_world_ids:
            raise ValueError("primary_world_id must be included in active_world_ids")

    def require_active(self, world_id: str | None) -> str:
        """Resolve an omitted world only for single-world scopes and validate membership.

        Args:
            world_id: Optional requested local world ID string; e.g. ``world_id="W0"``.

        Returns:

            Validated local world ID; the primary ID when omitted in a single-world scope.

        Raises:
            ValueError: If omitted for a multi-world scope or not active.

        Example:
            ``world = scope.require_active(None)``"""
        if world_id is None or world_id == "":
            if len(self.active_world_ids) == 1:
                return self.primary_world_id
            raise ValueError("world_id is required for a multi-world chapter")
        validate_scope_id(world_id, field="world_id")
        if world_id not in self.active_world_ids:
            raise ValueError(
                f"world_id {world_id!r} is outside active_world_ids "
                f"{self.active_world_ids!r}"
            )
        return world_id

    def storage_world(self, world_id: str | None = None) -> str:
        """Resolve a local world and convert it to its storage-qualified key.

        Args:
            world_id: Optional local world ID; omitted values use the primary; e.g. ``world_id="W0"``.
            world only when this scope contains one active world.

        Returns:

            Internal ``<novel_id>::<world_id>`` key.

        Example:
            ``stored = scope.storage_world("W1")``"""
        return storage_world_id(self.novel_id, self.require_active(world_id))
