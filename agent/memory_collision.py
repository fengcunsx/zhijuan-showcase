"""Small, provider-neutral collision state helpers for ``MemoryAgent``.

The graph owns identity and merge persistence.  This module only gives the
chapter extraction Agent a stable representation for a *candidate* collision
and the deterministic extraction of names/aliases from graph change records.
Keeping this state outside ``graph_tools`` is intentional: a graph write may
be committed successfully while the ReAct loop still has to ask the model
whether two records describe one entity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


COLLISION_PENDING = "pending"
COLLISION_RESOLVED = "resolved"
COLLISION_NONMATCH = "nonmatch"
COLLISION_DEFERRED = "defer"
COLLISION_STATUSES = frozenset({
    COLLISION_PENDING,
    COLLISION_RESOLVED,
    COLLISION_NONMATCH,
    COLLISION_DEFERRED,
})


def field_value(value: Any, name: str, default: Any = None) -> Any:
    """Read a field from a live change record or its serialized mapping.

    Args:
        value: A graph change dataclass or a JSON-like mapping.
        name: Field name to read.
        default: Value used when the field is absent.

    Returns:
        The requested field value, or ``default``.
    """

    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def change_kind(change: Any) -> str:
    """Return the stable graph-change kind for a live or serialized record."""

    return str(
        field_value(change, "_type", "")
        or type(change).__name__
    )


def alias_name(alias: Any) -> str:
    """Normalize one alias record to the model-visible alias text."""

    if isinstance(alias, Mapping):
        return str(alias.get("name") or alias.get("alias") or "").strip()
    return str(getattr(alias, "name", alias) or "").strip()


def identity_surfaces(change: Any, fallback_world_id: str) -> tuple[dict[str, str], ...]:
    """Extract exact canonical-name/alias writes from one graph change.

    Only mutations that can introduce a new identity surface are returned:
    entity creation, alias addition, and canonical-name changes.  Summary,
    property, edge, and invalidation changes deliberately produce no surfaces.

    Args:
        change: ``EntityCreated``, ``EntityUpdated``, ``EntityNameChanged``,
            or a serialized equivalent.
        fallback_world_id: World used by legacy name-change records that did
            not carry ``world_id``.

    Returns:
        Tuple of ``{"surface": ..., "world_id": ..., "kind": ...}`` mappings.
        Empty/whitespace surfaces are omitted and duplicate surfaces in one
        record are retained only once.
    """

    kind = change_kind(change)
    if kind not in {"EntityCreated", "EntityUpdated", "EntityNameChanged"}:
        return ()
    world_id = str(field_value(change, "world_id", "") or fallback_world_id)
    values: list[dict[str, str]] = []

    if kind in {"EntityCreated", "EntityNameChanged"}:
        name = field_value(change, "name", "")
        if kind == "EntityNameChanged":
            name = field_value(change, "new_name", name)
        name = str(name or "").strip()
        if name:
            values.append({"surface": name, "world_id": world_id, "kind": "name"})

    if kind == "EntityCreated":
        aliases = field_value(change, "aliases", ()) or ()
    else:
        aliases = field_value(change, "added_aliases", ()) or ()
    for item in aliases:
        name = alias_name(item)
        if name:
            values.append({"surface": name, "world_id": world_id, "kind": "alias"})

    unique: dict[tuple[str, str], dict[str, str]] = {}
    for item in values:
        unique.setdefault((item["world_id"], item["surface"]), item)
    return tuple(unique.values())


@dataclass
class CollisionCandidate:
    """One exact name/alias collision awaiting an Agent disposition.

    ``changed_uid`` is the entity whose successful write introduced the
    surface. ``candidate_uid`` is another entity returned by exact name/alias
    lookup.  The pair is scoped by ``world_id`` because the same novel UID may
    legitimately project different facts into different worlds.
    """

    changed_uid: str
    candidate_uid: str
    world_id: str
    surface: str
    match_kind: str = "exact"
    status: str = COLLISION_PENDING
    reason: str = ""
    merge: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the small state machine before exposing it to the model."""

        if not self.changed_uid or not self.candidate_uid:
            raise ValueError("collision candidate requires both entity UIDs")
        if self.changed_uid == self.candidate_uid:
            raise ValueError("collision candidate cannot contain the same UID twice")
        if not self.world_id:
            raise ValueError("collision candidate requires world_id")
        if self.status not in COLLISION_STATUSES:
            raise ValueError(f"unknown collision status: {self.status!r}")

    @property
    def key(self) -> str:
        """Return a stable state key independent of pair discovery order."""

        left, right = sorted((self.changed_uid, self.candidate_uid))
        return f"{self.world_id}:{left}:{right}"

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe mapping projected into the ReAct state."""

        return {
            "key": self.key,
            "changed_uid": self.changed_uid,
            "candidate_uid": self.candidate_uid,
            "world_id": self.world_id,
            "surface": self.surface,
            "match_kind": self.match_kind,
            "status": self.status,
            "reason": self.reason,
            "merge": dict(self.merge),
        }


def candidate_from_state(value: Mapping[str, Any]) -> CollisionCandidate:
    """Rebuild a validated candidate from the state mapping.

    This is used only for state updates, not for persistence.  A malformed
    old checkpoint raises a clear ``ValueError`` rather than silently marking
    an unrelated entity as resolved.
    """

    return CollisionCandidate(
        changed_uid=str(value.get("changed_uid") or ""),
        candidate_uid=str(value.get("candidate_uid") or ""),
        world_id=str(value.get("world_id") or ""),
        surface=str(value.get("surface") or ""),
        match_kind=str(value.get("match_kind") or "exact"),
        status=str(value.get("status") or COLLISION_PENDING),
        reason=str(value.get("reason") or ""),
        merge=dict(value.get("merge") or {}),
    )


__all__ = [
    "COLLISION_DEFERRED",
    "COLLISION_NONMATCH",
    "COLLISION_PENDING",
    "COLLISION_RESOLVED",
    "COLLISION_STATUSES",
    "CollisionCandidate",
    "alias_name",
    "candidate_from_state",
    "change_kind",
    "field_value",
    "identity_surfaces",
]
