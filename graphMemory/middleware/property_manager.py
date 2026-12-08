"""UID-backed property slots and versioned property values.

``PropHistory`` is the single source of truth for both property identity and
value history.  Property names are mutable metadata on that node; Entity nodes
do not cache dynamic property fields.
"""

from __future__ import annotations

import graphMemory.config as config
from graphMemory.config import DEFAULT_WORLD_ID
from graphMemory.middleware.rank_allocator import (
    assign_rank,
    lock_world,
    next_rank,
    observe_rank,
    rank_for_placement,
)
from graphMemory.middleware.property_timeline import project_property_history
from graphMemory.models.dataclasses import StoryPlacement
from graphMemory.utils.helpers import generate_uid, normalize_chapter, normalize_rank

K = config.PROP_ARRAY_PREFIX_K


def _slot_payload(record) -> dict:
    """Extract a detached property-slot payload from one PropHistory record.

    Args:
        record: Neo4j record whose ``h`` field contains a PropHistory node; false/missing records return an empty mapping.

    Returns:
        Mapping with stable ``property_uid``, ``canonical_key``, active/deprecated aliases, tenant/entity/world IDs, latest version number, and a copied ``history`` mapping including ``vN`` arrays.

    Example:
        A ``_slot("p-job", "职业", aliases=["职位"])`` history record becomes a payload with canonical key ``职业``, active alias ``职位``, and its chapter/story version under ``history["v1"]``."""
    if not record or not record.get("h"):
        return {}
    history = dict(record["h"])
    return {
        "property_uid": history.get("property_uid", ""),
        "canonical_key": history.get("canonical_key", ""),
        "active_aliases": list(history.get("active_aliases") or []),
        "deprecated_aliases": list(history.get("deprecated_aliases") or []),
        "novel_id": history.get("novel_id", ""),
        "entity_uid": history.get("entity_uid", ""),
        "world_id": history.get("world_id", ""),
        "ver": history.get("ver", 0) or 0,
        "history": history,
    }


def _public_candidate(slot: dict) -> dict:
    """Project a slot into the safe candidate fields used for ambiguity responses.

    Args:
        slot: Resolved slot payload from ``_slot_payload``.

    Returns:
        Mapping containing only ``property_uid``, ``canonical_key``, and copied ``active_aliases``; history and tenant data are omitted.

    Example:
        A candidate slot for UID ``p-job`` and canonical key ``职业`` returns those identifiers and alias ``职位`` without exposing its version arrays."""
    return {
        "property_uid": slot.get("property_uid", ""),
        "canonical_key": slot.get("canonical_key", ""),
        "active_aliases": list(slot.get("active_aliases") or []),
    }


def resolve_property_slot(
    tx,
    uid: str,
    *,
    novel_id: str,
    world_id: str,
    property_uid: str = "",
    key: str = "",
) -> dict:
    """Resolve a stable property slot within one entity, novel, and world.

    Args:
        tx: Open caller-owned Neo4j transaction; this lookup does not commit.
        uid: Entity UID whose PropHistory slots are considered.
        novel_id: Required tenant scope, such as ``"novel-test"``.
        world_id: Local world scope; empty values fall back to ``DEFAULT_WORLD_ID``.
        property_uid: When supplied, performs exact UID lookup and does not fall back to the name.
        key: Canonical name or active alias for unique name resolution; deprecated aliases are excluded.

    Returns:
        Mapping with ``status`` in ``resolved/not_found/ambiguous`` and ``match_source``. A resolved result carries ``slot``; name lookup with multiple matches carries public ``candidates``; not-found has an empty candidate list.

    Example:
        In the slot fixture where ``p-job`` has canonical ``职业`` and active alias ``职位``, ``resolve_property_slot(tx, "u-1", novel_id="novel-test", world_id="novel-test::W0", key="职位")`` resolves uniquely with ``match_source="active_alias"``; two slots sharing that alias return ``ambiguous``."""
    world_id = world_id or DEFAULT_WORLD_ID
    if property_uid:
        record = tx.run(
            "MATCH (n:Entity {uid: $uid})-[:HAS_HISTORY]->"
            "(h:PropHistory {property_uid: $property_uid}) "
            "WHERE h.novel_id = $novel_id AND h.entity_uid = $uid "
            "AND h.world_id = $world_id RETURN h",
            uid=uid,
            property_uid=property_uid,
            novel_id=novel_id,
            world_id=world_id,
        ).single()
        slot = _slot_payload(record)
        if slot:
            return {"status": "resolved", "match_source": "property_uid", "slot": slot}
        return {"status": "not_found", "match_source": "property_uid", "candidates": []}

    if not key:
        return {"status": "not_found", "match_source": "name", "candidates": []}

    records = list(tx.run(
        "MATCH (n:Entity {uid: $uid})-[:HAS_HISTORY]->(h:PropHistory) "
        "WHERE h.novel_id = $novel_id AND h.entity_uid = $uid "
        "AND h.world_id = $world_id "
        "AND (h.canonical_key = $key OR $key IN coalesce(h.active_aliases, [])) "
        "RETURN h ORDER BY h.canonical_key, h.property_uid",
        uid=uid,
        key=key,
        novel_id=novel_id,
        world_id=world_id,
    ))
    slots = [_slot_payload(record) for record in records]
    slots = [slot for slot in slots if slot]
    if len(slots) == 1:
        source = "canonical_key" if slots[0]["canonical_key"] == key else "active_alias"
        return {"status": "resolved", "match_source": source, "slot": slots[0]}
    candidates = [_public_candidate(slot) for slot in slots]
    if len(slots) > 1:
        return {"status": "ambiguous", "match_source": "name", "candidates": candidates}
    return {"status": "not_found", "match_source": "name", "candidates": []}


def list_property_slots(tx, uid: str, *, novel_id: str, world_id: str) -> list[dict]:
    """List every stable property slot for one entity/world tenant scope.

    Args:
        tx: Open caller-owned Neo4j transaction; this is a read and does not commit.
        uid: Entity UID owning the slots.
        novel_id: Tenant scope used to exclude another novel's history.
        world_id: World scope; an empty value uses the primary ``W0`` default.

    Returns:
        Canonical-key/property-UID ordered list of detached slot payloads, including aliases and value history; an entity with no slots returns ``[]``.

    Example:
        For test entity ``u-1`` with slot ``p-job`` (canonical ``职业``, alias ``职位``), listing its ``novel-test::W0`` slots returns that one slot for the proposal/inventory view."""
    records = tx.run(
        "MATCH (n:Entity {uid: $uid})-[:HAS_HISTORY]->(h:PropHistory) "
        "WHERE h.novel_id = $novel_id AND h.entity_uid = $uid "
        "AND h.world_id = $world_id "
        "RETURN h ORDER BY h.canonical_key, h.property_uid",
        uid=uid,
        novel_id=novel_id,
        world_id=world_id or DEFAULT_WORLD_ID,
    )
    return [_slot_payload(record) for record in records]


def _name_conflicts(
    tx,
    uid: str,
    *,
    novel_id: str,
    world_id: str,
    property_uid: str,
    name: str,
) -> list[dict]:
    """Find other slots in the same entity/world that already use a proposed name.

    Args:
        tx: Open caller-owned Neo4j transaction.
        uid: Entity whose other slots are checked.
        novel_id: Tenant scope for the check.
        world_id: Local world scope for the check.
        property_uid: Slot being renamed/aliased; this slot is excluded.
        name: Candidate canonical name or alias to check.

    Returns:
        List of public candidate mappings for other slots whose canonical key or active aliases equal ``name``; deprecated aliases do not conflict.

    Example:
        If ``p-job`` and ``p-role`` both actively use ``职位``, checking ``name="职位"`` for ``p-state`` returns both candidates so the write can fail closed."""
    records = tx.run(
        "MATCH (n:Entity {uid: $uid})-[:HAS_HISTORY]->(h:PropHistory) "
        "WHERE h.novel_id = $novel_id AND h.entity_uid = $uid "
        "AND h.world_id = $world_id AND h.property_uid <> $property_uid "
        "AND (h.canonical_key = $name OR $name IN coalesce(h.active_aliases, [])) "
        "RETURN h ORDER BY h.canonical_key, h.property_uid",
        uid=uid,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
        name=name,
    )
    return [_public_candidate(_slot_payload(record)) for record in records]


def add_property_alias(
    tx,
    uid: str,
    property_uid: str,
    alias: str,
    *,
    novel_id: str,
    world_id: str,
) -> dict:
    """Add a confirmed active alias without changing any property value version or story rank.

    Args:
        tx: Open caller-owned Neo4j transaction; the outer writer controls commit.
        uid: Entity UID owning the slot.
        property_uid: Exact stable slot ID.
        alias: Alternate name confirmed to identify this slot.
        novel_id: Tenant scope.
        world_id: Local world scope.

    Returns:
        A mapping with ``status`` and ``slot`` after a successful add (for example, ``{"status": "alias_added", "slot": {"property_uid": "p-job", "canonical_key": "职业", "active_aliases": ["职位"]}}``); ``status="skipped"`` when the alias is empty or already active; or ``status="ambiguous"`` with candidate slots when another property owns the name. A missing UID returns the ``not_found`` resolution mapping, including ``match_source`` and an empty ``candidates`` list.

    Example:
        Adding ``职位`` to ``p-job`` whose canonical key is ``职业`` in ``novel-test::W0`` returns ``alias_added`` and leaves ``ver``/``v1`` unchanged; if ``p-role`` already owns ``职位``, the operation returns ``ambiguous`` with both public candidates and performs no write."""
    resolved = resolve_property_slot(
        tx,
        uid,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
    )
    if resolved["status"] != "resolved":
        return resolved
    slot = resolved["slot"]
    if not alias or alias == slot["canonical_key"] or alias in slot["active_aliases"]:
        return {"status": "skipped", "slot": slot}
    conflicts = _name_conflicts(
        tx,
        uid,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
        name=alias,
    )
    if conflicts:
        return {"status": "ambiguous", "candidates": conflicts}
    tx.run(
        "MATCH (h:PropHistory {property_uid: $property_uid}) "
        "WHERE h.novel_id = $novel_id AND h.entity_uid = $uid "
        "AND h.world_id = $world_id "
        "SET h.active_aliases = coalesce(h.active_aliases, []) + $alias, "
        "h.deprecated_aliases = [a IN coalesce(h.deprecated_aliases, []) WHERE a <> $alias], "
        "h.updated_at = datetime()",
        property_uid=property_uid,
        novel_id=novel_id,
        uid=uid,
        world_id=world_id,
        alias=alias,
    )
    slot["active_aliases"].append(alias)
    slot["deprecated_aliases"] = [a for a in slot["deprecated_aliases"] if a != alias]
    return {"status": "alias_added", "slot": slot}


def rename_property_canonical(
    tx,
    uid: str,
    property_uid: str,
    new_key: str,
    *,
    novel_id: str,
    world_id: str,
    keep_old_as_alias: bool = True,
) -> dict:
    """Rename a slot's canonical key while keeping its UID and value history.

    Args:
        tx: Open caller-owned Neo4j transaction.
        uid: Entity owning the slot.
        property_uid: Exact stable slot UID; value versions remain attached to it.
        new_key: New canonical property name.
        novel_id: Tenant scope.
        world_id: Local world scope.
        keep_old_as_alias: Keep the prior canonical name active when true; otherwise move it to deprecated aliases.

    Returns:
        ``canonical_renamed`` with old key and updated slot; ``skipped`` for an empty/unchanged key; the resolution result if the UID is absent; or ``ambiguous`` with candidates if another slot already uses ``new_key``.

    Example:
        Renaming test slot ``p-job`` from ``职位`` to ``职业`` with ``keep_old_as_alias=True`` keeps ``p-job`` and ``v1`` intact while recording ``职位`` as an active alias."""
    resolved = resolve_property_slot(
        tx,
        uid,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
    )
    if resolved["status"] != "resolved":
        return resolved
    slot = resolved["slot"]
    old_key = slot["canonical_key"]
    if not new_key or new_key == old_key:
        return {"status": "skipped", "slot": slot}
    conflicts = _name_conflicts(
        tx,
        uid,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
        name=new_key,
    )
    if conflicts:
        return {"status": "ambiguous", "candidates": conflicts}
    active_aliases = [a for a in slot["active_aliases"] if a != new_key]
    deprecated_aliases = [a for a in slot["deprecated_aliases"] if a != new_key]
    if keep_old_as_alias and old_key and old_key not in active_aliases:
        active_aliases.append(old_key)
        deprecated_aliases = [a for a in deprecated_aliases if a != old_key]
    elif old_key and old_key not in deprecated_aliases:
        deprecated_aliases.append(old_key)
        active_aliases = [a for a in active_aliases if a != old_key]
    tx.run(
        "MATCH (h:PropHistory {property_uid: $property_uid}) "
        "WHERE h.novel_id = $novel_id AND h.entity_uid = $uid "
        "AND h.world_id = $world_id "
        "SET h.canonical_key = $new_key, h.active_aliases = $active_aliases, "
        "h.deprecated_aliases = $deprecated_aliases, h.updated_at = datetime()",
        property_uid=property_uid,
        novel_id=novel_id,
        uid=uid,
        world_id=world_id,
        new_key=new_key,
        active_aliases=active_aliases,
        deprecated_aliases=deprecated_aliases,
    )
    slot.update({
        "canonical_key": new_key,
        "active_aliases": active_aliases,
        "deprecated_aliases": deprecated_aliases,
    })
    return {"status": "canonical_renamed", "old_key": old_key, "slot": slot}


def deprecate_property_alias(
    tx,
    uid: str,
    property_uid: str,
    alias: str,
    *,
    novel_id: str,
    world_id: str,
) -> dict:
    """Move an active alias out of automatic slot resolution while retaining it for audit.

    Args:
        tx: Open caller-owned Neo4j transaction.
        uid: Entity owning the slot.
        property_uid: Exact stable slot UID.
        alias: Active alias to deprecate.
        novel_id: Tenant scope.
        world_id: Local world scope.

    Returns:
        ``alias_deprecated`` with updated slot when the alias was active; ``skipped`` if it was not active; otherwise propagates the exact UID-resolution result.

    Example:
        Deprecating ``职位`` on ``p-job`` retains it under ``deprecated_aliases`` so a later name lookup for ``职位`` no longer resolves automatically."""
    resolved = resolve_property_slot(
        tx,
        uid,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
    )
    if resolved["status"] != "resolved":
        return resolved
    slot = resolved["slot"]
    if alias not in slot["active_aliases"]:
        return {"status": "skipped", "slot": slot}
    active_aliases = [a for a in slot["active_aliases"] if a != alias]
    deprecated_aliases = list(slot["deprecated_aliases"])
    if alias not in deprecated_aliases:
        deprecated_aliases.append(alias)
    tx.run(
        "MATCH (h:PropHistory {property_uid: $property_uid}) "
        "WHERE h.novel_id = $novel_id AND h.entity_uid = $uid "
        "AND h.world_id = $world_id "
        "SET h.active_aliases = $active_aliases, "
        "h.deprecated_aliases = $deprecated_aliases, h.updated_at = datetime()",
        property_uid=property_uid,
        novel_id=novel_id,
        uid=uid,
        world_id=world_id,
        active_aliases=active_aliases,
        deprecated_aliases=deprecated_aliases,
    )
    slot.update({"active_aliases": active_aliases, "deprecated_aliases": deprecated_aliases})
    return {"status": "alias_deprecated", "slot": slot}


def _update_slot_result(
    status: str,
    key: str,
    property_uid: str,
    *,
    candidates: list[dict] | None = None,
) -> dict:
    """Wrap an early slot-resolution decision in the update pipeline's result envelope.

    Args:
        status: Terminal slot decision such as ``"unresolved"``, ``"ambiguous"``, or ``"deferred"``.
        key: Name requested by the write caller.
        property_uid: Explicit or previously resolved stable slot UID, or empty text.
        candidates: Public ambiguity candidates; defaults to an empty list.

    Returns:
        ``{"result": {"status", "requested_key", "property_uid", "candidates"}}`` so ``update_property`` can return before story-rank allocation.

    Example:
        ``_update_slot_result("ambiguous", "职位", "", candidates=[{"property_uid": "p-job", "canonical_key": "职业", "active_aliases": ["职位"]}])``
        packages the candidate list under ``result`` for the caller."""
    return {
        "result": {
            "status": status,
            "requested_key": key,
            "property_uid": property_uid,
            "candidates": candidates or [],
        }
    }


def _prepare_missing_update_slot(
    uid: str,
    key: str,
    *,
    novel_id: str,
    world_id: str,
    property_uid: str,
    create_new: bool,
    resolved: dict,
) -> dict:
    """Create an empty slot shell only when the caller explicitly allows a new identity.

    Args:
        uid: Entity UID that will own a newly generated slot.
        key: Requested canonical property name.
        novel_id: Tenant scope stored on the future history node.
        world_id: World scope stored on the future history node.
        property_uid: Explicit UID request; if present but unresolved, do not silently create another slot.
        create_new: Explicit authorization to create a slot for a missing name.
        resolved: Original not-found lookup result, including any candidate list.

    Returns:
        Update state with ``result=None`` and an empty version-0 slot when creation is allowed; otherwise an early ``unresolved`` result preserving candidates.

    Example:
        A missing ``性格`` key with ``property_uid=""`` and ``create_new=True`` gets a generated UID and empty history; the same miss with ``create_new=False`` returns ``unresolved`` without allocating a story rank."""
    if property_uid or not create_new or not key:
        return _update_slot_result(
            "unresolved",
            key,
            property_uid,
            candidates=resolved.get("candidates", []),
        )

    new_property_uid = generate_uid()
    return {
        "result": None,
        "resolved": resolved,
        "slot": {
            "property_uid": new_property_uid,
            "canonical_key": key,
            "active_aliases": [],
            "deprecated_aliases": [],
            "novel_id": novel_id,
            "entity_uid": uid,
            "world_id": world_id,
            "ver": 0,
            "history": {},
        },
        "property_uid": new_property_uid,
        "metadata_action": "",
        "metadata_details": {},
    }


def _prepare_existing_update_slot(
    tx,
    uid: str,
    key: str,
    *,
    novel_id: str,
    world_id: str,
    property_uid: str,
    resolution_action: str,
    keep_old_as_alias: bool,
    resolved: dict,
) -> dict:
    """Apply an explicit canonical rename or confirmed alias to an already-resolved slot.

    Args:
        tx: Open caller-owned Neo4j transaction for metadata writes.
        uid: Entity owning the resolved slot.
        key: Requested canonical/alias name.
        novel_id: Tenant scope.
        world_id: Local world scope.
        property_uid: Exact UID supplied by the caller; enables confirmed reuse behavior for a differing key.
        resolution_action: ``"rename_canonical"`` requests a rename; other actions can add the requested key as alias when an explicit UID confirms reuse.
        keep_old_as_alias: Rename policy for the former canonical key.
        resolved: Successful ``resolve_property_slot`` result.

    Returns:
        Pipeline state with ``result=None``, stable slot UID, slot payload, metadata action/details; on name conflict returns early ``ambiguous`` and does not append a property version.

    Example:
        Reusing ``p-job`` for ``职位`` with an explicit UID adds that alias while preserving ``职业``; ``resolution_action="rename_canonical"`` instead changes the canonical key and optionally keeps the old one active."""
    slot = resolved["slot"]
    resolved_property_uid = slot["property_uid"]
    metadata_action = ""
    metadata_details: dict = {}

    if resolution_action == "rename_canonical" and key != slot["canonical_key"]:
        renamed = rename_property_canonical(
            tx,
            uid,
            resolved_property_uid,
            key,
            novel_id=novel_id,
            world_id=world_id,
            keep_old_as_alias=keep_old_as_alias,
        )
        if renamed["status"] == "ambiguous":
            return _update_slot_result(
                "ambiguous",
                key,
                resolved_property_uid,
                candidates=renamed.get("candidates", []),
            )
        slot = renamed.get("slot", slot)
        metadata_action = renamed["status"]
        metadata_details = {
            "old_canonical_key": renamed.get("old_key", ""),
            "new_canonical_key": slot.get("canonical_key", ""),
            "old_name_kept_as_alias": keep_old_as_alias,
        }
    elif property_uid and key and key != slot["canonical_key"]:
        if key not in slot["active_aliases"]:
            aliased = add_property_alias(
                tx,
                uid,
                resolved_property_uid,
                key,
                novel_id=novel_id,
                world_id=world_id,
            )
            if aliased["status"] == "ambiguous":
                return _update_slot_result(
                    "ambiguous",
                    key,
                    resolved_property_uid,
                    candidates=aliased.get("candidates", []),
                )
            slot = aliased.get("slot", slot)
            metadata_action = aliased["status"]
            if metadata_action == "alias_added":
                metadata_details = {"alias": key}

    return {
        "result": None,
        "resolved": resolved,
        "slot": slot,
        "property_uid": resolved_property_uid,
        "metadata_action": metadata_action,
        "metadata_details": metadata_details,
    }


def _resolve_update_slot(
    tx,
    uid: str,
    key: str,
    *,
    novel_id: str,
    world_id: str,
    property_uid: str,
    create_new: bool,
    resolution_action: str,
    keep_old_as_alias: bool,
) -> dict:
    """Resolve update identity and choose defer, create, ambiguity, or existing-slot metadata flow.

    Args:
        tx: Open caller-owned Neo4j transaction.
        uid: Entity being updated.
        key: Requested property name.
        novel_id: Tenant scope.
        world_id: Local world scope.
        property_uid: Optional exact stable-slot identity.
        create_new: Whether a missing name may create a slot.
        resolution_action: ``"defer"``, ``"rename_canonical"``, or confirmed reuse action selected by the caller.
        keep_old_as_alias: Rename behavior for the old canonical key.

    Returns:
        Early result envelope for defer/ambiguity; a new-slot state for authorized create; or existing-slot preparation state. It does not allocate value ranks.

    Example:
        ``resolution_action="defer"`` returns status ``deferred`` without querying; resolving alias ``职位`` that matches both ``p-job`` and ``p-role`` returns ``ambiguous`` before rank allocation."""
    if resolution_action == "defer":
        return _update_slot_result("deferred", key, property_uid)

    resolved = resolve_property_slot(
        tx,
        uid,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
        key=key,
    )
    if resolved["status"] == "ambiguous":
        return _update_slot_result(
            "ambiguous",
            key,
            property_uid,
            candidates=resolved.get("candidates", []),
        )
    if resolved["status"] == "not_found":
        return _prepare_missing_update_slot(
            uid,
            key,
            novel_id=novel_id,
            world_id=world_id,
            property_uid=property_uid,
            create_new=create_new,
            resolved=resolved,
        )
    return _prepare_existing_update_slot(
        tx,
        uid,
        key,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
        resolution_action=resolution_action,
        keep_old_as_alias=keep_old_as_alias,
        resolved=resolved,
    )


def _current_property_version(slot: dict) -> tuple[int, list | None]:
    """Read the latest version number and value array from a detached slot payload.

    Args:
        slot: Property payload with ``ver`` and ``history`` fields.

    Returns:
        ``(version, array)``; empty slots return ``(0, None)``. A populated slot returns the latest array shaped ``[reveal_chapter, story_from, story_until, world_id, *values]``.

    Example:
        A slot with ``ver=1`` and ``history["v1"]=["ch.00001", "0000001000000", "", "novel-test::W0", "设计师"]`` returns ``(1, that_array)``."""
    version = slot.get("ver", 0) or 0
    old_arr = slot.get("history", {}).get(f"v{version}") if version else None
    return version, old_arr


def _property_versions(slot: dict) -> list[dict]:
    """Return all stored versions in story order for Writer planning.

    ``vN`` is deliberately retained only as the physical storage index.  The
    returned ``version_uid`` is the selector that may safely cross a correction
    or an insertion.
    """
    return project_property_history(slot.get("history", {}))


def _next_storage_index(slot: dict) -> int:
    """Allocate a never-reused physical ``vN`` slot for one property history."""
    try:
        current = int(slot.get("ver", 0) or 0)
    except (TypeError, ValueError):
        current = 0
    return current + 1


def _version_array(
    record: dict,
    *,
    world_id: str,
    story_until: int | str = "",
    reveal_at: str | None = None,
    values: list | None = None,
) -> list:
    """Build the stable K4 property array from a projected version record."""
    end = story_until if story_until is not None else record.get("story_until", "")
    end_value = normalize_rank(int(end)) if end != "" else ""
    start = normalize_rank(int(record.get("story_from", 0)))
    reveal = normalize_chapter(
        record.get("reveal_at", "") if reveal_at is None else reveal_at
    )
    return [
        reveal,
        start,
        end_value,
        record.get("world_id") or world_id,
        *(list(record.get("values") or ()) if values is None else list(values)),
    ]


def _set_version_slot(
    tx,
    property_uid: str,
    storage_index: int,
    arr: list | None,
    *,
    version_uid: str = "",
    end_reveal: str = "",
    end_reveal_mode: str = "open",
    end_reveal_source_uid: str = "",
    explicit_end_reveal: str = "",
    explicit_end_rank: int | str = "",
) -> None:
    """Write one physical version slot without renumbering its siblings."""
    suffix = f"v{storage_index}"
    if arr is None:
        tx.run(
            f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
            f"SET h.{suffix} = null, h.{suffix}_uid = null, "
            f"h.{suffix}_end_reveal = null, h.{suffix}_end_reveal_mode = null, "
            f"h.{suffix}_end_reveal_source_uid = null, "
            f"h.{suffix}_explicit_end_reveal = null, "
            f"h.{suffix}_explicit_end_rank = null, h.updated_at = datetime()",
            property_uid=property_uid,
        )
        return
    tx.run(
        f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
        f"SET h.{suffix} = $arr, h.{suffix}_uid = $version_uid, "
        f"h.{suffix}_end_reveal = $end_reveal, "
        f"h.{suffix}_end_reveal_mode = $end_reveal_mode, "
        f"h.{suffix}_end_reveal_source_uid = $end_reveal_source_uid, "
        f"h.{suffix}_explicit_end_reveal = $explicit_end_reveal, "
        f"h.{suffix}_explicit_end_rank = $explicit_end_rank, "
        "h.updated_at = datetime()",
        property_uid=property_uid,
        arr=arr,
        version_uid=version_uid,
        end_reveal=normalize_chapter(end_reveal),
        end_reveal_mode=end_reveal_mode,
        end_reveal_source_uid=end_reveal_source_uid,
        explicit_end_reveal=normalize_chapter(explicit_end_reveal),
        explicit_end_rank=(
            normalize_rank(int(explicit_end_rank))
            if explicit_end_rank not in (None, "") else ""
        ),
    )


def _timeline_neighbor(records: list[dict], story_from: int) -> tuple[dict | None, dict | None]:
    """Return the nearest predecessor and successor around a requested rank."""
    predecessor = None
    successor = None
    for record in records:
        start = int(record["story_from"])
        if start < story_from:
            predecessor = record
        elif start > story_from:
            successor = record
            break
    return predecessor, successor


def _record_contains(record: dict, story_from: int) -> bool:
    """Return whether a story rank is inside one projected half-open interval."""
    start = int(record["story_from"])
    end = record.get("story_until", "")
    return start <= story_from and (end == "" or int(end) > story_from)


def _active_version(records: list[dict], frontier: int) -> dict | None:
    """Select the version holding at the world's current story frontier."""
    candidates = [record for record in records if _record_contains(record, frontier)]
    return max(candidates, key=lambda record: int(record["story_from"])) if candidates else None


def _persist_property_version(
    tx,
    uid: str,
    property_uid: str,
    slot: dict,
    version: int,
    old_arr: list | None,
    new_arr: list,
    *,
    novel_id: str,
    world_id: str,
    story_from: int,
) -> str:
    """Create the initial history node or append the next value version for a stable slot.

    Args:
        tx: Open caller-owned Neo4j transaction; the enclosing writer commits it.
        uid: Owning entity UID.
        property_uid: Stable property identity retained across names and values.
        slot: Metadata used to create a first PropHistory node.
        version: Current latest version number.
        old_arr: Latest array, or ``None`` for an unpersisted slot.
        new_arr: New temporal array in reveal/story/world/value order.
        novel_id: Tenant scope for a new history node.
        world_id: World scope for the history node/version.
        story_from: Rank used to close an open prior value interval.

    Returns:
        ``"created"`` when ``old_arr is None``; otherwise ``"updated"`` after closing an open old array and writing ``v{version + 1}``.

    Example:
        Creating 林弦's initial 职业 slot returns ``created`` with ``v1``; changing 设计师 to 小组组长 at rank ``2000000`` closes the open v1 story interval and returns ``updated`` with v2."""
    if old_arr is None:
        tx.run(
            "MATCH (n:Entity {uid: $uid}) "
            "CREATE (n)-[:HAS_HISTORY]->(h:PropHistory {"
            "property_uid: $property_uid, novel_id: $novel_id, entity_uid: $uid, "
            "world_id: $world_id, canonical_key: $canonical_key, "
            "active_aliases: $active_aliases, deprecated_aliases: $deprecated_aliases, "
            "ver: 1, v1: $arr, v1_end_reveal: $end_reveal, "
            "created_at: datetime(), updated_at: datetime()}) "
            "SET n.updated_at = datetime()",
            uid=uid,
            property_uid=property_uid,
            novel_id=novel_id,
            world_id=world_id,
            canonical_key=slot["canonical_key"],
            active_aliases=slot["active_aliases"],
            deprecated_aliases=slot["deprecated_aliases"],
            arr=new_arr,
            end_reveal="",
        )
        return "created"

    if old_arr[2] == "":
        # The replacement value's reveal chapter is the chapter in which the
        # graph first learned that the old value ended.  Keep this narrative
        # endpoint separate from the story interval carried in ``old_arr``.
        _invalidate_old_value(
            tx,
            property_uid,
            old_arr,
            story_from,
            end_reveal=new_arr[0],
        )
    _append_new_version(tx, property_uid, version, new_arr)
    return "updated"


def _unchanged_property(slot, key, values, version, metadata_action, metadata_details, resolved):
    """Report an unchanged value while preserving any applied slot metadata."""
    return {
        "status": "skipped",
        "property_uid": slot["property_uid"],
        "version_uid": version["version_uid"],
        "canonical_key": slot["canonical_key"],
        "requested_key": key,
        "resolution_action": metadata_action or resolved.get("match_source", ""),
        "metadata_details": metadata_details,
        "values": values,
        "story_from": version["story_from"],
        "story_until": version["story_until"],
    }


def update_property(
    tx,
    uid: str,
    key: str,
    new_values: list[str],
    reveal_at: str = "",
    story_from: int | None = None,
    world_id: str = "",
    temporal: dict | None = None,
    *,
    novel_id: str = "",
    property_uid: str = "",
    create_new: bool = False,
    resolution_action: str = "",
    keep_old_as_alias: bool = True,
    placement: StoryPlacement | None = None,
) -> dict:
    """Resolve a stable property slot and persist a value version in the caller's transaction.

    New slots require ``create_new=True``. Explicit ``property_uid`` confirms slot reuse; with a changed key the caller's resolution action determines whether it becomes an alias or a canonical rename. Ambiguity and unauthorized misses return before story-rank allocation.

    Args:
        tx: Open caller-owned Neo4j transaction; the outer graph writer owns commit/rollback.
        uid: Entity UID whose property changes.
        key: Requested canonical name or active alias.
        new_values: Property values for the new version, such as ``["小组组长"]``.
        reveal_at: Narrative chapter when the value is revealed; normalized before storage.
        story_from: Optional story rank; allocated from the world when omitted.
        world_id: Local world ID; empty values default to ``W0`` unless temporal metadata selects another world.
        temporal: Optional story-time placement instruction; past anchored writes use rank allocation around the anchor.
        novel_id: Tenant scope for all resolution and writes.
        property_uid: Optional exact slot UID.
        create_new: Explicit permission to create a slot after a name miss.
        resolution_action: Identity decision such as ``"keep_distinct"``, ``"reuse_existing"``, ``"rename_canonical"``, or ``"defer"``.
        keep_old_as_alias: Whether a canonical rename preserves the old key as active alias.

    Returns:
        Mapping with write status, stable slot ID, canonical/requested names, resolution metadata, value list, and story rank for created/updated writes. Skipped identical active values and unresolved/ambiguous outcomes return without a new rank/version.

    Example:
        For fixture entity ``u-1`` representing 林弦, ``update_property(tx, "u-1", "职业", ["小组组长"], "ch.00008", world_id="novel-test::W0", novel_id="novel-test", property_uid="p-job", resolution_action="reuse_existing")``
        appends a chapter-8 value version to slot ``p-job``; an ambiguous alias ``职位`` shared by two slots returns both candidates before calling ``next_rank``."""
    if not world_id:
        world_id = DEFAULT_WORLD_ID
    if temporal and temporal.get("world"):
        world_id = temporal["world"]
    placement = placement or ((temporal or {}).get("placement") if temporal else None)
    if placement is not None and story_from is not None:
        raise ValueError("story_from cannot be combined with placement")
    if placement is not None and not isinstance(placement, StoryPlacement):
        raise TypeError("placement must be a StoryPlacement")

    # Resolve identity and read every existing version under the same world
    # lock.  In particular, never close the physical latest ``vN`` merely
    # because it was written last: a historical insertion may be older than it.
    frontier = lock_world(tx, world_id)
    reveal_at = normalize_chapter(reveal_at)
    value_list = new_values if isinstance(new_values, list) else [new_values]
    state = _resolve_update_slot(
        tx,
        uid,
        key,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
        create_new=create_new,
        resolution_action=resolution_action,
        keep_old_as_alias=keep_old_as_alias,
    )
    if state["result"] is not None:
        return state["result"]

    resolved = state["resolved"]
    slot = state["slot"]
    property_uid = state["property_uid"]
    metadata_action = state["metadata_action"]
    metadata_details = state["metadata_details"]
    records = _property_versions(slot)
    sequential = (
        story_from is None and placement is None
        and (not temporal or temporal.get("mode") != "past")
    )
    active = _active_version(records, frontier) if sequential else None

    if active and active.get("values", []) == value_list:
        return _unchanged_property(
            slot, key, value_list, active, metadata_action, metadata_details, resolved,
        )

    if story_from is None:
        if placement is not None:
            story_from = rank_for_placement(
                tx, world_id, placement, novel_id=novel_id,
            )
        elif temporal and temporal.get("mode") == "past":
            story_from = assign_rank(tx, world_id, temporal)
        else:
            story_from = next_rank(tx, world_id)
    try:
        story_from = int(story_from)
    except (TypeError, ValueError) as exc:
        raise ValueError("story_from must be a non-negative integer rank") from exc
    if story_from < 0:
        raise ValueError("story_from must be a non-negative integer rank")

    predecessor, successor = _timeline_neighbor(records, story_from)
    same_start = next(
        (record for record in records if int(record["story_from"]) == story_from),
        None,
    )
    if same_start is not None:
        if same_start.get("values", []) == value_list:
            return _unchanged_property(
                slot, key, value_list, same_start, metadata_action, metadata_details, resolved,
            )
        return {
            "status": "same_start_conflict",
            "property_uid": property_uid,
            "version_uid": same_start.get("version_uid", ""),
            "canonical_key": slot["canonical_key"],
            "requested_key": key,
            "candidates": [same_start.get("version_uid", "")],
        }

    predecessor_end = predecessor.get("story_until", "") if predecessor else ""
    inside_predecessor = bool(
        predecessor
        and (predecessor_end == "" or story_from < int(predecessor_end))
    )
    if inside_predecessor and successor and predecessor_end == "":
        raise ValueError("property history has overlapping open and successor versions")

    split = inside_predecessor
    if split:
        new_story_until = predecessor_end
        new_end_reveal = predecessor.get("end_revealed_at", "")
        new_end_mode = predecessor.get("end_reveal_mode", "") or "explicit_end"
        new_end_source_uid = predecessor.get("end_reveal_source_uid", "")
    elif successor:
        new_story_until = successor["story_from"]
        new_end_reveal = successor.get("reveal_at", "")
        new_end_mode = "auto_from_successor"
        new_end_source_uid = successor.get("version_uid", "")
    else:
        new_story_until = ""
        new_end_reveal = ""
        new_end_mode = "open"
        new_end_source_uid = ""

    if new_story_until != "" and int(new_story_until) <= story_from:
        return {
            "status": "no_rank_gap",
            "property_uid": property_uid,
            "canonical_key": slot["canonical_key"],
            "requested_key": key,
            "story_from": story_from,
            "story_until": new_story_until,
        }

    if not sequential:
        observe_rank(tx, world_id, story_from)

    version_uid = generate_uid()
    new_storage_index = _next_storage_index(slot)
    new_record = {
        "version": new_storage_index,
        "version_uid": version_uid,
        "story_from": story_from,
        "story_until": new_story_until,
        "reveal_at": reveal_at,
        "values": value_list,
        "world_id": world_id,
    }

    if not records:
        tx.run(
            "MATCH (n:Entity {uid: $uid}) "
            "CREATE (n)-[:HAS_HISTORY]->(h:PropHistory {"
            "property_uid: $property_uid, novel_id: $novel_id, entity_uid: $uid, "
            "world_id: $world_id, canonical_key: $canonical_key, "
            "active_aliases: $active_aliases, deprecated_aliases: $deprecated_aliases, "
            "ver: 1, v1: $arr, v1_uid: $version_uid, "
            "v1_end_reveal: $end_reveal, v1_end_reveal_mode: $end_reveal_mode, "
            "v1_end_reveal_source_uid: $end_reveal_source_uid, "
            "v1_explicit_end_reveal: $explicit_end_reveal, "
            "v1_explicit_end_rank: $explicit_end_rank, "
            "created_at: datetime(), updated_at: datetime()}) "
            "SET n.updated_at = datetime()",
            uid=uid,
            property_uid=property_uid,
            novel_id=novel_id,
            world_id=world_id,
            canonical_key=slot["canonical_key"],
            active_aliases=slot["active_aliases"],
            deprecated_aliases=slot["deprecated_aliases"],
            arr=_version_array(new_record, world_id=world_id),
            version_uid=version_uid,
            end_reveal=new_end_reveal,
            end_reveal_mode=new_end_mode,
            end_reveal_source_uid=new_end_source_uid,
            explicit_end_reveal=(
                new_end_reveal if new_end_mode == "explicit_end" else ""
            ),
            explicit_end_rank=(
                new_story_until if new_end_mode == "explicit_end" else ""
            ),
        )
        status = "created"
    else:
        if split and predecessor is not None:
            predecessor_arr = _version_array(
                predecessor, world_id=world_id, story_until=story_from,
            )
            _set_version_slot(
                tx,
                property_uid,
                int(predecessor["version"]),
                predecessor_arr,
                version_uid=predecessor["version_uid"],
                end_reveal=reveal_at,
                end_reveal_mode="auto_from_successor",
                end_reveal_source_uid=version_uid,
                explicit_end_reveal=predecessor.get("explicit_end_reveal_at", "")
                or (
                    predecessor.get("end_revealed_at", "")
                    if predecessor.get("end_reveal_mode") == "explicit_end"
                    else ""
                ),
                explicit_end_rank=predecessor.get("explicit_end_story_until", "")
                or (
                    predecessor.get("story_until", "")
                    if predecessor.get("end_reveal_mode") == "explicit_end"
                    else ""
                ),
            )
        _set_version_slot(
            tx,
            property_uid,
            new_storage_index,
            _version_array(new_record, world_id=world_id),
            version_uid=version_uid,
            end_reveal=new_end_reveal,
            end_reveal_mode=new_end_mode,
            end_reveal_source_uid=new_end_source_uid,
            explicit_end_reveal=(
                new_end_reveal if new_end_mode == "explicit_end" else ""
            ),
            explicit_end_rank=(
                new_story_until if new_end_mode == "explicit_end" else ""
            ),
        )
        tx.run(
            "MATCH (h:PropHistory {property_uid: $property_uid}) "
            "SET h.ver = $ver, h.updated_at = datetime()",
            property_uid=property_uid,
            ver=new_storage_index,
        )
        status = "split" if split else "inserted_into_gap" if successor else "updated"

    return {
        "status": status,
        "property_uid": property_uid,
        "version_uid": version_uid,
        "canonical_key": slot["canonical_key"],
        "requested_key": key,
        "resolution_action": metadata_action or (
            "create_new" if not records else resolved.get("match_source", "")
        ),
        "metadata_details": metadata_details,
        "values": value_list,
        "version": new_storage_index,
        "valid_from": reveal_at,
        "story_from": story_from,
        "story_until": new_story_until,
        "end_revealed_at": new_end_reveal,
        "end_reveal_mode": new_end_mode,
        "end_reveal_source_uid": new_end_source_uid,
        "explicit_end_reveal_at": (
            new_end_reveal if new_end_mode == "explicit_end" else ""
        ),
        "explicit_end_story_until": (
            new_story_until if new_end_mode == "explicit_end" else ""
        ),
        "predecessor_version_uid": predecessor.get("version_uid", "") if predecessor else "",
        "successor_version_uid": successor.get("version_uid", "") if successor else "",
        "predecessor_story_until": story_from if split else "",
        "predecessor_end_revealed_at": reveal_at if split else "",
        "predecessor_end_reveal_mode": "auto_from_successor" if split else "",
        "predecessor_end_reveal_source_uid": version_uid if split else "",
        "predecessor_explicit_end_reveal_at": (
            predecessor.get("explicit_end_reveal_at", "") if split and predecessor else ""
        ),
        "predecessor_explicit_end_story_until": (
            predecessor.get("explicit_end_story_until", "") if split and predecessor else ""
        ),
    }


def _invalidate_old_value(
    tx,
    property_uid: str,
    old_arr: list,
    story_until: int,
    *,
    end_reveal: str = "",
):
    """Close the story-time interval on one prior value version.

    Args:
        tx: Open caller-owned Neo4j transaction.
        property_uid: Stable history node identity.
        old_arr: Previous value array ``[reveal, story_from, story_until, world, *values]``.
        story_until: Exclusive story rank at which the old value stops holding.
        end_reveal: Narrative chapter in which the writer learned that the
            value ended.  This is stored in the version sidecar
            ``h.vN_end_reveal`` rather than changing the value array shape.

    Returns:
        None. When a history node with a version exists, rewrites only that prior ``vN`` array with a normalized story end; it does not create a new version.

    Example:
        Closing 林弦's ``设计师`` value at rank ``2000000`` changes v1's third array element from ``""`` to ``"0000002000000"`` before v2 is appended."""
    rank_str = normalize_rank(story_until)
    invalidated_arr = [old_arr[0], old_arr[1], rank_str, old_arr[3]] + old_arr[K:]
    record = tx.run(
        "MATCH (h:PropHistory {property_uid: $property_uid}) RETURN h.ver AS ver",
        property_uid=property_uid,
    ).single()
    if record and record.get("ver"):
        version = record["ver"]
        tx.run(
            f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
            f"SET h.v{version} = $arr, h.v{version}_end_reveal = $end_reveal, "
            "h.updated_at = datetime()",
            property_uid=property_uid,
            arr=invalidated_arr,
            end_reveal=normalize_chapter(end_reveal),
        )


def _append_new_version(tx, property_uid: str, version: int, new_arr: list):
    """Write the next version array and advance the history node's version counter.

    Args:
        tx: Open caller-owned Neo4j transaction.
        property_uid: Stable slot identity.
        version: Current latest version number; the function writes ``version + 1``.
        new_arr: New reveal/story/world/value array.

    Returns:
        None. Sets ``h.v{version + 1}`` and ``h.ver`` together in one Cypher update.

    Example:
        Appending ``["ch.00008", "0000002000000", "", "novel-test::W0", "小组组长"]`` to ``p-job`` at version 1 stores ``v2`` and sets ``ver=2``."""
    new_version = version + 1
    tx.run(
        f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
        f"SET h.v{new_version} = $arr, h.v{new_version}_end_reveal = $end_reveal, "
        "h.ver = $new_version, h.updated_at = datetime()",
        property_uid=property_uid,
        arr=new_arr,
        end_reveal="",
        new_version=new_version,
    )


def invalidate_property(
    tx,
    uid: str,
    key: str,
    valid_until: str,
    story_until: int | None = None,
    *,
    world_id: str,
    novel_id: str = "",
    property_uid: str = "",
    placement: StoryPlacement | None = None,
    version_uid: str = "",
) -> dict:
    """End a selected version of one uniquely resolved property slot.

    Args:
        tx: Open caller-owned Neo4j transaction.
        uid: Entity owning the slot.
        key: Canonical/active alias used for resolution unless an exact UID is supplied.
        valid_until: Narrative chapter in which the writer learned that the
            version ended.  It is persisted in the version sidecar
            ``h.vN_end_reveal`` while the value array keeps its stable shape.
        story_until: Exclusive story-order rank. If omitted along with placement,
            the writer allocates a sequential rank for an open version.
        placement: Optional typed story placement used to allocate the end rank
            inside an anchored interval.  It is mutually exclusive with an
            explicit ``story_until`` and is bounded below by the version's
            existing ``story_from``.
        world_id: Required local world used to resolve the slot.
        novel_id: Tenant scope.
        property_uid: Optional exact stable slot UID.
        version_uid: Exact version selector. With a supplied end rank or
            placement, a historical version's inferred end can be replaced by
            explicit evidence at or before its successor's start.

    Returns:
        The outcome and stable identifiers. Repeat endings are skipped and
        historical values remain in PropHistory.

    Raises:
        ValueError: The requested end is at or before the selected start, or
            after the successor's start.

    Example:
        Ending 林弦's current ``职业`` version for ``p-job`` at story rank ``2000000`` returns ``invalidated``; the previous value remains available in history with its ``story_until`` bound."""
    frontier = lock_world(tx, world_id)
    resolved = resolve_property_slot(
        tx,
        uid,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
        key=key,
    )
    if resolved["status"] != "resolved":
        return {
            "status": "ambiguous" if resolved["status"] == "ambiguous" else "unresolved",
            "requested_key": key,
            "property_uid": property_uid,
            "candidates": resolved.get("candidates", []),
        }
    slot = resolved["slot"]
    records = _property_versions(slot)
    target = (
        next((record for record in records if record.get("version_uid") == version_uid), None)
        if version_uid
        else _active_version(records, frontier)
    )
    if target is None:
        return {
            "status": "version_not_found" if version_uid else "skipped",
            "property_uid": slot["property_uid"],
            "canonical_key": slot["canonical_key"],
            "requested_key": key,
            "version_uid": version_uid,
        }
    has_end_coordinate = story_until not in (None, "") or placement is not None
    inferred_end = target.get("end_reveal_mode") == "auto_from_successor"
    can_replace_inferred_end = version_uid and has_end_coordinate and inferred_end
    if target.get("story_until", "") != "" and not can_replace_inferred_end:
        return {
            "status": "skipped",
            "property_uid": slot["property_uid"],
            "canonical_key": slot["canonical_key"],
            "requested_key": key,
            "version_uid": version_uid or (target or {}).get("version_uid", ""),
        }
    version = int(target["version"])
    story_from = int(target["story_from"])
    successor = next(
        (record for record in records if int(record["story_from"]) > story_from),
        None,
    )

    if placement is not None:
        if not isinstance(placement, StoryPlacement):
            raise TypeError("placement must be a StoryPlacement")
        if story_until not in (None, ""):
            raise ValueError("story_until cannot be combined with placement")
        story_until = rank_for_placement(
            tx,
            world_id,
            placement,
            novel_id=novel_id,
            lower_bound=story_from,
        )
    elif story_until in (None, ""):
        story_until = next_rank(tx, world_id)
    else:
        try:
            story_until = int(story_until)
        except (TypeError, ValueError) as exc:
            raise ValueError("story_until must be an integer rank") from exc
        if story_until < 0:
            raise ValueError("story_until must be non-negative")

    if story_until <= story_from:
        raise ValueError(
            f"story_until {story_until} must be greater than story_from {story_from}"
        )
    if successor and int(story_until) > int(successor["story_from"]):
        raise ValueError(
            f"story_until {story_until} crosses successor story_from "
            f"{successor['story_from']}"
        )
    if has_end_coordinate:
        observe_rank(tx, world_id, story_until)
    rank_str = normalize_rank(story_until)
    old_arr = _version_array(target, world_id=world_id, story_until=story_until)
    invalidated_arr = [old_arr[0], old_arr[1], rank_str, old_arr[3]] + old_arr[K:]
    tx.run(
        f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
        f"SET h.v{version} = $arr, h.v{version}_end_reveal = $end_reveal, "
        f"h.v{version}_end_reveal_mode = 'explicit_end', "
        f"h.v{version}_end_reveal_source_uid = '', "
        f"h.v{version}_explicit_end_reveal = $end_reveal, "
        f"h.v{version}_explicit_end_rank = $end_rank, "
        "h.updated_at = datetime()",
        property_uid=slot["property_uid"],
        arr=invalidated_arr,
        end_reveal=normalize_chapter(valid_until),
        end_rank=rank_str,
    )
    return {
        "status": "invalidated",
        "property_uid": slot["property_uid"],
        "canonical_key": slot["canonical_key"],
        "requested_key": key,
        "version": version,
        "version_uid": target["version_uid"],
        "story_from": story_from,
        "story_until": story_until,
        "valid_until": normalize_chapter(valid_until),
        "end_revealed_at": normalize_chapter(valid_until),
    }
