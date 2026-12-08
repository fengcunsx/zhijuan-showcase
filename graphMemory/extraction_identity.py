"""Preserve assertion provenance when the Writer migrates graph identities."""

from copy import deepcopy
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphMemory.extraction import GraphSnapshot
    from graphMemory.models.change_records import EntitiesMerged


_ASSERTION_FIELDS = ("evidence", "status", "speaker", "addressee", "unverified", "text_status", "name_status")


def preserve_merge_assertions(
    before: "GraphSnapshot", after: "GraphSnapshot", receipts: list["EntitiesMerged"],
) -> "GraphSnapshot":
    """Carry existing citations across a merge without creating new references.

    Args:
        before: Same-transaction snapshot immediately before the Writer merge.
        after: Writer's structural result before assertion patches.
        receipts: Authoritative UID and version remappings from that Writer.

    Returns:
        A copied postimage containing the original assertions on migrated facts,
        property versions and identity aliases. No storage effect is performed.

    Raises:
        ValueError: Referenced versions cannot be mapped uniquely, citation JSON
            is invalid, or merged assertions have incompatible cognitive identity.
            The caller must roll back the enclosing chapter transaction.
    """
    result = deepcopy(after)
    for receipt in receipts:
        _preserve_facts(before, result, receipt)
        _preserve_properties(before, result, receipt)
        _preserve_identity_alias(before, result, receipt)
    return result


def _copy_assertion(source, target, source_prefix="", target_prefix=""):
    """Union references while retaining the identity of the asserted statement."""
    for field in _ASSERTION_FIELDS:
        old_key, new_key = source_prefix + field, target_prefix + field
        if old_key not in source:
            continue
        value = source[old_key]
        if new_key not in target or target[new_key] in (None, ""):
            target[new_key] = deepcopy(value)
        elif field == "evidence":
            old, new = json.loads(value or "[]"), json.loads(target[new_key] or "[]")
            if not isinstance(old, list) or not isinstance(new, list):
                raise ValueError("identity merge requires citation lists")
            for reference in old:
                if reference not in new:
                    new.append(reference)
            target[new_key] = json.dumps(new, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        elif field in {"text_status", "name_status"}:
            if "unverified" in {value, target[new_key]}:
                target[new_key] = "unverified"
        elif field == "unverified":
            target[new_key] = bool(value or target[new_key])
        elif value != target[new_key]:
            raise ValueError("identity merge cannot conflate different cognitive assertions")


def _preserve_facts(before, after, receipt):
    """Map edge annotations using the Writer's edge UID receipts."""
    for cell in before.values():
        if cell.kind != "fact":
            continue
        uid = receipt.edge_uid_remaps.get(cell.uid, cell.uid)
        target = after.get("fact:" + uid)
        if target is not None:
            _copy_assertion(cell.properties, target.properties)
            _copy_assertion(cell.properties, target.properties, "end_", "end_")


def _preserve_properties(before, after, receipt):
    """Map version sidecars by immutable version UID, with an exact-value fallback."""
    for cell in before.values():
        if cell.kind != "property":
            continue
        uid = receipt.property_uid_remaps.get(cell.uid, cell.uid)
        target = after.get("property:" + uid)
        if target is None:
            continue
        for version in range(1, int(cell.properties.get("ver", 0)) + 1):
            prefix = f"v{version}"
            if not any(prefix + separator + key in cell.properties
                       for separator in ("_", "_end_") for key in _ASSERTION_FIELDS):
                continue
            candidates = _version_targets(cell.properties, target.properties, prefix, receipt)
            if len(candidates) != 1:
                raise ValueError("identity merge cannot locate a cited property version")
            new_prefix = candidates[0]
            _copy_assertion(cell.properties, target.properties, prefix + "_", new_prefix + "_")
            _copy_assertion(cell.properties, target.properties, prefix + "_end_", new_prefix + "_end_")


def _version_targets(source, target, prefix, receipt):
    """Locate one migrated version without guessing between equal values."""
    identity = source.get(prefix + "_uid")
    expected = receipt.version_uid_remaps.get(identity, identity)
    names = [f"v{n}" for n in range(1, int(target.get("ver", 0)) + 1)]
    if expected:
        return [name for name in names if target.get(name + "_uid") == expected]
    original = source[prefix]
    return [name for name in names if target.get(name)
            and target[name][:2] + target[name][3:] == original[:2] + original[3:]]


def _preserve_identity_alias(before, after, receipt):
    """Use the absorbed name's existing provenance for its new identity alias."""
    source = before.get("entity:" + receipt.absorbed_uid)
    if source is None:
        return
    evidence = source.properties.get("origin_evidence") or source.properties.get("evidence")
    origin = {key: source.properties[key] for key in _ASSERTION_FIELDS if key in source.properties}
    if evidence:
        origin["evidence"] = evidence
    for cell in after.values():
        if cell.kind == "alias" and cell.owner == receipt.survivor_uid and cell.key not in before \
                and cell.properties.get("name") == source.properties.get("name"):
            _copy_assertion(origin, cell.properties)
