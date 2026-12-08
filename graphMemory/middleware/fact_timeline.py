"""Reveal-ordered metadata revisions for a fact with a stable relationship UID."""

import json

from graphMemory.utils.helpers import normalize_chapter


def amend_fact_metadata(row, *, chapter: str, fields: dict[str, str]) -> tuple[str, str, str]:
    """Append the supplied fields and derive the latest view in reveal order.

    Args:
        row: Transaction-locked edge snapshot with its flat values and history.
        chapter: Normalized reveal chapter of the amendment.
        fields: Supplied role and/or description, including an explicit clear.

    Returns:
        Serialized history, current role and current description.
    """
    if row["history"]:
        revisions = json.loads(row["history"])
    else:
        revisions = [[
            "", {"role": row["role"] or "", "description": row["description"] or ""},
        ]]
    revisions.append([chapter, fields])
    revisions.sort(key=lambda item: item[0])
    encoded = json.dumps(revisions, ensure_ascii=False, separators=(",", ":"))
    role, description = fact_metadata_at(encoded, chapter=None)
    return encoded, role, description


def fact_metadata_at(
    history: str | None, *, chapter: str | None, role: str = "", description: str = "",
) -> tuple[str, str]:
    """Return effective metadata at an inclusive chapter cutoff.

    Unamended facts use the relationship fields. The revision list stores only
    supplied fields, so a later description edit cannot undo an earlier role edit.
    """
    if not history:
        return role or "", description or ""
    cutoff = normalize_chapter(chapter) if chapter else None
    current = {}
    for reveal, fields in json.loads(history):
        if cutoff and reveal > cutoff:
            break
        current.update(fields)
    return current.get("role", ""), current.get("description", "")
