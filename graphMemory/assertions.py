"""Small, read-only assertion projections; originals are joined outside graphMemory."""

import json
import re
from graphMemory.scope import storage_world_id
from graphMemory.utils.helpers import normalize_chapter
from graphMemory.middleware.fact_timeline import fact_metadata_at


def read_assertions(context, novel_id: str, identities: list[str], world_id: str = "W0", *, chapter: str | None = None) -> list[dict]:
    """Read only referenced identities and their owned assertion parts, within tenant.

    The caller owns the read transaction. Returned reference groups contain no
    prose and keep relationship ends and individual property versions separate.
    """
    if not identities:
        return []
    queries = [
        "MATCH (n:Entity {novel_id:$novel_id}) WHERE n.uid IN $identities RETURN 'entity' AS kind, n.uid AS uid, properties(n) AS props",
        "MATCH (e:Entity {novel_id:$novel_id})-[:HAS_ALIAS]->(n:Alias {novel_id:$novel_id}) WHERE e.uid IN $identities OR n.uid IN $identities RETURN 'alias' AS kind, n.uid AS uid, properties(n) AS props",
        "MATCH (e:Entity {novel_id:$novel_id})-[:HAS_HISTORY]->(n:PropHistory {novel_id:$novel_id}) WHERE n.world_id=$world_id AND (e.uid IN $identities OR n.property_uid IN $identities) RETURN 'property' AS kind, n.property_uid AS uid, properties(n) AS props",
        "MATCH (s:Entity {novel_id:$novel_id})-[r]->(t:Entity {novel_id:$novel_id}) WHERE r.novel_id=$novel_id AND r.world_id=$world_id AND (r.uid IN $identities OR s.uid IN $identities OR t.uid IN $identities) RETURN 'fact' AS kind, r.uid AS uid, properties(r) AS props",
    ]
    return [assertion for query in queries for row in context.run(query, novel_id=novel_id, identities=identities,
            world_id=storage_world_id(novel_id, world_id)).data()
            for assertion in project_assertions(row["kind"], row["uid"], row["props"], chapter=chapter)]


def project_assertions(kind: str, uid: str, props: dict, *, chapter: str | None = None) -> list[dict]:
    """Preserve statement-part cognition and exact references without text nodes."""
    rows = []
    cutoff = normalize_chapter(chapter) if chapter else ""
    if cutoff and not _visible_at(props.get("revealed_at") or props.get("valid_from"), cutoff):
        return rows
    prefixes = dict.fromkeys(
        key[:-len(suffix)]
        for key, value in props.items() if value
        for suffix in ("status", "evidence")
        if key == suffix or (key.endswith("_" + suffix)
                             and re.fullmatch(r"(?:summary|end|origin|v\d+(?:_end)?)_" + suffix, key))
    )
    for prefix in prefixes:
        encoded = props.get(prefix + "evidence") or "[]"
        part = prefix.rstrip("_") or "statement"
        version = re.fullmatch(r"(v\d+)(?:_end)?_", prefix)
        value = props.get(version[1], []) if version else None
        if cutoff and value is not None and (not value or not _visible_at(value[0], cutoff)):
            continue
        if cutoff and part.endswith("end"):
            end_key = version[1] + "_end_reveal" if version else "valid_until"
            if not props.get(end_key) or not _visible_at(props[end_key], cutoff):
                continue
        if cutoff and part == "summary" and any(
            not _visible_at(entry.split("\n", 1)[0], cutoff) for entry in props.get("profile_summaries") or ()
        ):
            continue
        row = {"uid": uid, "kind": kind, "part": part, "references": json.loads(encoded),
               "status": props.get(prefix+"status", ""), "speaker": props.get(prefix+"speaker", ""),
               "addressee": props.get(prefix+"addressee", "")}
        if part in {"statement", "summary"}:
            row.update({key: props[key] for key in ("text_status", "name_status") if key in props})
        if part == "summary":
            row["text"] = props.get("summary", "")
        elif value is not None:
            row["values"], row["property_key"] = value[4:], props.get("canonical_key", "")
            row["version_uid"] = props.get(version[1] + "_uid", "")
            row["revealed_at"] = value[0] if value else ""
        elif part == "end":
            row["until"] = props.get("story_until", props.get("valid_until", ""))
        elif kind == "fact":
            _, description = fact_metadata_at(props.get("fact_metadata_history"), chapter=chapter,
                                              role=props.get("role", ""), description=props.get("description", ""))
            row["text"] = description
        elif not cutoff or kind == "alias":
            row["text"] = props.get("description", props.get("summary", props.get("name", "")))
        rows.append(row)
    return rows


def _visible_at(reveals, cutoff: str) -> bool:
    """An undated record follows existing graph visibility rules."""
    chapters = (reveals,) if isinstance(reveals, str) else (reveals or ())
    known = [normalize_chapter(value) for value in chapters if value]
    return not known or any(value <= cutoff for value in known)
