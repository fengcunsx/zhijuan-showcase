"""Read-only, novel-scoped views for the memory side panels.

The web host presents committed memory through this module.  It deliberately
does not expose the Workspace VFS or a graph writer.  MainAgent remains the
conversation entry point and MemoryEdit remains the only repair path.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import PurePosixPath
from typing import Any, ContextManager, Iterator, Mapping, Protocol, Sequence, cast

from web_host.contracts import HostError
from workspace.extract_store import StoredChange


class GraphReader(Protocol):
    """Read-only graph operations needed by the entity side panel."""

    def list_worlds(self, *, novel_id: str) -> list[Mapping[str, Any]]: ...

    def recall(self, uid: str, *, novel_id: str, world_id: str) -> Mapping[str, Any]: ...


class GraphNameResolver(Protocol):
    """Optional batched name capability on a graph reader."""

    def resolve_entity_names(
        self,
        uids: Sequence[str],
        *,
        novel_id: str,
        world_id: str,
        chapter: str | None = None,
    ) -> Mapping[str, str]: ...


class GraphReaderFactory(Protocol):
    """Open a bounded context that yields a read-only ``GraphReader`` directly."""

    def __call__(self) -> ContextManager[GraphReader]: ...


class WorkspaceMemory:
    """Expose committed Change Log, Wiki documents, and graph entity snapshots.

    The instance is bound to one ``WorkspaceManager`` and one novel ID.  It has
    no mutation methods.  ``open_graph_reader`` is optional because the Change
    Log and Wiki side panels work without Neo4j.  When supplied, it must return
    a context manager yielding a graph ``MemoryReader`` directly.  The host
    composition owns the graph connection and its lifetime; this adapter never
    opens a driver or unwraps a session facade.

    Args:
        workspace: Novel-scoped ``WorkspaceManager``.  Its correction store is
            used for effective Change Log views and its VFS is used only through
            the published Wiki path allowlist.
        novel_id: Tenant ID used for correction filtering and graph reads.
        open_graph_reader: Factory for a short-lived read-only graph context.
    """

    # These are the authored, human-readable stores exposed by the Wiki side
    # panel.  Chapters, extracts, corrections, and drafts remain separate
    # surfaces or private implementation records.
    _STATIC_WIKI_PATHS = (
        ("memory/memory.md", "memory"),
        ("outline/outline.md", "outline"),
        ("outline/next_chapter_plan.md", "outline"),
        ("settings/index.md", "settings"),
        ("settings/worlds.yaml", "worlds"),
        ("foreshadowing/foreshadowing.yaml", "foreshadowing"),
        ("summaries/overview.md", "summary"),
    )
    _WIKI_DIRS = (
        ("memory/topics", "memory"),
        ("settings", "settings"),
        ("storylines", "storyline"),
        ("summaries/chapter", "summary"),
        ("summaries/volume", "summary"),
    )

    def __init__(self, workspace, novel_id: str,
                 open_graph_reader: GraphReaderFactory | None = None) -> None:
        """Bind read ports to a single novel and reject an empty tenant ID."""
        if not isinstance(novel_id, str) or not novel_id.strip():
            raise ValueError("novel_id is required")
        self.workspace = workspace
        self.novel_id = novel_id
        self._open_graph_reader = open_graph_reader

    def changes(self, chapter: int) -> dict[str, Any]:
        """Return the effective, human-readable Change Log for one chapter.

        Raw extract files remain immutable.  The correction store folds its
        committed corrections and novel-wide identity projections first.  The
        returned ``change_id`` is the stable extract envelope ID, including when
        the effective payload was projected onto a surviving entity UID.

        Raises:
            TypeError: ``chapter`` is not an integer.
            ValueError: ``chapter`` is not positive.
            FileNotFoundError: No extraction exists for the requested chapter.
        """
        chapter = _positive_chapter(chapter)
        stored = self.workspace.corrections.effective_stored(
            chapter, self.workspace.extracts, novel_id=self.novel_id,
        )
        # ``CorrectionStore`` selects corrections by novel, but raw extract
        # envelopes are still an input boundary.  Filter them again before
        # presentation so a malformed/shared extract can never leak another
        # novel's payload through this host-bound reader.
        stored = [
            item for item in stored
            if item.payload.get("novel_id") == self.novel_id
        ]
        names_by_entity: dict[tuple[str, str], str] = {}
        unresolved: set[tuple[str, str]] = set()
        for item in stored:
            payload = item.payload
            kind = str(payload.get("_type") or "")
            for entity in _change_entities(payload, str(payload.get("world_id") or ""), kind):
                key = (entity["uid"], entity["world_id"])
                if entity["name"]:
                    names_by_entity[key] = entity["name"]
                elif entity["world_id"]:
                    unresolved.add(key)
        self._resolve_entity_names(
            unresolved,
            names_by_entity,
            chapter=chapter,
        )
        return {
            "chapter": chapter,
            "changes": [self._change_view(item, names_by_entity) for item in stored],
        }

    def wiki_entries(self) -> dict[str, Any]:
        """List published Wiki documents without exposing private VFS paths."""
        entries = []
        for path, section in self._published_paths():
            if not self.workspace.vfs.exists(path):
                continue
            entries.append({
                "path": path,
                "title": _document_title(path, self.workspace.vfs.read_text(path)),
                "section": section,
            })
        entries.sort(key=lambda item: (item["section"], item["path"]))
        return {"entries": entries}

    def wiki_document(self, path: str) -> dict[str, Any]:
        """Read one allowlisted Wiki document.

        ``path`` must be an exact published virtual path.  Traversal, arbitrary
        workspace files, extracts, and correction records are rejected before
        the VFS is touched.
        """
        if not isinstance(path, str) or path not in dict(self._published_paths()):
            # An unlisted or traversal path is indistinguishable from a
            # document that is not published.  The host deliberately maps
            # this bounded lookup failure to HTTP 404 rather than exposing
            # workspace layout or returning an internal error.
            raise FileNotFoundError(path)
        section = dict(self._published_paths())[path]
        if not self.workspace.vfs.exists(path):
            raise FileNotFoundError(path)
        text = self.workspace.vfs.read_text(path)
        return {
            "path": path,
            "title": _document_title(path, text),
            "section": section,
            "text": text,
        }

    def entity(self, uid: str, world_id: str) -> dict[str, Any]:
        """Return a scoped graph snapshot for the entity side panel."""
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError("uid is required")
        if not isinstance(world_id, str) or not world_id.strip():
            raise ValueError("world_id is required")
        if self._open_graph_reader is None:
            raise HostError(503, "图谱读取服务未配置")
        try:
            with self._reader() as reader:
                worlds = reader.list_worlds(novel_id=self.novel_id)
                world_ids = {
                    str(item.get("world_id"))
                    for item in worlds
                    if isinstance(item, Mapping) and item.get("world_id")
                }
                if world_id not in world_ids:
                    raise FileNotFoundError(world_id)
                raw = reader.recall(
                    uid, novel_id=self.novel_id, world_id=world_id,
                )
        except FileNotFoundError:
            raise
        except HostError:
            raise
        except (KeyError, ValueError) as error:
            # MemoryReader uses ValueError for a UID absent from the selected
            # novel.  The web boundary maps this to a non-leaking 404.
            raise FileNotFoundError(uid) from error
        except Exception as error:
            # Driver/session failures are an unavailable dependency, not a
            # malformed UI selection.  Keep diagnostics behind HostError.
            raise HostError(503, "图谱读取服务不可用") from error
        entity = dict(raw.get("entity") or {})
        relations = []
        relation_groups = raw.get("relations") or {}
        for direction in ("outgoing", "incoming"):
            for edge in relation_groups.get(direction, ()) or ():
                relations.append({
                    "uid": str(edge.get("uid") or ""),
                    "name": str(edge.get("target" if direction == "outgoing" else "source") or ""),
                    "type": direction,
                    "relation": str(edge.get("relation") or ""),
                })
        return {
            "uid": str(entity.get("uid") or uid),
            "name": str(entity.get("name") or uid),
            "type": str(entity.get("type") or ""),
            "summary": str(entity.get("summary") or ""),
            "world_id": world_id,
            "properties": dict(entity.get("properties") or {}),
            "relations": relations,
        }

    def _resolve_entity_names(
        self,
        unresolved: set[tuple[str, str]],
        names_by_entity: dict[tuple[str, str], str],
        *,
        chapter: int,
    ) -> None:
        """Fill missing display names through one batched read per world.

        Change records commonly contain only endpoint UIDs for relationships;
        their canonical names may have been written in an earlier chapter.  A
        single ``recall`` per endpoint would turn an ordinary Change Log load
        into a Neo4j N+1 query.  The graph reader therefore exposes a narrow
        batch resolver.  Payload names remain authoritative, and any graph
        outage or missing endpoint leaves the compact reference unresolved
        instead of making the whole Change Log unavailable.
        """
        if not unresolved or self._open_graph_reader is None:
            return
        resolver_worlds: dict[str, list[str]] = {}
        for uid, world_id in sorted(unresolved):
            if world_id:
                resolver_worlds.setdefault(world_id, []).append(uid)
        if not resolver_worlds:
            return
        try:
            with self._reader() as reader:
                resolver = getattr(reader, "resolve_entity_names", None)
                if not callable(resolver):
                    return
                for world_id, uids in resolver_worlds.items():
                    try:
                        resolved = cast(Mapping[str, Any], resolver(
                            tuple(dict.fromkeys(uids)),
                            novel_id=self.novel_id,
                            world_id=world_id,
                            chapter=f"ch.{chapter:05d}",
                        ))
                    except TypeError:
                        # Keep test doubles and older injected readers useful
                        # while the production MemoryReader adopts the full
                        # chapter-aware contract.
                        resolved = cast(Mapping[str, Any], resolver(
                            tuple(dict.fromkeys(uids)),
                            novel_id=self.novel_id,
                            world_id=world_id,
                        ))
                    except Exception:
                        continue
                    for uid, name in (resolved or {}).items():
                        value = _short(name, 48)
                        if value:
                            names_by_entity[(str(uid), world_id)] = value
        except Exception:
            # Graph labels improve presentation only; Change Log itself is
            # still useful when Neo4j is unavailable during a web refresh.
            return

    def _change_view(
        self,
        item: StoredChange,
        names_by_entity: Mapping[tuple[str, str], str],
    ) -> dict[str, Any]:
        """Project one effective envelope onto the side-panel allowlist."""
        payload = item.payload
        kind = str(payload.get("_type") or "ChangeRecord")
        world_id = str(payload.get("world_id") or "")
        entities = _change_entities(payload, world_id, kind)
        for entity in entities:
            entity["name"] = entity["name"] or names_by_entity.get(
                (entity["uid"], entity["world_id"]), "",
            )
        return {
            "change_id": item.change_id,
            "kind": kind,
            "text": _change_text(kind, payload, entities),
            "world_id": world_id,
            "entities": entities,
            **({"cognition": cognition} if (cognition := _change_cognition(payload)) else {}),
        }

    def _published_paths(self) -> tuple[tuple[str, str], ...]:
        """Build the exact allowlist from published Workspace stores."""
        paths = list(self._STATIC_WIKI_PATHS)
        vfs = self.workspace.vfs
        for directory, section in self._WIKI_DIRS:
            for path in vfs.list_dir(directory, "*.md"):
                if path == "settings/index.md":
                    continue
                paths.append((path, section))
        return tuple(dict.fromkeys(paths))

    @contextmanager
    def _reader(self) -> Iterator[GraphReader]:
        """Yield the direct reader supplied by the injected context manager.

        The factory contract is intentionally narrow: composition passes
        ``GraphConnection.from_config().reader`` (or a test equivalent), whose
        context owns the Neo4j driver/session and yields ``MemoryReader``.
        Adapting a ``MemorySystem`` or session facade here would make resource
        ownership ambiguous and could accidentally expose write capabilities.
        """
        if self._open_graph_reader is None:
            raise HostError(503, "图谱读取服务未配置")
        with self._open_graph_reader() as reader:
            yield reader


def _change_cognition(payload: Mapping[str, Any]) -> list[dict[str, str]]:
    """Expose only safe, field-scoped cognition from an effective change."""
    rows: list[dict[str, str]] = []

    def add(part: str, value: Mapping[str, Any], prefix: str = "") -> None:
        status = value.get(prefix + "status")
        if status in ("narrated", "claimed", "inferred"):
            item = {"part": part, "status": str(status)}
            speaker = value.get(prefix + "speaker")
            if status == "claimed" and isinstance(speaker, str) and speaker:
                item["speaker"] = speaker[:100]
            if item not in rows:
                rows.append(item)

    kind = str(payload.get("_type") or "")
    uid = payload.get("uid") or payload.get("entity_uid")
    for cell in payload.get("graph_projection") or ():
        if not isinstance(cell, Mapping) or cell.get("deleted"):
            continue
        props = cell.get("properties") or {}
        if cell.get("kind") == "fact" and cell.get("uid") == uid:
            ending = kind == "EdgeInvalidated" and props.get("end_status")
            add("关系结束" if ending else "关系", props, "end_" if ending else "")
        elif cell.get("kind") == "entity" and cell.get("uid") == uid:
            if kind == "EntityCreated":
                add("事件" if props.get("type") == "事件" else "实体", props)
            if (kind == "EntityCreated" and props.get("summary")) or payload.get("summary_changed") or kind == "EntitySummaryChanged":
                add("简介", props, "summary_")
    for field in ("properties", "added_properties"):
        for prop in payload.get(field) or ():
            if isinstance(prop, Mapping):
                add(str(prop.get("key") or "属性")[:80], prop)
    if not rows and not payload.get("graph_projection"):
        assertion = payload.get("assertion") or {}
        add("变更", assertion)
    return rows


def _positive_chapter(value: Any) -> int:
    """Validate a one-based chapter number used at the HTTP boundary."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("chapter must be an integer")
    if value < 1:
        raise ValueError("chapter must be positive")
    return value


def _document_title(path: str, text: str) -> str:
    """Extract a concise Markdown title, falling back to the filename."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
    return {
        "memory/memory.md": "记忆笔记",
        "settings/index.md": "设定目录",
        "settings/worlds.yaml": "世界描述",
        "foreshadowing/foreshadowing.yaml": "伏笔",
        "summaries/overview.md": "全书摘要",
    }.get(path, PurePosixPath(path).stem)


def _change_entities(payload: Mapping[str, Any], world_id: str,
                     kind: str = "") -> list[dict[str, str]]:
    """Collect stable entity references without copying raw change payloads."""
    candidates = []
    if kind == "EntityNameChanged":
        candidates.append(("uid", "new_name"))
    elif kind in {"AliasSet", "AliasDeleted"}:
        candidates.append(("entity_uid", "entity_name"))
    elif kind.startswith("Entity"):
        candidates.append(("uid", "name"))
    candidates.extend((
        ("entity_uid", "entity_name"),
        ("source_uid", "source_name"), ("target_uid", "target_name"),
        ("survivor_uid", "survivor_name"), ("absorbed_uid", "absorbed_name"),
    ))
    result = []
    seen = set()
    for uid_key, name_key in candidates:
        uid = payload.get(uid_key)
        if not isinstance(uid, str) or not uid:
            continue
        if uid in seen:
            continue
        seen.add(uid)
        name = _text(payload.get(name_key))
        result.append({
            "uid": uid,
            "name": _short(name, 48) if name != uid else "",
            "world_id": world_id,
        })
    return result


def _change_text(kind: str, payload: Mapping[str, Any], entities: list[dict[str, str]]) -> str:
    """Describe the author's change while retaining identifiers only in references."""
    names = [entity["name"] or "未记录名称" for entity in entities]
    subject = names[0] if names else _short(payload.get("name"), 48) or "未记录名称"
    if kind == "EntityCreated":
        entity_type = _short(payload.get("type"), 12) or "实体"
        return f"新增{entity_type} · {subject}"
    if kind == "EntityUpdated":
        return _entity_update_text(payload, subject)
    if kind == "EntityNameChanged":
        old = _short(payload.get("old_name"), 48) or "原名"
        return f"改名 · {old} → {subject}"
    if kind == "EntityTypeChanged":
        new_type = _short(payload.get("new_type"), 12) or "类型已变更"
        return f"更新类型 · {subject} → {new_type}"
    if kind == "EntitiesMerged":
        return f"合并实体 · {' ← '.join(names)}" if names else "合并实体"
    if kind == "WikiMemoryChanged":
        operation = _wiki_operation(payload.get("operation"))
        entry = _short(payload.get("entry_id"), 32)
        return f"{operation} · {entry}" if entry else operation
    if kind in _EDGE_CHANGES:
        relation = _short(payload.get("relation"), 28) or "关系"
        source, target = (names + ["未记录名称", "未记录名称"])[:2]
        return f"{_EDGE_CHANGES[kind]} · {source} —{relation}— {target}"
    if kind in _PROPERTY_CHANGES:
        return _property_change_text(kind, payload, subject)
    if kind in {"AliasSet", "AliasDeleted"}:
        verb = "新增别名" if kind == "AliasSet" else "删除别名"
        alias = _short(payload.get("new_name") or payload.get("name"), 32)
        return f"{verb} · {subject} / {alias}" if alias and alias != subject else f"{verb} · {subject}"
    action = _OTHER_CHANGES.get(kind, "更新记忆")
    return f"{action} · {subject}" if subject != "未记录名称" else action


_EDGE_CHANGES = {
    "EdgeCreated": "新增关系",
    "EdgeUpdated": "更新关系",
    "EdgeInvalidated": "结束关系",
    "EdgeDeleted": "删除关系",
    "EdgeStoryChanged": "修订关系时间",
    "EdgeTimeChanged": "修订关系时间",
}

_PROPERTY_CHANGES = {
    "PropertySet": "设置属性",
    "PropertyDeleted": "删除属性",
    "PropertyRevealChanged": "修订属性揭示时间",
    "PropertyStoryChanged": "修订属性时间",
    "PropertyAliasAdded": "新增属性别名",
    "PropertyAliasDeprecated": "停用属性别名",
    "PropertyCanonicalRenamed": "属性改名",
}

_OTHER_CHANGES = {
    "EntitySummaryChanged": "更新摘要",
    "EntityStoryChanged": "修订实体时间",
    "EntityInvalidated": "停用实体",
    "EntityDeleted": "删除实体",
    "WorldCreated": "新增世界",
    "WorldUpdated": "更新世界",
}


def _text(value: Any, default: str = "") -> str:
    return str(value) if value not in (None, "") else default


def _short(value: Any, limit: int) -> str:
    """Bound a display value and prevent embedded whitespace from expanding a row."""
    text = " ".join(_text(value).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _entity_update_text(payload: Mapping[str, Any], subject: str) -> str:
    details = []
    for field in ("added_properties", "invalidated_properties"):
        items = payload.get(field)
        if not isinstance(items, (list, tuple)):
            continue
        for item in items:
            if isinstance(item, Mapping):
                key = _short(item.get("canonical_key") or item.get("key") or item.get("requested_key"), 20)
                if key and key not in details:
                    details.append(key)
    if payload.get("added_aliases"):
        details.append("别名")
    if payload.get("summary_changed"):
        details.append("摘要")
    if payload.get("story_interval_changed"):
        details.append("故事时间")
    if not details:
        return f"更新实体 · {subject}"
    suffix = "、".join(details[:3])
    if len(details) > 3:
        suffix += f"等 {len(details)} 项"
    return f"更新实体 · {subject} / {suffix}"


def _property_change_text(kind: str, payload: Mapping[str, Any], subject: str) -> str:
    key = _short(payload.get("canonical_key") or payload.get("requested_key") or payload.get("new_canonical_key"), 28)
    label = f"{subject} / {key or '属性'}"
    if kind == "PropertySet":
        values = payload.get("values")
        if isinstance(values, (list, tuple)):
            values = "、".join(_short(value, 22) for value in values[:2]) + ("等" if len(values) > 2 else "")
        value = _short(values, 45)
        if value:
            label = f"{label} → {value}"
    return f"{_PROPERTY_CHANGES[kind]} · {label}"


def _wiki_operation(value: Any) -> str:
    """Map persisted Wiki operations to labels visible in the author's log."""
    return {
        "foreshadow_added": "新增伏笔",
        "foreshadow_paid": "兑现伏笔",
        "foreshadow_abandoned": "放弃伏笔",
        "foreshadow_update": "修订伏笔",
        "storyline_advanced": "推进故事线",
        "storyline_update": "修订故事线",
        "memory_update": "修订记忆笔记",
        "topic_update": "修订记忆条目",
        "identity_reference_rebound": "同步实体引用",
    }.get(_text(value), "更新 Wiki")
