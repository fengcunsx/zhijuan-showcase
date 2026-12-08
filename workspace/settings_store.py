"""Typed access to authorial settings and the Graph-world Wiki projection.

The original Workspace layout keeps category Markdown in ``settings/*.md`` and
the world directory in ``settings/worlds.yaml``.  Newer workspaces may add
``settings/characters/<id>.md`` and ``settings/worlds/<world_id>.md``.  The
split files are optional overlays, so opening an old novel never requires a
migration and the directory/Graph identity remains separate from its prose.
"""

from dataclasses import dataclass
import re
from typing import Literal, Mapping

import yaml

from workspace.vfs import NovelVFS


_DOCUMENT_ID_RE = re.compile(r'^[^/\\<>:"|?*]+$')
_RESERVED_FILENAME_RE = re.compile(
    r"^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class SettingsDocumentRef:
    """One typed Markdown setting document discovered in a split directory.

    Attributes:
        kind: ``"character"`` or ``"world"``.
        item_id: Stable filename-derived ID.  A character ID is author-side;
            a world ID is the Graph ``world_id``.
        path: Workspace-relative virtual Markdown path.
        graph_uid: Optional Graph entity UID declared in character frontmatter.
        title: Optional human-facing title from frontmatter or the first H1.
    """

    kind: Literal["character", "world"]
    item_id: str
    path: str
    graph_uid: str | None = None
    title: str | None = None


class SettingsStore:
    """Manage worldbuilding category Markdown, category-index YAML, and world definitions.

    The store keeps authorial settings separate from graph-extracted facts; its world registry includes the stable ``W0`` identity for a single-world novel.

    Args:
        vfs: Novel-scoped VFS that owns this novel's settings Markdown and YAML files; pass the VFS held by its ``WorkspaceManager``.

    Example:
        The chapter context tool reads ``settings/characters.md`` through this store and marks it as authorial intent, so an Agent does not confuse planned setting with revealed graph facts."""

    def __init__(self, vfs: NovelVFS):
        """Bind settings category and world operations to the novel VFS.

        Args:
            vfs: Workspace VFS that resolves the novel's settings paths; reuse the same instance used by the chapter and memory stores.

        Returns:
            ``None``. The store uses the VFS for category/index/world files.

        Example:
            ``store = SettingsStore(vfs)`` reads the category index from ``settings/index.md`` and the world registry from ``settings/worlds.yaml``."""
        self._vfs = vfs

    # ── Category files ────────────────────────────────────────

    def list_categories(self) -> list[str]:
        """List category Markdown files other than the managed index.

        Returns:
            Sorted ``list[str]`` of filename stems. Files ``characters.md`` and ``places.md`` yield ``["characters", "places"]``; ``index.md`` is excluded.

        Example:
            Settings context loads ``list_categories()`` before selecting requested category files such as ``characters`` for chapter 12."""
        vpaths = self._vfs.list_dir("settings", "*.md")
        result: list[str] = []
        for vp in vpaths:
            stem = vp.rsplit("/", 1)[-1].replace(".md", "")
            if stem != "index":
                result.append(stem)
        return sorted(result)

    def read_category(self, category: str) -> str:
        """Read one settings category Markdown file.

        Args:
            category: Category filename stem, such as ``"characters"`` or ``"places"``.

        Returns:
            Complete category file body as ``str``.

        Example:
            ``read_category("characters")`` returns the author's character rules for the context window and remains distinct from graph-derived entity facts."""
        return self._vfs.read_text(self._vfs.settings_category_path(category))

    def write_category(self, category: str, content: str) -> None:
        """Replace one settings category Markdown file.

        Args:
            category: Category filename stem, such as ``"characters"`` or ``"places"``.
            content: Complete authorial category Markdown, such as ``"# 人物设定\\n\\n林越是旧城的巡夜人。"``.

        Returns:
            ``None`` after the file is written through the VFS.

        Example:
            An authorial edit to the character bible calls ``write_category("characters", content)``; the workspace context reader then serves the updated text as authorial intent."""
        self._vfs.write_text(self._vfs.settings_category_path(category), content)

    def delete_category(self, category: str) -> None:
        """Delete a category file if present and remove its index entry.

        Args:
            category: Category filename stem, such as ``"characters"`` or ``"places"``.

        Returns:
            ``None``. A missing file is tolerated and any matching index entry is removed.

        Example:
            Removing the obsolete ``places`` category deletes ``settings/places.md`` when present and prevents it from appearing in later settings indexes."""
        vpath = self._vfs.settings_category_path(category)
        if self._vfs.exists(vpath):
            abs_path = self._vfs.resolve(vpath)
            abs_path.unlink()
        self.remove_index_entry(category)

    # ── Index (YAML structured) ───────────────────────────────

    def read_index(self) -> list[dict]:
        """Read category-index entries, defaulting to an empty list when the index is empty.

        Returns:
            ``list[dict]`` entries conventionally containing ``name`` and ``description``; for example ``[{"name": "characters", "description": "人物设定"}]``.

        Example:
            After ``upsert_index_entry("characters", "人物设定")``, ``read_index()`` returns that category entry for the settings index view."""
        return self._vfs.read_yaml(self._vfs.settings_index_path()) or []

    def write_index(self, entries: list[dict]) -> None:
        """Replace the category index with the supplied entries.

        Args:
            entries: Category mappings containing ``name`` and ``description``, such as ``[{"name": "characters", "description": "主要人物身份与关系"}]``.

        Returns:
            ``None`` after writing ``settings/index.md`` as YAML.

        Example:
            When the author reorganizes category descriptions, ``write_index(entries)`` replaces the index while the separate category Markdown files retain their content."""
        self._vfs.write_yaml(self._vfs.settings_index_path(), entries)

    def upsert_index_entry(self, name: str, description: str) -> None:
        """Insert a category entry or replace the description for its existing name.

        Args:
            name: Category filename stem, such as ``"characters"``.
            description: Human-readable category description, such as ``"主要人物身份与关系"``.

        Returns:
            ``None``. Repeated upserts for ``characters`` leave one index entry with the latest description.

        Example:
            ``upsert_index_entry("characters", "主要人物与身份")`` updates the index description without creating a duplicate category row."""
        entries = self.read_index()
        for e in entries:
            if e.get("name") == name:
                e["description"] = description
                break
        else:
            entries.append({"name": name, "description": description})
        self.write_index(entries)

    def remove_index_entry(self, name: str) -> None:
        """Remove every category index entry whose name matches.

        Args:
            name: Category filename stem to remove, such as ``"places"``.

        Returns:
            ``None``. Category Markdown content is not deleted by this index-only helper.

        Example:
            ``remove_index_entry("places")`` removes that category from the index; use ``delete_category`` when the Markdown file should also be removed."""
        entries = self.read_index()
        entries = [e for e in entries if e.get("name") != name]
        self.write_index(entries)

    # ── Worlds ────────────────────────────────────────────────

    def read_worlds(self) -> list[dict]:
        """Read the stored world definitions, returning an empty list when unavailable.

        Returns:
            ``list[dict]`` of YAML world mappings. The single-world registry uses a record with ``world_id="W0"``; an empty/missing world registry returns ``[]``.

        Example:
            Chapter context calls ``read_worlds()`` to provide the active world identity; a single-line novel receives ``W0`` as its world scope."""
        vpath = self._vfs.worlds_path()
        if not self._vfs.exists(vpath):
            return []
        return self._vfs.read_yaml(vpath) or []

    def read_world_descriptions(self) -> dict[str, str]:
        """Read authorial world text keyed by the corresponding Graph world ID.

        A split ``settings/worlds/<world_id>.md`` file is the effective long
        description when present.  The legacy YAML ``description`` remains a
        fallback for an un-migrated world, while YAML continues to own world
        identity and structural fields.  Split files that have no YAML row are
        included as text only; Graph callers still decide whether the ID is a
        registered world.

        Returns:
            Descriptions present in Wiki, including explicitly empty ones.
            Graph registration and structural fields are outside this projection.
        """
        descriptions: dict[str, str] = {}
        for row in self.read_worlds():
            if not isinstance(row, Mapping):
                continue
            world_id = row.get("world_id", row.get("id"))
            if not isinstance(world_id, str) or not world_id:
                continue
            descriptions[world_id] = str(row.get("description") or "")

        for document in self.list_world_documents():
            # An existing split file is authoritative even when its content is
            # intentionally empty; do not fall back to stale YAML text.
            descriptions[document.item_id] = self._vfs.read_text(document.path)
        return descriptions

    # ── Split Markdown setting documents ─────────────────────

    def list_character_documents(self) -> list[SettingsDocumentRef]:
        """List per-character Markdown profiles in stable ID order.

        The filename stem is the stable author-side ID.  Optional YAML
        frontmatter may provide ``graph_uid`` and ``title`` but cannot change
        the ID, which prevents a display-name edit from changing identity.

        Returns:
            Sorted references.  A missing split directory returns ``[]`` and
            does not hide the legacy ``settings/characters.md`` category.

        Example:
            ``list_character_documents()`` returns a reference for
            ``settings/characters/shen-yan.md`` with ``item_id="shen-yan"``.
        """
        return self._list_split_documents(
            kind="character", directory=self._vfs.settings_characters_path()
        )

    def list_world_documents(self) -> list[SettingsDocumentRef]:
        """List per-world Markdown descriptions by Graph ``world_id``.

        Returns:
            Sorted references from ``settings/worlds/*.md``.  This is a Wiki
            text index only; it never registers an additional Graph world.

        Example:
            ``list_world_documents()`` finds ``settings/worlds/W1.md`` and
            returns it as ``SettingsDocumentRef(kind="world", item_id="W1", ...)``.
        """
        return self._list_split_documents(
            kind="world", directory=self._vfs.settings_world_documents_path()
        )

    def find_character_documents(self, selector: str) -> tuple[SettingsDocumentRef, ...]:
        """Resolve a stable character ID, title, or Graph UID to profiles.

        Args:
            selector: Stable filename ID, ``characters/<id>`` selector, exact
                frontmatter title, or optional ``graph_uid``.

        Returns:
            Zero or more matching references in deterministic ID order.  A
            caller can surface multiple matches instead of silently merging
            two same-named author profiles.

        Example:
            ``find_character_documents("characters/shen-yan")`` returns the
            profile whose stable ID is ``shen-yan``.
        """
        normalized = selector.strip()
        if normalized.startswith("characters/"):
            normalized = normalized[len("characters/"):]
        if normalized.startswith("character:"):
            normalized = normalized[len("character:"):]
        if normalized.endswith(".md"):
            normalized = normalized[:-3]
        if not normalized:
            return ()
        candidates = self.list_character_documents()
        exact = [item for item in candidates if item.item_id == normalized]
        if exact:
            return tuple(exact)
        folded = normalized.casefold()
        return tuple(
            item for item in candidates
            if (item.title and item.title.casefold() == folded)
            or (item.graph_uid and item.graph_uid == normalized)
        )

    def read_character_document(self, character_id: str) -> str:
        """Read a per-character profile by stable author-side ID.

        Raises:
            ValueError: If ``character_id`` is a path or unsafe filename.
            FileNotFoundError: If no split profile exists for the ID.
        """
        item_id = _validate_document_id(character_id, "character_id")
        return self._vfs.read_text(self._vfs.settings_character_path(item_id))

    def character_document_path(self, character_id: str) -> str:
        """Return the virtual path for a stable character profile ID."""
        item_id = _validate_document_id(character_id, "character_id")
        return self._vfs.settings_character_path(item_id)

    def write_character_document(self, character_id: str, content: str) -> None:
        """Atomically replace or create one per-character Markdown profile.

        The caller owns any Graph UID linkage in optional frontmatter.  This
        method does not create or mutate a Graph entity.
        """
        item_id = _validate_document_id(character_id, "character_id")
        self._vfs.write_text(self._vfs.settings_character_path(item_id), content)

    def has_world_document(self, world_id: str) -> bool:
        """Return whether a split long-description file exists for ``world_id``."""
        item_id = _validate_document_id(world_id, "world_id")
        return self._vfs.exists(self._vfs.settings_world_description_path(item_id))

    def read_world_document(self, world_id: str) -> str:
        """Read one split world description keyed by Graph ``world_id``."""
        item_id = _validate_document_id(world_id, "world_id")
        return self._vfs.read_text(self._vfs.settings_world_description_path(item_id))

    def world_document_path(self, world_id: str) -> str:
        """Return the virtual path for one Graph-world description."""
        item_id = _validate_document_id(world_id, "world_id")
        return self._vfs.settings_world_description_path(item_id)

    def write_world_document(self, world_id: str, content: str) -> None:
        """Atomically replace or create one split world long description.

        The file is an authorial Wiki projection only.  Graph registration,
        labels and branch structure remain owned by Graph; this method never
        appends a world row to ``worlds.yaml``.
        """
        item_id = _validate_document_id(world_id, "world_id")
        self._vfs.write_text(self._vfs.settings_world_description_path(item_id), content)

    def _list_split_documents(
        self, *, kind: Literal["character", "world"], directory: str
    ) -> list[SettingsDocumentRef]:
        """Build typed references for one split Markdown directory."""
        result: list[SettingsDocumentRef] = []
        for path in self._vfs.list_dir(directory, "*.md"):
            item_id = path.rsplit("/", 1)[-1][:-3]
            try:
                item_id = _validate_document_id(item_id, "item_id")
            except ValueError:
                # Ignore malformed file names in the index; ordinary VFS
                # readers can still report them explicitly when requested.
                continue
            text = self._vfs.read_text(path)
            metadata = _frontmatter_metadata(text)
            graph_uid = _optional_text(metadata.get("graph_uid"))
            title = _optional_text(metadata.get("title")) or _optional_text(metadata.get("name"))
            if title is None:
                title = _first_heading(text)
            result.append(SettingsDocumentRef(kind, item_id, path, graph_uid, title))
        return sorted(result, key=lambda item: item.item_id.casefold())

    def character_document_ref(self, character_id: str) -> SettingsDocumentRef | None:
        """Return one exact character profile reference, if it exists."""
        item_id = _validate_document_id(character_id, "character_id")
        return next(
            (item for item in self.list_character_documents() if item.item_id == item_id),
            None,
        )

    def sync_worlds(self, worlds: list) -> None:
        """Replace the persisted world registry from dataclass objects or mappings.

        Args:
            worlds: World dataclass objects or mappings; for a single-world novel, pass a ``WorldInfo`` for ``W0`` with label ``主世界``.

        Returns:
            ``None`` after serializing the supported world fields to ``settings/worlds.yaml``.

        Example:
            Importing a single-world novel calls ``sync_worlds([{"world_id": "W0", "label": "主世界", "description": "单线小说的主世界"}])`` so every later workspace read retains the explicit ``W0`` identity."""
        data = []
        for w in worlds:
            if hasattr(w, "__dict__"):
                data.append(_dataclass_world_to_dict(w))
            else:
                data.append(dict(w))
        self._vfs.write_yaml(self._vfs.worlds_path(), data)


def _dataclass_world_to_dict(w) -> dict:
    """Project one world dataclass onto fields supported by the Workspace YAML schema.

    Args:
        w: World definition dataclass, such as ``WorldInfo("W0", label="主世界", description="单线小说的主世界")``.

    Returns:
        ``dict`` containing supported persisted world fields; transient/non-schema dataclass fields are omitted.

    Example:
        ``_dataclass_world_to_dict(WorldInfo("W0", label="主世界", description="单线小说的主世界"))`` produces the mapping written into ``settings/worlds.yaml``."""
    return {
        "world_id": w.world_id,
        "label": w.label,
        "description": w.description,
        "progress": w.progress,
        "forked_from": w.forked_from,
        "fork_rank": w.fork_rank,
        "story_counter": w.story_counter,
    }


def _validate_document_id(value: str, name: str) -> str:
    """Validate one logical split-document ID without resolving a path.

    Args:
        value: Candidate filename stem.
        name: Field name used in the validation error.

    Returns:
        Trimmed, non-empty ID safe to append as one filename component.

    Raises:
        ValueError: If the value is not a single safe filename component.
    """
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    normalized = value.strip()
    if (
        not normalized
        or normalized in {".", ".."}
        or not _DOCUMENT_ID_RE.fullmatch(normalized)
        or _RESERVED_FILENAME_RE.match(normalized)
    ):
        raise ValueError(f"{name} must be one filename-safe logical identifier")
    return normalized


def _frontmatter_metadata(text: str) -> Mapping[str, object]:
    """Read optional YAML frontmatter without changing the Markdown body."""
    if not text.startswith("---"):
        return {}
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    try:
        end = next(index for index, line in enumerate(lines[1:], start=1) if line.strip() == "---")
    except StopIteration:
        return {}
    try:
        value = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError:
        return {}
    return value if isinstance(value, Mapping) else {}


def _optional_text(value: object) -> str | None:
    """Return a nonblank scalar as text, otherwise ``None``."""
    if isinstance(value, (str, int, float)):
        normalized = str(value).strip()
        return normalized or None
    return None


def _first_heading(text: str) -> str | None:
    """Return the first Markdown H1/H2 title when frontmatter has none."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
    return None
