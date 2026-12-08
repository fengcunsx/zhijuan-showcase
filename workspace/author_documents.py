"""Typed, compare-and-swap access to author-maintained Workspace documents.

The graph and the Workspace have different ownership rules.  This module is a
small Workspace-side port for the authoring tools: callers identify a
settings category, a stable per-character profile, a registered world, or a
book/volume outline by a logical identifier and never supply a filesystem
path.  The underlying stores remain the owners of their serialization and
atomic writes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Literal, Mapping, Protocol

from workspace.dataclasses import OutlineNode
from workspace.outline_store import OutlineStore
from workspace.settings_store import SettingsStore


DocumentKind = Literal["settings", "character", "world", "outline"]


class AuthorDocumentWorkspace(Protocol):
    """Narrow Workspace composition required by ``AuthorDocumentStore``.

    The protocol deliberately exposes stores rather than ``WorkspaceManager``
    itself.  This keeps the authoring port independent from the broader
    Workspace coordinator and gives tests a small, explicit seam.
    """

    settings: SettingsStore
    outline: OutlineStore


@dataclass(frozen=True, slots=True)
class AuthorDocument:
    """A bounded logical author document read from Workspace.

    Attributes:
        kind: Logical source, one of ``settings``, ``character``, ``world`` or
            ``outline``.
        item_id: Stable logical selector, never a filesystem path.
        text: Editable author text for the selected document.
        revision: SHA-256 compare-and-swap token.  Category and split profile
            documents use their body; legacy YAML world descriptions retain
            the complete registry revision; split world documents use their
            own body; outline nodes use the complete outline source.
        metadata: Machine-safe descriptive fields such as title, status and
            world ID.  It never contains a local filesystem path.
    """

    kind: DocumentKind
    item_id: str
    text: str
    revision: str
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AuthorDocumentReceipt:
    """Result of one successful author-document compare-and-swap write.

    ``changed`` is false for an idempotent write where ``old_text`` and
    ``new_text`` are equal.  Both revisions are returned so a caller can
    update its context without re-reading the document immediately.
    """

    kind: DocumentKind
    item_id: str
    revision_before: str
    revision_after: str
    changed: bool
    metadata: Mapping[str, object] = field(default_factory=dict)


class AuthorDocumentError(RuntimeError):
    """Base class for typed author-document failures."""


class AuthorDocumentNotFound(AuthorDocumentError, LookupError):
    """Raised when a logical document or registered world does not exist."""

    def __init__(self, kind: str, item_id: str) -> None:
        self.kind = kind
        self.item_id = item_id
        super().__init__(f"author document not found: kind={kind!r}, item_id={item_id!r}")


class AuthorDocumentValidationError(AuthorDocumentError, ValueError):
    """Raised when a kind, logical identifier or edit payload is invalid."""


class AuthorDocumentConflict(AuthorDocumentError):
    """Raised when the source changed after a document was read.

    The exception carries both tokens so an upper layer can explain the
    conflict and ask the model to re-read the bounded document.  No write is
    attempted when this exception is raised.
    """

    def __init__(
        self,
        kind: str,
        item_id: str,
        expected_revision: str,
        actual_revision: str,
        *,
        reason: str = "revision mismatch",
        expected_text: str | None = None,
        actual_text: str | None = None,
    ) -> None:
        self.kind = kind
        self.item_id = item_id
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        self.reason = reason
        self.expected_text = expected_text
        self.actual_text = actual_text
        super().__init__(
            f"author document conflict ({reason}): "
            f"kind={kind!r}, item_id={item_id!r}, "
            f"expected={expected_revision!r}, actual={actual_revision!r}"
        )


_LOGICAL_ID_RE = re.compile(r'^[^/\\<>:"|?*]+$')
_RESERVED_FILENAME_RE = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)", re.IGNORECASE)
_VOLUME_RE = re.compile(r"^volume:(\d+)$")


class AuthorDocumentStore:
    """Read and edit author-maintained settings, character profiles, worlds and outlines.

    Args:
        workspace: Object satisfying ``AuthorDocumentWorkspace``; production
            code passes its ``WorkspaceManager`` and tests may pass a small
            fake exposing only ``settings`` and ``outline`` stores.

    Invariants:
        - Logical IDs are validated before store access and cannot contain a
          path separator.
        - Every edit verifies both the expected source revision and the exact
          ``old_text`` returned by a prior read.
        - World writes replace only the selected description while preserving
          every other world row and field.  If a split Markdown description
          already exists, only that document is written; the YAML registry is
          not treated as a second active prose source.
        - Outline writes use ``OutlineStore.update_content`` so headings,
          chapter ranges, statuses and other volume nodes remain intact.
        - Underlying stores own atomic file replacement; this class owns only
          validation, compare-and-swap checks and the typed result.
    """

    def __init__(self, workspace: AuthorDocumentWorkspace) -> None:
        self._workspace = workspace

    def read(self, kind: DocumentKind, item_id: str) -> AuthorDocument:
        """Read one logical author document and its revision token.

        Args:
            kind: ``"settings"`` for a category, ``"character"`` for a
                stable per-character profile, ``"world"`` for a world
                description, or ``"outline"`` for ``"book"``/``"volume:N"``.
            item_id: Logical identifier for the selected kind; it is never
                interpreted as a filesystem path.

        Returns:
            A typed document containing bounded text and machine-safe metadata.

        Raises:
            AuthorDocumentValidationError: If ``kind`` or ``item_id`` is not
                an allowed selector.
            AuthorDocumentNotFound: If the selected file or outline node does
                not exist.  A missing world row is returned as an empty
                bootstrap document; the host is responsible for checking that
                its ID is a registered world before allowing a write.
        """
        normalized_kind = self._validate_kind(kind)
        normalized_item = self._validate_item(normalized_kind, item_id)

        if normalized_kind == "settings":
            return self._read_settings(normalized_item)
        if normalized_kind == "character":
            return self._read_character(normalized_item)
        if normalized_kind == "world":
            return self._read_world(normalized_item)
        return self._read_outline(normalized_item)

    def edit(
        self,
        kind: DocumentKind,
        item_id: str,
        expected_revision: str,
        old_text: str,
        new_text: str,
    ) -> AuthorDocumentReceipt:
        """Replace one author document after exact compare-and-swap checks.

        Args:
            kind: Logical source passed to :meth:`read`.
            item_id: Logical selector passed to :meth:`read`.
            expected_revision: Revision returned by the preceding read.
            old_text: Exact text returned by that read.  This second guard
                catches a caller using a mismatched cached payload even when
                the source revision token happens to be unchanged.
            new_text: Complete replacement body for the selected document.

        Returns:
            A receipt with before/after revisions and safe descriptive metadata.

        Raises:
            AuthorDocumentConflict: If the source revision or ``old_text`` no
                longer matches.  No underlying write occurs.
            AuthorDocumentValidationError: If payloads are not strings or the
                selector is invalid.
            AuthorDocumentNotFound: If the selected document disappeared.
        """
        normalized_kind = self._validate_kind(kind)
        normalized_item = self._validate_item(normalized_kind, item_id)
        self._validate_revision(expected_revision)
        self._validate_text(old_text, "old_text")
        self._validate_text(new_text, "new_text")

        current = self.read(normalized_kind, normalized_item)
        if current.revision != expected_revision:
            raise AuthorDocumentConflict(
                normalized_kind,
                normalized_item,
                expected_revision,
                current.revision,
            )
        if current.text != old_text:
            raise AuthorDocumentConflict(
                normalized_kind,
                normalized_item,
                expected_revision,
                current.revision,
                reason="old_text mismatch",
                expected_text=old_text,
                actual_text=current.text,
            )

        if old_text == new_text:
            return AuthorDocumentReceipt(
                normalized_kind,
                normalized_item,
                current.revision,
                current.revision,
                False,
                current.metadata,
            )

        self._write(normalized_kind, normalized_item, new_text)
        updated = self.read(normalized_kind, normalized_item)
        return AuthorDocumentReceipt(
            normalized_kind,
            normalized_item,
            current.revision,
            updated.revision,
            True,
            updated.metadata,
        )

    # ── Kind-specific reads/writes ───────────────────────────

    def _read_settings(self, category: str) -> AuthorDocument:
        try:
            text = self._workspace.settings.read_category(category)
        except FileNotFoundError:
            return AuthorDocument(
                "settings",
                category,
                "",
                _bootstrap_revision("settings", category),
                {
                    "document_type": "settings_category",
                    "category": category,
                    "bootstrap": True,
                },
            )
        return AuthorDocument(
            "settings",
            category,
            text,
            _text_revision(text),
            {"document_type": "settings_category", "category": category},
        )

    def _read_character(self, character_id: str) -> AuthorDocument:
        """Read one optional split character profile by stable filename ID."""
        settings = self._workspace.settings
        try:
            text = settings.read_character_document(character_id)
        except FileNotFoundError:
            return AuthorDocument(
                "character",
                character_id,
                "",
                _bootstrap_revision("character", character_id),
                {
                    "document_type": "character_profile",
                    "character_id": character_id,
                    "bootstrap": True,
                },
            )
        reference = settings.character_document_ref(character_id)
        metadata: dict[str, object] = {
            "document_type": "character_profile",
            "character_id": character_id,
        }
        if reference is not None:
            if reference.graph_uid is not None:
                metadata["graph_uid"] = reference.graph_uid
            if reference.title is not None:
                metadata["title"] = reference.title
            metadata["path"] = reference.path
        return AuthorDocument("character", character_id, text, _text_revision(text), metadata)

    def _read_world(self, world_id: str) -> AuthorDocument:
        settings = self._workspace.settings
        worlds = settings.read_worlds()
        row = _find_world_or_none(worlds, world_id)
        split_exists = settings.has_world_document(world_id)
        description = settings.read_world_document(world_id) if split_exists else None
        revision = _text_revision(description) if split_exists else _value_revision(worlds)
        if row is None:
            if split_exists:
                return AuthorDocument(
                    "world",
                    world_id,
                    description or "",
                    revision,
                    {
                        "document_type": "world_description",
                        "world_id": world_id,
                        "storage": "markdown",
                        "path": settings.world_document_path(world_id),
                    },
                )
            return AuthorDocument(
                "world",
                world_id,
                "",
                revision,
                {
                    "document_type": "world_description",
                    "world_id": world_id,
                    "bootstrap": True,
                },
            )
        if description is None:
            description = str(row.get("description") or "")
        label = row.get("label")
        metadata: dict[str, object] = {
            "document_type": "world_description",
            "world_id": world_id,
        }
        if label is not None:
            metadata["label"] = str(label)
        if split_exists:
            metadata["storage"] = "markdown"
            metadata["path"] = settings.world_document_path(world_id)
        else:
            metadata["storage"] = "worlds.yaml"
        return AuthorDocument("world", world_id, description, revision, metadata)

    def _read_outline(self, item_id: str) -> AuthorDocument:
        try:
            raw = self._workspace.outline.read_raw()
            node = _find_outline_node(self._workspace.outline, item_id)
        except FileNotFoundError as exc:
            raise AuthorDocumentNotFound("outline", item_id) from exc
        if node is None:
            raise AuthorDocumentNotFound("outline", item_id)

        metadata: dict[str, object] = {
            "document_type": "book_outline" if node.level == "book" else "volume_outline",
            "level": node.level,
            "title": node.title,
        }
        if node.level == "volume":
            metadata["volume"] = node.volume
            metadata["status"] = node.status
            if node.chapter_range is not None:
                metadata["chapter_start"] = node.chapter_range[0]
                metadata["chapter_end"] = node.chapter_range[1]
        return AuthorDocument("outline", item_id, node.content, _text_revision(raw), metadata)

    def _write(self, kind: DocumentKind, item_id: str, new_text: str) -> None:
        if kind == "settings":
            self._write_settings(item_id, new_text)
            return
        if kind == "character":
            self._workspace.settings.write_character_document(item_id, new_text)
            return
        if kind == "world":
            self._write_world(item_id, new_text)
            return
        level, volume = _outline_selector(item_id)
        self._workspace.outline.update_content(level, new_text, volume=volume)

    def _write_settings(self, category: str, text: str) -> None:
        settings = self._workspace.settings
        index = settings.read_index()
        indexed = any(entry.get("name", "").casefold() == category.casefold() for entry in index)
        settings.write_category(category, text)
        if not indexed:
            heading = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
            description = heading.group(1).strip()[:120] if heading else category
            settings.write_index([*index, {"name": category, "description": description}])

    def _write_world(self, world_id: str, description: str) -> None:
        """Write the effective long description once, through the Markdown store."""
        self._workspace.settings.write_world_document(world_id, description)

    # ── Validation ───────────────────────────────────────────

    @staticmethod
    def _validate_kind(kind: str) -> DocumentKind:
        if kind not in {"settings", "character", "world", "outline"}:
            raise AuthorDocumentValidationError(
                f"unsupported author document kind: {kind!r}"
            )
        return kind  # type: ignore[return-value]

    @staticmethod
    def _validate_item(kind: DocumentKind, item_id: str) -> str:
        if not isinstance(item_id, str) or not item_id.strip():
            raise AuthorDocumentValidationError("item_id must be a non-empty string")
        item_id = item_id.strip()
        if any(ord(char) < 32 for char in item_id):
            raise AuthorDocumentValidationError(
                f"{kind} item_id contains a control character"
            )
        if kind in {"settings", "character", "world"} and not _LOGICAL_ID_RE.fullmatch(item_id):
            raise AuthorDocumentValidationError(
                f"{kind} item_id must be one logical identifier, not a path"
            )
        if kind in {"settings", "character", "world"} and item_id in {".", ".."}:
            raise AuthorDocumentValidationError(
                f"{kind} item_id must be a logical identifier, not a directory marker"
            )
        if kind == "settings" and item_id.casefold() == "index":
            raise AuthorDocumentValidationError(
                "the managed settings index is not an author category"
            )
        if kind == "settings" and _RESERVED_FILENAME_RE.match(item_id):
            raise AuthorDocumentValidationError("settings item_id is a reserved filename")
        if kind == "character" and _RESERVED_FILENAME_RE.match(item_id):
            raise AuthorDocumentValidationError("character item_id is a reserved filename")
        if kind == "outline":
            if item_id == "book":
                return item_id
            match = _VOLUME_RE.fullmatch(item_id)
            if match is None or int(match.group(1)) < 1:
                raise AuthorDocumentValidationError(
                    "outline item_id must be 'book' or 'volume:<positive-int>'"
                )
        return item_id

    @staticmethod
    def _validate_revision(revision: str) -> None:
        if not isinstance(revision, str) or not revision:
            raise AuthorDocumentValidationError(
                "expected_revision must be the non-empty token returned by read"
            )

    @staticmethod
    def _validate_text(text: str, name: str) -> None:
        if not isinstance(text, str):
            raise AuthorDocumentValidationError(f"{name} must be a string")


def _find_world_or_none(worlds: list[dict], world_id: str) -> dict | None:
    """Find a unique world row, returning ``None`` for Workspace bootstrap."""
    if not isinstance(worlds, list):
        raise AuthorDocumentValidationError("world registry must contain a list")
    matches = [row for row in worlds if isinstance(row, dict) and _world_id(row) == world_id]
    if len(matches) > 1:
        raise AuthorDocumentValidationError(
            f"world registry contains duplicate world_id: {world_id!r}"
        )
    return matches[0] if matches else None


def _world_id(row: Mapping[str, object]) -> str | None:
    value = row.get("world_id", row.get("id"))
    return value if isinstance(value, str) and value else None


def _find_outline_node(outline: OutlineStore, item_id: str) -> OutlineNode | None:
    """Resolve ``book`` or ``volume:N`` without exposing parser internals."""
    level, volume = _outline_selector(item_id)
    if level == "book":
        return outline.get_book_outline()
    return outline.get_volume_outline(volume) if volume is not None else None


def _outline_selector(item_id: str) -> tuple[str, int | None]:
    if item_id == "book":
        return "book", None
    match = _VOLUME_RE.fullmatch(item_id)
    if match is None:
        raise AuthorDocumentValidationError(
            "outline item_id must be 'book' or 'volume:<positive-int>'"
        )
    return "volume", int(match.group(1))


def _text_revision(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _bootstrap_revision(kind: str, item_id: str) -> str:
    """Return a deterministic revision for a missing logical document."""
    return _text_revision(f"novelagi:author-document-bootstrap:{kind}:{item_id}")


def _value_revision(value: object) -> str:
    """Hash structured YAML content independent of serializer formatting."""
    material = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=lambda item: repr(item),
    )
    return _text_revision(material)
