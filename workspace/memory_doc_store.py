"""Human-readable, bounded project memory for one novel Workspace.

``memory/memory.md`` keeps its existing machine-maintained frontmatter and a
small, always-loadable index.  Long entries live under ``memory/topics`` and
are read only on demand.  A managed block lets the store update memory entries
without overwriting prose maintained by humans or other agents.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Mapping, Sequence, cast

import frontmatter

from workspace.vfs import NovelVFS
from workspace.dataclasses import MemoryDocState


INDEX_MAX_BYTES = 25_000
INDEX_MAX_LINES = 200
INLINE_CONTENT_CHARS = 800
MAX_ENTRIES = 100

_START = "<!-- novelagi:project-memory:start -->"
_END = "<!-- novelagi:project-memory:end -->"
_ENTRY_PREFIX = "<!-- novelagi:memory-entry "
_ENTRY_RE = re.compile(r"^<!-- novelagi:memory-entry (\{.*\}) -->$")
_FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n.*?^---[ \t]*(?:\r?\n|\Z)", re.MULTILINE | re.DOTALL)
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_KINDS = frozenset({"preference", "decision", "open_thread", "reference"})


class MemoryRevisionConflict(ValueError):
    """Raised when a project-memory write uses a missing or stale revision.

    The revision covers the Markdown document body and existing managed topic files.
    A caller should read the index, retain its ``revision``, and retry from a fresh
    read if another writer changes memory first.

    Example:
        The chapter planner reads revision ``r1``; another process records a new
        chapter decision, producing ``r2``. An upsert attempted with ``r1`` raises
        ``MemoryRevisionConflict`` instead of overwriting that newer decision."""


class MemoryIndexLimit(ValueError):
    """Raised when structured memory would exceed a configured storage bound.

    The always-loaded ``memory/memory.md`` document is limited to 200 lines and
    25,000 UTF-8 bytes, and the registry holds at most 100 entries. Long or multiline
    entry content can live in a topic file, but the managed index itself must still
    fit the document bounds.

    Example:
        If a chapter summary is appended as a 101st active memory entry,
        ``upsert_entry`` raises ``MemoryIndexLimit``; the caller can consolidate old
        entries or forget an obsolete one before retrying."""


@dataclass(frozen=True)
class ProjectMemoryEntry:
    """Immutable, validated project-memory entry with provenance and optional topic storage.

    Entries of at most 800 characters without newlines appear in the managed index. Longer or multiline content is written under ``memory/topics`` and the index retains a summary. ``source`` records provenance; ``canonical_ref`` links to the authoritative Workspace or GraphMemory record.

    Attributes:
        entry_id: Stable 1–80 character ID used in the managed index and topic filename.
        kind: One of ``preference``, ``decision``, ``open_thread``, or ``reference``.
        content: Non-empty memory text, stored inline or in a topic file based on length and line breaks.
        source: Non-empty provenance mapping identifying the source, such as a chapter commit.
        updated_at: Non-blank update timestamp.
        canonical_ref: Optional URI or path to the authoritative record.
        topic_path: Store-assigned path for long content; callers normally leave this unset.

    Args:
        entry_id: Safe stable ID, for example ``chapter-12-old-key``.
        kind: Entry category, such as ``open_thread`` for an unresolved clue.
        content: Story memory text, such as ``林越在第12章发现旧宅钥匙，计划第24章揭示其用途。``.
        source: Non-empty provenance, such as ``{"type": "chapter_commit", "chapter": 12, "workspace": "tcjbf"}``.
        updated_at: Timestamp such as ``2026-10-08T10:30:00+08:00``.
        canonical_ref: Optional source-of-truth reference such as ``workspace://tcjbf/foreshadowing/f-key-12``.
        topic_path: Optional managed topic path; omit it when creating a new entry.

    Example:
        ``entry = ProjectMemoryEntry("chapter-12-old-key", "open_thread", "林越在第12章发现旧宅钥匙，计划第24章揭示其用途。", {"type": "chapter_commit", "chapter": 12, "workspace": "tcjbf"}, "2026-10-08T10:30:00+08:00", canonical_ref="workspace://tcjbf/foreshadowing/f-key-12")`` creates the record that the chapter planner can retrieve before drafting the payoff."""

    entry_id: str
    kind: str
    content: str
    source: Mapping[str, Any]
    updated_at: str
    canonical_ref: str | None = None
    topic_path: str | None = None

    def __post_init__(self) -> None:
        """Validate the identifier, kind, content, timestamp, and provenance mapping.

        Returns:
            None: Construction completes after all entry invariants pass; the method does
            not normalize or rewrite the supplied values.

        Raises:
            ValueError: If the ID is not a safe 1–80 character identifier, ``kind`` is
            unsupported, content or timestamp is blank, or ``source`` is not a
            non-empty mapping.

        Example:
            Constructing the chapter 12 open-thread entry with
            ``source={"type": "chapter_commit", "chapter": 12, "workspace": "tcjbf"}``
            succeeds. An entry with ``source={}`` raises ``ValueError`` because it loses
            the provenance needed to audit the remembered hook."""
        if not _SAFE_ID.fullmatch(self.entry_id):
            raise ValueError("entry_id must be a safe 1-80 character identifier")
        if self.kind not in _KINDS:
            raise ValueError(f"unsupported project-memory kind: {self.kind}")
        if not self.content.strip():
            raise ValueError("project-memory content is required")
        if not self.updated_at.strip():
            raise ValueError("updated_at is required")
        if not isinstance(self.source, Mapping) or not self.source:
            raise ValueError("a non-empty source reference is required")


class MemoryDocStore:
    """Maintain human-authored memory prose and a bounded structured index in one novel Workspace.

    The store updates a managed block in ``memory/memory.md`` and may place long entry bodies under ``memory/topics``. Replacing structured entries preserves unmanaged prose and unrelated frontmatter. ``read_index`` returns the revision token required by later compare-and-swap mutations.

    Args:
        vfs: Novel-scoped ``NovelVFS`` that owns the memory document and topic paths. Reuse the same VFS held by this novel's ``WorkspaceManager``.

    Example:
        ``store = MemoryDocStore(workspace.vfs)`` binds project-memory reads and chapter-commit updates to the same novel filesystem."""

    def __init__(self, vfs: NovelVFS):
        """Bind memory-document operations to one novel's Workspace VFS.

        Args:
            vfs (NovelVFS): VFS used for ``memory/memory.md`` and topic paths. In a
            ``WorkspaceManager`` flow, pass the same VFS used for chapter and memory
            operations so project memory stays novel-scoped.

        Returns:
            ``None``; Stores the supplied VFS for memory prose and topic paths; it does not load or mutate memory until a read/write method is called.

        Example:
            ``store = MemoryDocStore(vfs)`` binds the document store to the novel; ``store._vfs is vfs`` before a chapter-commit read or upsert."""
        self._vfs = vfs

    # ── Full text and machine state ─────────────────────────────

    def read(self) -> str:
        """Read the complete UTF-8 memory Markdown document, including frontmatter and human notes.

        Returns:
            str: Full ``memory/memory.md`` contents. For example, it may begin with
            frontmatter containing ``novel_title: tcjbf`` and continue with the managed
            project-memory block followed by human-authored notes.

        Example:
            After ``store = MemoryDocStore(vfs)``, ``document = store.read()`` reads the chapter-memory frontmatter, managed index, and author notes together; use ``read_index`` when the planner needs the bounded view."""
        return self._vfs.read_text(self._vfs.memory_path())

    def write(self, content: str) -> None:
        """Replace the complete memory Markdown document through the VFS.

        This low-level operation does not merge managed entries or preserve omitted
        content for the caller; callers replacing structured memory should use the
        entry APIs so the human-authored body and unrelated frontmatter are retained.

        Args:
            content: Complete frontmatter-plus-Markdown document, including human notes and any managed project-memory block.

        Returns:
            ``None`` after writing ``content`` to this novel's memory path.

        Example:
            ``document = "---\\nnovel_title: tcjbf\\n---\\n林越在第12章发现旧宅钥匙。\\n\\n# Project memory\\n\\n_No active project-memory entries._"``; ``store.write(document)`` replaces the complete file while preserving exactly the text supplied.
        """
        self._vfs.write_text(self._vfs.memory_path(), content)

    def editable_text(self, entry_id: str | None = None) -> str:
        """Read the exact source of the home document or a registered entry.

        Raises:
            KeyError: The entry is unknown. Entry IDs never act as file paths.
        """
        if entry_id is None:
            return self.read()
        return self._entry_for_edit(entry_id).content

    def _entry_for_edit(self, entry_id: str) -> ProjectMemoryEntry:
        entry = next((record for record in self.list_entries(load_topics=False)
                      if record.entry_id == entry_id), None)
        if entry is None:
            raise KeyError(entry_id)
        if entry.topic_path:
            return replace(entry, content=self._read_topic_path(entry.topic_path)["content"])
        return entry

    def plan_text_patches(self, patches: Sequence[Mapping[str, str]]) -> dict[str | None, str]:
        """Resolve digest-bound, unique, non-overlapping replacements without writing.

        All edits to a source are anchored in its same original revision. An
        approval cannot authorize positions created by another edit in the batch.

        Args:
            patches: Validated source IDs, digests and exact old/new text.

        Returns:
            New text per addressed source. None identifies the Wiki home.

        Raises:
            MemoryRevisionConflict: A source differs from the planned revision.
            ValueError: An anchor is missing, overlapping, ambiguous or protected.
            KeyError: A selected entry has disappeared.
        """
        sources: dict[str | None, str] = {}
        changes: dict[str | None, list[tuple[int, int, str]]] = {}
        for item in patches:
            entry_id = item.get("entry_id")
            if entry_id not in sources:
                sources[entry_id] = self.editable_text(entry_id)
            source = sources[entry_id]
            digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
            if digest != item["before_digest"].removeprefix("sha256:"):
                raise MemoryRevisionConflict("wiki content changed since patch planning")
            old_text = item["old_text"]
            start = source.find(old_text)
            if not old_text or start < 0:
                raise ValueError("wiki patch old_text is missing or no longer present")
            if source.find(old_text, start + 1) >= 0:
                raise ValueError("wiki patch old_text is ambiguous")
            changes.setdefault(entry_id, []).append((start, start + len(old_text), item["new_text"]))

        outputs: dict[str | None, str] = {}
        for entry_id, replacements in changes.items():
            source = sources[entry_id]
            result = source
            boundary = len(source)
            for start, end, new_text in sorted(replacements, reverse=True):
                if end > boundary:
                    raise ValueError("wiki patches overlap in the same source")
                result = result[:start] + new_text + result[end:]
                boundary = start
            if entry_id is None:
                self._validate_home_patch(source, result)
            else:
                replace(self._entry_for_edit(entry_id), content=result)
            outputs[entry_id] = result
        return outputs

    def apply_text_patches(self, patches: Sequence[Mapping[str, str]]) -> int:
        """Apply checked Wiki patches inside the caller's Workspace checkpoint.

        The repair service serializes mutations and owns Git commit/rollback.
        This method rechecks all file digests before the first write.

        Args:
            patches: Validated replacements approved together by the caller.

        Returns:
            Number of applied replacements.

        Raises:
            ValueError: The patch can no longer be applied to the approved text.
            KeyError: A selected entry no longer exists.
        """
        expected = self.revision()
        outputs = self.plan_text_patches(patches)
        self._require_revision(expected)
        if None in outputs:
            self.write(outputs.pop(None))
            expected = self.revision()
        for entry_id, content in outputs.items():
            assert entry_id is not None
            entry = replace(self._entry_for_edit(entry_id), content=content)
            result = self.upsert_entry(entry, expected_revision=expected)
            expected = result["revision"]
        return len(patches)

    def _validate_home_patch(self, source: str, result: str) -> None:
        original = frontmatter.loads(source)
        updated = frontmatter.loads(result)
        if (original.metadata != updated.metadata
                or _FRONTMATTER.findall(source) != _FRONTMATTER.findall(result)):
            raise ValueError("wiki home changes cannot edit or introduce frontmatter")
        if (self._managed_block(original.content) != self._managed_block(updated.content)
                or any(source.count(marker) != result.count(marker)
                       for marker in (_START, _END, _ENTRY_PREFIX))):
            raise ValueError("wiki home changes cannot edit the generated index; select its entry_id")
        self._require_file_bound(result)

    def revision(self) -> str:
        """Compute the SHA-256 revision for the memory body and existing topic-file contents.

        Args:
            None.

        Returns:
            Lowercase 64-character hexadecimal digest. It changes when the managed memory body, a referenced topic path, or that topic's contents change; the token is suitable for ``upsert_entry`` and ``forget_entry`` compare-and-swap checks.

        Example:
            ``expected_revision = store.revision()`` captures the current token before the chapter planner records a new decision."""
        _metadata, body = self._document_parts()
        material = [body]
        for entry in self.list_entries(load_topics=False):
            if entry.topic_path and self._vfs.exists(entry.topic_path):
                material.append(entry.topic_path)
                material.append(self._vfs.read_text(entry.topic_path))
        return hashlib.sha256("\n".join(material).encode("utf-8")).hexdigest()

    def read_state(self) -> MemoryDocState | None:
        """Parse recognized ``MemoryDocState`` fields from frontmatter when possible.

        Malformed, absent, or non-frontmatter documents return ``None``; unknown
        frontmatter keys are ignored. Parsing errors are intentionally contained here.

        Returns:
            MemoryDocState | None: Known state fields, or ``None`` if there is no usable
            state. For example, a chapter-12 memory document may yield
            ``MemoryDocState(novel_title="tcjbf", current_chapter=12)``.

        Example:
            ``state = store.read_state()`` lets chapter planning resume from the saved
            current chapter without parsing arbitrary memory prose."""
        try:
            raw = self.read()
            if not raw.startswith("---"):
                return None
            metadata = cast(Mapping[str, Any], frontmatter.loads(raw).metadata)
            allowed = {item.name for item in fields(MemoryDocState)}
            return MemoryDocState(**{key: value for key, value in metadata.items() if key in allowed})
        except Exception:
            return None

    def inject_state(self, state: MemoryDocState) -> None:
        """Merge ``MemoryDocState`` fields into frontmatter and preserve the document body.

        Existing frontmatter fields not represented by ``state`` remain intact; values
        in ``state`` replace corresponding keys. The method rewrites the complete
        frontmatter-plus-body document through ``write``.

        Args:
            state (MemoryDocState): Structured state to merge; e.g. ``MemoryDocState(novel_title="tcjbf", current_chapter=12)`` records the chapter boundary used by the Workspace flow.

        Returns:
            None: Saves the merged frontmatter while retaining the managed block and
            human-authored memory notes.

        Example:
            ``store.inject_state(MemoryDocState(current_chapter=12))`` updates the saved
            chapter number after chapter 12 commits without replacing memory prose."""
        metadata, body = self._document_parts()
        metadata.update(asdict(state))
        self.write(frontmatter.dumps(frontmatter.Post(body, **metadata)))

    # ── Bounded always-loaded project memory ────────────────────

    def read_index(self, *, max_lines: int = INDEX_MAX_LINES,
                   max_bytes: int = INDEX_MAX_BYTES) -> dict[str, Any]:
        """Build a revision-bound view of project-memory entries and human-authored notes within size limits.

        The revision covers the memory document body and topic files present when read. Pass the returned token to ``upsert_entry`` or ``forget_entry``; a stale token raises ``MemoryRevisionConflict`` rather than overwriting a concurrent writer.

        Args:
            max_lines: Maximum complete lines in the rendered index; must be from 1 through 200. The default is 200; use 80 for a compact chapter-planning context.
            max_bytes: Maximum UTF-8 bytes in the rendered index; must be from 256 through 25,000. The default is 25,000; use 8,000 to bound context sent to a chapter planner.

        Returns:
            Mapping with ``content`` (bounded index text), ``revision`` (SHA-256 hex token), ``entries`` (entry count), the selected limits, and ``truncated``. For example, two records can produce content containing ``[open_thread] chapter-12-old-key`` and ``[decision] chapter-12``, with ``entries=2`` and ``truncated=False`` when both fit.

        Raises:
            ValueError: If either requested limit is outside its supported range.

        Example:
            ``view = store.read_index(max_lines=80, max_bytes=8_000)``; pass ``view["revision"]`` unchanged when recording the chapter-12 key decision."""
        if not 1 <= max_lines <= INDEX_MAX_LINES:
            raise ValueError(f"max_lines must be between 1 and {INDEX_MAX_LINES}")
        if not 256 <= max_bytes <= INDEX_MAX_BYTES:
            raise ValueError(f"max_bytes must be between 256 and {INDEX_MAX_BYTES}")
        entries = self.list_entries(load_topics=False)
        _metadata, body = self._document_parts()
        text = self._index_text(body, entries)
        text, truncated = _bounded_utf8_lines(text, max_lines=max_lines, max_bytes=max_bytes)
        return {
            "content": text,
            "revision": self.revision(),
            "entries": len(entries),
            "max_lines": max_lines,
            "max_bytes": max_bytes,
            "truncated": truncated,
        }

    def list_entries(self, *, load_topics: bool = True) -> tuple[ProjectMemoryEntry, ...]:
        """Parse managed entry markers and optionally hydrate long-form topic content.

        Args:
            load_topics (bool): If true, replace each topic-backed summary with its full topic-file content; use ``False`` when the chapter planner needs only compact IDs and metadata.

        Returns:
            tuple[ProjectMemoryEntry, ...]: Immutable ordered tuple of parsed entries.
            For example, index-only loading may return
            ``(ProjectMemoryEntry("chapter-12-key", "open_thread", "Resolve the old-key hook before chapter 24; it was planted in chapter 12.", {"type": "chapter_commit", "chapter": 12, "workspace": "tcjbf"}, "2026-10-08T10:30:00+08:00", canonical_ref="workspace://tcjbf/foreshadowing/f-key-12", topic_path="memory/topics/chapter-12-key.md"),)``;
            with ``load_topics=True``, that entry's ``content`` contains the complete
            topic text instead of its summary.

        Example:
            ``entries = store.list_entries(load_topics=False)`` reads the compact entry
            metadata before the caller decides whether to open a topic file."""
        _metadata, body = self._document_parts()
        managed = self._managed_block(body)
        result: list[ProjectMemoryEntry] = []
        for line in managed.splitlines():
            match = _ENTRY_RE.fullmatch(line.strip())
            if match is None:
                continue
            payload = json.loads(match.group(1))
            topic_path = payload.get("topic_path")
            content = str(payload.get("content", payload.get("summary", "")))
            if topic_path and load_topics:
                content = self._read_topic_path(str(topic_path))["content"]
            result.append(ProjectMemoryEntry(
                entry_id=str(payload["entry_id"]),
                kind=str(payload["kind"]),
                content=content,
                source=dict(payload["source"]),
                updated_at=str(payload["updated_at"]),
                canonical_ref=payload.get("canonical_ref"),
                topic_path=topic_path,
            ))
        return tuple(result)

    def upsert_entry(self, entry: ProjectMemoryEntry, *, expected_revision: str) -> dict[str, Any]:
        """Create or replace one structured memory entry using a revision compare-and-swap.

        The caller must read the current revision first. Content longer than 800 characters or containing a newline is stored in a topic file. If the index write fails, a newly written topic is deleted or its prior contents are restored. When replacing an entry with a different storage mode, the previous topic is deleted only after the index write succeeds.

        Args:
            entry: Validated project-memory record, such as the chapter-12 open thread about the old key's chapter-24 payoff.
            expected_revision: Exact token from the preceding ``read_index`` or ``revision`` snapshot; stale tokens are rejected.

        Returns:
            Mapping with ``entry`` (serialized stored record), ``revision`` (new SHA-256 hex digest), and ``created``. The old-key record includes its stable ID, provenance, timestamp, canonical reference, and topic path when its content is multiline or long.

        Raises:
            MemoryRevisionConflict: If the supplied revision is missing or differs from the current document/topic snapshot.
            MemoryIndexLimit: If the entry count or rendered document bounds would be exceeded.

        Example:
            ``view = store.read_index()``; ``entry = ProjectMemoryEntry("chapter-12-old-key", "open_thread", "第12章林越发现旧宅钥匙。\\n第24章计划揭示钥匙用途。", {"type": "chapter_commit", "chapter": 12, "workspace": "tcjbf"}, "2026-10-08T10:30:00+08:00", canonical_ref="workspace://tcjbf/foreshadowing/f-key-12")``; ``result = store.upsert_entry(entry, expected_revision=view["revision"])`` stores the multiline clue in ``memory/topics/chapter-12-old-key.md`` and returns the new revision.
        """
        self._require_revision(expected_revision)
        entries = list(self.list_entries())
        existing = next((item for item in entries if item.entry_id == entry.entry_id), None)
        topic_path = self._topic_path(entry.entry_id) if self._needs_topic(entry.content) else None
        stored = ProjectMemoryEntry(
            entry_id=entry.entry_id,
            kind=entry.kind,
            content=entry.content,
            source=dict(entry.source),
            updated_at=entry.updated_at,
            canonical_ref=entry.canonical_ref,
            topic_path=topic_path,
        )
        if existing is None:
            if len(entries) >= MAX_ENTRIES:
                raise MemoryIndexLimit("project memory reached its entry limit; consolidate or forget entries")
            entries.append(stored)
        else:
            entries[entries.index(existing)] = stored

        self._validate_entries(entries)
        old_topic = None
        if topic_path and self._vfs.exists(topic_path):
            old_topic = self._vfs.read_text(topic_path)
        if topic_path:
            self._write_topic(stored)
        try:
            self._write_entries(entries)
        except Exception:
            if topic_path:
                if old_topic is None:
                    self._delete_topic(topic_path)
                else:
                    self._vfs.write_text(topic_path, old_topic)
            raise
        if existing and existing.topic_path and existing.topic_path != topic_path:
            self._delete_topic(existing.topic_path)
        return {
            "entry": _entry_json(stored),
            "revision": self.revision(),
            "created": existing is None,
        }

    def upsert_inline_entries(
        self, entries: Sequence[ProjectMemoryEntry], *, expected_revision: str,
    ) -> str:
        """Publish a group of short notebook entries in one index replacement.

        The caller holds the Workspace writer slot. Neither new topic files nor
        changes to existing topic-backed entries are part of this operation.

        Args:
            entries: Deduplicated in-memory records with concise one-line bodies.
            expected_revision: Exact notebook and topic-file revision read by the caller.

        Returns:
            The notebook revision after the atomic index replacement.

        Raises:
            MemoryRevisionConflict: The notebook changed before publication.
            MemoryIndexLimit: The resulting index would exceed its bounds.
            ValueError: An entry is duplicated, long, or backed by an existing topic.
        """
        self._require_revision(expected_revision)
        current = {entry.entry_id: entry for entry in self.list_entries()}
        seen: set[str] = set()
        for entry in entries:
            previous = current.get(entry.entry_id)
            if (entry.entry_id in seen or entry.topic_path
                    or (previous is not None and previous.topic_path)
                    or self._needs_topic(entry.content)):
                raise ValueError("batch edits require distinct inline memory entries")
            seen.add(entry.entry_id)
            current[entry.entry_id] = entry
        if len(current) > MAX_ENTRIES:
            raise MemoryIndexLimit("project memory reached its entry limit; consolidate or forget entries")
        next_entries = list(current.values())
        self._validate_entries(next_entries)
        self._require_revision(expected_revision)
        if entries:
            self._write_entries(next_entries)
        return self.revision()

    def forget_entry(self, entry_id: str, *, expected_revision: str) -> dict[str, Any]:
        """Remove one structured entry using a revision compare-and-swap and restore its topic if index writing fails.

        Args:
            entry_id: Existing stable ID, such as ``chapter-12-old-key`` for the unresolved clue.
            expected_revision: Exact SHA-256 token returned by the read_index snapshot the caller reviewed.

        Returns:
            Mapping with the removed ``entry_id``, ``status="forgotten"``, and the new revision digest after the index update.

        Raises:
            MemoryRevisionConflict: If the document or topic set changed after the caller's read.
            KeyError: If no entry has the supplied ID; nothing is removed.

        Example:
            After the Workspace foreshadowing registry becomes authoritative for the old-key clue, ``view = store.read_index(); result = store.forget_entry("chapter-12-old-key", expected_revision=view["revision"])`` removes the duplicate project-memory entry and its topic file."""
        self._require_revision(expected_revision)
        entries = list(self.list_entries())
        existing = next((item for item in entries if item.entry_id == entry_id), None)
        if existing is None:
            raise KeyError(entry_id)
        retained = [item for item in entries if item.entry_id != entry_id]
        self._validate_entries(retained)
        old_topic = None
        if existing.topic_path:
            old_topic = self._vfs.read_text(existing.topic_path)
            self._delete_topic(existing.topic_path)
        try:
            self._write_entries(retained)
        except Exception:
            if existing.topic_path and old_topic is not None:
                self._vfs.write_text(existing.topic_path, old_topic)
            raise
        return {"entry_id": entry_id, "status": "forgotten", "revision": self.revision()}

    def read_topic(self, entry_id: str, *, max_chars: int = 20_000) -> dict[str, Any]:
        """Read one topic-backed entry, truncating only the returned content and leaving the file unchanged.

        Args:
            entry_id: ID of an entry with a topic file, such as ``"chapter-12-old-key"``.
            max_chars: Returned content cap from 256 through 100,000 characters; defaults to 20,000. Use ``5_000`` when the chapter planner needs only the first part of a long decision record.

        Returns:
            Mapping containing ``entry_id``, ``kind``, provenance, timestamp, canonical reference, full topic path, returned ``content``, and ``truncated``. If content exceeds ``max_chars``, only the returned string is sliced and ``truncated`` is ``True``; stored text is unchanged.

        Raises:
            ValueError: If ``max_chars`` is outside 256–100,000.
            KeyError: If the entry is absent or has no topic file.

        Example:
            ``topic = store.read_topic("chapter-12-old-key", max_chars=5_000)`` opens the key's long-form record without hydrating every topic into the always-loaded index."""
        if not 256 <= max_chars <= 100_000:
            raise ValueError("max_chars must be between 256 and 100000")
        entry = next((item for item in self.list_entries(load_topics=False)
                      if item.entry_id == entry_id), None)
        if entry is None or not entry.topic_path:
            raise KeyError(entry_id)
        result = self._read_topic_path(entry.topic_path)
        content = result["content"]
        result["content"] = content[:max_chars]
        result["truncated"] = len(content) > max_chars
        return result

    # ── Managed Markdown representation ─────────────────────────

    def _document_parts(self) -> tuple[dict[str, Any], str]:
        """Split the complete document into parsed frontmatter metadata and Markdown body.

        If frontmatter parsing fails, the method treats the entire raw document as body
        and returns empty metadata so human text can still be preserved by later writes.

        Returns:
            tuple[dict[str, Any], str]: ``(metadata, body)``. For example, a document
            with ``novel_title: tcjbf`` frontmatter and human notes returns
            ``({"novel_title": "tcjbf"}, "Human note about the chapter 12 key")``.

        Example:
            ``metadata, body = store._document_parts()`` is the split used before
            ``inject_state`` merges the saved chapter number."""
        try:
            raw = self.read()
        except FileNotFoundError:
            return {}, ""
        try:
            post = frontmatter.loads(raw)
            return dict(post.metadata), post.content
        except Exception:
            return {}, raw

    @staticmethod
    def _managed_block(body: str) -> str:
        """Extract the text enclosed by both valid project-memory markers.

        Args:
            body: Markdown body that may place human notes before or after the managed region.

        Returns:
            Text between the first start marker and the following end marker, with outer newlines stripped. Returns an empty string when either marker is missing or the end marker precedes the start marker.

        Example:
            ``body = "Human note\\n<!-- novelagi:project-memory:start -->\\n- [open_thread] chapter-12-key: explain by chapter 24\\n<!-- novelagi:project-memory:end -->\\n"``; ``MemoryDocStore._managed_block(body)`` returns ``"- [open_thread] chapter-12-key: explain by chapter 24"``.
        """
        start = body.find(_START)
        end = body.find(_END)
        if start < 0 or end < start:
            return ""
        return body[start + len(_START):end].strip("\n")

    @staticmethod
    def _without_managed_block(body: str) -> str:
        """Remove a valid managed block while retaining surrounding human-authored body text.

        Args:
            body: Markdown body containing the managed project-memory markers and possibly notes written before or after them.

        Returns:
            The body outside a valid managed block, trimmed at its outer edges. If the markers are absent or invalid, returns the original body with trailing whitespace removed.

        Example:
            ``body = "Ask who owned the chapter-12 key.\\n<!-- novelagi:project-memory:start -->\\n# Project memory\\n<!-- novelagi:project-memory:end -->\\nReview this before chapter 24."``; ``MemoryDocStore._without_managed_block(body)`` returns ``"Ask who owned the chapter-12 key.\\n\\nReview this before chapter 24."``.
        """
        start = body.find(_START)
        end = body.find(_END)
        if start < 0 or end < start:
            return body.rstrip()
        return (body[:start] + body[end + len(_END):]).strip()

    def _write_entries(self, entries: list[ProjectMemoryEntry]) -> None:
        """Replace the managed block with the complete entry list after enforcing document bounds.

        The write preserves parsed frontmatter and body text outside the old managed block. It serializes the candidate document and checks the 200-line and 25,000-byte limits before writing through the VFS.

        Args:
            entries: Complete desired active entry set, not only changed records; for example, the chapter-12 key thread and its payoff decision both remain in this list.

        Returns:
            None. Writes the new complete Markdown document after rendering the managed block and validating its UTF-8 size.

        Raises:
            MemoryIndexLimit: If the serialized document exceeds either hard bound.

        Example:
            When an upsert adds the chapter-12 key thread, this helper writes the full active set and preserves the author's question about the old dock keeper outside the managed markers."""
        metadata, body = self._document_parts()
        block = self._render_managed(entries)
        custom = self._without_managed_block(body)
        next_body = (custom + "\n\n" if custom else "") + block
        serialized = frontmatter.dumps(frontmatter.Post(next_body, **metadata))
        self._require_file_bound(serialized)
        self.write(serialized)

    def _validate_entries(self, entries: list[ProjectMemoryEntry]) -> None:
        """Check the serialized document bound for a candidate complete entry set without writing.

        Args:
            entries: All active memory entries that would remain after an upsert or forget operation; for example, the chapter-12 open thread and the current chapter-boundary decision.

        Returns:
            None when the rendered document with preserved frontmatter and human notes fits within 200 lines and 25,000 UTF-8 bytes.

        Raises:
            MemoryIndexLimit: If the candidate document exceeds either bound.

        Example:
            Before deleting the chapter-12 topic file, forget_entry validates the retained entries; if the remaining index still exceeds the limit, this helper raises before any topic deletion."""
        metadata, body = self._document_parts()
        custom = self._without_managed_block(body)
        next_body = (custom + "\n\n" if custom else "") + self._render_managed(entries)
        self._require_file_bound(frontmatter.dumps(frontmatter.Post(next_body, **metadata)))

    @staticmethod
    def _require_file_bound(serialized: str) -> None:
        """Reject a complete serialized memory document above either hard storage bound.

        Args:
            serialized: Full frontmatter-plus-body candidate, including human notes and the bounded managed index.

        Returns:
            ``None`` when the document has no more than 200 lines and no more than 25,000 UTF-8 bytes.

        Raises:
            MemoryIndexLimit: If either serialized bound is exceeded.

        Example:
            ``document = "---\\nnovel_title: tcjbf\\n---\\n# Project memory\\n\\n_No active project-memory entries._"``; ``MemoryDocStore._require_file_bound(document)`` returns normally before the empty index is written.
        """
        if len(serialized.splitlines()) > INDEX_MAX_LINES or len(serialized.encode("utf-8")) > INDEX_MAX_BYTES:
            raise MemoryIndexLimit(
                "memory/memory.md exceeds 200 lines or 25KB; consolidate entries or move detail to topics"
            )

    @staticmethod
    def _render_managed(entries: list[ProjectMemoryEntry]) -> str:
        """Render machine-readable entry markers and their compact visible Markdown lines.

        Long-form entries keep a summary in the marker and point to their topic file; short entries keep their content directly in the marker. The block is delimited by the managed start and end comments.

        Args:
            entries: Ordered active ProjectMemoryEntry values, such as the chapter-12 decision followed by the unresolved old-key thread.

        Returns:
            Markdown block beginning with the project-memory start marker and heading, containing one machine marker and visible line per entry, and ending with the project-memory end marker. Topic-backed entries link to their topic path.

        Example:
            MemoryDocStore._render_managed([ProjectMemoryEntry("chapter-12-key", "open_thread", "Explain the old-key payoff by chapter 24.", {"type": "chapter_commit", "chapter": 12, "workspace": "tcjbf"}, "2026-10-08T10:30:00+08:00")]) renders the entry marker and visible open-thread line used by _write_entries."""
        lines = [_START, "# Project memory", ""]
        if not entries:
            lines.append("_No active project-memory entries._")
        for entry in entries:
            payload = _entry_json(entry)
            if entry.topic_path:
                payload.pop("content", None)
                payload["summary"] = _summary(entry.content)
            marker = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            lines.append(f"{_ENTRY_PREFIX}{marker} -->")
            value = _summary(entry.content)
            if entry.topic_path:
                relative = entry.topic_path.removeprefix("memory/")
                value = f"{value} ([details]({relative}))"
            if entry.canonical_ref:
                value += f" — canonical: `{entry.canonical_ref}`"
            lines.append(f"- **[{entry.kind}] {entry.entry_id}** — {value}")
        lines.extend(["", _END])
        return "\n".join(lines)

    @staticmethod
    def _visible_index(entries: tuple[ProjectMemoryEntry, ...] | list[ProjectMemoryEntry]) -> str:
        """Render a compact index without machine-readable marker comments.

        Args:
            entries: Ordered ProjectMemoryEntry values selected for the visible, size-bounded index.

        Returns:
            Markdown beginning with ``# Project memory``. Each entry has a visible kind, ID, and compact content line; topic-backed entries also show their details path and canonical references are retained. Empty input renders ``_No active project-memory entries._``.

        Example:
            MemoryDocStore._visible_index([ProjectMemoryEntry("chapter-12-key", "open_thread", "Resolve the old-key hook before chapter 24.", {"type": "chapter_commit", "chapter": 12, "workspace": "tcjbf"}, "2026-10-08T10:30:00+08:00")]) produces the chapter-planning line in read_index's bounded content."""
        lines = ["# Project memory", ""]
        if not entries:
            return "\n".join([*lines, "_No active project-memory entries._"])
        for entry in entries:
            value = _summary(entry.content)
            if entry.topic_path:
                value += f" (details: {entry.topic_path})"
            if entry.canonical_ref:
                value += f"; canonical: {entry.canonical_ref}"
            lines.append(f"- [{entry.kind}] {entry.entry_id}: {value}")
        return "\n".join(lines)

    @classmethod
    def _index_text(cls, body: str, entries) -> str:
        """Combine the visible index with human notes outside the managed block.

        Args:
            body: Existing Markdown body that may contain the managed block and author notes.
            entries: Ordered entries to render in the compact project index.

        Returns:
            Visible project index followed by ``# Additional memory notes`` and preserved custom text when such notes exist.

        Example:
            ``body = "Ask whether the chapter-12 key belonged to the old dock keeper.\\n<!-- novelagi:project-memory:start -->\\n# Project memory\\n<!-- novelagi:project-memory:end -->"``; ``entry = ProjectMemoryEntry("chapter-12-key", "open_thread", "Resolve by chapter 24.", {"type": "chapter_commit", "chapter": 12, "workspace": "tcjbf"}, "2026-10-08T10:30:00+08:00")``; ``MemoryDocStore._index_text(body, [entry])`` renders the entry and preserves the question under the additional-notes heading.
        """
        custom = cls._without_managed_block(body)
        managed = cls._visible_index(entries)
        return managed + ("\n\n# Additional memory notes\n\n" + custom if custom else "")

    @staticmethod
    def _needs_topic(content: str) -> bool:
        """Return whether entry content needs a separate long-form topic file.

        Content goes to a topic file when it exceeds 800 characters or contains at least one newline. Short, single-line memories remain inline in the index.

        Args:
            content: Candidate memory text, such as the chapter-12 key discovery followed by a planned chapter-24 payoff.

        Returns:
            ``True`` for multiline or over-800-character content; ``False`` for shorter single-line content.

        Example:
            ``content = "Chapter 12: 林越 finds the old key.\\nChapter 24: explain that it opens the dock archive."``; ``MemoryDocStore._needs_topic(content)`` returns ``True``, so ``upsert_entry`` assigns a topic path.
        """
        return len(content) > INLINE_CONTENT_CHARS or "\n" in content

    @staticmethod
    def _topic_path(entry_id: str) -> str:
        """Return the canonical workspace-relative topic path for a safe entry ID.

        Args:
            entry_id (str): Safe stable memory ID, such as ``"chapter-12-key"``.

        Returns:
            str: ``memory/topics/<entry_id>.md``; for the example,
            ``"memory/topics/chapter-12-key.md"``.

        Raises:
            ValueError: If the ID does not match the safe filename pattern.

        Example:
            ``path = MemoryDocStore._topic_path("chapter-12-key")`` gives the path that
            ``upsert_entry`` uses when the chapter note is long or multiline."""
        if not _SAFE_ID.fullmatch(entry_id):
            raise ValueError("unsafe topic entry_id")
        return f"memory/topics/{entry_id}.md"

    def _write_topic(self, entry: ProjectMemoryEntry) -> None:
        """Write an entry's full content and provenance to its managed topic Markdown file.

        Frontmatter stores identity, kind, source, timestamp, and canonical reference; the Markdown body stores the complete entry content. The path is the entry's assigned topic_path or the canonical path derived from its ID.

        Args:
            entry: Topic-backed ProjectMemoryEntry, normally assigned by upsert_entry because its content is multiline or longer than 800 characters.

        Returns:
            None. Writes the frontmatter and full text through the novel's VFS.

        Example:
            For the chapter-12 key history, upsert_entry calls this helper with a record whose topic_path is ``memory/topics/chapter-12-key.md`` before replacing the index marker with its summary."""
        metadata = {
            "entry_id": entry.entry_id,
            "kind": entry.kind,
            "source": dict(entry.source),
            "updated_at": entry.updated_at,
            "canonical_ref": entry.canonical_ref,
        }
        self._vfs.write_text(
            entry.topic_path or self._topic_path(entry.entry_id),
            frontmatter.dumps(frontmatter.Post(entry.content, **metadata)),
        )

    def _read_topic_path(self, topic_path: str) -> dict[str, Any]:
        """Validate a canonical topic path and parse its metadata and Markdown body.

        Args:
            topic_path: Exact managed path matching an entry ID, such as ``memory/topics/chapter-12-key.md``.

        Returns:
            Mapping with ``entry_id``, ``kind``, ``source``, ``updated_at``, ``canonical_ref``, complete ``content``, and the supplied workspace-relative ``path``.

        Raises:
            ValueError: If the path is not the canonical managed topic path for its safe ID.
            FileNotFoundError: If the canonical topic file does not exist in the VFS.

        Example:
            store._read_topic_path("memory/topics/chapter-12-key.md") is the lookup used by read_topic and by topic-hydrated list_entries."""
        if topic_path != self._topic_path(topic_path.rsplit("/", 1)[-1].removesuffix(".md")):
            raise ValueError("invalid project-memory topic path")
        post = frontmatter.loads(self._vfs.read_text(topic_path))
        source = cast(Mapping[str, Any], post.metadata.get("source", {}))
        return {
            "entry_id": str(post.metadata.get("entry_id", "")),
            "kind": str(post.metadata.get("kind", "")),
            "source": dict(source),
            "updated_at": str(post.metadata.get("updated_at", "")),
            "canonical_ref": post.metadata.get("canonical_ref"),
            "content": post.content,
            "path": topic_path,
        }

    def _delete_topic(self, topic_path: str) -> None:
        """Delete a managed topic file only when its resolved parent is the topic directory.

        A missing file is tolerated. The resolved target must be a direct child of ``memory/topics``; nested or escaped paths are rejected before unlinking.

        Args:
            topic_path: Canonical managed topic path, such as ``memory/topics/chapter-12-key.md``.

        Returns:
            None. Removes the topic file if it exists.

        Raises:
            ValueError: If the resolved file is not directly inside the managed topic directory.

        Example:
            After forget_entry removes the chapter-12 key entry from the index, it deletes ``memory/topics/chapter-12-key.md`` so no orphaned detail remains."""
        target = self._vfs.resolve(topic_path)
        expected_root = self._vfs.resolve("memory/topics")
        if target.parent != expected_root:
            raise ValueError("invalid project-memory topic path")
        target.unlink(missing_ok=True)

    def _require_revision(self, expected_revision: str) -> None:
        """Require a non-empty expected digest matching the current memory revision.

        The revision includes the current document body and contents of existing managed topic files, so changes to long-form memory also invalidate an earlier token.

        Args:
            expected_revision: SHA-256 revision returned by a prior read_index call; it must be the exact token the caller reviewed.

        Returns:
            None when the supplied digest equals the current revision.

        Raises:
            MemoryRevisionConflict: If the value is empty or differs from the current revision; the caller must re-read and reconcile before retrying.

        Example:
            store._require_revision(store.read_index()["revision"]) checks that no writer changed the chapter-memory index since the fresh snapshot."""
        current = self.revision()
        if not expected_revision or expected_revision != current:
            raise MemoryRevisionConflict(
                f"project memory revision is {current}, expected {expected_revision or '<missing>'}"
            )


def _entry_json(entry: ProjectMemoryEntry) -> dict[str, Any]:
    """Serialize a validated memory entry into the managed marker field mapping.

    Args:
        entry: Validated ProjectMemoryEntry; for example, the chapter-12 open-thread entry has a stable ID, chapter-commit provenance, and an optional topic path.

    Returns:
        Mapping with ``entry_id``, ``kind``, ``content``, ``source``, ``updated_at``, ``canonical_ref``, and ``topic_path``. For the key thread, the source remains ``{"type": "chapter_commit", "chapter": 12, "workspace": "tcjbf"}``.

    Example:
        _entry_json(ProjectMemoryEntry("chapter-12-key", "open_thread", "Resolve the old-key hook before chapter 24.", {"type": "chapter_commit", "chapter": 12, "workspace": "tcjbf"}, "2026-10-08T10:30:00+08:00")) creates the data encoded in the managed memory-entry marker."""
    return {
        "entry_id": entry.entry_id,
        "kind": entry.kind,
        "content": entry.content,
        "source": dict(entry.source),
        "updated_at": entry.updated_at,
        "canonical_ref": entry.canonical_ref,
        "topic_path": entry.topic_path,
    }


def _summary(content: str, limit: int = 240) -> str:
    """Collapse whitespace and shorten content for one visible memory-index line.

    Text within the limit is returned unchanged apart from whitespace normalization. Longer text is cut to ``limit - 1`` characters and ends with a Unicode ellipsis, so the output remains no longer than the limit.

    Args:
        content: Entry content, such as ``"第12章林越发现旧宅钥匙，计划第24章揭示用途。"``.
        limit: Maximum output characters; defaults to 240. Use ``80`` for a compact chapter-planning index line.

    Returns:
        Whitespace-collapsed string with length at most ``limit``. For an overlong old-key thread, the summary ends at character 79 plus ``…`` when ``limit=80``.

    Example:
        ``summary = _summary("第12章 林越发现旧宅钥匙；第24章计划揭示用途", limit=80)`` supplies the one-line text stored in the managed index."""
    compact = " ".join(str(content).split())
    return compact if len(compact) <= limit else compact[: limit - 1] + "…"


def _bounded_utf8_lines(text: str, *, max_lines: int, max_bytes: int) -> tuple[str, bool]:
    """Retain the longest initial sequence of complete lines that fits both limits.

    A line is never cut mid-text. ``truncated`` is true if any source line is omitted because the line cap or UTF-8 byte cap was reached.

    Args:
        text: Candidate rendered memory index, such as a heading followed by an open-thread entry.
        max_lines: Maximum complete lines to retain; ``3`` allows a heading, blank separator, and first entry.
        max_bytes: Maximum encoded UTF-8 bytes including line separators.

    Returns:
        Pair ``(bounded_text, truncated)``. If either cap omits a line, ``truncated`` is ``True``; it is ``False`` when all lines fit.

    Example:
        ``text = "# Project memory\\n\\n- [open_thread] chapter-12-key: Resolve the old-key hook before chapter 24."``; ``content, truncated = _bounded_utf8_lines(text, max_lines=3, max_bytes=256)`` returns the complete three-line text and ``False`` when both limits fit it.
    """
    selected: list[str] = []
    used = 0
    lines = text.splitlines()
    for line in lines[:max_lines]:
        encoded = (line + ("\n" if selected else "")).encode("utf-8")
        if used + len(encoded) > max_bytes:
            break
        selected.append(line)
        used += len(encoded)
    truncated = len(selected) < len(lines)
    return "\n".join(selected), truncated


__all__ = [
    "INDEX_MAX_BYTES", "INDEX_MAX_LINES", "MAX_ENTRIES", "MemoryDocStore",
    "MemoryIndexLimit", "MemoryRevisionConflict", "ProjectMemoryEntry",
]
