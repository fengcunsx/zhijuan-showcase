"""StorylineStore — manage per-storyline markdown files.

Each file = YAML frontmatter (StorylineMeta) + body (## 当前态 + ## 节点).
"""

import re

import frontmatter

from workspace.vfs import NovelVFS
from workspace.dataclasses import StorylineBeat, StorylineMeta

# Beat line format:
#   - ch.{chapter}  {description}  [added_at:{added_at}]
#   - ch.{chapter}  {description}  [added_at:{added_at}] → {event_uid}
_BEAT_RE = re.compile(
    r"^- ch\.(\d+)\s+(.+?)\s+\[added_at:(\d+)\](?:\s*→\s*(\S+))?\s*$"
)

_CURRENT_STATE_HEADER = "## 当前态"
_BEATS_HEADER = "## 节点"


class StorylineStore:
    """Persist storyline metadata, current state, and beat history as Workspace Markdown files.

    The VFS owns path construction and writes; this store owns the storyline frontmatter
    and the ``当前态`` / ``节点`` body format. Rollback removes beats at or after the
    requested ``added_at`` chapter and updates ``last_active`` for affected files.

    Example:
        After chapter 12 establishes that 林越 found an old brass key, load the
        active investigation thread with ``meta, state, beats = store.load("missing-sister")``.
        ``meta`` identifies the storyline, ``state`` is the current-state prose, and
        ``beats`` contains the chapter history used when preparing chapter 13.

    Args:
        vfs (NovelVFS): Novel-scoped VFS used for storyline paths and text I/O. For ``tcjbf``, pass the same ``vfs`` instance already owned by its ``WorkspaceManager``."""

    def __init__(self, vfs: NovelVFS):
        """Bind storyline persistence to the novel-scoped VFS.

        Args:
            vfs (NovelVFS): The VFS whose ``storylines/`` directory contains this novel's
            Markdown records. In a ``WorkspaceManager`` workflow, pass its existing
            ``vfs`` so reads and writes stay inside the same novel workspace.

        Returns:
            ``None``; Stores the supplied VFS as the root for this novel's storyline Markdown records.

        Example:
            ``store = StorylineStore(vfs)`` binds storyline paths to the novel; ``store._vfs is vfs`` when the manager loads ``missing-sister``."""
        self._vfs = vfs

    # ── Read ──────────────────────────────────────────────────

    def list_lines(self) -> list[StorylineMeta]:
        """Load metadata for every storyline Markdown file in the workspace.

        Returns:
            list[StorylineMeta]: One metadata record per ``storylines/*.md`` file. For
            example, the chapter 12 workspace may yield ``[StorylineMeta(id="missing-sister",
            type="investigation", status="active", entities=["entity-linyue"],
            last_active=12, open_hook="Who left the key?")]``.

        Example:
            ``lines = store.list_lines()`` gives the manager the metadata it uses to
            assemble the current-state view; the body text and beats require ``load``."""
        result: list[StorylineMeta] = []
        for vpath in self._vfs.list_dir("storylines", "*.md"):
            raw = self._vfs.read_text(vpath)
            result.append(StorylineMeta(**frontmatter.loads(raw).metadata))
        return result

    def list_by_status(self, status: str) -> list[StorylineMeta]:
        """Select storylines whose status exactly matches ``status``.

        Args:
            status (str): Lifecycle value such as ``"active"`` or ``"paused"``.


        Example: ``"active"`` selects threads that can advance during the
            current chapter commit.

        Returns:
            list[StorylineMeta]: Matching metadata only. For an active investigation,
            the result can be ``[StorylineMeta(id="missing-sister",
            type="investigation", status="active", entities=["entity-linyue"],
            last_active=12, open_hook="Who left the key in the old house?")]``;
            completed storylines are excluded.

        Example:
            ``active_threads = store.list_by_status("active")`` supplies the threads
            considered while preparing chapter 13."""
        return [m for m in self.list_lines() if m.status == status]

    def list_by_entity(self, entity_uid: str) -> list[StorylineMeta]:
        """Select storyline metadata linked to an entity UID.

        Args:
            entity_uid (str): Exact graph entity UID stored in ``StorylineMeta.entities``.


        Example: ``"entity-linyue"`` identifies 林越 after entity resolution.

        Returns:
            list[StorylineMeta]: Metadata records containing that UID. A storyline about
            林越's search for the key is returned when its entities include
            ``"entity-linyue"``; a thread about another cast member is not.

        Example:
            ``linyue_threads = store.list_by_entity("entity-linyue")`` narrows the
            storyline context to threads involving the resolved 林越 entity."""
        return [m for m in self.list_lines() if entity_uid in m.entities]

    def query_dormant(self, current_chapter: int,
                      threshold: int = 20) -> list[StorylineMeta]:
        """Find active storylines whose last beat is more than ``threshold`` chapters old.

        Args:
            current_chapter (int): One-based chapter being planned, such as ``20``.
            threshold (int): Dormancy gap; the comparison is strictly greater than this value. With ``threshold=5``, a thread last active in chapter 12 is dormant at chapter 20.

        Example: ``5`` excludes a thread last active at chapter
            15 when checking chapter 20, because its gap is exactly five.

        Returns:
            list[StorylineMeta]: Active threads satisfying
            ``current_chapter - last_active > threshold``. At chapter 20 with a threshold
            of 5, a storyline last active at chapter 12 is returned, while one last
            active at chapter 15 is not.

        Example:
            ``dormant = store.query_dormant(20, threshold=5)`` lets the manager surface
            an unresolved thread that has not appeared for several chapters."""
        return [
            m for m in self.list_lines()
            if m.status == "active"
            and current_chapter - m.last_active > threshold
        ]

    def load(self, storyline_id: str) -> tuple[StorylineMeta, str, list[StorylineBeat]]:
        """Load one storyline's frontmatter, current-state prose, and parsed beats.

        Args:
            storyline_id (str): File-stem ID without ``.md``; ``"missing-sister"`` selects ``storylines/missing-sister.md``.

        Returns:
            tuple[StorylineMeta, str, list[StorylineBeat]]: ``(metadata, current_state,
            beats)``. After chapter 12's old-house discovery, a concrete value is
            ``(StorylineMeta(id="missing-sister", type="investigation", status="active",
            entities=["entity-linyue"], last_active=12,
            open_hook="Who left the key in the old house?"),
            "林越拿着钥匙追查旧宅来客", [StorylineBeat(chapter=12,
            description="林越在旧宅找到一把陌生钥匙", added_at=12, event_uid="evt-7f12")])``.

        Example:
            ``meta, state, beats = store.load("missing-sister")`` gives the commit flow
            existing state and beat history before it appends chapter 13 events."""
        raw = self._vfs.read_text(self._vfs.storyline_path(storyline_id))
        post = frontmatter.loads(raw)
        meta = StorylineMeta(**post.metadata)
        current_state, beats = _parse_body(post.content)
        return meta, current_state, beats

    def load_multi(
        self, storyline_ids: list[str]
    ) -> list[tuple[StorylineMeta, str, list[StorylineBeat]]]:
        """Load several storylines in the same order as the supplied IDs.

        Args:
            storyline_ids (list[str]): Ordered file-stem IDs, such as ``["missing-sister", "guild-debt"]``; the returned tuples keep this order.

        Returns:
            list[tuple[StorylineMeta, str, list[StorylineBeat]]]: One ``(metadata,
            current_state, beats)`` tuple per ID, preserving the input order. For the
            two chapter 12 threads, the result has the shape ``[(meta_for_missing_sister,
            state_text, beats), (meta_for_guild_debt, state_text, beats)]`` with actual
            ``StorylineMeta`` and ``StorylineBeat`` values in each tuple.

        Example:
            ``threads = store.load_multi(["missing-sister", "guild-debt"])`` lets a
            chapter-context builder render both active plotlines without reordering them."""
        return [self.load(sid) for sid in storyline_ids]

    # ── Write ─────────────────────────────────────────────────

    def create(
        self,
        meta: StorylineMeta,
        current_state: str = "",
        initial_beats: list[StorylineBeat] | None = None,
    ) -> None:
        """Create a Markdown storyline file; an existing ID is never overwritten.

        Args:
            meta (StorylineMeta): Frontmatter metadata including the stable file ID; for example, ``StorylineMeta("missing-sister", "investigation", "active", ["entity-linyue"], 12, "旧宅钥匙用途待揭示")``.
            current_state (str): Initial prose for ``## 当前态``, such as ``"林越刚在旧宅找到一把陌生钥匙。"``.
            initial_beats (list[StorylineBeat] | None): Optional ordered beats to seed the thread; for chapter 12, pass ``[StorylineBeat(12, "林越在旧宅找到一把陌生钥匙", added_at=12)]`` or ``None`` when the file starts without beats.

        Returns:
            None: Writes YAML frontmatter and the formatted Markdown body through the VFS.

        Raises:
            FileExistsError: If ``storylines/<meta.id>.md`` already exists; this method
            will not replace prior storyline history.

        Example:
            ``store.create(StorylineMeta("missing-sister", "investigation", "active", ["entity-linyue"]), "林越刚在旧宅找到一把陌生钥匙。", initial_beats=[StorylineBeat(12, "林越在旧宅找到一把陌生钥匙", added_at=12)])``
            initializes the new thread after chapter 12 extraction has resolved 林越's UID."""
        vpath = self._vfs.storyline_path(meta.id)
        if self._vfs.exists(vpath):
            raise FileExistsError(f"Storyline {meta.id!r} already exists: {vpath!r}")
        beats = initial_beats or []
        body = _format_body(current_state, beats)
        post = frontmatter.Post(body, **meta.__dict__)
        self._vfs.write_text(vpath, frontmatter.dumps(post))

    def advance(
        self,
        storyline_id: str,
        new_beats: list[StorylineBeat],
        commit_chapter: int,
        current_state: str | None = None,
        open_hook: str | None = None,
        status: str | None = None,
    ) -> None:
        """Append beats and update the selected storyline's current metadata.

        Each appended beat receives ``added_at=commit_chapter``. ``None`` for
        ``current_state``, ``open_hook``, or ``status`` preserves the stored value; supplied
        values replace it. The existing file is loaded and rewritten as one storyline
        record, so callers should pass the complete chapter-level beat set for this thread.

        Args:
            storyline_id (str): Existing storyline file stem, such as ``"missing-sister"``.
            new_beats (list[StorylineBeat]): Beats to append; each ``added_at`` is overwritten with ``commit_chapter``.
            commit_chapter (int): Chapter that introduces the beats, such as ``13``.
            current_state (str | None): Replacement current-state prose, or ``None`` to keep the stored text.
            open_hook (str | None): Replacement unresolved question, or ``None`` to preserve it.
            status (str | None): Replacement lifecycle state, or ``None`` to preserve it.

        Returns:
            None: Rewrites the existing storyline Markdown file with appended beats and
            updated frontmatter.

        Example:
            ``store.advance("missing-sister", [StorylineBeat(13, "钥匙刻痕指向旧码头")], 13, current_state="刻痕指向旧码头，林越准备去核实。")``
            records chapter 13 after the chapter commit has produced the new plot beat."""
        meta, old_state, old_beats = self.load(storyline_id)

        for beat in new_beats:
            beat.added_at = commit_chapter
        all_beats = old_beats + new_beats

        new_meta_dict = meta.__dict__.copy()
        new_meta_dict["last_active"] = max(b.chapter for b in all_beats)
        if open_hook is not None:
            new_meta_dict["open_hook"] = open_hook
        if status is not None:
            new_meta_dict["status"] = status

        new_meta = StorylineMeta(**new_meta_dict)
        state = current_state if current_state is not None else old_state
        body = _format_body(state, all_beats)

        vpath = self._vfs.storyline_path(storyline_id)
        post = frontmatter.Post(body, **new_meta.__dict__)
        self._vfs.write_text(vpath, frontmatter.dumps(post))

    # ── Rollback ──────────────────────────────────────────────

    def rollback_to(self, chapter: int) -> None:
        """Remove beats whose ``added_at`` is at or after ``chapter``.

        For every affected storyline, the method rewrites its body with the retained
        beats and sets ``last_active`` to the greatest retained beat chapter (or zero if
        none remain). Unchanged storyline files are not written.

        Args:
            chapter (int): Inclusive rollback boundary for ``added_at``.

        Example:
            ``13`` removes beats added by chapter 13 and later, retaining chapter 12.

        Returns:
            None: Persists only storyline files from which one or more beats were removed.

        Example:
            If chapter 13 was rolled back after the key led 林越 to the old dock,
            ``store.rollback_to(13)`` removes that dock lead and restores the thread's
            ``last_active`` value to 12."""
        for meta in self.list_lines():
            _meta, state, beats = self.load(meta.id)
            kept = [b for b in beats if b.added_at < chapter]
            if len(kept) == len(beats):
                continue
            new_last_active = max((b.chapter for b in kept), default=0)
            meta.last_active = new_last_active
            body = _format_body(state, kept)
            vpath = self._vfs.storyline_path(meta.id)
            post = frontmatter.Post(body, **meta.__dict__)
            self._vfs.write_text(vpath, frontmatter.dumps(post))


# ── Body parsing / formatting ──────────────────────────────────


def _parse_body(body: str) -> tuple[str, list[StorylineBeat]]:
    """Parse persisted storyline Markdown into current-state text and beat records.

    Only lines matching the store's beat syntax are converted to ``StorylineBeat``;
    unrecognized lines in the beats section are ignored. The current-state section is
    captured as text up to the next recognized section header.

    Args:
        body: Markdown body after frontmatter, such as ``"## 当前态\\n林越拿着钥匙追查旧宅来客\\n## 节点\\n- ch.12  在旧宅找到陌生钥匙  [added_at:12]"``.

    Returns:
        ``(current_state, beats)``. For that body, the state is ``"林越拿着钥匙追查旧宅来客"`` and one beat is parsed with chapter and added_at both 12.

    Example:
        ``body = "## 当前态\\n林越拿着钥匙追查旧宅来客\\n## 节点\\n- ch.12  在旧宅找到陌生钥匙  [added_at:12]"``; ``state, beats = _parse_body(body)`` returns the current-state sentence and the chapter-12 beat.
    """
    current_state = ""
    beats: list[StorylineBeat] = []

    if _CURRENT_STATE_HEADER in body and _BEATS_HEADER in body:
        parts = body.split(_BEATS_HEADER, 1)
        state_part = parts[0].replace(_CURRENT_STATE_HEADER, "", 1).strip()
        current_state = state_part
        beats_part = parts[1]
        for line in beats_part.strip().split("\n"):
            line = line.strip()
            m = _BEAT_RE.match(line)
            if m:
                beats.append(StorylineBeat(
                    chapter=int(m.group(1)),
                    description=m.group(2),
                    added_at=int(m.group(3)),
                    event_uid=m.group(4) or None,
                ))
    elif _CURRENT_STATE_HEADER in body:
        current_state = body.replace(_CURRENT_STATE_HEADER, "", 1).strip()

    return current_state, beats


def _format_body(current_state: str, beats: list[StorylineBeat]) -> str:
    """Render current-state prose and beats in the persisted storyline Markdown format.

    Args:
        current_state (str): Prose for ``## 当前态``, such as ``"林越拿着钥匙追查旧宅来客。"``.
        beats (list[StorylineBeat]): Ordered beat records, such as ``[StorylineBeat(12, "在旧宅找到陌生钥匙", added_at=12)]``.

    Returns:
        str: Markdown containing ``## 当前态`` and ``## 节点`` sections. With the
        supplied values, the result is ``"## 当前态
        林越拿着钥匙追查旧宅来客。

        ## 节点
        - ch.12  在旧宅找到陌生钥匙  [added_at:12]"``.

    Example:
        ``body = _format_body(state, beats)`` produces the body that
        ``StorylineStore.create`` or ``advance`` stores beneath frontmatter."""
    parts = [_CURRENT_STATE_HEADER, current_state, "", _BEATS_HEADER]
    for b in beats:
        line = f"- ch.{b.chapter}  {b.description}  [added_at:{b.added_at}]"
        if b.event_uid:
            line += f" → {b.event_uid}"
        parts.append(line)
    return "\n".join(parts)
