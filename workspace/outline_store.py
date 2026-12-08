"""OutlineStore — read, parse, and update the outline/outline.md file.

Supports two node levels: book (# 全书构思) and volume (# 第N卷·标题（ch.NNNN-NNNN）[status]).
Chapter-level outlines are NOT stored here — they live in next_chapter_plan.md.
"""

import re

from workspace.vfs import NovelVFS
from workspace.dataclasses import OutlineNode

# # 第1卷·废材崛起（ch.0001-0060）  [written]
_VOL_RE = re.compile(
    r"^# 第(\d+)卷·(.+?)（ch\.(\d+)-(\d+)）\s+\[(\w+)\]$"
)

_BOOK_HEADER = "# 全书构思"


class OutlineStore:
    """Parse and rewrite the novel's book/volume outline and next-chapter plan.

    Volume headings carry their chapter range and status; each node's following Markdown is its body. The store owns the outline file through a novel-scoped VFS.

    Args:
        vfs: Novel-scoped VFS owning ``outline/outline.md`` and the optional next-plan file; reuse the instance held by this novel's ``WorkspaceManager``.

    Example:
        The chapter workflow uses ``get_volume_outline(1)`` to inspect volume 1's chapter range and ``update_status("volume", "written", volume=1)`` after every chapter in that range has been committed."""

    def __init__(self, vfs: NovelVFS):
        """Bind outline reads and rewrites to the novel's VFS.

        Args:
            vfs: Workspace VFS used for ``outline/outline.md`` and the optional next plan.

        Returns:
            ``None``. The instance retains the VFS for outline and plan operations.

        Example:
            ``store = OutlineStore(vfs)`` reads and updates ``outline/outline.md`` within that novel's workspace root."""
        self._vfs = vfs

    # ── Read ──────────────────────────────────────────────────

    def read_raw(self) -> str:
        """Read the complete book/volume outline Markdown file.

        Returns:
            Raw outline ``str`` including headings and body text. For an initialized workspace, it begins with ``"# 全书构思"``; if volume nodes exist, their headings and chapter ranges follow.

        Raises:
            FileNotFoundError: If the outline template has not been initialized.

        Example:
            ``store.read_raw()`` lets a planning step inspect all author-authored book and volume outline content before replacing one node body."""
        return self._vfs.read_text(self._vfs.outline_path())

    def parse_nodes(self) -> list[OutlineNode]:
        """Parse top-level book and volume headings with their following body content.

        Returns:
            Ordered ``list[OutlineNode]``. The first node is the book-level outline; each recognized volume heading creates a volume node with its number, chapter range, status, title, and following Markdown body.

        Example:
            After adding volume 1 for chapters 1–12, ``parse_nodes()`` returns a book node followed by a volume node with ``volume=1``, ``chapter_range=(1, 12)``, and its outline body."""
        raw = self.read_raw()
        nodes: list[OutlineNode] = []
        current_node: OutlineNode | None = None
        current_lines: list[str] = []

        for line in raw.split("\n"):
            if line.startswith("# ") and not line.startswith("## "):
                if current_node is not None:
                    current_node.content = "\n".join(current_lines).strip()
                    nodes.append(current_node)
                current_node = self._parse_heading(line)
                current_lines = []
            elif current_node is not None:
                current_lines.append(line)

        if current_node is not None:
            current_node.content = "\n".join(current_lines).strip()
            nodes.append(current_node)

        return nodes

    def get_book_outline(self) -> OutlineNode | None:
        """Return the parsed book-level outline node, when present.

        Returns:
            First matching ``OutlineNode`` or ``None`` when the document has no book node.

        Example:
            ``store.get_book_outline()`` returns the node whose body contains the full-novel direction, such as the author plan for 林越's return to the old city."""
        for node in self.parse_nodes():
            if node.level == "book":
                return node
        return None

    def get_volume_outline(self, volume: int) -> OutlineNode | None:
        """Return one volume's parsed outline node if it exists.

        Args:
            volume: One-based volume number; e.g. ``volume=1``.

        Returns:
            Matching ``OutlineNode`` with title, inclusive chapter range, status, and body; ``None`` if the outline has no node for that volume.

        Example:
            ``store.get_volume_outline(1)`` returns the planned chapter range used by WorkspaceManager to decide whether volume 1 is complete."""
        for node in self.parse_nodes():
            if node.level == "volume" and node.volume == volume:
                return node
        return None

    def list_volume_statuses(self) -> list[dict]:
        """Project volume outline nodes into compact status mappings.

        Returns:
            ``list[dict]`` with ``volume``, ``title``, ``status``, and ``chapter_range`` fields. A volume 1 node titled ``旧城篇`` for chapters 1–12 yields a mapping with ``volume=1``, ``status="planned"``, and ``chapter_range=(1, 12)``.

        Example:
            A progress display calls ``list_volume_statuses()`` after chapter commits to show which volume ranges remain planned or have been marked written."""
        return [
            {
                "volume": n.volume, "title": n.title, "status": n.status,
                "chapter_range": n.chapter_range,
            }
            for n in self.parse_nodes()
            if n.level == "volume"
        ]

    # ── Write ─────────────────────────────────────────────────

    def update_status(self, level: str, status: str,
                      volume: int | None = None) -> None:
        """Change one book/volume status and rewrite the complete outline file.

        Args:
            level: Node kind, either ``"book"`` or ``"volume"``.
            status: New status text; e.g. ``status="active"``.
            volume: Volume number for a volume node; ``None`` selects the book node.

        Returns:
            ``None``. All parsed nodes are rendered back to ``outline/outline.md`` with the selected status changed.

        Raises:
            ValueError: If the requested book/volume node does not exist.

        Example:
            After chapters 1 through 12 are committed for volume 1, ``store.update_status("volume", "written", volume=1)`` marks that volume written while preserving the other outline bodies."""
        nodes = self.parse_nodes()
        target = _find_node(nodes, level, volume)
        target.status = status
        self._write_nodes(nodes)

    def update_content(self, level: str, content: str,
                       volume: int | None = None) -> None:
        """Replace the Markdown body of one book or volume outline node.

        Args:
            level: Node kind, either ``"book"`` or ``"volume"``.
            content: Complete replacement body Markdown; e.g. ``content="林越在雨夜找到旧钥匙，决定返回旧城。"``.
            volume: Volume number when ``level="volume"``; ``None`` selects the book node.

        Returns:
            ``None``. The updated node is rendered into the complete outline file.

        Raises:
            ValueError: If the requested node does not exist.

        Example:
            ``store.update_content("volume", "林越沿旧钥匙的刻痕追查旧城铁匠铺。", volume=1)`` replaces only volume 1's body and preserves its heading, range, status, and all other volumes."""
        nodes = self.parse_nodes()
        target = _find_node(nodes, level, volume)
        target.content = content
        self._write_nodes(nodes)

    # ── Rollback ──────────────────────────────────────────────

    def rollback_statuses(self, chapter: int) -> None:
        """Reopen volume statuses whose chapter ranges begin at or after a rollback boundary.

        Args:
            chapter: First chapter removed by rollback; e.g. ``chapter=12``.

        Returns:
            ``None``. Matching volume nodes are rewritten with ``status="planned"``; ranges beginning before chapter 12 retain their prior status.

        Example:
            If volume 2 begins at chapter 13, ``store.rollback_statuses(12)`` reopens volume 2 after rolling the workspace back to chapter 11, while volume 1's status is unchanged."""
        nodes = self.parse_nodes()
        for n in nodes:
            if n.level == "volume" and n.chapter_range is not None:
                if n.chapter_range[0] >= chapter:
                    n.status = "planned"
        self._write_nodes(nodes)

    # ── Next chapter plan ─────────────────────────────────────

    def read_next_plan(self) -> str | None:
        """Read the optional Markdown direction for the next chapter.

        Returns:
            Plan content as ``str``, or ``None`` if ``outline/next_chapter_plan.md`` is absent.

        Example:
            After the author records a chapter-13 direction, ``store.read_next_plan()`` returns that Markdown; a new workspace with no plan returns ``None``."""
        vpath = self._vfs.next_chapter_plan_path()
        if not self._vfs.exists(vpath):
            return None
        return self._vfs.read_text(vpath)

    def write_next_plan(self, content: str) -> None:
        """Replace the optional next-chapter plan Markdown file.

        Args:
            content: Complete plan Markdown for the next chapter, such as ``"第13章：林越沿旧钥匙的刻痕追查旧城铁匠铺。"``.

        Returns:
            ``None``. The VFS creates the parent directory if needed and writes the complete plan.

        Example:
            After chapter 12 reveals an old key, ``store.write_next_plan(content)`` replaces the optional plan with the investigation direction for chapter 13."""
        self._vfs.write_text(self._vfs.next_chapter_plan_path(), content)

    # ── Internal ──────────────────────────────────────────────

    @staticmethod
    def _parse_heading(line: str) -> OutlineNode:
        """Parse a Markdown heading into a book-level or volume-level OutlineNode.

        Args:
            line: One top-level outline heading, such as ``"# 第1卷·旧城篇（ch.0001-0012）  [planned]"``.

        Returns:
            ``OutlineNode``. A recognized volume heading supplies ``level="volume"``, ``volume=1``, ``chapter_range=(1, 12)``, ``title="旧城篇"``, and ``status="planned"``; unrecognized headings use the fallback book-level node.

        Example:
            ``OutlineStore._parse_heading("# 第1卷·旧城篇（ch.0001-0012）  [planned]")`` produces the volume node used by the chapter-completion check."""
        line = line.strip()
        if line == _BOOK_HEADER:
            return OutlineNode(level="book", title="全书构思", status="")
        m = _VOL_RE.match(line)
        if m:
            vol_num = int(m.group(1))
            return OutlineNode(
                level="volume",
                title=m.group(2),
                volume=vol_num,
                chapter_range=(int(m.group(3)), int(m.group(4))),
                status=m.group(5),
            )
        # fallback: treat unrecognized # heading as book-level with no status
        title = line[2:].strip()
        return OutlineNode(level="book", title=title, status="")

    def _write_nodes(self, nodes: list[OutlineNode]) -> None:
        """Render the ordered outline nodes and replace ``outline/outline.md``.

        Args:
            nodes (list[OutlineNode]): Complete parsed outline in desired order, such as the existing book node followed by volume 1 with ``chapter_range=(1, 12)`` after its status is updated.

        Returns:
            None: Renders each heading and its body, then writes the full outline through
            the VFS.

        Example:
            After updating the volume-1 outline, ``store.update_content("volume", "林越发现钥匙后追查旧码头。", volume=1)`` passes the ordered updated nodes here; existing book and chapter nodes remain in their positions."""
        parts: list[str] = []
        for n in nodes:
            parts.append(_format_heading(n))
            if n.content:
                parts.append(n.content)
            parts.append("")
        self._vfs.write_text(self._vfs.outline_path(), "\n".join(parts))


def _find_node(nodes: list[OutlineNode], level: str,
               volume: int | None) -> OutlineNode:
    """Select a book node or a numbered volume node from parsed outline nodes.

    Args:
        nodes: Parsed book/volume nodes; for example, the nodes returned by ``OutlineStore.parse_nodes()`` before updating volume 1.
        level: Requested node kind, either ``"book"`` or ``"volume"``.
        volume: Volume number for a volume lookup, otherwise ``None`` for the book.

    Returns:
        The matching ``OutlineNode`` object from ``nodes``.

    Raises:
        ValueError: If no node matches the requested kind/volume.

    Example:
        ``_find_node(nodes, "volume", 1)`` selects only the volume-1 node before its status or body is updated."""
    for n in nodes:
        if n.level == level:
            if level == "book":
                return n
            if level == "volume" and n.volume == volume:
                return n
    raise ValueError(f"Node not found: level={level!r} volume={volume!r}")


def _format_heading(n: OutlineNode) -> str:
    """Render an outline node as the supported top-level Markdown heading.

    Args:
        n: Book-level or volume-level node, such as the volume-1 ``旧城篇`` node with range ``(1, 12)``.

    Returns:
        Heading line as ``str``. The example renders exactly as ``"# 第1卷·旧城篇（ch.0001-0012）  [planned]"``.

    Example:
        ``_format_heading(node)`` is used during outline rewrite so changing volume 1's status preserves its title and inclusive chapter range in Markdown."""
    if n.level == "book":
        return _BOOK_HEADER
    start, end = n.chapter_range or (0, 0)
    return f"# 第{n.volume}卷·{n.title}（ch.{start:04d}-{end:04d}）  [{n.status}]"
