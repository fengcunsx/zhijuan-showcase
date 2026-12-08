"""Phase 1: workspace dataclasses for Zhijuan per-novel file storage.

ChangeRecord subclasses and WorldInfo are NOT redefined here — import them
directly from graphMemory.models.dataclasses.
"""

from dataclasses import dataclass, field


@dataclass
class ChapterMeta:
    """Frontmatter metadata for one chapter file stored in a novel Workspace.

    Args:
        chapter: One-based chapter number, such as ``12``.
        volume: One-based containing volume, such as ``1``.
        title: Display title, such as ``"旧宅来客"``; defaults to empty text.
        word_count: Character count of the committed chapter body, such as ``4_280``.
        committed_at: ISO-8601 commit timestamp, such as ``"2026-10-08T09:30:00+08:00"``.
        leading_newlines: Number of leading newlines preserved from source text, such as ``2``.
        leading_whitespace: Exact prefix removed by frontmatter; ``None`` selects
            the legacy leading-newline representation when reading older files.
        trailing_whitespace: Exact suffix removed by frontmatter, excluding the
            trailing newlines trimmed by the existing chapter commit contract.

    Example:
        ``meta = ChapterMeta(12, 1, "旧宅来客", 4280, "2026-10-08T09:30:00+08:00", 2)`` stores the metadata returned after chapter 12 is committed with its original leading whitespace."""

    chapter: int
    volume: int
    title: str = ""
    word_count: int = 0
    committed_at: str = ""
    leading_newlines: int = 0
    leading_whitespace: str | None = None
    trailing_whitespace: str = ""


@dataclass
class EntityMention:
    """Compact graph-entity reference captured in summary metadata.

    The UID is the stable identity; the name is a display label from the summary snapshot. Consumers join by UID rather than treating a name as a graph key.

    Args:
        uid: Stable GraphMemory entity UID, such as ``"entity-linyue"``.
        name: Display name at summary time, such as ``"林越"``.

    Example:
        ``mention = EntityMention("entity-linyue", "林越")`` lets chapter 12's summary display 林越 while retaining the UID used by graph reads."""

    uid: str
    name: str


@dataclass
class ChapterSummaryMeta:
    """Frontmatter metadata linking a chapter summary to its chapter, entities, and plot threads.

    Args:
        chapter: One-based chapter summarized, such as ``12``.
        volume: Containing volume, such as ``1``.
        title: Optional display title, such as ``"旧宅来客"``.
        entities: Graph mentions in the summary, such as ``[EntityMention("entity-linyue", "林越")]``.
        storylines_touched: Storyline IDs advanced or referenced, such as ``["missing-sister"]``.

    Example:
        ``meta = ChapterSummaryMeta(12, 1, "旧宅来客", [EntityMention("entity-linyue", "林越")], ["missing-sister"])`` links chapter 12's old-house discovery to 林越 and the investigation thread."""

    chapter: int
    volume: int
    title: str = ""
    entities: list[EntityMention] = field(default_factory=list)
    storylines_touched: list[str] = field(default_factory=list)


@dataclass
class VolumeSummaryMeta:
    """Frontmatter metadata for a summary covering a volume's inclusive chapter range.

    Args:
        volume: One-based volume number, such as ``1``.
        title: Display title, such as ``"旧城篇"``.
        chapter_range: Inclusive first/last chapter pair, such as ``(1, 12)``, or ``None`` when unassigned.
        status: Summary lifecycle label; the default is ``"written"``.
        entities: Graph mentions in the summary, such as ``[EntityMention("entity-linyue", "林越")]``.
        storylines_touched: Storyline IDs covered, such as ``["missing-sister"]``.
        word_count: Aggregate character count represented by the summary, such as ``52_000``.

    Example:
        ``meta = VolumeSummaryMeta(1, "旧城篇", (1, 12), "written", [EntityMention("entity-linyue", "林越")], ["missing-sister"], 52000)`` describes the first-volume summary after chapter 12."""

    volume: int
    title: str = ""
    chapter_range: tuple[int, int] | None = None
    status: str = "written"
    entities: list[EntityMention] = field(default_factory=list)
    storylines_touched: list[str] = field(default_factory=list)
    word_count: int = 0


@dataclass
class Foreshadow:
    """Workspace record for a planted narrative hook and its expected or actual payoff.

    Args:
        id: Stable hook ID, such as ``"f-key-12"``.
        description: Unresolved clue or question, such as ``"旧宅钥匙能打开什么？"``.
        planted_chapter: One-based planting chapter, such as ``12``.
        expected_payoff_start: First planned payoff chapter, such as ``18``.
        expected_payoff_end: Last planned payoff chapter, such as ``24``.
        status: Lifecycle state, normally ``"open"``, ``"paid"``, or ``"abandoned"``.
        entities: Related GraphMemory UIDs, such as ``["entity-linyue"]``.
        paid_chapter: Resolution chapter, or ``None`` while unresolved.
        abandoned_chapter: Abandonment chapter, or ``None`` while not abandoned.
        notes: Optional provenance or plot note, such as ``"林越在旧宅发现钥匙"``.

    Example:
        ``hook = Foreshadow("f-key-12", "旧宅钥匙能打开什么？", 12, 18, 24, entities=["entity-linyue"], notes="林越在旧宅发现")`` tracks the clue until a later chapter pays or abandons it."""

    id: str
    description: str
    planted_chapter: int
    expected_payoff_start: int
    expected_payoff_end: int
    status: str = "open"
    entities: list[str] = field(default_factory=list)
    paid_chapter: int | None = None
    abandoned_chapter: int | None = None
    notes: str = ""


@dataclass
class StorylineMeta:
    """Frontmatter identity and progress fields for one plot thread.

    Args:
        id: Stable storyline filename stem, such as ``"missing-sister"``.
        type: Storyline category, such as ``"investigation"``.
        status: Lifecycle state, such as ``"active"``.
        entities: Related graph entity UIDs, such as ``["entity-linyue"]``.
        last_active: Latest chapter with a recorded beat, such as ``12``.
        open_hook: Unresolved question, such as ``"旧宅钥匙是谁留下的？"``; use empty text when none is tracked.

    Example:
        ``storyline = StorylineMeta("missing-sister", "investigation", "active", ["entity-linyue"], 12, "旧宅钥匙是谁留下的？")`` is loaded before drafting chapter 13."""

    id: str
    type: str
    status: str
    entities: list[str] = field(default_factory=list)
    last_active: int = 0
    open_hook: str = ""


@dataclass
class StorylineBeat:
    """One chapter event in the ordered beat history of a storyline.

    Args:
        chapter: One-based narrative chapter for the event, such as ``12``.
        description: Short event description, such as ``"林越在旧宅找到一把陌生钥匙"``.
        event_uid: Optional GraphMemory event UID linked to the event, or ``None``.
        added_at: Chapter in which this Workspace beat was appended, used by rollback; for example, ``12``.

    Example:
        ``beat = StorylineBeat(12, "林越在旧宅找到一把陌生钥匙", "evt-7f12", 12)`` preserves the event and the chapter boundary that owns it."""

    chapter: int
    description: str
    event_uid: str | None = None
    added_at: int = 0


@dataclass
class OutlineNode:
    """Parsed heading and body content from the novel's Markdown outline.

    Args:
        level: Heading role, such as ``"volume"`` or ``"chapter"``.
        title: Heading text, such as ``"旧城篇"``.
        content: Text under the heading, such as ``"林越发现钥匙并追查旧码头。"``.
        status: Planning state, normally ``"planned"`` or ``"in_progress"``.
        volume: Owning one-based volume, or ``None`` for a book-level node.
        chapter: Specific one-based chapter, or ``None`` for a volume/range node.
        chapter_range: Inclusive bounds for a range heading, such as ``(1, 12)``, or ``None``.

    Example:
        ``node = OutlineNode("volume", "旧城篇", "林越追查旧码头线索。", "planned", 1, chapter_range=(1, 12))`` represents the first volume heading parsed from the outline."""

    level: str
    title: str = ""
    content: str = ""
    status: str = "planned"
    volume: int | None = None
    chapter: int | None = None
    chapter_range: tuple[int, int] | None = None


@dataclass
class MemoryDocState:
    """Machine-readable counters written into the human-readable Workspace memory document.

    Args:
        novel_title: Novel display title, such as ``"tcjbf"``.
        current_chapter: Latest committed one-based chapter, such as ``12``.
        current_volume: Volume containing that chapter, such as ``1``.
        total_chapters: Number of committed chapter files, such as ``12``.
        active_worlds: Count of active world records, such as ``1`` for primary world ``W0``.
        active_storylines: Count of advancing storyline records, such as ``2``.
        dormant_storylines: Count of dormant storyline records, such as ``1``.
        open_foreshadows: Count of unresolved hooks, such as ``3``.
        overdue_foreshadows: Count of hooks past their expected payoff end, such as ``1``.
        last_updated: Refresh timestamp, such as ``"2026-10-08T09:30:00+08:00"``.

    Example:
        ``state = MemoryDocState("tcjbf", 12, 1, 12, 1, 2, 1, 3, 1, "2026-10-08T09:30:00+08:00")`` records the memory snapshot after chapter 12 is refreshed."""

    novel_title: str = ""
    current_chapter: int = 0
    current_volume: int = 0
    total_chapters: int = 0
    active_worlds: int = 1
    active_storylines: int = 0
    dormant_storylines: int = 0
    open_foreshadows: int = 0
    overdue_foreshadows: int = 0
    last_updated: str = ""
