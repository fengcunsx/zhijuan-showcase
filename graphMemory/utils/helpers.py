import re
import uuid

import graphMemory.config as config

K = config.PROP_ARRAY_PREFIX_K  # 4: [reveal_at, story_from, story_until, world_id, value...]
_LEGACY_K = 3  # old format: [reveal_at, story_from, story_until, value...]

# Matches narrative timestamps like "ch.1", "vol.2", "ch.100"
_TS_PATTERN = re.compile(r'^(ch|vol|pt|arc)\.(\d+)$')
_TS_PAD = 5  # zero-pad to 5 digits, supporting up to 99999 chapters

_RANK_PAD = 15  # zero-pad story_from to 15 digits for lexicographic sorting in arrays

# Auto-detect public ``W0`` IDs and tenant-safe ``novel::W0`` storage IDs.
_WORLD_ID_PAT = re.compile(r'^(?:W\d*|[A-Za-z0-9_.-]+::[A-Za-z0-9_.-]+)$')


def generate_uid() -> str:
    """Generate a random hexadecimal UID for a graph record.

    Returns:
        A 32-character lowercase hexadecimal string from ``uuid4``; the caller stores it as a stable entity, fact, or property identifier.

    Example:
        When ``add_entity`` creates a newly extracted ``林越`` node, ``uid = generate_uid()`` supplies a unique UID such as ``"8f31a2c09d3e4b76a122334455667788"``."""
    return uuid.uuid4().hex


def normalize_chapter(s: str) -> str:
    """Zero-pad a recognized chapter or volume number for lexical ordering.

    ``ch``, ``vol``, ``pt``, and ``arc`` numeric suffixes are padded to five digits;
    empty strings and unrecognized formats are returned unchanged.

    Args:
        s: Chapter-like timestamp such as ``"ch.12"`` or ``"vol.2"``.

    Returns:
        Normalized timestamp such as ``"ch.00012"``; ``""`` remains ``""`` to represent an open validity bound.

    Example:
        A fact extracted from chapter 12 stores ``normalize_chapter("ch.12")`` as ``"ch.00012"``, so it sorts before ``ch.00100``."""
    if not s:
        return ""
    m = _TS_PATTERN.match(s)
    if m:
        return f"{m.group(1)}.{int(m.group(2)):0{_TS_PAD}d}"
    return s


def display_chapter(s: str) -> str:
    """Remove zero-padding from a recognized chapter or volume for display.

    Args:
        s: Stored chapter-like timestamp such as ``"ch.00012"``.

    Returns:
        User-facing timestamp ``"ch.12"`` for a recognized padded value; empty or unrecognized values pass through unchanged.

    Example:
        Workspace summaries render a stored reveal chapter with ``display_chapter("ch.00012")`` as ``"ch.12"``."""
    if not s:
        return ""
    m = _TS_PATTERN.match(s)
    if m:
        return f"{m.group(1)}.{int(m.group(2))}"
    return s


def normalize_rank(rank: int) -> str:
    """Format a story rank as a fixed-width string for Neo4j property arrays.

    Args:
        rank: Integer story-order rank, normally allocated with million-point gaps.

    Returns:
        Decimal rank left-padded to 15 characters, preserving lexicographic ordering in homogeneous arrays.

    Example:
        The first allocated story position ``1000000`` is stored with ``normalize_rank(1000000)`` as ``"000000001000000"``."""
    return str(rank).zfill(_RANK_PAD)


def rank_snapshot_predicate(
    alias: str,
    *,
    require_active_when_open: bool,
    allow_unrevealed_story_end: bool = False,
) -> str:
    """Build the Cypher condition for a relationship's half-open rank interval.

    Args:
        alias: Internal Cypher relationship variable, never a caller parameter.
        require_active_when_open: Require a current relationship when the end
            rank is missing. Disable this when a chapter interval independently
            establishes whether the relationship was still open.
        allow_unrevealed_story_end: When reading a combined chapter/rank
            snapshot, treat a stored story end as open until its narrative end
            chapter is known. The caller must bind ``$chapter`` and apply the
            chapter interval predicate separately.

    Returns:
        A predicate that uses the caller's bound ``$anchor_rank``. Relationships
        without a start rank cannot match.
    """
    open_end = f"coalesce({alias}.story_until, '') = ''"
    if allow_unrevealed_story_end:
        open_end = (
            f"({open_end} AND {alias}.is_valid = true AND "
            f"coalesce({alias}.valid_until, '') = '') OR "
            f"(coalesce({alias}.valid_until, '') <> '' AND "
            f"{alias}.valid_until > $chapter)"
        )
    if require_active_when_open:
        open_end += f" AND {alias}.is_valid = true"
    return (
        f"{alias}.story_from <= $anchor_rank AND "
        f"(({open_end}) OR toInteger({alias}.story_until) > $anchor_rank)"
    )


def chapter_profile_revision(chapter: str, value: str) -> str:
    """Encode a dated profile value for a Neo4j string-array property.

    Args:
        chapter: Normalized reveal chapter of the profile value.
        value: Canonical name or summary text, which may include newlines.

    Returns:
        A chapter prefix followed by a delimiter and the original value.
    """
    return f"{chapter}\n{value}"


def chapter_profile_value(revisions: list[str], chapter: str) -> str:
    """Select the last profile value known by the requested chapter.

    Args:
        revisions: Chapter-prefixed values in write order.
        chapter: Inclusive, normalized reveal cutoff.

    Returns:
        The value with the latest qualifying chapter, breaking same-chapter
        ties by write order. An empty string indicates no visible value.
    """
    selected_chapter, selected_value = "", ""
    for revision in revisions:
        revealed, delimiter, value = revision.partition("\n")
        if delimiter and revealed and selected_chapter <= revealed <= chapter:
            selected_chapter, selected_value = revealed, value
    return selected_value


def display_rank(s: str) -> int:
    """Convert a stored zero-padded story rank back to an integer.

    Args:
        s: Decimal rank string read from a property-history array; an empty value represents rank zero.

    Returns:
        Integer story rank, or ``0`` when ``s`` is empty.

    Example:
        Reading the first allocated story position ``"000000001000000"`` with ``display_rank`` returns ``1000000`` for ordering chapter facts."""
    if not s:
        return 0
    return int(s)


def parse_prop(arr: list | None, world_id_from_edge: str = ""):
    """Parse a property-history array in either legacy or current storage format.

    Args:
        arr: Stored list ``[reveal_at, story_from, story_until, value, ...]`` (legacy K=3) or ``[reveal_at, story_from, story_until, world_id, value, ...]`` (current K=4); ``None`` or a too-short list has no property record.
        world_id_from_edge: World ID read from the owning ``HAS_HISTORY`` edge, used when a legacy array does not carry its own world ID.

    Returns:
        ``None`` for missing/short input; otherwise a mapping with display-form ``reveal_at``, integer ``story_from``/``story_until``, ``world_id``, ``is_valid``, ``values``, and a scalar-or-list ``value`` convenience field.

    Example:
        Parsing ``["ch.00012", "000000001000000", "", "W0", "凡人"]`` returns a current-format ``W0`` property revealed in chapter 12 at story rank 1000000, with ``values=["凡人"]``."""
    if not arr or len(arr) < _LEGACY_K + 1:
        return None

    world_id = ""
    value_start = _LEGACY_K  # default K=3

    # Auto-detect K=4 format
    if len(arr) >= K + 1:
        candidate = arr[3] or ""
        if _WORLD_ID_PAT.match(candidate):
            world_id = candidate
            value_start = K

    if not world_id and world_id_from_edge:
        world_id = world_id_from_edge

    return {
        "reveal_at": display_chapter(arr[0] or ""),
        "story_from": display_rank(arr[1]),
        "story_until": display_rank(arr[2]) if arr[2] else "",
        "world_id": world_id,
        "is_valid": arr[2] == "",
        "values": arr[value_start:],
        "value": arr[value_start] if len(arr) == value_start + 1 else arr[value_start:],
    }


# get_active_labels() moved to middleware/label_sync.py (now query-based, not array-based)
