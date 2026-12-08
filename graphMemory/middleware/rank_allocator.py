"""Allocate discrete story coordinates within a world transaction.

Forward placement advances the world counter by GAP. Anchored placement reads
the nearest known start/end coordinates and observes the selected midpoint.
Past placement uses resolved anchors or a bounded interval supplied by the caller.
"""

import graphMemory.config as config
from graphMemory.models.dataclasses import StoryAnchor, StoryPlacement

GAP = config.RANK_ALLOC_GAP  # insertion headroom between consecutive forward ranks


_PROPERTY_LOWER_RANK_QUERY = """
        MATCH (e:Entity)-[:HAS_HISTORY]->(h:PropHistory)
        WHERE h.world_id = $wid
        UNWIND range(1, h.ver) AS vi
        WITH h['v' + toString(vi)] AS arr
        WHERE arr IS NOT NULL AND size(arr) >= 3
        UNWIND [
            toInteger(arr[1]),
            toInteger(arr[2])
        ] AS r
        WITH r
        WHERE r < $anchor
        RETURN DISTINCT r ORDER BY r DESC LIMIT 1
        """

_PROPERTY_HIGHER_RANK_QUERY = """
        MATCH (e:Entity)-[:HAS_HISTORY]->(h:PropHistory)
        WHERE h.world_id = $wid
        UNWIND range(1, h.ver) AS vi
        WITH h['v' + toString(vi)] AS arr
        WHERE arr IS NOT NULL AND size(arr) >= 3
        UNWIND [
            toInteger(arr[1]),
            toInteger(arr[2])
        ] AS r
        WITH r
        WHERE r > $anchor
        RETURN DISTINCT r ORDER BY r ASC LIMIT 1
        """

_RELATIONSHIP_LOWER_RANK_QUERY = """
        MATCH ()-[r]->() WHERE r.world_id = $wid
        UNWIND [
            toInteger(r.story_from),
            toInteger(r.story_until)
        ] AS rank
        WITH rank
        WHERE rank < $anchor
        RETURN DISTINCT rank AS r ORDER BY r DESC LIMIT 1
        """

_RELATIONSHIP_HIGHER_RANK_QUERY = """
        MATCH ()-[r]->() WHERE r.world_id = $wid
        UNWIND [
            toInteger(r.story_from),
            toInteger(r.story_until)
        ] AS rank
        WITH rank
        WHERE rank > $anchor
        RETURN DISTINCT rank AS r ORDER BY r ASC LIMIT 1
        """

_EVENT_LOWER_RANK_QUERY = """
        MATCH (n:Entity {type: '事件'}) WHERE n.world_id = $wid
        UNWIND [
            toInteger(n.story_from),
            toInteger(n.story_until)
        ] AS rank
        WITH rank
        WHERE rank < $anchor
        RETURN DISTINCT rank AS r ORDER BY r DESC LIMIT 1
        """

_EVENT_HIGHER_RANK_QUERY = """
        MATCH (n:Entity {type: '事件'}) WHERE n.world_id = $wid
        UNWIND [
            toInteger(n.story_from),
            toInteger(n.story_until)
        ] AS rank
        WITH rank
        WHERE rank > $anchor
        RETURN DISTINCT rank AS r ORDER BY r ASC LIMIT 1
        """


def next_rank(tx, world_id: str) -> int:
    """Allocate the next story rank in *world_id* by advancing its counter by GAP.

    Returns the new counter value (the first call returns GAP and every later call advances the counter by one GAP.).
    This leaves space between 0 and GAP for past insertions via rank_between().

    Args:
        tx: Active Neo4j transaction belonging to the chapter write; rank updates participate in that transaction and this helper does not commit it.
        world_id: Storage-world ID whose story counter is advanced; use ``"W0"`` for a single-line novel.

    Returns:

        ``int`` value

    Example:
        ``result = next_rank(tx=chapter_write_tx, world_id="W0")`` returns the next allocated story rank (normally ``1000000`` for a fresh world)."""
    result = tx.run(
        "MATCH (w:World {world_id: $wid}) "
        "SET w.story_counter = w.story_counter + $gap "
        "RETURN w.story_counter AS r",
        wid=world_id,
        gap=GAP,
    ).single()
    return result["r"]


def lock_world(tx, world_id: str) -> int:
    """Acquire the Neo4j write lock for a world without advancing its frontier.

    The returned counter is only an observation.  The important effect is the
    write-shaped ``SET``: Neo4j holds the world's lock until the caller's
    transaction commits, allowing a subsequent read of an edge, property slot,
    or anchor neighbors to make a no-op/replay decision before allocating a
    rank.  This keeps concurrent endings and midpoint insertions from consuming
    ranks after another transaction has already completed the same mutation.

    Args:
        tx: Active Neo4j transaction that owns the lock.
        world_id: Storage-qualified world ID to lock.

    Returns:
        Current non-negative story frontier.

    Raises:
        ValueError: If the world does not exist.

    Example:
        ``lock_world(tx, "novel-a::W0")`` serializes the following temporal
        read/allocate/write sequence without consuming a rank itself.
    """
    record = tx.run(
        "MATCH (w:World {world_id: $wid}) "
        "SET w._story_rank_lock = true "
        "REMOVE w._story_rank_lock "
        "RETURN w.story_counter AS r",
        wid=world_id,
    ).single()
    if record is None:
        raise ValueError(f"world not found for story rank: {world_id!r}")
    return int(record["r"] or 0)


def observe_rank(tx, world_id: str, rank: int) -> int:
    """Advance a world's story frontier to include an explicitly trusted rank.

    Explicit story ranks are authoritative coordinates supplied by a caller that
    already resolved the temporal position.  They must still move the world's
    monotonic counter forward so the next automatically allocated rank cannot
    collide with one of those coordinates.  Observing a rank never allocates a
    replacement rank and is idempotent.

    Args:
        tx: Active Neo4j transaction that owns the world update.
        world_id: Storage-qualified world ID whose frontier is updated.
        rank: Explicit non-negative story rank that was actually written.

    Returns:
        The resulting world frontier.

    Raises:
        ValueError: If ``rank`` is not a non-negative integer or the world does
            not exist in the caller's transaction.

    Example:
        ``observe_rank(tx, "novel-a::W0", 7_500_000)`` makes the next ordinary
        allocation start after 7,500,000 while preserving the explicit rank.
    """
    try:
        value = int(rank)
    except (TypeError, ValueError) as exc:
        raise ValueError("story rank must be an integer") from exc
    if value < 0:
        raise ValueError("story rank must be non-negative")
    record = tx.run(
        "MATCH (w:World {world_id: $wid}) "
        "SET w.story_counter = CASE "
        "WHEN coalesce(w.story_counter, 0) < $rank THEN $rank "
        "ELSE coalesce(w.story_counter, 0) END "
        "RETURN w.story_counter AS r",
        wid=world_id,
        rank=value,
    ).single()
    if record is None:
        raise ValueError(f"world not found for story rank: {world_id!r}")
    return int(record["r"] or 0)


def rank_between(lo: int, hi: int) -> int | None:
    """Return the midpoint between *lo* and *hi*, or None if no room.

    With GAP=1_000_000 this provides ~20 levels of binary subdivision before
    a local re-rank is needed (extremely rare in practice).

    Args:
        lo: ``int``
        hi: ``int``

    Returns:

        ``int | None`` value

    Example:
        ``result = rank_between(lo=1, hi=1)``"""
    if hi - lo > 1:
        return (lo + hi) // 2
    return None


def _append_adjacent_rank(
    tx,
    query: str,
    params: dict,
    ranks: list[int],
) -> None:
    """Execute one rank probe and append its non-null result in query order.

    Args:
        tx: Active Neo4j transaction from the surrounding chapter write; the caller retains transaction ownership.
        query: Exact Cypher for one fact-family and bound direction; e.g. ``query=_PROPERTY_LOWER_RANK_QUERY``.
        params: Bound values for the selected rank probe; e.g. ``params={"wid": "W0", "anchor": 12000000}`` when finding neighbors of the chapter-12 story rank.
        ranks: Mutable integer list receiving the queried neighbor rank, e.g. ``lower_ranks=[]``.

    Returns:

        None.

    Example:
        ``result = _append_adjacent_rank(tx=chapter_write_tx, query=_PROPERTY_LOWER_RANK_QUERY, params={"wid": "W0", "anchor": 12000000}, ranks=lower_ranks)``"""
    result = tx.run(query, **params)
    for rec in result:
        if rec["r"] is not None:
            ranks.append(int(rec["r"]))


def _dedupe_ranks(ranks: list[int]) -> list[int]:
    """Return ranks once each while preserving the probe order.

    A coordinate can be returned by both a fact's start and end, or by more
    than one storage family.  Neighbor selection only needs the coordinate
    set, while keeping first-seen order makes the helper deterministic for
    callers and test doubles.

    Args:
        ranks: Integer coordinates collected from the six adjacent probes.

    Returns:
        A new list containing each coordinate once, in first-seen order.
    """
    seen: set[int] = set()
    deduped: list[int] = []
    for rank in ranks:
        if rank not in seen:
            seen.add(rank)
            deduped.append(rank)
    return deduped


def _collect_adjacent_ranks(tx, world_id: str, anchor_rank: int) -> tuple[list[int], list[int]]:
    """Collect adjacent property, relationship, and event ranks by direction.

    Args:
        tx: Active Neo4j transaction from the surrounding chapter write; the caller retains transaction ownership.
        world_id: Storage-world identifier used by every probe; e.g. ``world_id="W0"``.
        anchor_rank: Rank around which neighboring facts are requested; e.g. ``anchor_rank=12``.

    Returns:

        Lower ranks in probe order and higher ranks in probe order.

    Example:
        ``lower_ranks, higher_ranks = _collect_adjacent_ranks(tx=chapter_write_tx, world_id="W0", anchor_rank=12000000)``"""
    params = {"wid": world_id, "anchor": anchor_rank}
    lo_ranks = []
    hi_ranks = []

    for query, ranks in (
        (_PROPERTY_LOWER_RANK_QUERY, lo_ranks),
        (_PROPERTY_HIGHER_RANK_QUERY, hi_ranks),
        (_RELATIONSHIP_LOWER_RANK_QUERY, lo_ranks),
        (_RELATIONSHIP_HIGHER_RANK_QUERY, hi_ranks),
        (_EVENT_LOWER_RANK_QUERY, lo_ranks),
        (_EVENT_HIGHER_RANK_QUERY, hi_ranks),
    ):
        _append_adjacent_rank(tx, query, params, ranks)

    return _dedupe_ranks(lo_ranks), _dedupe_ranks(hi_ranks)


def neighbors(tx, world_id: str, anchor_rank: int, rel: str) -> tuple[int, int]:
    """Return (lo, hi) boundary ranks for inserting around *anchor_rank*.

    rel == "before": insert before anchor → lo = nearest lower rank, hi = anchor
    rel == "after":  insert after anchor  → lo = anchor, hi = nearest higher rank
    rel == "around": insert near anchor  → lo = anchor - GAP//2, hi = anchor

    Args:
        tx: Active Neo4j transaction belonging to the chapter write; rank updates participate in that transaction and this helper does not commit it.
        world_id: Storage-world ID whose story counter is advanced; use ``"W0"`` for a single-line novel.
        anchor_rank: Resolved story-order rank used as the insertion anchor; e.g. ``12000000`` for a chapter-12 fact after twelve standard 1,000,000-step forward allocations.
        rel: Insertion position relative to the anchor: ``"before"``, ``"after"`` or ``"around"``.

    Returns:

        ``tuple[int, int]`` value

    Example:
        ``lower_bound, upper_bound = neighbors(tx=chapter_write_tx, world_id="W0", anchor_rank=12000000, rel="before")``"""
    if rel not in {"before", "after", "around"}:
        raise ValueError("rank insertion position must be before, after, or around")

    if rel == "around":
        lo = max(0, anchor_rank - GAP // 2)
        return lo, anchor_rank

    lo_ranks, hi_ranks = _collect_adjacent_ranks(tx, world_id, anchor_rank)

    if rel == "before":
        lo = max(lo_ranks) if lo_ranks else 0
        return lo, anchor_rank

    # rel == "after"
    hi = min(hi_ranks) if hi_ranks else anchor_rank + GAP
    return anchor_rank, hi


def _allocate_anchored_rank(
    tx,
    world_id: str,
    anchor_rank: int,
    rel: str,
    *,
    insertion_context: str,
) -> int:
    """Allocate and observe one strict midpoint for an anchored insertion.

    The caller must lock the world before invoking this helper when it is
    reading live neighbors.  Keeping boundary selection, strict midpoint
    validation, and frontier observation together ensures explicit and legacy
    anchor paths share the same no-collision contract.

    Args:
        tx: Active Neo4j transaction that owns the read and frontier update.
        world_id: Storage-world identifier for the insertion.
        anchor_rank: Existing story coordinate used as the insertion anchor.
        rel: Relative placement direction accepted by ``neighbors``.
        insertion_context: Human-readable context included in exhausted-gap
            errors, such as ``"before anchor event 'event-1'"``.

    Returns:
        The allocated midpoint, strictly between the selected bounds.

    Raises:
        ValueError: If the requested side has no integer midpoint remaining.
    """
    lo, hi = neighbors(tx, world_id, anchor_rank, rel)
    rank = rank_between(lo, hi)
    if rank is None:
        raise ValueError(
            f"no story-rank gap remains {insertion_context} between {lo} and {hi}"
        )
    observe_rank(tx, world_id, rank)
    return rank


def rank_for_event_anchor(
    tx,
    world_id: str,
    anchor_event_uid: str,
    anchor_position: str,
) -> int:
    """Allocate an open midpoint immediately before or after an event anchor.

    This is the explicit-anchor path used by normal fact and event writes.  It
    deliberately fails closed when the anchor cannot be resolved or when the
    neighboring ranks leave no integer midpoint; silently falling back to the
    world's forward frontier would change the caller's requested story order.

    Args:
        tx: Active Neo4j transaction containing the anchor and neighboring rows.
        world_id: Storage-qualified world ID used to scope both the anchor and
            all neighboring rank probes.
        anchor_event_uid: UID of an existing ``事件`` entity in ``world_id``.
        anchor_position: ``"before"`` or ``"after"``.

    Returns:
        A new integer rank strictly on the requested side of the anchor.

    Raises:
        ValueError: If the position is invalid, the anchor is absent/untimed, or
            no integer rank remains between the anchor and its neighbor.

    Example:
        ``rank_for_event_anchor(tx, "novel-a::W0", event_uid, "before")``
        returns the midpoint between the nearest lower rank and the event.
    """
    if not anchor_event_uid:
        raise ValueError("anchor_event_uid is required for anchored writes")
    if anchor_position not in {"before", "after"}:
        raise ValueError("anchor_position must be 'before' or 'after'")
    lock_world(tx, world_id)
    record = tx.run(
        "MATCH (n:Entity {uid: $uid, type: '事件', world_id: $wid}) "
        "RETURN n.story_from AS rank",
        uid=anchor_event_uid,
        wid=world_id,
    ).single()
    if record is None or record.get("rank") in (None, ""):
        raise ValueError(
            f"anchor event {anchor_event_uid!r} has no story rank in {world_id!r}"
        )
    try:
        anchor_rank = int(record["rank"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"anchor event {anchor_event_uid!r} has an invalid story rank"
        ) from exc

    return _allocate_anchored_rank(
        tx,
        world_id,
        anchor_rank,
        anchor_position,
        insertion_context=f"{anchor_position} anchor event {anchor_event_uid!r}",
    )


def _placement_anchor_rank(
    tx, world_id: str, anchor: StoryAnchor, *, novel_id: str,
) -> int:
    """Resolve one event or fact endpoint inside the locked story world."""
    uid, endpoint = anchor.uid.strip(), anchor.endpoint
    params = {"uid": uid, "wid": world_id, "nid": novel_id}
    record = tx.run(
        "MATCH (n:Entity {uid: $uid, world_id: $wid, novel_id: $nid, type: '事件'}) "
        "RETURN n.story_from AS story_from, n.story_until AS story_until",
        **params,
    ).single()
    if record is None:
        record = tx.run(
            "MATCH (:Entity {novel_id: $nid})-[r {uid: $uid, world_id: $wid, novel_id: $nid}]->"
            "(:Entity {novel_id: $nid}) "
            "RETURN r.story_from AS story_from, r.story_until AS story_until",
            **params,
        ).single()
    if record is None:
        raise ValueError(
            f"story placement anchor {uid!r} was not found in {world_id!r}"
        )

    raw = record.get("story_from" if endpoint == "start" else "story_until")
    if raw in (None, ""):
        raise ValueError(
            f"story placement anchor {uid!r} has no {endpoint} rank in {world_id!r}"
        )
    try:
        rank = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"story placement anchor {uid!r} has an invalid {endpoint} rank"
        ) from exc
    if rank < 0:
        raise ValueError("story placement anchor rank must be non-negative")
    return rank


def _all_story_ranks(
    tx, world_id: str, lo: int, hi: int, *, novel_id: str,
) -> list[int]:
    """Return every occupied coordinate inside an insertion interval."""
    params = {"wid": world_id, "nid": novel_id, "lo": lo, "hi": min(hi, 2**63 - 1)}
    ranks: list[int] = [lo, hi]
    for query in (
        "MATCH (n:Entity {world_id: $wid, novel_id: $nid, type: '事件'}) "
        "UNWIND [toInteger(n.story_from), toInteger(n.story_until)] AS rank "
        "WITH rank WHERE rank >= $lo AND rank <= $hi RETURN DISTINCT rank AS rank",
        "MATCH ()-[r {world_id: $wid, novel_id: $nid}]->() "
        "UNWIND [toInteger(r.story_from), toInteger(r.story_until)] AS rank "
        "WITH rank WHERE rank >= $lo AND rank <= $hi RETURN DISTINCT rank AS rank",
        "MATCH (:Entity {novel_id: $nid})-[:HAS_HISTORY]->(h:PropHistory {world_id: $wid, novel_id: $nid}) "
        "UNWIND range(1, h.ver) AS vi "
        "WITH h['v' + toString(vi)] AS arr "
        "WHERE arr IS NOT NULL AND size(arr) >= 3 "
        "UNWIND [toInteger(arr[1]), toInteger(arr[2])] AS rank "
        "WITH rank WHERE rank >= $lo AND rank <= $hi RETURN DISTINCT rank AS rank",
    ):
        for record in tx.run(query, **params):
            raw = record.get("rank")
            if raw not in (None, ""):
                ranks.append(int(raw))
    return sorted(set(ranks))


def _largest_open_gap(
    tx, world_id: str, lo: int, hi: int, *, novel_id: str,
) -> tuple[int, int]:
    """Choose the widest consecutive occupied gap, preferring the earliest."""
    coordinates = _all_story_ranks(tx, world_id, lo, hi, novel_id=novel_id)
    gaps = [
        (left, right)
        for left, right in zip(coordinates, coordinates[1:])
        if right - left > 1
    ]
    if not gaps:
        raise ValueError(
            f"no story-rank gap remains for placement between {lo} and {hi}"
        )
    return max(gaps, key=lambda pair: (pair[1] - pair[0], -pair[0]))


def rank_for_placement(
    tx,
    world_id: str,
    placement: StoryPlacement,
    *,
    novel_id: str,
    lower_bound: int | None = None,
) -> int:
    """Allocate and observe one vacant rank while holding the world lock.

    Args:
        tx: Caller-owned Neo4j transaction. The lock remains held until it ends.
        world_id: Storage-qualified world ID.
        placement: Scoped relative endpoints and optional inclusive past bound.
        novel_id: Novel owning the world and any endpoint records.
        lower_bound: Additional exclusive lower bound, normally a fact start.

    Returns:
        The newly allocated integer, within all supplied bounds.

    Raises:
        ValueError: An endpoint is missing, bounds conflict, or the interval is full.
    """
    frontier = lock_world(tx, world_id)
    after, before = placement.after, placement.before
    fallback = placement.fallback_upper_rank
    if fallback is not None and fallback > frontier:
        raise ValueError(f"past upper rank {fallback} exceeds the world frontier {frontier}")
    if after:
        lo = _placement_anchor_rank(tx, world_id, after, novel_id=novel_id)
    else:
        lo = 0 if before else -1
    if lower_bound is not None:
        lo = max(lo, lower_bound)

    if before:
        hi = _placement_anchor_rank(tx, world_id, before, novel_id=novel_id)
    elif after:
        _, hi = neighbors(tx, world_id, lo, "after")
    elif fallback is not None:
        hi = fallback + 1
    else:
        raise ValueError("placement requires an upper bound")

    if fallback is not None:
        hi = min(hi, fallback + 1)

    if hi <= lo:
        raise ValueError(
            f"story placement bounds are reversed or equal: {lo} and {hi}"
        )
    if before and not after:
        nearest_lower, _ = neighbors(tx, world_id, hi, "before")
        gap_lo = max(lo, nearest_lower)
        rank = rank_between(gap_lo, hi)
    elif before or not after:
        gap_lo, gap_hi = _largest_open_gap(
            tx, world_id, lo, hi, novel_id=novel_id
        )
        rank = rank_between(gap_lo, gap_hi)
    else:
        rank = rank_between(lo, hi)
    if rank is None:
        raise ValueError(f"no story-rank gap remains for placement between {lo} and {hi}")
    observe_rank(tx, world_id, rank)
    return rank


def assign_rank(tx, world_id: str, temporal: dict | None) -> int:
    """Top-level rank dispatcher — called by property_manager / transaction.

    temporal == None or mode=="current"  →  next_rank() (forward narrative).
    mode == "past"                       →  rank_between insertion.

    Past requests supply the caller's previously resolved ``_anchor_rank``.
    Missing anchors and exhausted bounds raise distinct placement errors.

    Returns an int rank suitable for writing into story_from / PropHistory arr[1].

    Args:
        tx: Active Neo4j transaction belonging to the chapter write; rank updates participate in that transaction and this helper does not commit it.
        world_id: Storage-world ID whose story counter is advanced; use ``"W0"`` for a single-line novel.
        temporal: ``None`` or mapping with ``mode``; for past insertion, also provide ``rel`` and the pre-resolved ``_anchor_rank``. Missing ``_anchor_rank`` raises ``ValueError``.

    Returns:

        ``int`` value

    Example:
        ``story_rank = assign_rank(tx=chapter_write_tx, world_id="W0", temporal={"mode": "past", "rel": "before", "_anchor_rank": 12000000})``"""
    if temporal is None:
        return next_rank(tx, world_id)

    mode = temporal.get("mode", "current")
    if mode == "current":
        return next_rank(tx, world_id)

    rel = temporal.get("rel", "before")

    anchor_rank = temporal.get("_anchor_rank")
    if anchor_rank is None:
        raise ValueError(
            "past insertion anchor is missing: _anchor_rank is required"
        )

    try:
        anchor_rank = int(anchor_rank)
    except (TypeError, ValueError) as exc:
        raise ValueError("past insertion anchor must be an integer") from exc

    lock_world(tx, world_id)
    return _allocate_anchored_rank(
        tx,
        world_id,
        anchor_rank,
        rel,
        insertion_context=f"for past {rel} insertion",
    )
