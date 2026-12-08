"""Versioned chapter-gold loading and deterministic chapter-delta audit metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from graphMemory.models.registry import RELATION_REGISTRY

PARTICIPANT_RELATION = "PARTICIPATED_IN"
EVENT_TYPE = "事件"

# Symmetric relations have no direction to get wrong, so they match either way
# regardless of a chapter's `bidirectional` flag — gold sets that flag
# inconsistently (ch15 marks a symmetric HOSTILE_TO as directional).
SYMMETRIC = frozenset(
    name for name, meta in RELATION_REGISTRY.items() if getattr(meta, "reversible", False)
)


def build_gold_alias_map(corpus: "GoldCorpus") -> dict[str, str]:
    """
    Build a lookup from every gold surface form to the name declared at first creation.

    Gold aliases declared in ``new_entities[].aliases`` and later ``entity_updates[].new_aliases`` resolve to the original canonical name. In the test corpus, chapter 1 creates ``女人`` with alias ``密码专家`` and chapter 2 reveals ``CC``; all three map to ``女人``.

    Args:
        corpus: Loaded GoldCorpus containing entity creations and later alias updates for the same novel.

    Returns:
        Mapping from each declared surface name to its canonical creation name; undeclared names are absent.

    Example:
        ``corpus = GoldCorpus({1: GoldChapter("ch.1", new_entities=({"name": "女人", "type": "人物", "aliases": ["密码专家"]},)), 2: GoldChapter("ch.2", entity_updates=({"name": "女人", "new_aliases": ["CC"]},))})`` followed by ``build_gold_alias_map(corpus)`` returns ``{"女人": "女人", "密码专家": "女人", "CC": "女人"}``.
    """

    canonical: dict[str, str] = {}
    for number in sorted(corpus.chapters):
        for item in corpus.chapter(number).new_entities:
            name = str(item.get("name", ""))
            if not name:
                continue
            canonical.setdefault(name, name)
            for alias in item.get("aliases") or ():
                canonical.setdefault(str(alias), name)
    for number in sorted(corpus.chapters):
        for item in corpus.chapter(number).entity_updates:
            name = str(item.get("name", ""))
            if not name:
                continue
            target = canonical.get(name, name)
            canonical.setdefault(name, target)
            for alias in item.get("new_aliases") or ():
                canonical.setdefault(str(alias), target)
    return canonical


def match_relations(gold: set, actual: set, *, any_direction=False,
                    bidirectional=frozenset()) -> tuple[set, set]:
    """
    Match expected relation triples and report which extracted triples each match consumes.

    Direct orientation always matches. Reverse orientation matches when ``any_direction`` is true, the relation is registered symmetric, or the exact gold triple appears in ``bidirectional``. Keeping consumed actual triples separate prevents a reversed match from also appearing as an extra.

    Args:
        gold: Set of ``(source_name, relation_type, target_name)`` triples from one gold chapter.
        actual: Set of typed graph-extraction triples in stored source/target orientation.
        any_direction: Whether to allow reverse matches for every relation; the comparator uses this only for its diagnostic any-direction metric.
        bidirectional: Gold triples whose YAML row explicitly sets ``bidirectional: true``.

    Returns:
        Pair ``(matched_gold, consumed_actual)``. The first set preserves gold orientation; the second contains the exact observed orientation used for each match.

    Example:
        With gold ``("天庭", "HOSTILE_TO", "方源")`` and actual ``("方源", "HOSTILE_TO", "天庭")``, ``match_relations({("天庭", "HOSTILE_TO", "方源")}, {("方源", "HOSTILE_TO", "天庭")})`` matches and consumes the reverse triple because ``HOSTILE_TO`` is registered symmetric.
    """

    matched, consumed = set(), set()
    for triple in gold:
        source, relation, target = triple
        reverse = (target, relation, source)
        if triple in actual:
            matched.add(triple)
            consumed.add(triple)
        elif reverse in actual and (
            any_direction or relation in SYMMETRIC or triple in bidirectional
        ):
            matched.add(triple)
            consumed.add(reverse)
    return matched, consumed


def _alias_name(alias) -> str:
    """Extract a name from either a plain alias or a gold alias mapping.

    Args:
        alias: String alias or mapping with a ``name`` key; e.g. ``{"name": "CC"}``.

    Returns:

        Alias name coerced to string, or an empty string when a mapping has no name.

    Example:
        ``name = _alias_name({"name": "CC"})``."""
    if isinstance(alias, dict):
        return str(alias.get("name", ""))
    return str(alias)


@dataclass(frozen=True)
class GoldChapter:
    """
    Hold the gold extraction delta for one chapter as typed tuple fields.

    The record mirrors the chapter YAML keys. It does not validate graph identities or infer missing fields; ``GoldCorpus.load`` converts the YAML lists to tuples before constructing it.

    Attributes:
        chapter: Gold chapter label such as ``"ch.1"``.
        new_entities: Expected entity mappings with ``name`` and ``type``; alias declarations may use ``aliases``.
        entity_updates: Expected updates to existing entities, including newly revealed aliases.
        new_relations: Expected relation mappings with source/target names and relation ``type``.
        invalidated_relations: Expected relation invalidations for this chapter.
        new_events: Expected event mappings, including optional participants.
        event_updates: Expected updates to existing events.
        notes: Free-text corpus-author notes.

    Args:
        chapter: Chapter label matching the corpus filename convention, for example ``"ch.1"``.
        new_entities: Tuple of expected entity dictionaries; for the alias test this contains ``{"name": "女人", "type": "人物", "aliases": ["密码专家"]}``.
        entity_updates: Tuple of later entity-update dictionaries, such as ``{"name": "女人", "new_aliases": ["CC"]}``.
        new_relations: Tuple of source/type/target relation dictionaries.
        invalidated_relations: Tuple of relations whose prior validity ends in this chapter.
        new_events: Tuple of event dictionaries with names, summaries, and optional participants.
        event_updates: Tuple of event-update dictionaries.
        notes: Tuple of corpus annotations, defaulting to empty.

    Returns:
        Immutable GoldChapter value; tuple fields retain the supplied records without deep-copying their mappings.

    Example:
        ``chapter = GoldChapter("ch.1", new_entities=({"name": "女人", "type": "人物", "aliases": ["密码专家"]},))`` represents the creation row used by the gold alias comparison test.
    """
    chapter: str
    new_entities: tuple[dict[str, Any], ...] = ()
    entity_updates: tuple[dict[str, Any], ...] = ()
    new_relations: tuple[dict[str, Any], ...] = ()
    invalidated_relations: tuple[dict[str, Any], ...] = ()
    new_events: tuple[dict[str, Any], ...] = ()
    event_updates: tuple[dict[str, Any], ...] = ()
    notes: tuple[str, ...] = ()


class GoldCorpus:
    """
    Store chapter-number keyed GoldChapter records with stable corpus identity metadata.

    Construction sorts chapter numbers but does not load files or verify filename/chapter agreement; use ``load`` for YAML-backed corpora.

    Attributes:
        chapters: Mapping keyed by integer chapter number, ordered numerically at construction.
        corpus_id: Stable corpus name copied into audit reports.
        version: Corpus version string copied into audit reports.

    Args:
        chapters: Mapping from one-based chapter number to GoldChapter records.
        corpus_id: Optional stable corpus identifier used in reports.
        version: Corpus version, default ``"1"``.

    Returns:
        GoldCorpus with a sorted copy of the chapter mapping and the supplied metadata.

    Example:
        ``corpus = GoldCorpus({1: GoldChapter("ch.1", new_entities=({"name": "女人", "type": "人物"},))}, corpus_id="alias-test", version="1")`` constructs a one-chapter corpus for comparator tests.
    """
    def __init__(self, chapters: dict[int, GoldChapter], *, corpus_id="", version="1"):
        """
        Create a corpus from integer chapter numbers and GoldChapter records.

        Args:
            chapters: Mapping from one-based chapter number to GoldChapter; the constructor stores a numerically sorted copy.
            corpus_id: Stable identifier copied into report metadata, default empty.
            version: Version string copied into report metadata, default ``"1"``.

        Returns:
            None; the new object exposes ``chapters``, ``corpus_id``, and ``version``.

        Example:
            ``corpus = GoldCorpus({1: GoldChapter("ch.1"), 2: GoldChapter("ch.2")}, corpus_id="tcjbf-gold", version="2")`` stores the two chapter records in numeric order.
        """
        self.chapters = dict(sorted(chapters.items()))
        self.corpus_id = corpus_id
        self.version = version

    @classmethod
    def load(cls, root, *, corpus_id="", version="1"):
        """
        Load chapter gold YAML files and validate each declared chapter against its filename.

        Args:
            root: Directory containing files named ``ch<number>.yaml``.
            corpus_id: Optional identifier attached to the loaded corpus and reports.
            version: Optional corpus version string, default ``"1"``.

        Returns:
            GoldCorpus whose integer chapter keys are parsed from filenames and whose YAML list fields are stored as tuples.

        Raises:
            ValueError: No matching chapter files exist, or a YAML ``chapter`` value disagrees with the filename-derived label.
            OSError: A matching YAML file cannot be read. YAML parser errors are propagated.

        Example:
            The alias audit fixture writes ``ch1.yaml`` with ``女人`` and ``密码专家`` and ``ch2.yaml`` with the later ``CC`` reveal; ``GoldCorpus.load(fixture_dir, corpus_id="alias-audit")`` loads both chapter deltas for the alias-map check.
        """
        root = Path(root).resolve()
        chapters = {}
        for path in sorted(root.glob("ch*.yaml"), key=_chapter_number):
            number = _chapter_number(path)
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            chapter = str(payload.get("chapter", f"ch.{number}"))
            expected = f"ch.{number}"
            if chapter != expected:
                raise ValueError(f"gold chapter mismatch in {path.name}: {chapter!r} != {expected!r}")
            chapters[number] = GoldChapter(
                chapter=chapter,
                new_entities=tuple(payload.get("new_entities") or ()),
                entity_updates=tuple(payload.get("entity_updates") or ()),
                new_relations=tuple(payload.get("new_relations") or ()),
                invalidated_relations=tuple(payload.get("invalidated_relations") or ()),
                new_events=tuple(payload.get("new_events") or ()),
                event_updates=tuple(payload.get("event_updates") or ()),
                notes=tuple(str(item) for item in payload.get("notes") or ()),
            )
        if not chapters:
            raise ValueError(f"no ch*.yaml gold files found under {root}")
        return cls(chapters, corpus_id=corpus_id, version=version)

    def chapter(self, number: int) -> GoldChapter:
        """
        Return one gold record by its one-based integer chapter number.

        Args:
            number: Integer chapter number derived from the ``ch<number>.yaml`` filename.

        Returns:
            The matching GoldChapter object, including its expected extraction delta.

        Raises:
            KeyError: The corpus has no record for that chapter number; the raised message identifies the missing number.

        Example:
            ``gold = corpus.chapter(2)`` selects the chapter-2 update that reveals ``CC`` as an alias of ``女人`` in the alias fixture.
        """
        try:
            return self.chapters[number]
        except KeyError as exc:
            raise KeyError(f"gold chapter not found: {number}") from exc


@dataclass
class ChapterGoldComparator:
    """
    Compare one chapter's extracted delta with gold while carrying entity identity across chapter comparisons.

    Participants are scored separately from ordinary relations because event creation emits PARTICIPATED_IN edges while gold can declare participants inside ``new_events``. Gold-declared aliases canonicalize both gold and agent surfaces; symmetric relations match in either graph orientation, with an additional any-direction diagnostic metric. Semantic event alignment is optional and injected: the aligner must expose ``align(chapter, gold_events, agent_events)`` and return a mapping from gold event name to agent event name. Without it, ``event_semantic`` remains exact-name matching and ``deferred.semantic_alignment`` is true.

    Attributes:
        uid_to_name: Cache of extracted graph UIDs to observed names.
        resolve_uid: Optional fallback resolver used when an edge refers to a UID not in the current change batch.
        alias_map: Gold surface-name to canonical-name lookup.
        aligner: Optional semantic event aligner.
        uid_surfaces: Observed names and aliases bound to each extracted UID.

    Args:
        uid_to_name: Optional existing UID/name ledger for earlier chapter changes.
        resolve_uid: Optional callable that looks up a missing UID from GraphMemory.
        alias_map: Gold alias map; ``for_corpus`` builds it from all loaded chapters.
        aligner: Optional object implementing the event ``align`` contract above.
        uid_surfaces: Optional existing per-UID alias surface sets.

    Returns:
        Mutable comparator whose UID/name ledger is updated as ``compare`` consumes change records.

    Example:
        ``corpus = GoldCorpus({1: GoldChapter("ch.1", new_entities=({"name": "女人", "type": "人物", "aliases": ["密码专家"]},)), 2: GoldChapter("ch.2", entity_updates=({"name": "女人", "new_aliases": ["CC"]},))}); comparator = ChapterGoldComparator.for_corpus(corpus)`` creates a comparator that treats all three surfaces as the chapter-1 canonical identity.
    """

    uid_to_name: dict[str, str] = field(default_factory=dict)
    resolve_uid: Callable[[str], str | None] | None = None
    alias_map: dict[str, str] = field(default_factory=dict)
    aligner: Any = None
    uid_surfaces: dict[str, set] = field(default_factory=dict)

    @classmethod
    def for_corpus(cls, corpus: "GoldCorpus", **kwargs) -> "ChapterGoldComparator":
        """
        Build a comparator whose alias map includes every creation and later-reveal alias in the corpus.

        Args:
            corpus: Loaded gold corpus for the novel being audited.
            **kwargs: ChapterGoldComparator fields such as a GraphMemory ``resolve_uid`` callback or a semantic event ``aligner``; unsupported names are rejected by the constructor.

        Returns:
            Comparator initialized with ``build_gold_alias_map(corpus)`` and the supplied optional collaborators.

        Example:
            Given the two-chapter alias fixture where ``女人`` is later called ``CC``, ``ChapterGoldComparator.for_corpus(corpus)`` configures comparisons to score ``CC`` against the canonical ``女人`` identity.
        """
        return cls(alias_map=build_gold_alias_map(corpus), **kwargs)

    def compare(self, gold: GoldChapter, changes) -> dict[str, Any]:
        """
        Compare one chapter's typed extraction changes with its gold expectations.

        Args:
            gold: GoldChapter delta for the same chapter being compared.
            changes: Iterable of typed GraphMemory change records, such as EntityCreated and EdgeCreated; records update the comparator's UID/name and alias ledgers before metrics are computed.

        Returns:
            Mapping containing ``chapter``; per-dimension ``entity``, ``event``, ``event_semantic``, ``event_participant``, ``relation``, and ``relation_any_direction`` metrics; participant-edge totals; semantic event pairs; unresolved edge UIDs; and deferred update/invalidation counts. Each metric contains counts, coverage, precision, missing items, and extras.

        Example:
            For the chapter-1 gold row creating ``女人`` with alias ``密码专家``, comparing the test's ``EntityCreated(uid="u1", name="面具女", type="人物", aliases=[{"name": "密码专家"}])`` credits the entity through its declared alias rather than reporting a miss plus an extra.
        """
        materialized = list(changes)
        for change in materialized:
            uid = str(getattr(change, "uid", "") or "")
            name = str(getattr(change, "name", "") or "")
            if uid and name:
                self.uid_to_name[uid] = name
            if not uid:
                continue
            surfaces = self.uid_surfaces.setdefault(uid, set())
            if name:
                surfaces.add(name)
            for alias in (
                *(getattr(change, "aliases", None) or ()),
                *(getattr(change, "added_aliases", None) or ()),
            ):
                resolved = _alias_name(alias)
                if resolved:
                    surfaces.add(resolved)

        normalize = self._normalize
        gold_entities = {
            (normalize(str(item.get("name", ""))), str(item.get("type", "")))
            for item in gold.new_entities
            if str(item.get("type", "")) != EVENT_TYPE
        }
        gold_event_summaries = {
            str(item.get("name", "")): str(item.get("summary", "") or "")
            for item in gold.new_events
            if item.get("name")
        }
        gold_events = set(gold_event_summaries)

        gold_relations, gold_participants, bidirectional = set(), set(), set()
        for item in gold.new_relations:
            source = normalize(str(item.get("source", "")))
            target = normalize(str(item.get("target", "")))
            relation = str(item.get("type", ""))
            if relation == PARTICIPANT_RELATION:
                gold_participants.add((str(item.get("target", "")), source))
            else:
                gold_relations.add((source, relation, target))
                if bool(item.get("bidirectional")):
                    bidirectional.add((source, relation, target))
        gold_participants |= {
            (str(event.get("name", "")), normalize(str(person.get("name", ""))))
            for event in gold.new_events
            for person in event.get("participants") or ()
            if person.get("name")
        }

        agent_entities = set()
        agent_event_summaries: dict[str, str] = {}
        agent_relations, participant_edges = set(), set()
        unresolved = set()
        for change in materialized:
            kind = type(change).__name__
            if kind == "EntityCreated":
                if str(change.type) == EVENT_TYPE:
                    agent_event_summaries[str(change.name)] = str(
                        getattr(change, "summary", "") or ""
                    )
                else:
                    agent_entities.add((self._canonical(str(change.uid)), str(change.type)))
            elif kind == "EdgeCreated":
                source = self._name(change.source_uid)
                target = self._name(change.target_uid)
                if not source:
                    unresolved.add(str(change.source_uid))
                if not target:
                    unresolved.add(str(change.target_uid))
                if not (source and target):
                    continue
                source = self._canonical(str(change.source_uid))
                target = self._canonical(str(change.target_uid))
                if str(change.relation) == PARTICIPANT_RELATION:
                    participant_edges.add((target, source))   # (event, participant)
                else:
                    agent_relations.add((source, str(change.relation), target))

        agent_events = set(agent_event_summaries)
        event_pairs = {name: name for name in gold_events & agent_events}
        semantic_pairs = {}
        if self.aligner is not None:
            semantic_pairs = self.aligner.align(
                gold.chapter,
                {k: v for k, v in gold_event_summaries.items() if k not in event_pairs},
                {k: v for k, v in agent_event_summaries.items() if k not in event_pairs.values()},
            ) or {}
            for gold_name, agent_name in semantic_pairs.items():
                event_pairs.setdefault(gold_name, agent_name)

        agent_to_gold_event = {agent: gold_name for gold_name, agent in event_pairs.items()}
        scorable_gold_participants = {
            item for item in gold_participants if item[0] in event_pairs
        }
        scorable_agent_participants = {
            (agent_to_gold_event[event], person)
            for event, person in participant_edges
            if event in agent_to_gold_event
        }

        matched, consumed = match_relations(
            gold_relations, agent_relations, bidirectional=bidirectional,
        )
        any_matched, any_consumed = match_relations(
            gold_relations, agent_relations, any_direction=True,
        )
        return {
            "chapter": gold.chapter,
            "entity": _set_metrics(gold_entities, agent_entities),
            "event": _set_metrics(gold_events, agent_events),
            "event_semantic": _set_metrics(
                gold_events, agent_events,
                matched=set(event_pairs), consumed=set(event_pairs.values()),
            ),
            "event_participant": _set_metrics(
                scorable_gold_participants, scorable_agent_participants,
            ),
            "relation": _set_metrics(
                gold_relations, agent_relations, matched=matched, consumed=consumed,
            ),
            "relation_any_direction": _set_metrics(
                gold_relations, agent_relations,
                matched=any_matched, consumed=any_consumed,
            ),
            "participant_edges_total": len(participant_edges),
            "participant_edges_on_unmatched_events": (
                len(participant_edges) - len(scorable_agent_participants)
            ),
            "semantic_event_pairs": [list(pair) for pair in sorted(semantic_pairs.items())],
            "unresolved_edge_uids": sorted(unresolved),
            "deferred": {
                "entity_updates": len(gold.entity_updates),
                "invalidated_relations": len(gold.invalidated_relations),
                "event_updates": len(gold.event_updates),
                "semantic_alignment": self.aligner is None,
            },
        }

    def _normalize(self, name: str) -> str:
        """
        Resolve a surface name through the gold alias map, leaving undeclared names unchanged.

        Args:
            name: Extracted or gold entity surface form, such as ``"密码专家"``.

        Returns:
            Canonical creation name when the surface is declared as an alias; otherwise the original string.

        Example:
            With the alias fixture map ``{"女人": "女人", "密码专家": "女人", "CC": "女人"}``, ``comparator._normalize("CC")`` returns ``"女人"``.
        """
        return self.alias_map.get(name, name)

    def _canonical(self, uid: str) -> str:
        """
        Resolve an extracted UID through its observed surfaces and the gold alias map.

        Args:
            uid: Graph entity UID already associated with a name/alias in this comparison, or resolvable by ``resolve_uid``.

        Returns:
            Canonical gold name for any bound surface present in ``alias_map``; otherwise the current name, or the UID itself when no name can be resolved.

        Example:
            With ``uid_to_name={"u1": "面具女"}``, ``uid_surfaces={"u1": {"密码专家"}}``, and the alias fixture map mapping ``密码专家`` to ``女人``, ``comparator._canonical("u1")`` returns ``"女人"``.
        """

        primary = self._name(uid) or uid
        for surface in (primary, *sorted(self.uid_surfaces.get(uid, ()))):
            if surface in self.alias_map:
                return self.alias_map[surface]
        return primary

    def _name(self, uid: str) -> str | None:
        """
        Look up a graph UID in the per-comparison name ledger, then use the optional injected resolver.

        Args:
            uid: Extracted graph entity UID from an EdgeCreated endpoint.

        Returns:
            Resolved entity name string, caching resolver results in ``uid_to_name``; returns None when both lookup paths miss.

        Example:
            With ``uid_to_name={"u1": "女人"}``, ``comparator._name("u1")`` returns ``"女人"`` without querying GraphMemory.
        """
        name = self.uid_to_name.get(uid)
        if name:
            return name
        if self.resolve_uid is not None:
            name = self.resolve_uid(uid)
            if name:
                self.uid_to_name[uid] = name
                return name
        return None


def _set_metrics(gold, actual, *, matched=None, consumed=None):
    """
    Compute precision/coverage counts and JSON-compatible missing/extra values for one scoring dimension.

    ``matched`` is expressed in gold orientation. ``consumed`` identifies actual values used by those matches; it can differ from matched for direction-insensitive relation comparisons.

    Args:
        gold: Set of expected hashable values for this dimension.
        actual: Set of extracted hashable values in their observed orientation.
        matched: Optional gold-oriented values considered matched; defaults to the exact intersection.
        consumed: Optional actual values consumed by those matches; defaults to ``matched``.

    Returns:
        Mapping with ``gold``, ``actual``, ``matched`` counts, six-decimal ``coverage`` and ``precision``, and JSON-ready sorted ``missing`` and ``extra`` lists. Empty denominators produce zero rather than division errors.

    Example:
        For the alias fixture after canonicalization, ``_set_metrics({("女人", "人物")}, {("女人", "人物")})`` returns one gold, actual, and matched value with coverage and precision both 1.0.
    """

    matched = set(gold & actual if matched is None else matched)
    missing = set(gold) - matched
    extra = set(actual) - set(matched if consumed is None else consumed)
    return {
        "gold": len(gold),
        "actual": len(actual),
        "matched": len(matched),
        "coverage": round(len(matched) / max(len(gold), 1), 6),
        "precision": round(len(matched) / max(len(actual), 1), 6),
        "missing": [_json_key(item) for item in sorted(missing)],
        "extra": [_json_key(item) for item in sorted(extra)],
    }


def _json_key(value):
    """Convert tuple keys to JSON-compatible lists and pass other values through.

    Args:
        value: Hashable or scalar metric value; e.g. ``("A", "R", "B")``.

    Returns:

        List for tuple input; otherwise the original value.

    Example:
        ``encoded = _json_key(("A", "R", "B"))``."""
    return list(value) if isinstance(value, tuple) else value


def _chapter_number(path: Path) -> int:
    """
    Parse the numeric chapter suffix from a gold YAML filename.

    Args:
        path: Path whose stem begins with ``ch`` followed only by decimal digits.

    Returns:
        Integer chapter number used as the GoldCorpus key and sort order.

    Raises:
        ValueError: The stem has no numeric suffix after its ``ch`` prefix.

    Example:
        ``_chapter_number(Path("ch15.yaml"))`` returns ``15`` so chapter 15 sorts after chapter 2.
    """
    stem = path.stem
    suffix = stem[2:]
    if not suffix.isdigit():
        raise ValueError(f"invalid gold filename: {path.name}")
    return int(suffix)
