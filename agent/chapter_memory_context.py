"""Bounded, chapter-scoped context exposed to the chapter MemoryAgent.

The graph reader/writer are deliberately not part of this module.  Graph access is
provided by the existing ``MemoryAgent`` graph tool layer; this module owns the
other half of the extraction contract: the approved chapter evidence and the
read-only Wiki snapshot from which a Wiki proposal may be made.  A proposal is
only collected here.  The ChapterOrchestrator validates and applies it inside the
same Workspace/graph saga.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from agent.tools import ToolBinding, ToolDefinition, ToolPolicy
from agent.world_context import worlds_with_descriptions


_MAX_SOURCE_CHARS = 12_000
_MAX_PROSE_ITEMS = 8
_MAX_LOG_ITEMS = 15
_MAX_WIKI_ITEMS = 50


def _digest(text: str) -> str:
    """Return the stable UTF-8 revision used by source-range evidence."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_copy(value: Any) -> Any:
    """Make a JSON-safe copy so model-facing context cannot mutate stores."""

    if hasattr(value, "__dict__") and not isinstance(value, type):
        value = vars(value)
    if isinstance(value, Mapping):
        return {str(key): _json_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_copy(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _bounded(text: str, limit: int = _MAX_SOURCE_CHARS) -> tuple[str, bool]:
    """Keep a deterministic prefix while retaining the full-source revision."""

    value = str(text or "")
    return value[:limit], len(value) > limit


class ChapterMemoryContextPort(Protocol):
    """Narrow read/proposal port consumed by a chapter MemoryAgent.

    Implementations must not write a Workspace file or graph record from a read
    or ``submit_wiki_changes`` call.  The returned proposal is applied only by
    ``ChapterOrchestrator`` after graph extraction has completed.
    """

    novel_id: str
    chapter: int
    primary_world_id: str
    active_world_ids: tuple[str, ...]
    chapter_revision: str

    def prompt_payload(self) -> Mapping[str, Any]: ...

    def read_chapter(
        self,
        chapter: int | None = None,
        *,
        start: int = 0,
        end: int | None = None,
        revision: str | None = None,
    ) -> Mapping[str, Any]: ...

    def read_summary(self, chapter: int | None = None) -> Mapping[str, Any]: ...

    def read_effective_change_log(self, chapter: int | None = None) -> Mapping[str, Any]: ...

    def read_wiki(self, section: str, item_id: str | None = None) -> Mapping[str, Any]: ...

    def submit_wiki_changes(self, changes: Mapping[str, Any] | None = None, **kwargs: Any) -> Mapping[str, Any]: ...

    @property
    def pending_wiki_changes(self) -> tuple[Mapping[str, Any], ...]: ...


def submit_wiki_changes_binding(context: ChapterMemoryContextPort) -> ToolBinding:
    """Create the typed MemoryAgent binding for deferred Wiki proposals.

    The handler is intentionally the context's proposal collector rather than a
    Workspace writer.  The ChapterOrchestrator consumes the collected records
    after graph extraction and applies the existing ``WorkspaceToolLayer``
    operations inside its transaction.
    """

    return ToolBinding(
        capability_id="memory.wiki.submit",
        definition=ToolDefinition(
            name="submit_wiki_changes",
            description=(
                "提交当前章节的 Wiki 变更提案。只能记录伏笔和故事线的变更，"
                "不会直接写文件；必须提供当前已批准正文的 source_range "
                "(chapter/start/end/revision)。若正文证据归属特定世界，请填写 source_range.world_id。"
                "修改现有伏笔或故事线时使用读取到的 ID。"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "source_range": {
                        "type": "object",
                        "properties": {
                            "chapter": {"type": "integer", "minimum": 1},
                            "start": {"type": "integer", "minimum": 0},
                            "end": {"type": "integer", "minimum": 1},
                            "revision": {"type": "string", "minLength": 64, "maxLength": 64},
                            "world_id": {"type": "string", "minLength": 1},
                        },
                        "required": ["start", "end", "revision"],
                        "additionalProperties": False,
                    },
                    "storylines_touched": {
                        "type": "array", "items": {"type": "string"}, "maxItems": 50,
                    },
                    "storyline_updates": {
                        "type": "array", "maxItems": 50,
                        "items": {"type": "object", "properties": {
                            "storyline_id": {"type": "string", "minLength": 1},
                            "new_beats": {"type": "array", "items": {"type": "object"}},
                            "current_state": {"type": "string"},
                            "open_hook": {"type": "string"},
                            "status": {"type": "string"},
                        }, "required": ["storyline_id", "new_beats"], "additionalProperties": False},
                    },
                    "foreshadow_add": {
                        "type": "array", "maxItems": 50,
                        "items": {"type": "object", "properties": {
                            "id": {"type": "string", "minLength": 1},
                            "description": {"type": "string", "minLength": 1},
                            "planted_chapter": {"type": "integer", "minimum": 1},
                            "expected_payoff_start": {"type": "integer", "minimum": 1},
                            "expected_payoff_end": {"type": "integer", "minimum": 1},
                            "status": {"type": "string", "enum": ["open"]},
                            "entities": {"type": "array", "items": {"type": "string"}},
                            "notes": {"type": "string"},
                        }, "required": ["id", "description", "planted_chapter", "expected_payoff_start", "expected_payoff_end"], "additionalProperties": False},
                    },
                    "foreshadow_pay": {
                        "type": "array", "items": {"type": "string"}, "maxItems": 50,
                    },
                    "foreshadow_abandon": {
                        "type": "array", "maxItems": 50,
                        "items": {"type": "object", "properties": {
                            "id": {"type": "string", "minLength": 1},
                            "reason": {"type": "string", "maxLength": 2000},
                        }, "required": ["id"], "additionalProperties": False},
                    },
                },
                "required": ["source_range"],
                "additionalProperties": False,
            },
        ),
        handler=context.submit_wiki_changes,
        policy=ToolPolicy(
            possible_effects=frozenset({"metadata"}),
            resource_domains=frozenset({"novel_workspace"}),
            default_risk="medium",
            reversibility="reversible",
            idempotency="chapter_proposal",
        ),
        provider="memory_agent",
    )


def _read_world_descriptions(
    workspace, active_world_ids: Sequence[str], world_directory: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], ...]:
    """Read Wiki text for approved worlds using the Graph directory's labels."""
    labels = {world["world_id"]: world.get("label") for world in world_directory}
    selected = ({"world_id": world_id, "label": labels.get(world_id)} for world_id in active_world_ids)
    return worlds_with_descriptions(
        selected, workspace.settings.read_world_descriptions(), include_unconfigured=True,
    )


def _read_previous_prose(
    workspace,
    initial_window: Sequence[Mapping[str, Any]],
    chapter: int,
    active_world_ids: Sequence[str],
    recent_count: int,
    max_chars: int,
) -> list[dict[str, Any]]:
    """Read a small committed-prose horizon and preserve retained log metadata."""

    window_rows = {
        str(_json_copy(item).get("chapter", "")): _json_copy(item)
        for item in (initial_window or ())
    }
    previous_numbers = [number for number in workspace.chapters.list_chapters() if number < chapter][-recent_count:]
    previous_prose = []
    for number in previous_numbers:
        row = window_rows.get(str(number)) or window_rows.get(f"ch.{number:05d}") or {}
        text = ""
        for volume in workspace.chapters.list_volumes():
            if number not in workspace.chapters.list_chapters(volume):
                continue
            try:
                text = workspace.chapters.read(number, volume)
            except (FileNotFoundError, ValueError):
                text = ""
            break
        text = text or str(row.get("text", ""))
        if not text:
            continue
        clipped, truncated = _bounded(text, max_chars)
        previous_prose.append({
            "chapter": number,
            "content": clipped,
            "revision": _digest(text),
            "truncated": truncated,
            "world_ids": row.get("world_ids", list(active_world_ids)),
            "log": row.get("log", ""),
        })
    return previous_prose


def _read_effective_logs(workspace, novel_id: str, chapter: int, recent_count: int) -> list[dict[str, Any]]:
    """Read correction-folded records from the latest committed chapters."""

    logs = []
    numbers = [number for number in workspace.extracts.list_extracts() if number < chapter][-recent_count:]
    for number in numbers:
        try:
            records = workspace.corrections.effective_stored(
                number, workspace.extracts, novel_id=novel_id,
            )
        except (FileNotFoundError, ValueError, TypeError):
            continue
        logs.append({
            "chapter": number,
            "records": [_json_copy(item.payload) for item in records[:_MAX_LOG_ITEMS]],
            "record_count": len(records),
        })
    return logs


def _validate_source_range(context, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate source identity before any Wiki proposal is collected."""

    source = payload.pop("source_range", None) or payload.pop("source", None)
    if not isinstance(source, Mapping):
        raise ValueError("Wiki changes require source_range with start, end and revision")
    source = dict(source)
    if source.get("chapter", context.chapter) != context.chapter:
        raise ValueError("source chapter must be the approved current chapter")
    if not isinstance(source.get("revision"), str) or len(source["revision"]) != 64:
        raise ValueError("source revision must be a 64-character SHA-256 digest")
    world_id = source.get("world_id")
    if world_id is not None and world_id not in context.active_world_ids:
        raise ValueError("source world must be in the approved active world scope")
    context.read_chapter(
        context.chapter,
        start=source.get("start"),
        end=source.get("end"),
        revision=source.get("revision"),
    )
    result = {
        "chapter": context.chapter,
        "start": source["start"],
        "end": source["end"],
        "revision": source["revision"],
    }
    if world_id is not None:
        result["world_id"] = world_id
    return result


def _storyline_identity(item: Mapping[str, Any]) -> str | None:
    """Resolve the stable ID from a bounded storyline record."""

    data = item.get("data") or {}
    meta = data.get("meta") or {}
    return item.get("id") or item.get("name") or meta.get("id")


def _validate_storyline_changes(context, payload: Mapping[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    """Validate touched/advanced storyline IDs and beat container shapes."""

    storylines = {
        str(identity): item for item in context.storylines
        if (identity := _storyline_identity(item))
    }
    touched = list(dict.fromkeys(str(item) for item in (payload.get("storylines_touched") or ())))
    for storyline_id in touched:
        if storyline_id not in storylines:
            selected = context.read_wiki("storylines", storyline_id)
            if selected.get("missing"):
                raise ValueError(f"unknown storyline id: {storyline_id}")
            storylines[storyline_id] = selected
    updates = list(payload.get("storyline_updates") or ())
    for update in updates:
        if not isinstance(update, Mapping) or not update.get("storyline_id"):
            raise ValueError("storyline_updates require storyline_id")
        storyline_id = str(update["storyline_id"])
        if storyline_id not in storylines:
            selected = context.read_wiki("storylines", storyline_id)
            if selected.get("missing"):
                raise ValueError(f"unknown storyline id: {storyline_id}")
            storylines[storyline_id] = selected
        beats = update.get("new_beats", ())
        if not isinstance(beats, Sequence) or isinstance(beats, (str, bytes)):
            raise ValueError("storyline new_beats must be a sequence")
    normalized_updates = []
    for update in updates:
        normalized = dict(update)
        normalized_beats = []
        for beat in update.get("new_beats", ()):
            if not isinstance(beat, Mapping):
                raise ValueError("storyline beat must be an object")
            normalized_beat = dict(beat)
            if "description" not in normalized_beat and "text" in normalized_beat:
                normalized_beat["description"] = normalized_beat.pop("text")
            if type(normalized_beat.get("chapter")) is not int or normalized_beat["chapter"] <= 0:
                raise ValueError("storyline beat requires a positive chapter")
            if not isinstance(normalized_beat.get("description"), str) or not normalized_beat["description"].strip():
                raise ValueError("storyline beat requires description")
            normalized_beats.append(normalized_beat)
        normalized["new_beats"] = normalized_beats
        normalized_updates.append(normalized)
    return touched, [_json_copy(item) for item in normalized_updates]


def _validate_foreshadow_changes(context, payload: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """Validate foreshadow IDs, lifecycle state, and new-hook identities."""

    foreshadows = {str(item.get("id")): item for item in context.foreshadows if item.get("id")}
    additions = list(payload.get("foreshadow_add") or ())
    for addition in additions:
        if not isinstance(addition, Mapping) or not addition.get("id") or not addition.get("description"):
            raise ValueError("foreshadow_add requires id and description")
        for field_name in ("planted_chapter", "expected_payoff_start", "expected_payoff_end"):
            if type(addition.get(field_name)) is not int or addition[field_name] <= 0:
                raise ValueError(f"foreshadow_add requires positive integer {field_name}")
        if addition["expected_payoff_start"] > addition["expected_payoff_end"]:
            raise ValueError("foreshadow payoff start must not exceed payoff end")
        if addition.get("status", "open") != "open":
            raise ValueError("new foreshadow status must be open")
        if str(addition["id"]) in foreshadows:
            raise ValueError(f"foreshadow already exists: {addition['id']}")
    pay = [str(item) for item in (payload.get("foreshadow_pay") or ())]
    for item_id in pay:
        if item_id not in foreshadows:
            selected = context.read_wiki("foreshadows", item_id)
            if not selected.get("missing"):
                foreshadows[item_id] = selected
        if item_id not in foreshadows or foreshadows[item_id].get("status") != "open":
            raise ValueError(f"foreshadow is not open: {item_id}")
    abandon = list(payload.get("foreshadow_abandon") or ())
    for item in abandon:
        if not isinstance(item, Mapping) or not item.get("id"):
            raise ValueError("foreshadow_abandon requires id")
        if not isinstance(item.get("reason", ""), str) or len(item.get("reason", "")) > 2000:
            raise ValueError("foreshadow abandonment reason exceeds 2000 characters")
        item_id = str(item["id"])
        if item_id not in foreshadows:
            selected = context.read_wiki("foreshadows", item_id)
            if not selected.get("missing"):
                foreshadows[item_id] = selected
        existing = foreshadows.get(item_id)
        if existing is None or existing.get("status") != "open":
            raise ValueError(f"foreshadow is not open: {item.get('id')}")
    return ([_json_copy(item) for item in additions], pay,
            [_json_copy(item) for item in abandon])


def _read_workspace_chapter(workspace, chapter: int) -> str | None:
    """Read one already committed chapter through ChapterStore only."""

    if workspace is None:
        return None
    for volume in workspace.chapters.list_volumes():
        if chapter not in workspace.chapters.list_chapters(volume):
            continue
        try:
            return workspace.chapters.read(chapter, volume)
        except (FileNotFoundError, ValueError):
            return None
    return None


def _read_workspace_effective_log(workspace, novel_id: str, chapter: int) -> dict[str, Any] | None:
    """Read one correction-folded prior chapter on demand."""

    if workspace is None or chapter not in workspace.extracts.list_extracts():
        return None
    try:
        records = workspace.corrections.effective_stored(
            chapter, workspace.extracts, novel_id=novel_id,
        )
    except (FileNotFoundError, ValueError, TypeError):
        return None
    return {
        "chapter": chapter,
        "records": [_json_copy(item.payload) for item in records[:_MAX_LOG_ITEMS]],
        "record_count": len(records),
    }


def _validate_pending_lifecycle(
    pending: Sequence[Mapping[str, Any]],
    additions: Sequence[Mapping[str, Any]],
    pay: Sequence[str],
    abandon: Sequence[Mapping[str, Any]],
    updates: Sequence[Mapping[str, Any]],
) -> None:
    """Reject duplicate/incompatible proposals before they reach Workspace."""

    added_ids = {
        str(item.get("id"))
        for proposal in pending
        for item in proposal.get("foreshadow_add", ())
        if item.get("id")
    }
    paid_ids = {
        str(item)
        for proposal in pending
        for item in proposal.get("foreshadow_pay", ())
    }
    abandoned_ids = {
        str(item.get("id"))
        for proposal in pending
        for item in proposal.get("foreshadow_abandon", ())
        if item.get("id")
    }
    storyline_ids = {
        str(item.get("storyline_id"))
        for proposal in pending
        for item in proposal.get("storyline_updates", ())
        if item.get("storyline_id")
    }
    current_add_ids = [str(item.get("id")) for item in additions if item.get("id")]
    current_pay_ids = [str(item) for item in pay]
    current_abandon_ids = [str(item.get("id")) for item in abandon if item.get("id")]
    current_storyline_ids = [str(item.get("storyline_id")) for item in updates if item.get("storyline_id")]

    if len(current_add_ids) != len(set(current_add_ids)) or added_ids.intersection(current_add_ids):
        raise ValueError("duplicate foreshadow add in the current chapter proposals")
    if len(current_pay_ids) != len(set(current_pay_ids)) or paid_ids.intersection(current_pay_ids):
        raise ValueError("duplicate foreshadow pay in the current chapter proposals")
    if len(current_abandon_ids) != len(set(current_abandon_ids)) or abandoned_ids.intersection(current_abandon_ids):
        raise ValueError("duplicate foreshadow abandon in the current chapter proposals")
    if set(current_pay_ids) & (abandoned_ids | set(current_abandon_ids)):
        raise ValueError("the same foreshadow cannot be paid and abandoned")
    if set(current_abandon_ids) & paid_ids:
        raise ValueError("the same foreshadow cannot be paid and abandoned")
    if set(current_pay_ids + current_abandon_ids) & set(current_add_ids):
        raise ValueError("a newly added foreshadow cannot be paid or abandoned in the same proposal")
    if len(current_storyline_ids) != len(set(current_storyline_ids)) or storyline_ids.intersection(current_storyline_ids):
        raise ValueError("duplicate storyline update in the current chapter proposals")


@dataclass
class ChapterMemoryContext:
    """Immutable-input chapter context with a validated Wiki proposal sink.

    The ``world_descriptions``, previous evidence, and Wiki records are snapshots
    assembled before the MemoryAgent starts.  ``submit_wiki_changes`` only appends
    a validated, source-bound proposal to ``pending_wiki_changes``; it never calls
    a Workspace writer.  This keeps author approval and the chapter saga's
    transaction boundary in the orchestrator.

    ``author_intent`` starts as the already authorized ``ChapterBrief`` and may
    include a bounded ``consult_character_documents`` snapshot for the stable
    IDs explicitly selected in that brief.  It is context, not a second
    approval channel: callers cannot replace it through this object or through
    the model-facing tool.
    """

    novel_id: str
    chapter: int
    volume: int
    chapter_text: str
    primary_world_id: str
    active_world_ids: tuple[str, ...]
    chapter_summary: str = ""
    world_descriptions: tuple[Mapping[str, Any], ...] = ()
    author_intent: Mapping[str, Any] = field(default_factory=dict)
    previous_prose: tuple[Mapping[str, Any], ...] = ()
    previous_summaries: tuple[Mapping[str, Any], ...] = ()
    effective_change_log: tuple[Mapping[str, Any], ...] = ()
    storylines: tuple[Mapping[str, Any], ...] = ()
    foreshadows: tuple[Mapping[str, Any], ...] = ()
    _workspace: Any = field(default=None, init=False, repr=False)
    _pending_wiki_changes: list[Mapping[str, Any]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        """Normalize and validate the snapshot before exposing it to tools."""

        if not isinstance(self.novel_id, str) or not self.novel_id.strip():
            raise ValueError("novel_id must be nonblank")
        if type(self.chapter) is not int or self.chapter <= 0:
            raise ValueError("chapter must be a positive integer")
        if type(self.volume) is not int or self.volume <= 0:
            raise ValueError("volume must be a positive integer")
        if not isinstance(self.chapter_text, str) or not self.chapter_text.strip():
            raise ValueError("chapter_text must be nonblank")
        if not self.primary_world_id or self.primary_world_id not in self.active_world_ids:
            raise ValueError("primary_world_id must be in active_world_ids")
        object.__setattr__(self, "active_world_ids", tuple(dict.fromkeys(self.active_world_ids)))
        object.__setattr__(self, "world_descriptions", tuple(_json_copy(item) for item in self.world_descriptions))
        object.__setattr__(self, "author_intent", _json_copy(self.author_intent))
        for name in ("previous_prose", "previous_summaries", "effective_change_log", "storylines", "foreshadows"):
            object.__setattr__(self, name, tuple(_json_copy(item) for item in getattr(self, name)))

    @property
    def chapter_revision(self) -> str:
        """Return the full approved chapter text revision."""

        return _digest(self.chapter_text)

    @classmethod
    def from_workspace(
        cls,
        workspace,
        request,
        initial_window: Sequence[Mapping[str, Any]] = (),
        *,
        world_directory: Sequence[Mapping[str, Any]] = (),
        recent_count: int = 5,
        max_chars_per_section: int = 12_000,
    ) -> "ChapterMemoryContext":
        """Build a bounded production context from one Workspace snapshot.

        Reads happen after the chapter prose has been checkpointed/committed to
        the Workspace but before graph projection.  All selected sections are
        strictly bounded; omitted optional files are represented by an empty
        section instead of becoming an implicit write permission.
        """

        if not 1 <= recent_count <= 20:
            raise ValueError("recent_count must be between 1 and 20")
        if not 256 <= max_chars_per_section <= 50_000:
            raise ValueError("max_chars_per_section must be between 256 and 50000")

        context = workspace.get_memory_section(
            "summaries", chapter=request.chapter, recent_count=recent_count,
            max_chars_per_section=max_chars_per_section,
        )
        storylines = workspace.get_memory_section(
            "storylines", max_items=_MAX_WIKI_ITEMS,
            max_chars_per_section=max_chars_per_section,
        )
        foreshadows = workspace.get_memory_section(
            "foreshadowing", max_items=_MAX_WIKI_ITEMS,
            max_chars_per_section=max_chars_per_section,
        )

        # The ReAct window intentionally may retain logs without raw prose
        # (``raw_text_k`` defaults to zero).  The dedicated helper reads only
        # the latest committed chapter files, never arbitrary VFS paths.
        worlds = _read_world_descriptions(workspace, request.active_world_ids, world_directory)
        previous_prose = _read_previous_prose(
            workspace, initial_window, request.chapter, request.active_world_ids,
            recent_count, max_chars_per_section,
        )
        effective_logs = _read_effective_logs(
            workspace, request.novel_id, request.chapter, recent_count,
        )

        intent = getattr(request, "approved_brief", {}) or {}
        if isinstance(intent, (list, tuple)) and all(
            isinstance(item, (list, tuple)) and len(item) == 2 for item in intent
        ):
            intent = {str(item[0]): item[1] for item in intent}
        if isinstance(intent, Mapping):
            intent = dict(intent)
            selectors = intent.get("consult_characters") or ()
            if isinstance(selectors, Sequence) and not isinstance(selectors, (str, bytes)):
                character_selectors = [
                    f"characters/{str(selector).strip()}"
                    for selector in selectors
                    if isinstance(selector, str) and selector.strip()
                ]
                if character_selectors:
                    character_section = workspace.get_memory_section(
                        "settings",
                        settings_categories=character_selectors,
                        max_items=min(_MAX_WIKI_ITEMS, len(character_selectors)),
                        max_chars_per_section=max_chars_per_section,
                    )
                    intent["consult_character_documents"] = character_section.get("value", ())
                    intent["consult_character_documents_missing"] = character_section.get(
                        "missing_optional_sources", ()
                    )
        result = cls(
            novel_id=request.novel_id,
            chapter=request.chapter,
            volume=request.volume,
            chapter_text=request.text,
            chapter_summary=str(getattr(request.derivation, "summary", "") or ""),
            primary_world_id=request.primary_world_id,
            active_world_ids=tuple(request.active_world_ids),
            world_descriptions=tuple(worlds),
            author_intent=intent,
            previous_prose=tuple(previous_prose),
            previous_summaries=tuple(context.get("value", ())),
            effective_change_log=tuple(effective_logs),
            storylines=tuple(storylines.get("value", ())),
            foreshadows=tuple(
                (foreshadows.get("value") or {}).get("data", ())
                if isinstance(foreshadows.get("value"), Mapping) else ()
            ),
        )
        # The manager is a private read adapter.  No model-facing method exposes
        # it, and all writes remain owned by WorkspaceToolLayer/orchestration.
        result._workspace = workspace
        return result

    def prompt_payload(self) -> Mapping[str, Any]:
        """Return the bounded JSON-safe context used by initial Agent setup."""

        return {
            "novel_id": self.novel_id,
            "chapter": self.chapter,
            "volume": self.volume,
            "primary_world_id": self.primary_world_id,
            "active_world_ids": list(self.active_world_ids),
            "chapter_revision": self.chapter_revision,
            "chapter_summary": self.chapter_summary,
            "world_descriptions": [_json_copy(item) for item in self.world_descriptions],
            "author_intent": _json_copy(self.author_intent),
            "previous_prose": [_json_copy(item) for item in self.previous_prose],
            "previous_summaries": [_json_copy(item) for item in self.previous_summaries],
            "effective_change_log": [_json_copy(item) for item in self.effective_change_log],
            "storylines": [_json_copy(item) for item in self.storylines],
            "foreshadows": [_json_copy(item) for item in self.foreshadows],
        }

    def read_chapter(
        self,
        chapter: int | None = None,
        *,
        start: int = 0,
        end: int | None = None,
        revision: str | None = None,
    ) -> Mapping[str, Any]:
        """Read the approved chapter or one bounded retained previous chapter."""

        target = self.chapter if chapter is None else chapter
        if type(target) is not int or target <= 0 or target > self.chapter:
            raise ValueError("chapter must identify the current or an earlier committed chapter")
        source = self.chapter_text if target == self.chapter else _read_workspace_chapter(self._workspace, target)
        if source is None and target != self.chapter:
            source = next(
                (str(item.get("content", "")) for item in self.previous_prose
                 if str(item.get("chapter", "")) == str(target) or str(item.get("chapter", "")).endswith(f"{target:05d}")),
                None,
            )
        if source is None:
            raise ValueError(f"chapter {target} is outside the retained context")
        if type(start) is not int or start < 0:
            raise ValueError("start must be a non-negative integer")
        if end is None:
            end = len(source)
        if type(end) is not int or start >= end or end > len(source):
            raise ValueError("source range must satisfy 0 <= start < end <= chapter length")
        if end - start > _MAX_SOURCE_CHARS:
            raise ValueError(f"source range exceeds {_MAX_SOURCE_CHARS} characters")
        full_revision = self.chapter_revision if target == self.chapter else _digest(source)
        if revision is not None and revision != full_revision:
            raise ValueError("source revision does not match the approved chapter evidence")
        return {
            "chapter": target,
            "start": start,
            "end": end,
            "revision": full_revision,
            "content": source[start:end],
        }

    def read_summary(self, chapter: int | None = None) -> Mapping[str, Any]:
        """Return one previous bounded summary, or the complete summary index."""

        if chapter is None:
            return {"summaries": [_json_copy(item) for item in self.previous_summaries]}
        selected = next(
            (_json_copy(item) for item in self.previous_summaries if item.get("chapter") == chapter),
            None,
        )
        if selected is not None:
            return selected
        if type(chapter) is int and 0 < chapter < self.chapter and self._workspace is not None:
            try:
                text = self._workspace.summaries.read_chapter_summary_text(chapter)
            except (FileNotFoundError, ValueError):
                text = None
            if text is not None:
                clipped, truncated = _bounded(text)
                return {"chapter": chapter, "content": clipped, "revision": _digest(text), "truncated": truncated}
        return {"chapter": chapter, "content": "", "missing": True}

    def read_effective_change_log(self, chapter: int | None = None) -> Mapping[str, Any]:
        """Return the correction-folded change log for one prior chapter."""

        if chapter is None:
            return {"chapters": [_json_copy(item) for item in self.effective_change_log]}
        selected = next(
            (_json_copy(item) for item in self.effective_change_log if item.get("chapter") == chapter),
            None,
        )
        if selected is not None:
            return selected
        if type(chapter) is int and 0 < chapter < self.chapter:
            selected = _read_workspace_effective_log(self._workspace, self.novel_id, chapter)
            if selected is not None:
                return selected
        return {"chapter": chapter, "records": [], "missing": True}

    def read_wiki(self, section: str, item_id: str | None = None) -> Mapping[str, Any]:
        """Read a bounded Wiki section or one storyline by stable ID."""

        sections = {
            "worlds": self.world_descriptions,
            "storylines": self.storylines,
            "foreshadows": self.foreshadows,
        }
        if section not in sections:
            raise ValueError("section must be one of worlds, storylines, foreshadows")
        values = [_json_copy(item) for item in sections[section]]
        if item_id is None:
            return {"section": section, "items": values}
        def identity(item):
            if section == "worlds":
                return item.get("world_id")
            if section == "storylines":
                return item.get("id") or item.get("name") or (item.get("data") or {}).get("meta", {}).get("id")
            return item.get("id")
        selected = next((item for item in values if identity(item) == item_id), None)
        if selected is not None:
            return selected
        if item_id and self._workspace is not None:
            selected = self._read_wiki_item_on_demand(section, item_id)
            if selected is not None:
                return selected
        return {"section": section, "id": item_id, "missing": True}

    def _read_wiki_item_on_demand(self, section: str, item_id: str) -> Mapping[str, Any] | None:
        """Hydrate one old Wiki ID without expanding the bootstrap index."""

        if section == "worlds":
            if item_id not in self.active_world_ids:
                return None
            worlds = _read_world_descriptions(
                self._workspace, (item_id,), self.world_descriptions,
            )
            return worlds[0]
        if section == "foreshadows":
            item = self._workspace.foreshadowing.get(item_id)
            return _json_copy(item) if item is not None else None
        if section == "storylines":
            try:
                meta, current_state, beats = self._workspace.storylines.load(item_id)
            except (FileNotFoundError, ValueError):
                return None
            data = {
                "meta": _json_copy(meta),
                "current_state": current_state,
                "beats": [_json_copy(beat) for beat in beats[-_MAX_WIKI_ITEMS:]],
            }
            return {
                "name": item_id,
                "data": data,
                "revision": _digest(json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)),
                "truncated": len(beats) > _MAX_WIKI_ITEMS,
            }
        return None

    def submit_wiki_changes(
        self,
        changes: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        """Validate and collect a source-bound Wiki proposal without writing.

        Accepted keys intentionally mirror ``ChapterDerivation``.  Unknown keys,
        stale source revisions, duplicate foreshadow IDs, non-open lifecycle
        transitions, and unknown storyline/foreshadow IDs are rejected before a
        proposal is visible to the orchestrator.
        """

        payload = dict(changes or {})
        payload.update(kwargs)
        allowed = {
            "source", "source_range", "storylines_touched", "storyline_updates",
            "foreshadow_add", "foreshadow_pay", "foreshadow_abandon",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"unsupported Wiki change fields: {sorted(unknown)}")
        source = _validate_source_range(self, payload)
        touched, updates = _validate_storyline_changes(self, payload)
        additions, pay, abandon = _validate_foreshadow_changes(self, payload)
        _validate_pending_lifecycle(
            self._pending_wiki_changes, additions, pay, abandon, updates,
        )

        source_payload = {
            "chapter": self.chapter,
            "start": source["start"],
            "end": source["end"],
            "revision": source["revision"],
        }
        if source.get("world_id") is not None:
            source_payload["world_id"] = source["world_id"]
        proposal = {
            "source_range": source_payload,
            "storylines_touched": tuple(touched),
            "storyline_updates": tuple(updates),
            "foreshadow_add": tuple(additions),
            "foreshadow_pay": tuple(pay),
            "foreshadow_abandon": tuple(abandon),
        }
        self._pending_wiki_changes.append(proposal)
        return {
            "accepted": True,
            "proposal_index": len(self._pending_wiki_changes) - 1,
            "source_range": dict(proposal["source_range"]),
            "storyline_updates": len(updates),
            "foreshadow_add": len(additions),
            "foreshadow_pay": len(pay),
            "foreshadow_abandon": len(abandon),
        }

    @property
    def pending_wiki_changes(self) -> tuple[Mapping[str, Any], ...]:
        """Return collected proposals as an immutable snapshot."""

        return tuple(_json_copy(item) for item in self._pending_wiki_changes)


__all__ = ["ChapterMemoryContext", "ChapterMemoryContextPort", "submit_wiki_changes_binding"]
