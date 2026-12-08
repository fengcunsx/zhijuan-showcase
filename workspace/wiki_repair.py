"""Structured, compare-and-swap writes for Wiki storyline records.

The chapter extraction flow writes storylines and foreshadows as part of a
chapter commit.  Memory repair is a different write path: an edit agent reads
an existing record, decides on a correction, and must not silently overwrite a
newer editor or agent update.  This module is the small workspace-side port for
that path.

It deliberately does not own a correction-log transaction or a Git commit.
The caller (normally the memory-repair orchestration saga) owns those concerns.
``apply_structured_changes`` returns immutable, JSON-ready receipts so the
caller can append the same before/after revisions to its correction record.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import frontmatter

from workspace.dataclasses import Foreshadow, StorylineBeat, StorylineMeta
from workspace.foreshadowing_store import _dict_to_foreshadow, _foreshadow_to_dict
from workspace.storyline_store import _format_body, _parse_body
from workspace.vfs import NovelVFS


_STORYLINE_SET_FIELDS = frozenset({"type", "status", "entities", "open_hook", "current_state"})
_FORESHADOW_SET_FIELDS = frozenset(
    {
        "description",
        "planted_chapter",
        "expected_payoff_start",
        "expected_payoff_end",
        "status",
        "entities",
        "paid_chapter",
        "abandoned_chapter",
        "notes",
    }
)
_FORESHADOW_STATUSES = frozenset({"open", "paid", "abandoned"})


class WikiRevisionConflict(ValueError):
    """Raised when a structured Wiki edit uses a stale source revision.

    The revision is a SHA-256 digest of the complete source file, not a digest
    of only the selected row.  Foreshadow records share one YAML file, so an
    edit to any row invalidates a plan based on an older registry.  Callers
    should re-read the affected item and let the edit agent reconcile it.
    """

    def __init__(
        self,
        *,
        source_path: str,
        expected_revision: str | None,
        actual_revision: str | None,
    ) -> None:
        self.source_path = source_path
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        expected = expected_revision or "<missing>"
        actual = actual_revision or "<missing>"
        super().__init__(
            f"Wiki source changed: {source_path!r}; "
            f"expected revision {expected}, current revision {actual}"
        )


class WikiChangeValidationError(ValueError):
    """Raised when a structured Wiki change violates the storage contract."""


@dataclass(frozen=True)
class WikiChangeReceipt:
    """Receipt for one structured Wiki record update.

    ``before_revision`` and ``after_revision`` are source-file revisions.  For
    a no-op update they are equal and ``changed_fields`` is empty; no file is
    rewritten in that case.  ``changed_fields`` intentionally names logical
    fields (rather than exposing an implementation-specific diff) so the
    orchestration layer can place it in a correction log.
    """

    kind: str
    item_id: str
    source_path: str
    before_revision: str
    after_revision: str
    changed_fields: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-ready receipt for a correction event."""

        return {
            "kind": self.kind,
            "item_id": self.item_id,
            "source_path": self.source_path,
            "before_revision": self.before_revision,
            "after_revision": self.after_revision,
            "changed_fields": list(self.changed_fields),
        }


@dataclass(frozen=True)
class StructuredWikiChange:
    """Normalized change accepted by :class:`StructuredWikiRepair`.

    The public wire representation is a mapping.  Storyline mappings use
    ``{"kind": "storyline_update", "storyline_id": ..., "expected_revision":
    ..., "set": {...}, "replace_beats": [...]}``; foreshadow mappings use
    ``foreshadow_id`` and ``set`` without ``replace_beats``.  ``set`` is
    partial, while ``replace_beats`` is a complete replacement when present.
    """

    kind: str
    item_id: str
    expected_revision: str
    fields: Mapping[str, Any]
    replace_beats: tuple[StorylineBeat, ...] | None = None

    @classmethod
    def from_mapping(cls, change: Mapping[str, Any]) -> "StructuredWikiChange":
        """Validate and normalize the JSON-like change shape.

        Raises:
            WikiChangeValidationError: If the kind, stable ID, revision, or
                payload shape is missing or malformed.
        """

        if not isinstance(change, Mapping):
            raise WikiChangeValidationError("structured Wiki change must be a mapping")
        kind = change.get("kind")
        if kind not in {"storyline_update", "foreshadow_update"}:
            raise WikiChangeValidationError(
                "kind must be 'storyline_update' or 'foreshadow_update'"
            )
        id_key = "storyline_id" if kind == "storyline_update" else "foreshadow_id"
        item_id = change.get(id_key, change.get("item_id"))
        if not isinstance(item_id, str) or not item_id.strip():
            raise WikiChangeValidationError(f"{id_key} must be a non-empty string")
        expected = change.get("expected_revision")
        if not isinstance(expected, str) or not expected:
            raise WikiChangeValidationError(
                f"{id_key} requires a non-empty expected_revision"
            )
        fields = change.get("set", {})
        if not isinstance(fields, Mapping):
            raise WikiChangeValidationError("structured Wiki change 'set' must be a mapping")

        replace_beats: tuple[StorylineBeat, ...] | None = None
        raw_beats = change.get("replace_beats")
        if kind == "foreshadow_update" and raw_beats is not None:
            raise WikiChangeValidationError("foreshadow updates cannot contain replace_beats")
        if raw_beats is not None:
            if not isinstance(raw_beats, Sequence) or isinstance(raw_beats, (str, bytes)):
                raise WikiChangeValidationError("replace_beats must be a sequence")
            parsed: list[StorylineBeat] = []
            for index, raw_beat in enumerate(raw_beats):
                if not isinstance(raw_beat, Mapping):
                    raise WikiChangeValidationError(
                        f"replace_beats[{index}] must be a mapping"
                    )
                try:
                    chapter = int(raw_beat["chapter"])
                    description = raw_beat["description"]
                except (KeyError, TypeError, ValueError) as exc:
                    raise WikiChangeValidationError(
                        f"replace_beats[{index}] requires chapter and description"
                    ) from exc
                if not isinstance(description, str) or not description.strip():
                    raise WikiChangeValidationError(
                        f"replace_beats[{index}].description must be non-empty"
                    )
                added_at = int(raw_beat.get("added_at", chapter))
                event_uid = raw_beat.get("event_uid")
                if event_uid is not None and not isinstance(event_uid, str):
                    raise WikiChangeValidationError(
                        f"replace_beats[{index}].event_uid must be a string or null"
                    )
                if chapter < 0 or added_at < 0:
                    raise WikiChangeValidationError(
                        f"replace_beats[{index}] chapter values must be non-negative"
                    )
                parsed.append(
                    StorylineBeat(
                        chapter=chapter,
                        description=description,
                        event_uid=event_uid,
                        added_at=added_at,
                    )
                )
            replace_beats = tuple(parsed)

        return cls(
            kind=kind,
            item_id=item_id,
            expected_revision=expected,
            fields=dict(fields),
            replace_beats=replace_beats,
        )


class StructuredWikiRepair:
    """Read and CAS-update structured storyline and foreshadow Wiki records.

    Args:
        vfs: Novel-scoped VFS for the target Workspace.  The caller owns the
            novel/world authorization and any outer transaction or Git
            checkpoint; this class only validates record IDs and revisions.

    Invariants:
        * Storyline revisions cover one complete ``storylines/<id>.md`` file.
        * Foreshadow revisions cover the complete shared
          ``foreshadowing/foreshadowing.yaml`` registry.
        * All expected revisions are checked before the first write in a
          batch.  If a write then fails, already-written sources are restored
          byte-for-byte from their pre-write snapshots.
    """

    def __init__(self, vfs: NovelVFS):
        self._vfs = vfs

    @staticmethod
    def normalize_change(change: Mapping[str, Any]) -> StructuredWikiChange:
        """Validate a correction payload and return the typed Workspace request."""
        return StructuredWikiChange.from_mapping(change)

    # ── Read helpers ──────────────────────────────────────────

    def read_storyline(self, storyline_id: str) -> dict[str, Any]:
        """Read one storyline with its complete state and source revision."""

        path = self._vfs.storyline_path(_require_id(storyline_id, "storyline_id"))
        raw, revision = self._read_source(path)
        if raw is None or revision is None:
            raise FileNotFoundError(path)
        post = frontmatter.loads(raw)
        meta = StorylineMeta(**post.metadata)
        state, beats = _parse_body(post.content)
        return {
            "kind": "storyline",
            "storyline_id": meta.id,
            "source_path": path,
            "revision": revision,
            "meta": asdict(meta),
            "current_state": state,
            "beats": [asdict(beat) for beat in beats],
        }

    def list_storylines(self, storyline_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Read all or selected storylines, preserving requested ID order."""

        if storyline_ids is None:
            paths = self._vfs.list_dir("storylines", "*.md")
            ids = [Path(path).stem for path in paths]
        else:
            ids = list(storyline_ids)
        return [self.read_storyline(storyline_id) for storyline_id in ids]

    def read_foreshadow(self, foreshadow_id: str) -> dict[str, Any]:
        """Read one foreshadow row and the shared registry revision."""

        foreshadow_id = _require_id(foreshadow_id, "foreshadow_id")
        path = self._vfs.foreshadowing_path()
        raw, revision = self._read_source(path)
        if raw is None or revision is None:
            raise FileNotFoundError(path)
        row = _find_foreshadow_row(self._load_rows(raw), foreshadow_id)
        result = dict(row)
        result.update(
            {
                "kind": "foreshadow",
                "foreshadow_id": foreshadow_id,
                "source_path": path,
                "revision": revision,
            }
        )
        return result

    def list_foreshadows(self, foreshadow_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Read all or selected foreshadows with a shared registry revision."""

        path = self._vfs.foreshadowing_path()
        raw, revision = self._read_source(path)
        if raw is None or revision is None:
            raise FileNotFoundError(path)
        rows = self._load_rows(raw)
        wanted = None if foreshadow_ids is None else set(foreshadow_ids)
        result: list[dict[str, Any]] = []
        for row in rows:
            item_id = row.get("id")
            if not isinstance(item_id, str) or wanted is not None and item_id not in wanted:
                continue
            item = dict(row)
            item.update(
                {
                    "kind": "foreshadow",
                    "foreshadow_id": item_id,
                    "source_path": path,
                    "revision": revision,
                }
            )
            result.append(item)
        if wanted is not None:
            missing = wanted - {item["foreshadow_id"] for item in result}
            if missing:
                raise FileNotFoundError(
                    f"Foreshadow IDs not found: {sorted(missing)!r}"
                )
        return result

    def read(self, kind: str, item_id: str) -> dict[str, Any]:
        """Dispatch a scoped Wiki read using a stable item kind."""

        if kind == "storyline":
            return self.read_storyline(item_id)
        if kind == "foreshadow":
            return self.read_foreshadow(item_id)
        raise WikiChangeValidationError("kind must be 'storyline' or 'foreshadow'")

    # ── CAS write ─────────────────────────────────────────────

    def rebind_entity_uids(self, resolve: Callable[[str], str]) -> list[dict[str, Any]]:
        """Rebind stored references to the canonical entity inside a Workspace saga.

        The caller owns the novel-level authorization and Git checkpoint. The
        write set changes only entity lists and structured event UID pointers.

        Returns:
            CAS receipts for changed Wiki entries.
        """
        changes = []
        for item in self.list_storylines():
            original = item["meta"]["entities"]
            entities = list(dict.fromkeys(resolve(uid) for uid in original))
            beats = [
                {**beat, "event_uid": resolve(beat["event_uid"])} if beat["event_uid"] else beat
                for beat in item["beats"]
            ]
            if entities != original or beats != item["beats"]:
                change = {
                    "kind": "storyline_update", "item_id": item["storyline_id"],
                    "expected_revision": item["revision"], "set": {"entities": entities},
                }
                if beats != item["beats"]:
                    change["replace_beats"] = beats
                changes.append(change)
        hooks = self.list_foreshadows() if self._vfs.exists(self._vfs.foreshadowing_path()) else ()
        for item in hooks:
            original = item.get("entities", [])
            entities = list(dict.fromkeys(resolve(uid) for uid in original))
            if entities != original:
                changes.append({
                    "kind": "foreshadow_update", "item_id": item["foreshadow_id"],
                    "expected_revision": item["revision"], "set": {"entities": entities},
                })
        return self.apply_structured_changes(changes)

    def apply_structured_changes(
        self,
        changes: Sequence[Mapping[str, Any] | StructuredWikiChange],
    ) -> list[dict[str, Any]]:
        """Apply a validated batch and return correction-log-ready receipts.

        Every change must include the revision returned by its corresponding
        read.  The method validates all revisions and constructs all desired
        source snapshots before writing.  A stale source raises
        :class:`WikiRevisionConflict` and leaves every source untouched.

        Raises:
            WikiRevisionConflict: If any source changed since planning.
            WikiChangeValidationError: If a change is malformed, targets the
                same item twice, or would violate a storyline/foreshadow
                invariant.
        """

        normalized = [
            change if isinstance(change, StructuredWikiChange)
            else StructuredWikiChange.from_mapping(change)
            for change in changes
        ]
        if not normalized:
            return []
        self._reject_duplicate_items(normalized)

        source_plans: dict[str, _SourcePlan] = {}
        for change in normalized:
            path = self._path_for(change)
            plan = source_plans.get(path)
            if plan is None:
                raw, actual_revision = self._read_source(path)
                if raw is None or actual_revision is None:
                    raise FileNotFoundError(path)
                plan = _SourcePlan(
                    path=path,
                    raw=raw,
                    revision=actual_revision,
                    expected_revision=change.expected_revision,
                    changes=[],
                )
                source_plans[path] = plan
            elif plan.expected_revision != change.expected_revision:
                raise WikiChangeValidationError(
                    f"all changes for {path!r} must use the same expected_revision"
                )
            plan.changes.append(change)

        # CAS all sources before constructing or writing anything.
        for plan in source_plans.values():
            if plan.revision != plan.expected_revision:
                raise WikiRevisionConflict(
                    source_path=plan.path,
                    expected_revision=plan.expected_revision,
                    actual_revision=plan.revision,
                )

        desired: dict[str, _RenderedSource] = {}
        receipts: list[WikiChangeReceipt] = []
        for path, plan in source_plans.items():
            if path.endswith(".yaml"):
                rendered, source_receipts = self._plan_foreshadow(path, plan)
            else:
                rendered, source_receipts = self._plan_storylines(path, plan)
            desired[path] = rendered
            receipts.extend(source_receipts)

        changed_sources = {
            path: rendered
            for path, rendered in desired.items()
            if rendered.raw != source_plans[path].raw
        }
        if not changed_sources:
            return [receipt.as_dict() for receipt in receipts]

        snapshots = {path: source_plans[path].raw for path in changed_sources}
        written: list[str] = []
        try:
            for path, rendered in changed_sources.items():
                self._vfs.write_text(path, rendered.raw)
                written.append(path)
        except Exception:
            for path in reversed(written):
                self._vfs.write_text(path, snapshots[path])
            raise

        # Recompute after revisions from exactly what was written.  This is
        # important for the correction log and for a caller that immediately
        # starts another repair against the same source.
        after_revisions = {
            path: _sha256(rendered.raw) for path, rendered in changed_sources.items()
        }
        return [
            receipt.as_dict()
            | {"after_revision": after_revisions.get(receipt.source_path, receipt.after_revision)}
            for receipt in receipts
        ]

    # ── Planning / rendering ─────────────────────────────────

    def _plan_storylines(
        self, path: str, plan: "_SourcePlan"
    ) -> tuple["_RenderedSource", list[WikiChangeReceipt]]:
        post = frontmatter.loads(plan.raw)
        try:
            meta = StorylineMeta(**post.metadata)
        except TypeError as exc:
            raise WikiChangeValidationError(
                f"storyline frontmatter is not a StorylineMeta: {path!r}"
            ) from exc
        current_state, beats = _parse_body(post.content)
        receipts: list[WikiChangeReceipt] = []
        for change in plan.changes:
            if change.kind != "storyline_update":
                raise WikiChangeValidationError(
                    f"{path!r} cannot receive {change.kind!r}"
                )
            if change.item_id != meta.id:
                raise WikiChangeValidationError(
                    f"storyline ID {change.item_id!r} does not match {meta.id!r}"
                )
            invalid = set(change.fields) - _STORYLINE_SET_FIELDS
            if invalid:
                raise WikiChangeValidationError(
                    f"unsupported storyline fields: {sorted(invalid)!r}"
                )
            updates = dict(change.fields)
            next_state = updates.pop("current_state", current_state)
            if not isinstance(next_state, str):
                raise WikiChangeValidationError("storyline current_state must be a string")
            for field in ("type", "status", "open_hook"):
                if field in updates and not isinstance(updates[field], str):
                    raise WikiChangeValidationError(
                        f"storyline {field} must be a string"
                    )
            if "entities" in updates:
                updates["entities"] = _string_list(updates["entities"], "storyline entities")
            next_meta = replace(meta, **updates)
            next_beats = list(change.replace_beats) if change.replace_beats is not None else beats
            if change.replace_beats is not None:
                next_meta = replace(
                    next_meta,
                    last_active=max((beat.chapter for beat in next_beats), default=0),
                )
            changed = _changed_storyline_fields(
                meta, current_state, beats, next_meta, next_state, next_beats
            )
            rendered_raw = _render_storyline(next_meta, next_state, next_beats)
            receipts.append(
                WikiChangeReceipt(
                    kind=change.kind,
                    item_id=change.item_id,
                    source_path=path,
                    before_revision=plan.revision,
                    after_revision=_sha256(rendered_raw),
                    changed_fields=tuple(changed),
                )
            )
            meta, current_state, beats = next_meta, next_state, next_beats
        return _RenderedSource(_render_storyline(meta, current_state, beats)), receipts

    def _plan_foreshadow(
        self, path: str, plan: "_SourcePlan"
    ) -> tuple["_RenderedSource", list[WikiChangeReceipt]]:
        rows = self._load_rows(plan.raw)
        receipts: list[WikiChangeReceipt] = []
        for change in plan.changes:
            if change.kind != "foreshadow_update":
                raise WikiChangeValidationError(
                    f"{path!r} cannot receive {change.kind!r}"
                )
            row = _find_foreshadow_row(rows, change.item_id)
            invalid = set(change.fields) - _FORESHADOW_SET_FIELDS
            if invalid:
                raise WikiChangeValidationError(
                    f"unsupported foreshadow fields: {sorted(invalid)!r}"
                )
            updated = deepcopy(row)
            for field, value in change.fields.items():
                updated[field] = _validate_foreshadow_field(field, value)
            _validate_foreshadow_lifecycle(updated)
            changed = tuple(
                f"{field}"
                for field in _FORESHADOW_SET_FIELDS
                if field in change.fields and row.get(field) != updated.get(field)
            )
            index = rows.index(row)
            rows[index] = updated
            rendered_raw = _dump_rows(rows)
            receipts.append(
                WikiChangeReceipt(
                    kind=change.kind,
                    item_id=change.item_id,
                    source_path=path,
                    before_revision=plan.revision,
                    after_revision=_sha256(rendered_raw),
                    changed_fields=changed,
                )
            )
        return _RenderedSource(_dump_rows(rows)), receipts

    def _path_for(self, change: StructuredWikiChange) -> str:
        if change.kind == "storyline_update":
            return self._vfs.storyline_path(change.item_id)
        return self._vfs.foreshadowing_path()

    @staticmethod
    def _reject_duplicate_items(changes: Sequence[StructuredWikiChange]) -> None:
        seen: set[tuple[str, str]] = set()
        for change in changes:
            key = (change.kind, change.item_id)
            if key in seen:
                raise WikiChangeValidationError(
                    f"duplicate structured Wiki target: {change.kind}:{change.item_id}"
                )
            seen.add(key)

    def _read_source(self, path: str) -> tuple[str | None, str | None]:
        if not self._vfs.exists(path):
            return None, None
        raw = self._vfs.read_text(path)
        return raw, _sha256(raw)

    @staticmethod
    def _load_rows(raw: str) -> list[dict[str, Any]]:
        import yaml

        rows = yaml.safe_load(raw)
        if rows is None:
            return []
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise WikiChangeValidationError(
                "foreshadowing/foreshadowing.yaml must contain a list of mappings"
            )
        return rows


@dataclass
class _SourcePlan:
    path: str
    raw: str
    revision: str
    expected_revision: str
    changes: list[StructuredWikiChange]


@dataclass(frozen=True)
class _RenderedSource:
    raw: str


def _render_storyline(
    meta: StorylineMeta, current_state: str, beats: Sequence[StorylineBeat]
) -> str:
    post = frontmatter.Post(_format_body(current_state, list(beats)), **asdict(meta))
    return frontmatter.dumps(post)


def _changed_storyline_fields(
    old_meta: StorylineMeta,
    old_state: str,
    old_beats: Sequence[StorylineBeat],
    new_meta: StorylineMeta,
    new_state: str,
    new_beats: Sequence[StorylineBeat],
) -> list[str]:
    changed: list[str] = []
    for field in ("type", "status", "entities", "last_active", "open_hook"):
        if getattr(old_meta, field) != getattr(new_meta, field):
            changed.append(f"meta.{field}")
    if old_state != new_state:
        changed.append("current_state")
    if list(old_beats) != list(new_beats):
        changed.append("beats")
    return changed


def _find_foreshadow_row(rows: Sequence[dict[str, Any]], item_id: str) -> dict[str, Any]:
    for row in rows:
        if row.get("id") == item_id:
            return row
    raise FileNotFoundError(f"Foreshadow {item_id!r} not found")


def _validate_foreshadow_field(field: str, value: Any) -> Any:
    if field in {
        "planted_chapter",
        "expected_payoff_start",
        "expected_payoff_end",
        "paid_chapter",
        "abandoned_chapter",
    }:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise WikiChangeValidationError(f"foreshadow {field} must be a non-negative integer or null")
        return value
    if field in {"description", "notes"}:
        if not isinstance(value, str):
            raise WikiChangeValidationError(f"foreshadow {field} must be a string")
        return value
    if field == "status":
        if value not in _FORESHADOW_STATUSES:
            raise WikiChangeValidationError(
                f"foreshadow status must be one of {sorted(_FORESHADOW_STATUSES)!r}"
            )
        return value
    if field == "entities":
        return _string_list(value, "foreshadow entities")
    raise WikiChangeValidationError(f"unsupported foreshadow field: {field!r}")


def _validate_foreshadow_lifecycle(row: Mapping[str, Any]) -> None:
    status = row.get("status", "open")
    paid = row.get("paid_chapter")
    abandoned = row.get("abandoned_chapter")
    if status == "open" and (paid is not None or abandoned is not None):
        raise WikiChangeValidationError(
            "open foreshadow must clear paid_chapter and abandoned_chapter"
        )
    if status == "paid" and (paid is None or abandoned is not None):
        raise WikiChangeValidationError(
            "paid foreshadow requires paid_chapter and clears abandoned_chapter"
        )
    if status == "abandoned" and (abandoned is None or paid is not None):
        raise WikiChangeValidationError(
            "abandoned foreshadow requires abandoned_chapter and clears paid_chapter"
        )


def _string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise WikiChangeValidationError(f"{label} must be a sequence of strings")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise WikiChangeValidationError(f"{label} must contain non-empty strings")
    return list(value)


def _require_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WikiChangeValidationError(f"{label} must be a non-empty string")
    if ".." in value or "/" in value or "\\" in value:
        raise WikiChangeValidationError(f"{label} must be a simple record ID")
    return value


def _dump_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    import yaml

    return yaml.safe_dump(
        [dict(row) for row in rows],
        allow_unicode=True,
        default_flow_style=False,
        sort_keys=False,
    )


def _sha256(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


__all__ = [
    "StructuredWikiChange",
    "StructuredWikiRepair",
    "WikiChangeReceipt",
    "WikiChangeValidationError",
    "WikiRevisionConflict",
]
