"""Checkpointed short-transaction application of validated MemoryPatch values."""

from __future__ import annotations

import hashlib
import json
import threading
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from agent.memory_edit_agent import MemoryPatchValidator, request_digest
from agent.memory_operations import MemoryOperationSpec, memory_operation_spec
from graphMemory.models.correction_records import CorrectionOperation, CorrectionRecord, MemoryEditRequest, MemoryPatch
from graphMemory.utils.helpers import normalize_chapter
from orchestration.checkpoint import GitWorkspaceCheckpointStore, WorkspaceRestoreConflict
from orchestration.workspace_mutation import workspace_mutation
from orchestration.lifecycle import GraphCommitMarker, RepairPhase, RepairTransitionPolicy
from orchestration.memory_session import MemorySessionStore
from orchestration.memory_repair_merge import merge_projections, remap_wiki_changes


def _canonical(value) -> str:
    """Serialize a value as stable, compact JSON for digest calculations.

    Args:
        value: JSON-serializable value or dataclass; e.g. ``{"b": 2, "a": 1}``.

    Returns:

        Canonical JSON string with sorted keys; e.g. ``'{"a":1,"b":2}'``.

    Example:
        ``encoded = _canonical(value)``."""
    if is_dataclass(value):
        value = asdict(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)


def _digest(value) -> str:
    """Return the SHA-256 digest of a canonical JSON representation.

Args:
    value: JSON-serializable data or a dataclass such as ``{"patch_id": "p1"}``.

Returns:
    Lowercase 64-character SHA-256 hex digest of the canonical UTF-8 JSON string.

Example:
    ``_digest({"patch_id": "p1"})`` returns ``"af0aac45ff4ce1df8f785ce723b82b240af1073acd9a582bad0b664f7a6bd036"``; repair journaling uses this stable key to identify the same patch payload."""
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MemoryRepairReport:
    """Structured result of a correction repair or recovery attempt.

Attributes:
    patch_id: Source ``MemoryPatch`` identifier.
    correction_id: Deterministic ID of the committed correction record.
    novel_id: Novel tenant whose workspace and graph were repaired.
    status: ``completed``, ``paused``, ``failed``, or ``recovery_required`` outcome.
    phase: Last durable repair phase or phase where recovery became necessary.
    graph_changes: Counts keyed by graph change-record type.
    affected_chapters: Ordered chapter numbers whose projections changed.
    workspace_commit: Git commit containing the corrected workspace state, when known.
    warnings: Safe mappings for non-fatal or post-commit failures.
    recovery_actions: Actions performed or still required.
    error: Safe error summary, or an empty string when absent.

Args:
    patch_id: Candidate patch identifier.
    correction_id: Deterministic correction record ID.
    novel_id: Workspace/graph tenant identifier.
    status: Repair lifecycle result.
    phase: Last repair phase.
    graph_changes: Change-type to count mapping.
    affected_chapters: Chapter numbers changed by the patch.
    workspace_commit: Committed workspace Git SHA, if available.
    warnings: Post-commit or recovery warning mappings.
    recovery_actions: Recovery action descriptions.
    error: Error summary if repair did not complete.

Example:
    A completed correction for the chapter-12 old-key hook reports ``affected_chapters=(12,)``, its workspace commit SHA, and graph change counts for the repaired entity/fact projections."""
    patch_id: str
    correction_id: str
    novel_id: str
    status: str
    phase: str
    graph_changes: dict[str, int] = field(default_factory=dict)
    affected_chapters: tuple[int, ...] = ()
    workspace_commit: str = ""
    warnings: tuple[dict, ...] = ()
    recovery_actions: tuple[str, ...] = ()
    error: str = ""
    wiki_changes: tuple[dict, ...] = ()
    merges: tuple[dict, ...] = ()


@dataclass
class _RepairExecutionState:
    """Mutable evidence collected while one repair saga owns the novel lock.

    Example:
        ``_RepairExecutionState(graph_changes=[], warnings=[])``.

    Attributes:
        graph_committed: ``bool``
        graph_changes: ``list``
        checkpoint: ``dict | None``
        warnings: ``list``

    Args:
        graph_committed: ``bool``
        graph_changes: ``list``
        checkpoint: ``dict | None``
        warnings: ``list``"""

    graph_committed: bool = False
    graph_changes: list = field(default_factory=list)
    checkpoint: dict | None = None
    warnings: list = field(default_factory=list)


class MemoryRepairOrchestrator:
    """Run the single-writer correction repair saga after semantic planning is complete.

    The orchestrator validates and locks the novel, checkpoints workspace files,
    applies the approved patch, and coordinates graph/workspace commit and recovery.

    Args:
        workspace: Per-novel workspace containing chapters and derived projections.
        memory: Novel-scoped graph memory interface used for reads and writes.
        checkpoints: Optional Git checkpoint store; defaults to one rooted at this workspace's VFS.
        memory_sessions: Optional session store rebuilt after committed correction changes.

    Example:
        Application composition creates this service for ``tcjbf`` after the edit agent has produced and validated a patch correcting the old-key reveal in chapter 12."""

    _locks_guard = threading.Lock()
    _locks: dict[str, threading.Lock] = {}
    @classmethod
    def _auto_project(cls, operation) -> bool:
        """Decide whether emitted graph changes update effective projections.

        Args:
            operation: Correction operation being applied; e.g. ``operation=operation``.

        Returns:

            ``True`` when emitted changes should become replacement records.

        Example:
            ``should_project = MemoryRepairOrchestrator._auto_project(operation)``."""

        spec = memory_operation_spec(operation.op)
        return (
            (spec is not None and spec.auto_project)
            or (
                operation.op == "fact.invalidate"
                and operation.effective_chapter != operation.origin_chapter
            )
        )

    def __init__(self, workspace, memory, *, checkpoints=None, memory_sessions=None):
        """Bind the repair service to its Workspace and GraphMemory owners.

        Args:
            workspace: Novel Workspace receiving correction projections; e.g. ``workspace=workspace``.
            memory: GraphMemory system receiving transactional mutations; e.g. ``memory=memory``.
            checkpoints: Optional Git checkpoint store override; e.g. ``checkpoints=checkpoints``.
            memory_sessions: Optional durable MemoryAgent window store override; e.g. ``memory_sessions=memory_sessions``.

        Returns:

            None. Defaults are constructed from the supplied Workspace when omitted.

        Example:
            ``service = MemoryRepairOrchestrator(workspace, memory)``."""

        self.workspace = workspace
        self.memory = memory
        self.checkpoints = checkpoints or GitWorkspaceCheckpointStore(workspace.vfs.root)
        self.memory_sessions = memory_sessions or MemorySessionStore(workspace)
        self.journal_root = Path(workspace.vfs.root).resolve() / ".novelagi" / "memory_repairs"

    def _lock(self, novel_id: str) -> threading.Lock:
        """Return the process-local single-writer lock for a novel.

        Args:
            novel_id: Novel tenant whose repair must be serialized; e.g. ``novel_id="tcjbf"``.

        Returns:

            The shared lock for the Workspace and novel pair.

        Example:
            ``_lock(novel_id="tcjbf")``"""

        key = f"{Path(self.workspace.vfs.root).resolve()}::{novel_id}"
        with self._locks_guard:
            return self._locks.setdefault(key, threading.Lock())

    def _project_targeted_time_move(self, operation, changes=(), *, novel_id=""):
        """Replace the current effective records for a UID-preserving time move.

        Args:
            operation: Validated correction operation with origin chapter and
                target change IDs; e.g. an ``edge.set_time`` operation.
            changes: Graph change records emitted by the writer.  Event retimes
                can include inherited participant edge changes, so these are
                used to extend the same effective replacement atomically.

        Returns:

            The original operation or a replacement carrying copied effective
            ``replacement_records``.  The copied record keeps its original
            ``_type`` and all fields that were not explicitly changed.

        Example:
            ``operation = service._project_targeted_time_move(operation)``."""

        if operation.op not in self._TIME_PROJECTION_OPS:
            return operation
        effective = self._effective_stored_changes(
            operation.origin_chapter, operation, novel_id=novel_id
        )
        if not effective and operation.target_change_ids:
            raise ValueError(
                f"repair operation {operation.operation_id} has no effective "
                f"records in origin chapter {operation.origin_chapter}"
            )
        if not effective or not operation.target_change_ids:
            return operation

        target_ids = list(operation.target_change_ids)
        missing_ids = [
            change_id for change_id in target_ids
            if change_id not in effective
            or not self._time_payload_matches(operation, effective[change_id].payload)
        ]
        if missing_ids:
            raise ValueError(
                f"repair operation {operation.operation_id} targets stale or "
                f"incompatible effective changes: {sorted(missing_ids)}"
            )
        selected = []
        explicit_by_target = {
            change_id: dict(payload)
            for change_id, payload in zip(
                target_ids, operation.replacement_records, strict=False
            )
        }
        for change_id in target_ids:
            stored = effective.get(change_id)
            if stored is None:
                continue
            # An explicit replacement is already a complete ChangeRecord and
            # is authoritative for fields it supplies.  An omitted replacement
            # starts from the current effective envelope and receives the
            # operation's requested time fields below.
            payload = explicit_by_target.get(change_id)
            direct = payload is None
            selected.append((deepcopy(payload if payload is not None else stored.payload), direct))

        if not selected:
            return operation
        replacements = []
        for payload, direct in selected:
            if direct:
                payload = self._apply_operation_time_fields(payload, operation)
            for change in changes:
                self._apply_graph_time_change(
                    payload,
                    change,
                    preserve_fields=(
                        self._operation_time_fields(operation)
                        if not direct
                        else frozenset()
                    ),
                )
            replacements.append(payload)
        return replace(
            operation,
            target_change_ids=tuple(target_ids),
            replacement_records=tuple(replacements),
        )

    _TIME_PROJECTION_OPS = frozenset({
        "entity.set_story",
        "event.update",
        "edge.set_story",
        "edge.set_time",
        "property.set_reveal",
        "property.set_story",
    })

    def _effective_stored_changes(self, chapter: int, operation, *, novel_id="") -> dict:
        """Load the current effective envelopes addressed by one operation."""
        return {
            item.change_id: item
            for item in self.workspace.corrections.effective_stored(
                chapter,
                self.workspace.extracts,
                novel_id=novel_id
                or operation.arguments.get("novel_id", "")
                or getattr(operation, "novel_id", ""),
            )
        }

    def _projection_chapters(self, origin_chapter: int) -> tuple[int, ...]:
        """Return chapters whose effective extracts may contain inherited edges.

        The graph mutation is one transaction, but its participant edges can
        have been extracted in a later chapter than the event.  The correction
        ledger must therefore create a projection operation for each such
        origin chapter rather than moving every edge into the event chapter.
        Test doubles may expose no chapter inventory; in that case the origin
        chapter remains the safe fallback.
        """
        chapters = {int(origin_chapter)}
        extract_store = getattr(self.workspace, "extracts", None)
        if extract_store is not None:
            try:
                chapters.update(int(chapter) for chapter in extract_store.list_extracts())
            except (AttributeError, TypeError, ValueError, OSError):
                pass
        chapter_store = getattr(self.workspace, "chapters", None)
        if chapter_store is None:
            return tuple(sorted(chapters))
        try:
            volumes = chapter_store.list_volumes()
            for volume in volumes:
                chapters.update(int(chapter) for chapter in chapter_store.list_chapters(volume))
        except (AttributeError, TypeError, ValueError, OSError):
            return tuple(sorted(chapters))
        return tuple(sorted(chapters))

    def _cross_chapter_time_projection_operations(
        self, operation, changes, *, novel_id="", allowed_chapters=None
    ) -> tuple:
        """Build projection-only operations for inherited edges from other chapters.

        ``event.update`` is applied once to the event.  If the writer reports an
        inherited ``EdgeStoryChanged``/``EdgeTimeChanged`` whose effective record
        originated in another chapter, that record is replaced in its own
        chapter.  No event-level arguments are copied to the participant edge.
        """
        if (
            operation.op not in self._TIME_PROJECTION_OPS
            or not changes
        ):
            return ()
        edge_changes = [
            change for change in changes
            if type(change).__name__ in {"EdgeStoryChanged", "EdgeTimeChanged"}
        ]
        property_changes = [
            change for change in changes
            if type(change).__name__ in {
                "PropertyStoryChanged", "PropertyTimeChanged", "PropertyRevealChanged",
            }
        ]
        if not edge_changes and not property_changes:
            return ()
        target_ids = set(operation.target_change_ids)
        grouped: dict[int, list[tuple[str, dict, object, frozenset[str]]]] = {}
        for chapter in self._projection_chapters(operation.origin_chapter):
            effective = self._effective_stored_changes(
                chapter, operation, novel_id=novel_id
            )
            for change in edge_changes:
                uid = str(getattr(change, "uid", "") or "")
                if not uid:
                    continue
                for change_id, stored in effective.items():
                    if (
                        change_id in target_ids
                        or stored.payload.get("uid") != uid
                        or stored.payload.get("_type")
                        not in {"EdgeCreated", "EdgeInvalidated"}
                    ):
                        continue
                    payload = dict(stored.payload)
                    self._apply_graph_time_change(payload, change)
                    if allowed_chapters is not None and chapter not in set(allowed_chapters):
                        raise ValueError(
                            f"repair operation {operation.operation_id} inherited edge "
                            f"projection requires chapter {chapter}; request allowed "
                            f"chapters are {sorted(allowed_chapters)}"
                        )
                    grouped.setdefault(chapter, []).append(
                        (
                            change_id,
                            payload,
                            change,
                            self._change_projection_fields(change),
                        )
                    )
            for change in property_changes:
                property_uid = str(getattr(change, "property_uid", "") or "")
                if not property_uid:
                    continue
                for change_id, stored in effective.items():
                    if change_id in target_ids:
                        continue
                    payload = deepcopy(stored.payload)
                    nested = list(self._property_projection_items(payload))
                    if type(change).__name__ == "PropertyRevealChanged":
                        linked = getattr(change, "linked_previous_version_uid", "")
                        matches = linked and any(
                            item.get("property_uid") == property_uid
                            and item.get("version_uid") == linked
                            for item in nested
                        )
                    else:
                        matches = any(
                            self._property_item_matches_story_change(item, change)[1]
                            for item in nested
                        )
                    if not matches:
                        continue
                    self._apply_graph_time_change(payload, change)
                    if allowed_chapters is not None and chapter not in set(allowed_chapters):
                        raise ValueError(
                            f"repair operation {operation.operation_id} adjacent property "
                            f"projection requires chapter {chapter}; request allowed "
                            f"chapters are {sorted(allowed_chapters)}"
                        )
                    grouped.setdefault(chapter, []).append(
                        (
                            change_id,
                            payload,
                            change,
                            self._change_projection_fields(change),
                        )
                    )
        operations = []
        for chapter, entries in sorted(grouped.items()):
            unique: dict[str, tuple[dict, frozenset[str]]] = {}
            for change_id, payload, _change, fields in entries:
                if change_id not in unique:
                    unique[change_id] = (payload, fields)
                    continue
                previous_payload, previous_fields = unique[change_id]
                unique[change_id] = (
                    self._merge_related_payload(
                        previous_payload,
                        payload,
                        None,
                        incoming_fields=fields,
                    ),
                    previous_fields | fields,
                )
            if not unique:
                continue
            fields_by_change = {
                change_id: sorted(fields)
                for change_id, (_payload, fields) in unique.items()
            }
            operations.append(replace(
                operation,
                operation_id=f"{operation.operation_id}:projection:{chapter}",
                op="projection.replace",
                origin_chapter=chapter,
                effective_chapter=chapter,
                target_change_ids=tuple(unique),
                target_uid="",
                reveal_chapter=None,
                world_id="",
                before={},
                after={},
                arguments={"_derived_fields_by_change": fields_by_change},
                replacement_records=tuple(
                    payload for payload, _fields in unique.values()
                ),
            ))
        return tuple(operations)

    @staticmethod
    def _change_projection_fields(change) -> frozenset[str]:
        """Return only temporal fields actually changed by one writer delta."""
        name = type(change).__name__
        if name in {"EntityStoryChanged", "EdgeStoryChanged"}:
            return frozenset({"story_from", "story_until"})
        if name == "EdgeTimeChanged":
            return frozenset({"valid_from", "story_from", "revealed_at"})
        if name == "PropertyRevealChanged":
            return frozenset({"property_temporal"})
        if name in {"PropertyStoryChanged", "PropertyTimeChanged"}:
            return frozenset({"story_from", "story_until"})
        return frozenset()

    @staticmethod
    def _set_story_projection(payload: dict, arguments: dict) -> None:
        """Apply explicit story coordinates while preserving omitted bounds."""
        if "story_from" in arguments and arguments["story_from"] is not None and "story_from" in payload:
            payload["story_from"] = int(arguments["story_from"])
        if "story_until" in arguments and arguments["story_until"] is not None and "story_until" in payload:
            value = arguments["story_until"]
            payload["story_until"] = "" if value == "" else str(int(value))

    @staticmethod
    def _property_projection_items(payload: dict):
        """Yield nested property projection mappings without changing record shape."""
        for field_name in ("properties", "added_properties", "invalidated_properties"):
            items = payload.get(field_name) or ()
            for item in items:
                if isinstance(item, dict):
                    yield item

    def _time_payload_matches(self, operation, payload: dict) -> bool:
        """Check that a target envelope has the shape required by its time op."""
        kind = str(payload.get("_type") or "")
        expected_uid = str(
            operation.arguments.get("uid")
            or operation.arguments.get("fact_uid")
            or operation.target_uid
            or ""
        )
        if operation.op in {"entity.set_story", "event.update"}:
            return (
                kind in {"EntityCreated", "EntityUpdated"}
                and (not expected_uid or str(payload.get("uid") or "") == expected_uid)
            )
        if operation.op in {"edge.set_story", "edge.set_time"}:
            return (
                kind in {"EdgeCreated", "EdgeInvalidated"}
                and (not expected_uid or str(payload.get("uid") or "") == expected_uid)
            )
        if operation.op in {"property.set_reveal", "property.set_story"}:
            property_uid = str(
                operation.arguments.get("property_uid") or operation.target_uid
            )
            owner_uid = str(operation.arguments.get("uid") or "")
            if owner_uid and str(payload.get("uid") or "") != owner_uid:
                return False
            items = [
                item for item in self._property_projection_items(payload)
                if str(item.get("property_uid") or "") == property_uid
            ]
            if not items:
                return False
            return any(self._property_item_matches(item, operation) for item in items)
        return True

    def _apply_operation_time_fields(self, payload: dict, operation) -> dict:
        """Copy an effective payload and apply operation-supplied time fields."""
        result = deepcopy(payload)
        arguments = dict(operation.arguments)
        if operation.op in {"entity.set_story", "event.update", "edge.set_story"}:
            self._set_story_projection(result, arguments)
        if operation.op in {"event.update", "edge.set_time"}:
            for field_name in ("valid_from", "valid_until"):
                value = arguments.get(field_name)
                if value is not None and field_name in result:
                    result[field_name] = normalize_chapter(value)
        if operation.op == "edge.set_time":
            if arguments.get("revealed_at") is not None and "revealed_at" in result:
                result["revealed_at"] = [normalize_chapter(arguments["revealed_at"])]
        if operation.op in {"property.set_reveal", "property.set_story"}:
            property_uid = str(arguments.get("property_uid") or operation.target_uid)
            items = list(self._property_projection_items(result))
            candidates = [
                item for item in items
                if self._property_item_matches(item, operation)
                and str(item.get("property_uid") or "") == property_uid
            ]
            for item in candidates:
                if operation.op == "property.set_reveal":
                    item["valid_from"] = normalize_chapter(arguments["reveal_at"])
                else:
                    self._set_story_projection(item, arguments)
        return result

    @staticmethod
    def _operation_time_fields(operation) -> frozenset[str]:
        """Return serialized fields that an operation explicitly owns."""
        fields = set()
        if operation.op in {"entity.set_story", "event.update", "edge.set_story"}:
            fields.update(
                field_name
                for field_name in ("story_from", "story_until")
                if field_name in operation.arguments
                and operation.arguments[field_name] is not None
            )
        if operation.op in {"event.update", "edge.set_time"}:
            fields.update(
                field_name
                for field_name in ("valid_from", "valid_until")
                if field_name in operation.arguments
                and operation.arguments[field_name] is not None
            )
        if operation.op == "edge.set_time" and operation.arguments.get("revealed_at"):
            fields.add("revealed_at")
        if operation.op in {"property.set_reveal", "property.set_story"}:
            fields.add("property_temporal")
        return frozenset(fields)

    @staticmethod
    def _property_item_matches(item: dict, operation) -> bool:
        """Match one property-history projection by stable UID or a rank selector.

        A property UID identifies the stable slot, not a particular historical
        version.  Story corrections therefore require the version/old-rank
        selector; silently changing every occurrence of the slot would corrupt
        the history represented by one ``EntityUpdated`` record.
        """
        arguments = operation.arguments
        version_uid = arguments.get("version_uid")
        if version_uid:
            return item.get("version_uid") == version_uid
        version = arguments.get("version")
        expected = (
            arguments.get("story_from")
            if operation.op == "property.set_reveal"
            else arguments.get("expected_story_from")
        )
        item_version = item.get("version")
        item_start = item.get("story_from", item.get("story_rank"))
        if version is not None:
            if item_version is None or int(item_version) != int(version):
                return False
        if expected is not None and item_start is not None:
            if int(item_start) != int(expected):
                return False
        return True

    @staticmethod
    def _property_item_matches_story_change(item: dict, change) -> tuple[str, bool]:
        """Return which part of a property story change matches one item.

        The returned selector is ``"current"`` for the changed version,
        ``"previous"`` for the explicitly coupled preceding version, and
        ``""`` when the item cannot be identified without guessing.
        """
        if item.get("property_uid") != getattr(change, "property_uid", ""):
            return "", False
        item_uid = item.get("version_uid")
        current_uid = getattr(change, "version_uid", "")
        previous_uid = getattr(change, "previous_version_uid", "")
        if item_uid and current_uid:
            if item_uid == current_uid:
                return "current", True
            if item_uid == previous_uid:
                return "previous", True
            return "", False
        item_version = item.get("version")
        version = getattr(change, "version", 0) or 0
        previous_version = getattr(change, "previous_version", 0) or 0
        if item_version is not None:
            try:
                item_version = int(item_version)
            except (TypeError, ValueError):
                return "", False
            if item_version == version:
                return "current", True
            if previous_version and item_version == previous_version:
                return "previous", True
            return "", False
        item_start = item.get("story_from", item.get("story_rank"))
        try:
            item_start = int(item_start)
        except (TypeError, ValueError):
            return "", False
        old_start = getattr(change, "old_story_from", None)
        if old_start is not None and item_start == int(old_start):
            return "current", True
        # A projection without explicit version can still identify the
        # previous entry by its old end, but only when that end is present.
        old_end = getattr(change, "previous_old_story_until", "") or ""
        item_end = str(item.get("story_until", "") or "")
        if previous_version and old_end and item_end == str(old_end):
            return "previous", True
        return "", False

    @staticmethod
    def _same_time_value(field: str, left, right) -> bool:
        """Compare graph and projection time values after serialization normalization."""
        if field in {"story_from", "story_until"}:
            if left in (None, "") or right in (None, ""):
                return left in (None, "") and right in (None, "")
            try:
                return int(left) == int(right)
            except (TypeError, ValueError):
                return str(left) == str(right)
        if field == "revealed_at":
            left_values = left if isinstance(left, (list, tuple)) else [left]
            right_values = right if isinstance(right, (list, tuple)) else [right]
            return [normalize_chapter(str(value)) for value in left_values] == [
                normalize_chapter(str(value)) for value in right_values
            ]
        if field in {"valid_from", "valid_until"}:
            if left in (None, "") and right in (None, ""):
                return True
            return normalize_chapter(str(left or "")) == normalize_chapter(
                str(right or "")
            )
        return left == right

    @classmethod
    def _merge_time_field(
        cls, payload: dict, field: str, value, *, preserve_fields=frozenset()
    ) -> None:
        """Merge one writer field and fail on an explicit contradictory value."""
        if value is None:
            return
        if field not in payload:
            if field in preserve_fields:
                raise ValueError(
                    f"explicit projection omits writer-owned temporal field {field}"
                )
            payload[field] = value
            return
        if cls._same_time_value(field, payload[field], value):
            return
        if field in preserve_fields:
            raise ValueError(
                f"explicit projection conflicts with writer {field}: "
                f"{payload[field]!r} != {value!r}"
            )
        payload[field] = value

    @classmethod
    def _apply_graph_time_change(
        cls, payload: dict, change, *, preserve_fields=frozenset()
    ) -> None:
        """Merge authoritative writer output into a copied effective payload.

        ``preserve_fields`` marks values explicitly supplied by a complete
        replacement.  Equal values are retained; a different value is a
        contradictory duplicate and aborts the repair instead of silently
        choosing one writer/projection order.
        """
        name = type(change).__name__
        if name in {
            "PropertyRevealChanged", "PropertyStoryChanged", "PropertyTimeChanged",
        }:
            property_uid = getattr(change, "property_uid", "")
            items = [
                item for item in cls._property_projection_items(payload)
                if item.get("property_uid") == property_uid
            ]
            for item in items:
                if name == "PropertyRevealChanged":
                    item_uid = item.get("version_uid")
                    linked_uid = getattr(change, "linked_previous_version_uid", "")
                    if item_uid and item_uid == linked_uid:
                        item.update(
                            story_until=change.story_from,
                            end_revealed_at=change.new_previous_end_reveal,
                            end_reveal_mode="auto_from_successor",
                            end_reveal_source_uid=change.version_uid,
                        )
                        continue
                    target_uid = getattr(change, "version_uid", "")
                    if item_uid and target_uid and item_uid != target_uid:
                        continue
                    old_story_from = getattr(change, "story_from", None)
                    item_story_from = item.get("story_from", item.get("story_rank"))
                    if (
                        old_story_from is not None
                        and item_story_from is not None
                        and int(item_story_from) != int(old_story_from)
                    ):
                        continue
                    cls._merge_time_field(
                        item,
                        "valid_from",
                        getattr(change, "new_reveal_at", ""),
                        preserve_fields=(
                            {"valid_from"}
                            if "property_temporal" in preserve_fields
                            else set()
                        ),
                    )
                else:
                    selector, matched = cls._property_item_matches_story_change(item, change)
                    if not matched:
                        continue
                    if selector == "previous":
                        cls._merge_time_field(
                            item,
                            "story_until",
                            getattr(change, "previous_new_story_until", ""),
                            preserve_fields=(
                                {"story_until"}
                                if "property_temporal" in preserve_fields
                                else set()
                            ),
                        )
                        continue
                    cls._merge_time_field(
                        item,
                        "story_from",
                        getattr(change, "new_story_from", None),
                        preserve_fields=(
                            {"story_from"}
                            if "property_temporal" in preserve_fields
                            else set()
                        ),
                    )
                    cls._merge_time_field(
                        item,
                        "story_until",
                        getattr(change, "new_story_until", None),
                        preserve_fields=(
                            {"story_until"}
                            if "property_temporal" in preserve_fields
                            else set()
                        ),
                    )
            return
        if payload.get("uid") != getattr(change, "uid", ""):
            return
        if name in {"EntityStoryChanged", "EdgeStoryChanged"}:
            cls._merge_time_field(
                payload,
                "story_from",
                getattr(change, "new_story_from", None),
                preserve_fields=preserve_fields,
            )
            cls._merge_time_field(
                payload,
                "story_until",
                getattr(change, "new_story_until", None),
                preserve_fields=preserve_fields,
            )
        elif name == "EdgeTimeChanged":
            cls._merge_time_field(
                payload,
                "valid_from",
                getattr(change, "new_valid_from", ""),
                preserve_fields=preserve_fields,
            )
            cls._merge_time_field(
                payload,
                "story_from",
                getattr(change, "new_story_from", 0),
                preserve_fields=preserve_fields,
            )
            cls._merge_time_field(
                payload,
                "revealed_at",
                list(getattr(change, "new_revealed_at", ()) or ()),
                preserve_fields=preserve_fields,
            )

    def _journal_path(self, repair_key: str) -> Path:
        """Resolve the JSON journal path for one repair identity.

Args:
    repair_key: Stable 64-character digest identifying this repair attempt.

Returns:
    Resolved ``Path`` under ``.novelagi/memory_repairs`` for atomic journal persistence.

Example:
    The digest ``af0aac45ff4ce1df8f785ce723b82b240af1073acd9a582bad0b664f7a6bd036`` resolves beneath the ``tcjbf`` control directory to ``.novelagi/memory_repairs/<repair_key>.json``; retries read the same saga state."""
        path = (self.journal_root / f"{repair_key}.json").resolve()
        path.relative_to(self.journal_root.resolve())
        return path

    def _journal(self, repair_key: str, payload: dict) -> None:
        """Atomically persist the current journal payload for a repair key.

Args:
    repair_key: Stable digest identifying the correction saga.
    payload: JSON-serializable journal state, including its phase, request/patch digests, and workspace/graph checkpoint evidence.

Returns:
    ``None``; writes a temporary JSON file and atomically replaces the repair journal after the write succeeds.

Raises:
    OSError: If creating, writing, or replacing the journal fails.

Example:
    Before applying the approved chapter-12 patch, the saga writes a ``PREPARED`` journal with ``repair_key`` and checkpoint details; a restart then resumes or blocks from that durable phase."""
        path = self._journal_path(repair_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                        default=str), encoding="utf-8")
        temporary.replace(path)

    def _load_journal(self, repair_key: str) -> dict | None:
        """Load the durable repair journal when it exists.

        Args:
            repair_key: Digest identifying the repair execution; e.g. ``repair_key="林越"``.

        Returns:

            The journal payload, or ``None`` before the first transition.

        Example:
            ``payload = service._load_journal(repair_key)``."""

        path = self._journal_path(repair_key)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _transition_journal(
        self,
        repair_key: str,
        phase: RepairPhase,
        payload: dict,
    ) -> None:
        """Validate and persist one Memory Repair journal transition.

        Args:
            repair_key: Digest identifying the repair execution; e.g. ``repair_key="林越"``.
            phase: Requested next durable repair phase; e.g. ``phase=EvaluationPhase.PRE_COMMIT``.
            payload: Phase-specific journal fields excluding ``phase``.

        Raises:
            InvalidSagaTransition: If the requested phase edge is illegal.

        Returns:

            None. The payload is stored with ``phase`` set to the requested value.

        Example:
            ``service._transition_journal(key, RepairPhase.PREPARED, payload)``."""

        existing = self._load_journal(repair_key)
        current = str((existing or {}).get("phase", ""))
        RepairTransitionPolicy.require(current, phase)
        self._journal(repair_key, {**payload, "phase": phase.value})

    def _verify_evidence(self, patch: MemoryPatch) -> None:
        """Verify prose evidence digests against the current committed chapters.

        Args:
            patch: MemoryPatch whose evidence references must be checked; e.g. ``patch=patch``.

        Returns:

            None when every locatable prose reference matches its recorded digest.

        Raises:
            ValueError: If a cited chapter is absent or its text digest changed.

        Example:
            ``service._verify_evidence(patch)``."""
        evidence_refs = list(patch.evidence_refs)
        if patch.evidence_bundle is not None:
            evidence_refs.extend(patch.evidence_bundle.prose_refs)
        sources = {item.chapter for item in evidence_refs
                   if item.source_kind == "prose" and item.status == "active" and item.revision}
        for operation in patch.operations:
            chapter = operation.cognition.get("source_chapter")
            if chapter is not None and chapter not in sources:
                raise ValueError(f"cognition source chapter {chapter} is missing from the approved evidence")
        seen = set()
        for evidence in evidence_refs:
            identity = (evidence.source_kind, evidence.source_ref, evidence.revision)
            if identity in seen:
                continue
            seen.add(identity)
            if evidence.source_kind != "prose" or evidence.chapter is None:
                continue
            volume = next((
                volume for volume in self.workspace.chapters.list_volumes()
                if evidence.chapter in self.workspace.chapters.list_chapters(volume)
            ), None)
            if volume is None:
                raise ValueError(f"evidence chapter not found: {evidence.chapter}")
            text = self.workspace.chapters.read(evidence.chapter, volume)
            actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
            expected = evidence.revision.removeprefix("sha256:")
            if expected and actual != expected:
                raise ValueError(f"evidence revision changed for chapter {evidence.chapter}")

    @staticmethod
    def _world(operation, request: MemoryEditRequest) -> str:
        """Resolve an operation's world and enforce the request's active-world scope.

        Args:
            operation: Correction operation with optional ``world_id``.
            request: MemoryEditRequest containing primary and active world IDs; e.g. ``request=request``.

        Returns:

            Selected active world ID as ``str``; e.g. ``"W0"``.

        Raises:
            ValueError: If the selected world is inactive for the request.

        Example:
            ``world_id = MemoryRepairOrchestrator._world(operation, request)``."""
        world_id = operation.world_id or request.primary_world_id
        if world_id not in request.writable_worlds:
            raise ValueError(f"inactive world in patch: {world_id}")
        return world_id

    def _apply_operation(self, writer, operation, request):
        """Apply one validated operation through the authoritative registry.

        Args:
            writer: Writer bound to the repair graph transaction; e.g. ``writer=writer``.
            operation: Validated correction operation; e.g. ``operation=operation``.
            request: Request providing tenant and active-world scope; e.g. ``request=request``.

        Returns:

            The operation-specific result returned by its registered spec.

        Raises:
            ValueError: If the operation or its supplied scope is invalid.

        Example:
            ``result = service._apply_operation(writer, operation, request)``."""

        spec = self._require_operation_spec(operation.op)
        args = self._operation_arguments(operation, request)
        return spec.invoke(
            writer,
            args,
            novel_id=request.novel_id,
            world_id=self._world(operation, request),
        )

    def _assert_graph_world(self, writer, operation, request) -> None:
        """Validate an existing UID through the repair writer's graph port."""
        family, action = operation.op.split(".", 1)
        if family == "projection" or (family in {"entity", "event", "fact"} and action in {"add", "create"}):
            return
        args = operation.arguments
        if family in {"fact", "edge"}:
            kind = "edge"
            uid = args.get("fact_uid") or args.get("uid") or operation.target_uid
        elif family == "property" and args.get("property_uid"):
            kind = "property"
            uid = args["property_uid"]
        else:
            kind = "entity"
            uid = args.get("entity_uid") or args.get("event_uid") or args.get("uid") or operation.target_uid
        if uid:
            writer.assert_target_world(
                uid, kind=kind, novel_id=request.novel_id,
                world_id=self._world(operation, request),
            )

    @staticmethod
    def _require_operation_spec(operation_name: str) -> MemoryOperationSpec:
        """Resolve a supported operation or fail closed.

        Args:
            operation_name: Serialized operation name from the patch; e.g. ``operation_name="林越"``.

        Returns:

            The registered immutable operation contract.

        Raises:
            ValueError: If the operation is unsupported.

        Example:
            ``spec = MemoryRepairOrchestrator._require_operation_spec("entity.rename")``."""

        spec = memory_operation_spec(operation_name)
        if spec is None:
            raise ValueError(f"unsupported repair operation: {operation_name}")
        return spec

    def _operation_arguments(self, operation, request) -> dict:
        """Remove and verify any caller-supplied runtime scope fields.

        Args:
            operation: Validated correction operation; e.g. ``operation=operation``.
            request: Request owning novel and world scope; e.g. ``request=request``.

        Returns:

            Writer arguments without runtime-injected scope fields.

        Raises:
            ValueError: If supplied scope conflicts with the request.

        Example:
            ``arguments = service._operation_arguments(operation, request)``."""

        args = dict(operation.arguments)
        supplied_novel = args.pop("novel_id", None)
        if supplied_novel and supplied_novel != request.novel_id:
            raise ValueError("operation novel_id conflicts with request")
        supplied_world = args.pop("world_id", None)
        if supplied_world and supplied_world != self._world(operation, request):
            raise ValueError("operation world_id conflicts with arguments")
        if operation.op == "fact.add" and operation.cognition.get("status"):
            from graphMemory.extraction import InferredReading, bind_cognition
            fields = operation.cognition
            assertion = bind_cognition(fields["status"], fields.get("speaker", ""), fields.get("addressee", ""))
            args["reading"] = InferredReading(args.get("description", ""), assertion.status,
                                              assertion.speaker, assertion.addressee)
        if operation.op == "fact.update" and not args.get("revealed_at"):
            args["revealed_at"] = f"ch.{operation.reveal_chapter or operation.effective_chapter}"
        if operation.op == "entity.merge":
            args.pop("inspection_revision", None)
            args["chapter"] = f"ch.{operation.effective_chapter}"
            args["authorized_world_ids"] = request.writable_worlds
        return args

    def _apply_wiki_patches(self, patch: MemoryPatch, request: MemoryEditRequest, detected_at: str, graph_changes: list) -> list:
        """Apply Wiki corrections and produce the corresponding effective projection."""
        text = [item for item in patch.wiki_patches if "kind" not in item]
        structured = [item for item in patch.wiki_patches if "kind" in item]
        if text:
            self.workspace.memory.apply_text_patches(text)
        if not structured:
            return []
        wiki = self.workspace.wiki_repair
        structured = remap_wiki_changes(
            structured, wiki,
            [*self.workspace.corrections.novel_merges(request.novel_id), *graph_changes],
            request.primary_world_id,
        )
        receipts = wiki.apply_structured_changes(structured)
        by_item = {
            (item["kind"], item.get("item_id") or item.get("storyline_id") or item.get("foreshadow_id")): item
            for item in structured
        }
        projected = []
        for index, receipt in enumerate(receipts):
            source = by_item[receipt["kind"], receipt["item_id"]]
            chapter = source["chapter"]
            world_id = source.get("world_id") or request.primary_world_id
            projected.append(CorrectionOperation(
                operation_id=f"wiki-repair-{index}", op="wiki.correct",
                origin_chapter=chapter, effective_chapter=chapter, world_id=world_id,
                before={"revision": receipt["before_revision"]}, after=receipt,
                replacement_records=({
                    "_type": "WikiMemoryChanged", "timestamp": detected_at,
                    "novel_id": request.novel_id, "world_id": world_id,
                    "operation": receipt["kind"], "entry_id": receipt["item_id"],
                    "source_range": {"chapter": chapter, "world_id": world_id},
                },),
            ))
        return projected

    def execute(self, request: MemoryEditRequest, patch: MemoryPatch, *, approved=False):
        """Apply an approved MemoryPatch with checkpointed recovery semantics.

        Args:
            request: Evidence-bound correction request being applied; e.g. ``request=request``.
            patch: Validated patch whose operations and wiki edits are projected; e.g. ``patch=patch``.
            approved: Whether the caller has granted permission to mutate state; e.g. ``approved=approved``.

        Returns:

            A ``MemoryRepairReport`` describing approval, validation, completion,
            or any recovery action required after an interrupted repair.

        Example:
            ``report = service.execute(request, patch, approved=True)``.

        Raises:
            RuntimeError: If another repair already owns the novel lock.
            ValueError: If the patch is not bound to the request or its evidence
            cannot be applied safely.
            request: ``MemoryEditRequest``
            patch: ``MemoryPatch``
            approved: ``Any (unannotated)``"""
        with workspace_mutation(self.workspace.vfs.root) if approved else nullcontext():
            return self._execute_locked(request, patch, approved=approved)

    def _execute_locked(self, request: MemoryEditRequest, patch: MemoryPatch, *, approved: bool):
        """Validate a repair and drive its transaction under the Workspace writer lock."""
        validator = MemoryPatchValidator(self.workspace, request)
        preview = validator.preview(patch)
        correction_id = "corr-" + _digest(patch.to_dict())[:24]
        affected = tuple(preview["affected_chapters"])
        preflight = self._preflight_report(
            request, patch, preview, correction_id, affected, approved=approved
        )
        if not approved:
            return preflight

        repair_key = _digest({"request": request.to_dict(), "patch": patch.to_dict()})
        if preflight is not None and self._load_journal(repair_key) is None:
            return preflight

        lock = self._lock(request.novel_id)
        if not lock.acquire(blocking=False):
            raise RuntimeError(f"another repair is active for novel {request.novel_id}")
        state = _RepairExecutionState()
        try:
            existing = self._existing_repair_report(
                request, patch, repair_key, correction_id, affected,
            )
            if existing is not None:
                return existing
            detected_at = self._restore_incomplete_repair(
                repair_key, request
            )
            # A prior attempt can have staged its replacement before graph
            # commit. Validate freshness against the restored workspace.
            preview = validator.preview(patch)
            affected = tuple(preview["affected_chapters"])
            preflight = self._preflight_report(
                request, patch, preview, correction_id, affected, approved=True,
            )
            if preflight is not None:
                return preflight
            self._verify_evidence(patch)
            self._transition_journal(
                repair_key,
                RepairPhase.PREPARED,
                {
                    "version": 1, "request": request.to_dict(),
                    "patch": patch.to_dict(), "correction_id": correction_id,
                    "detected_at": detected_at,
                },
            )
            state.checkpoint = self.checkpoints.create(repair_key)
            self._apply_repair_saga(
                request, patch, repair_key, correction_id, detected_at, state
            )
            return self._complete_repair(
                request, patch, repair_key, correction_id, affected, detected_at, state
            )
        except Exception as exc:
            return self._repair_failure(
                request, patch, repair_key, correction_id, affected, state, exc
            )
        finally:
            lock.release()

    def _preflight_report(
        self,
        request,
        patch,
        preview,
        correction_id: str,
        affected: tuple[int, ...],
        *,
        approved: bool,
    ) -> MemoryRepairReport | None:
        """Return a validation/approval report before acquiring the novel lock.

Args:
    request: Evidence-bound ``MemoryEditRequest`` being approved.
    patch: Candidate ``MemoryPatch`` validated against that request.
    preview: Validator preview describing the patch effects.
    correction_id: Deterministic ID assigned to this correction.
    affected: Ordered affected chapter numbers, such as ``(12,)``.
    approved: Whether the caller granted mutation approval.

Returns:
    A paused/failed ``MemoryRepairReport`` when approval or validation blocks execution; ``None`` when the saga may proceed to lock acquisition and mutation.

Raises:
    ValueError: If an approved patch is bound to a different request.

Example:
    A valid approved patch correcting the chapter-12 ``uid-linye-01`` alias returns ``None``; the same preview with ``approved=False`` returns a paused report without acquiring the write lock."""
        if not approved:
            return MemoryRepairReport(
                patch.patch_id, correction_id, request.novel_id,
                "paused", "APPROVAL_REQUIRED", affected_chapters=affected,
            )
        if preview["ok"]:
            if patch.request_digest != request_digest(request):
                raise ValueError("patch is not bound to this edit request")
            return None
        if preview["scope_expansion_required"]:
            return MemoryRepairReport(
                patch.patch_id, correction_id, request.novel_id, "paused",
                "SCOPE_EXPANSION_REQUIRED", affected_chapters=affected,
                error="; ".join(preview["errors"]),
            )
        return MemoryRepairReport(
            patch.patch_id, correction_id, request.novel_id, "failed",
            "VALIDATION_FAILED", affected_chapters=affected,
            error="; ".join(preview["errors"]),
        )

    def _existing_repair_report(
        self,
        request,
        patch,
        repair_key: str,
        correction_id: str,
        affected: tuple[int, ...],
    ) -> MemoryRepairReport | None:
        """Resolve an already-marked repair without opening a graph transaction.

        Args:
            request: Evidence-bound correction request; e.g. ``request=request``.
            patch: Candidate correction patch; e.g. ``patch=patch``.
            repair_key: Digest identifying the request and patch; e.g. ``repair_key="林越"``.
            correction_id: Deterministic correction identifier; e.g. ``correction_id="change-ch0012-01"``.
            affected: Chapters touched by the preview; e.g. ``affected=12``.

        Returns:

            An idempotent or inconsistent-commit report, or ``None`` if new work is needed.

        Example:
            ``report = service._existing_repair_report(request, patch, key, correction_id, affected)``."""
        marker = self.memory.get_orchestration_commit(
            request.novel_id,
            repair_key,
        )
        correction_exists = correction_id in self.workspace.corrections.list_ids()
        journal = self._load_journal(repair_key)
        if marker is not None and not correction_exists:
            return MemoryRepairReport(
                patch.patch_id, correction_id, request.novel_id,
                "recovery_required", "INCONSISTENT_COMMIT",
                affected_chapters=affected,
                recovery_actions=("restore_workspace_commit_from_graph_marker",),
                error="graph commit marker exists but correction ledger is missing",
            )
        if marker is None:
            if journal is not None and journal.get("phase") == RepairPhase.FINALIZED.value:
                return MemoryRepairReport(
                    patch.patch_id, correction_id, request.novel_id,
                    "recovery_required", "INCONSISTENT_COMMIT",
                    affected_chapters=affected,
                    recovery_actions=("verify_graph_commit_marker",),
                    error="repair journal is FINALIZED but graph commit marker is missing",
                )
            return None
        if journal is None or journal.get("phase") not in {
            RepairPhase.FINALIZING.value,
            RepairPhase.FINALIZED.value,
        }:
            phase = str((journal or {}).get("phase", "missing"))
            return MemoryRepairReport(
                patch.patch_id, correction_id, request.novel_id,
                "recovery_required", "FINALIZATION_REQUIRED",
                affected_chapters=affected,
                workspace_commit=str(marker.get("workspace_commit", "")),
                recovery_actions=("finalize_repair_journal",),
                error=f"graph marker and correction ledger exist but repair journal is {phase}",
            )
        evidence, error = self._finalization_evidence(
            request, patch, repair_key, correction_id, marker, journal,
        )
        if evidence is None:
            return MemoryRepairReport(
                patch.patch_id, correction_id, request.novel_id,
                "recovery_required", "FINALIZATION_REQUIRED",
                affected_chapters=affected,
                workspace_commit=str(marker.get("workspace_commit", "")),
                recovery_actions=("verify_repair_evidence",),
                error=error,
            )
        return self._finalize_from_evidence(
            request, patch, repair_key, correction_id, affected, journal, evidence,
        )

    def _finalization_evidence(
        self,
        request,
        patch,
        repair_key: str,
        correction_id: str,
        marker: dict,
        journal: dict,
    ) -> tuple[dict | None, str]:
        """Validate every durable artifact before completing a repair journal.

        The graph marker proves that the graph commit crossed its durable
        boundary.  The committed correction record proves that the effective
        Workspace projection exists.  The checkpoint manifest binds the marker
        to the exact Git base/output revisions.  A repair is not reported as
        finalized unless all three agree with the request and patch currently
        being replayed.

        Args:
            request: Current evidence-bound repair request.
            patch: Current validated patch.
            repair_key: Stable repair identity.
            correction_id: Committed correction ledger identity.
            marker: Graph commit marker read by repair key.
            journal: Existing repair journal in FINALIZING or FINALIZED.

        Returns:
            ``(evidence, "")`` when all durable records agree; otherwise
            ``(None, safe_reason)`` without mutating any store.
        """
        if marker.get("novel_id") != request.novel_id:
            return None, "graph marker novel does not match repair request"
        if marker.get("primary_world_id") != request.primary_world_id:
            return None, "graph marker primary world does not match repair request"
        if journal.get("correction_id") != correction_id:
            return None, "repair journal correction identity does not match request"
        saved_request = journal.get("request")
        if saved_request is not None and _canonical(saved_request) != _canonical(request.to_dict()):
            return None, "repair journal request does not match replay request"
        saved_patch = journal.get("patch")
        if saved_patch is not None and _canonical(saved_patch) != _canonical(patch.to_dict()):
            return None, "repair journal patch does not match replay patch"
        try:
            checkpoint = self.checkpoints.read(repair_key)
        except Exception as exc:
            return None, f"checkpoint evidence unavailable: {type(exc).__name__}"
        checkpoint_fields = {
            "workspace_base": checkpoint.get("base_commit"),
            "workspace_commit": checkpoint.get("workspace_commit"),
        }
        for marker_field, checkpoint_value in checkpoint_fields.items():
            marker_value = marker.get(marker_field)
            if not isinstance(checkpoint_value, str) or not checkpoint_value:
                return None, f"checkpoint has no {marker_field}"
            if marker_value != checkpoint_value:
                return None, f"graph marker {marker_field} does not match checkpoint"
        saved_checkpoint = journal.get("checkpoint")
        if saved_checkpoint is not None:
            for key in ("checkpoint_id", "base_commit", "workspace_commit"):
                if saved_checkpoint.get(key) != checkpoint.get(key):
                    return None, f"repair journal checkpoint {key} does not match manifest"
        try:
            record = self.workspace.corrections.read(correction_id)
            path = self.workspace.vfs.correction_path(correction_id)
            committed = self.checkpoints.read_committed_json(checkpoint["workspace_commit"], path)
            if committed != self.workspace.vfs.read_json(path):
                return None, "working correction ledger differs from the committed ledger"
        except Exception as exc:
            return None, f"correction ledger unavailable: {type(exc).__name__}"
        if record.status != "committed":
            return None, "correction ledger record is not committed"
        if record.novel_id != request.novel_id:
            return None, "correction ledger novel does not match repair request"
        if record.request_digest != patch.request_digest:
            return None, "correction ledger request digest does not match replay patch"
        return {
            "checkpoint": checkpoint,
            "record": record,
            "detected_at": journal.get("detected_at") or record.detected_at,
        }, ""

    @staticmethod
    def _correction_graph_counts(record: CorrectionRecord) -> dict[str, int]:
        """Count serialized graph replacements available during finalization recovery."""
        counts: dict[str, int] = {}
        for operation in record.operations:
            for replacement in operation.replacement_records:
                change_type = replacement.get("_type")
                if change_type:
                    counts[change_type] = counts.get(change_type, 0) + 1
        return counts

    def _finalize_from_evidence(
        self,
        request,
        patch,
        repair_key: str,
        correction_id: str,
        affected: tuple[int, ...],
        journal: dict,
        evidence: dict,
    ) -> MemoryRepairReport:
        """Publish FINALIZED only after marker, correction, and Git evidence agree."""
        record = evidence["record"]
        checkpoint = evidence["checkpoint"]
        report = MemoryRepairReport(
            patch.patch_id,
            correction_id,
            request.novel_id,
            "completed",
            RepairPhase.FINALIZED.value,
            graph_changes=self._correction_graph_counts(record),
            **self._committed_details(correction_id, affected),
            workspace_commit=str(checkpoint["workspace_commit"]),
            # Preserve the established replay action for both an ambiguous
            # graph commit and a journal-write crash.  The durable journal
            # phase is the authoritative distinction; adding a second action
            # would break consumers that already treat ``idempotent_replay``
            # as the stable recovery contract.
            recovery_actions=("idempotent_replay",),
        )
        if journal.get("phase") == RepairPhase.FINALIZED.value:
            return report
        try:
            self._transition_journal(
                repair_key,
                RepairPhase.FINALIZED,
                {
                    "version": 1,
                    "request": request.to_dict(),
                    "patch": patch.to_dict(),
                    "correction_id": correction_id,
                    "detected_at": evidence["detected_at"],
                    "report": asdict(report),
                },
            )
        except Exception as exc:
            return replace(
                report,
                status="recovery_required",
                phase=RepairPhase.FINALIZING.value,
                recovery_actions=("finalization_journal_write_failed",),
                error=f"{type(exc).__name__}: {exc}",
            )
        return report

    def _committed_details(self, correction_id: str, affected: tuple[int, ...]) -> dict:
        """Summarize actual committed Wiki items, merge identities and affected chapters."""
        record = self.workspace.corrections.read(correction_id)
        chapters = set(affected)
        wiki = [
            {"kind": "memory_text", "item_id": item.get("entry_id", "home")}
            for item in record.wiki_patches if "kind" not in item
        ]
        merges = []
        for operation in record.operations:
            chapters.update((operation.origin_chapter, operation.effective_chapter))
            if operation.op == "wiki.correct":
                wiki.append(dict(operation.after))
            elif operation.op == "entity.merge":
                changes = (record for record in operation.replacement_records if record["_type"] == "EntitiesMerged")
                merges.extend({
                    key: change[key] for key in ("world_id", "survivor_uid", "absorbed_uid",
                                               "properties_migrated", "edges_migrated")
                } for change in changes)
        return {"affected_chapters": tuple(sorted(chapters)), "wiki_changes": tuple(wiki), "merges": tuple(merges)}

    def _restore_incomplete_repair(
        self,
        repair_key: str,
        request: MemoryEditRequest,
    ) -> str:
        """Restore a prior non-finalized Workspace checkpoint when available.

        Args:
            repair_key: Digest identifying the repair journal and checkpoint; e.g. ``repair_key="林越"``.
            request: Request supplying the novel and primary world scope; e.g. ``request=request``.

        Returns:

            The original detection timestamp, or a new UTC timestamp.

        Example:
            ``detected_at = service._restore_incomplete_repair(key, request)``."""
        existing_journal = self._load_journal(repair_key)
        if existing_journal is not None and existing_journal.get("phase") != "FINALIZED":
            try:
                self.checkpoints.restore(repair_key)
                self.memory_sessions.rebuild(
                    request.novel_id, request.primary_world_id
                )
            except FileNotFoundError:
                # A crash may happen after PREPARED but before checkpoint creation.
                pass
        return (
            existing_journal.get("detected_at", "")
            if existing_journal is not None
            else ""
        ) or datetime.now(timezone.utc).isoformat()

    def _apply_repair_saga(
        self,
        request: MemoryEditRequest,
        patch: MemoryPatch,
        repair_key: str,
        correction_id: str,
        detected_at: str,
        state: _RepairExecutionState,
    ) -> None:
        """Apply graph, correction, Workspace, journal, and marker phases in order.

        Args:
            request: Evidence-bound correction request; e.g. ``request=request``.
            patch: Validated correction patch; e.g. ``patch=patch``.
            repair_key: Digest identifying the repair journal and marker; e.g. ``repair_key="林越"``.
            correction_id: Deterministic correction identifier; e.g. ``correction_id="change-ch0012-01"``.
            detected_at: Stable detection timestamp for the correction record; e.g. ``detected_at="林越"``.
            state: Mutable saga state receiving changes, checkpoint, and warnings; e.g. ``state=state``.

        Returns:

            None. Completion and recovery evidence are written to the journal/state.

        Example:
            ``service._apply_repair_saga(request, patch, key, correction_id, detected_at, state)``."""

        with self.memory.chapter_unit_of_work() as graph:
            self._check_merge_inventories(graph, patch, request)
            applied_operations = self._apply_graph_operations(
                graph.writer,
                patch,
                request,
                state,
            )
            self._commit_repair_workspace(
                request,
                patch,
                repair_key,
                correction_id,
                detected_at,
                applied_operations,
                state,
            )
            self._prepare_repair_graph_commit(
                graph,
                request,
                patch,
                repair_key,
                correction_id,
                detected_at,
                state,
            )
            self._commit_repair_graph(graph, state)

    def _check_merge_inventories(self, graph, patch, request) -> None:
        """Verify inspected entity pairs in the scoped transaction before graph writes."""
        merges = [operation for operation in patch.operations if operation.op == "entity.merge"]
        inventories = []
        worlds_to_lock = set()
        for operation in merges:
            args = operation.arguments
            world_id = self._world(operation, request)
            snapshot = graph.reader.inspect_novel_entity_merge(
                args["survivor_uid"], args["absorbed_uid"],
                novel_id=request.novel_id, world_id=world_id,
            )
            affected = set(snapshot["affected_world_ids"])
            outside_worlds = affected - set(request.writable_worlds)
            if outside_worlds:
                raise ValueError(f"entity merge requires write authority for worlds: {sorted(outside_worlds)}")
            worlds_to_lock.update(affected)
            inventories.append((args, world_id))
        for world_id in sorted(worlds_to_lock):
            graph.writer.lock_repair_world(novel_id=request.novel_id, world_id=world_id)
        for args, world_id in inventories:
            snapshot = graph.reader.inspect_novel_entity_merge(
                args["survivor_uid"], args["absorbed_uid"],
                novel_id=request.novel_id, world_id=world_id,
            )
            actual = hashlib.sha256(
                json.dumps(snapshot, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            if actual != args.get("inspection_revision"):
                raise ValueError("merge inventory changed; inspect the entities again")

    def _apply_graph_operations(
        self,
        writer,
        patch: MemoryPatch,
        request: MemoryEditRequest,
        state: _RepairExecutionState,
    ) -> list:
        """Apply graph operations and build their effective projections.

        Args:
            writer: Writer bound to the open repair transaction; e.g. ``writer=writer``.
            patch: Validated correction patch; e.g. ``patch=patch``.
            request: Request providing tenant and world scope; e.g. ``request=request``.
            state: Saga state receiving emitted graph changes; e.g. ``state=state``.

        Returns:

            Operations augmented with any automatically generated projections.

        Example:
            ``operations = service._apply_graph_operations(writer, patch, request, state)``."""

        applied = []
        related = []
        for operation in patch.operations:
            result = self._apply_graph_operation(
                writer, operation, request, state, include_related=True
            )
            if isinstance(result, tuple):
                applied.append(result[0])
                related.extend(result[1:])
            else:
                applied.append(result)
        return self._coalesce_related_projections(applied, related)

    @staticmethod
    def _coalesce_related_projections(applied, related) -> list:
        """Keep one final replacement per ``(chapter, effective change ID)``.

        Related writer deltas are folded in the order in which the graph
        operations ran.  Explicit and derived fields can be disjoint; two
        different values for the same field are rejected rather than hidden by
        whichever operation happens to be processed last.
        """
        result = list(applied)
        destinations = {
            (operation.effective_chapter, change_id): (operation_index, record_index)
            for operation_index, operation in enumerate(applied)
            if operation.op in MemoryRepairOrchestrator._TIME_PROJECTION_OPS
            if len(operation.target_change_ids) == len(operation.replacement_records)
            for record_index, change_id in enumerate(operation.target_change_ids)
        }
        for derived in related:
            remaining_ids = []
            remaining_records = []
            seen_derived = set()
            for change_id, payload in zip(
                derived.target_change_ids, derived.replacement_records, strict=True,
            ):
                if change_id in seen_derived:
                    raise ValueError(
                        f"derived projection {derived.operation_id} targets "
                        f"change ID {change_id!r} more than once"
                    )
                seen_derived.add(change_id)
                destination = destinations.get((derived.effective_chapter, change_id))
                if destination is None:
                    destinations[(derived.effective_chapter, change_id)] = (
                        len(result), len(remaining_ids)
                    )
                    remaining_ids.append(change_id)
                    remaining_records.append(payload)
                    continue
                operation_index, record_index = destination
                existing = result[operation_index]
                records = list(existing.replacement_records)
                fields_by_change = (
                    derived.arguments.get("_derived_fields_by_change", {})
                    if isinstance(derived.arguments, dict)
                    else {}
                )
                incoming_fields = fields_by_change.get(change_id)
                if incoming_fields is None:
                    # Hand-authored projection operations in older patches do
                    # not carry a delta map.  Their derived EdgeStory payload
                    # is known to retain the old reveal list, so only story
                    # fields are considered changed by default.
                    incoming_fields = {"story_from", "story_until"}
                records[record_index] = MemoryRepairOrchestrator._merge_related_payload(
                    records[record_index], payload, existing,
                    incoming_fields=frozenset(incoming_fields),
                )
                result[operation_index] = replace(existing, replacement_records=tuple(records))
            if remaining_ids:
                result.append(replace(
                    derived,
                    target_change_ids=tuple(remaining_ids),
                    replacement_records=tuple(remaining_records),
                ))
        return result

    @staticmethod
    def _merge_related_payload(
        explicit_payload,
        derived_payload,
        explicit,
        *,
        incoming_fields=None,
    ):
        """Merge one related projection, rejecting contradictory duplicates.

        A direct time correction may explicitly own one endpoint while a
        writer-emitted participant/property delta owns another.  Those fields
        are disjoint and are merged.  If both sides provide different values
        for the same field, the repair is ambiguous and fails closed.
        """
        merged_payload = dict(explicit_payload)
        explicit_fields = (
            MemoryRepairOrchestrator._operation_time_fields(explicit)
            if explicit is not None else frozenset()
        )
        identity_fields = ("_type", "uid", "entity_uid", "property_uid", "novel_id", "world_id")
        for field_name in identity_fields:
            if field_name not in derived_payload:
                continue
            if (
                field_name in merged_payload
                and merged_payload[field_name] not in (None, "")
                and derived_payload[field_name] not in (None, "")
                and merged_payload[field_name] != derived_payload[field_name]
            ):
                raise ValueError(
                    f"contradictory projection identity field {field_name}: "
                    f"{merged_payload[field_name]!r} != {derived_payload[field_name]!r}"
                )
            merged_payload.setdefault(field_name, derived_payload[field_name])

        if incoming_fields is None:
            incoming_fields = frozenset({
                "story_from", "story_until", "valid_from", "valid_until", "revealed_at",
            })
        for field_name in (
            "story_from", "story_until", "valid_from", "valid_until", "revealed_at",
        ):
            if field_name not in incoming_fields:
                continue
            if field_name not in derived_payload:
                continue
            if field_name not in merged_payload:
                merged_payload[field_name] = derived_payload[field_name]
                continue
            if MemoryRepairOrchestrator._same_time_value(
                field_name, merged_payload[field_name], derived_payload[field_name]
            ):
                continue
            if field_name in explicit_fields:
                raise ValueError(
                    f"contradictory projection field {field_name}: "
                    f"{merged_payload[field_name]!r} != {derived_payload[field_name]!r}"
                )
            merged_payload[field_name] = derived_payload[field_name]

        for field_name in ("properties", "added_properties", "invalidated_properties"):
            explicit_items = list(merged_payload.get(field_name) or ())
            derived_items = list(derived_payload.get(field_name) or ())
            if not derived_items:
                continue
            for derived_item in derived_items:
                if not isinstance(derived_item, dict):
                    continue
                match_index = next(
                    (
                        index for index, item in enumerate(explicit_items)
                        if isinstance(item, dict)
                        and item.get("property_uid") == derived_item.get("property_uid")
                        and (
                            (
                                item.get("version") is not None
                                and derived_item.get("version") is not None
                                and item.get("version") == derived_item.get("version")
                            )
                            or (
                                item.get("version") is None
                                and derived_item.get("version") is None
                                and item.get("story_from", item.get("story_rank"))
                                == derived_item.get("story_from", derived_item.get("story_rank"))
                            )
                        )
                    ),
                    None,
                )
                if match_index is None:
                    explicit_items.append(dict(derived_item))
                    continue
                merged_item = dict(explicit_items[match_index])
                for key, value in derived_item.items():
                    if key in {
                        "story_from", "story_until", "valid_from",
                        "valid_until", "revealed_at",
                    } and key not in incoming_fields:
                        continue
                    if key not in merged_item:
                        merged_item[key] = value
                        continue
                    if key not in {"story_from", "story_until", "valid_from", "valid_until", "revealed_at"}:
                        if (
                            merged_item[key] not in (None, "")
                            and value not in (None, "")
                            and merged_item[key] != value
                        ):
                            raise ValueError(
                                f"contradictory property projection field {key}: "
                                f"{merged_item[key]!r} != {value!r}"
                            )
                        continue
                    if MemoryRepairOrchestrator._same_time_value(
                        key, merged_item[key], value
                    ):
                        continue
                    if "property_temporal" in explicit_fields:
                        raise ValueError(
                            f"contradictory property projection field {key}: "
                            f"{merged_item[key]!r} != {value!r}"
                        )
                    merged_item[key] = value
                explicit_items[match_index] = merged_item
            merged_payload[field_name] = explicit_items
        return merged_payload

    def _apply_graph_operation(
        self,
        writer,
        operation,
        request: MemoryEditRequest,
        state: _RepairExecutionState,
        *,
        include_related: bool = False,
    ):
        """Apply one operation and attach emitted changes when required.

        Args:
            writer: Writer bound to the open repair transaction; e.g. ``writer=writer``.
            operation: Correction operation to apply; e.g. ``operation=operation``.
            request: Request providing tenant and world scope; e.g. ``request=request``.
            state: Saga state receiving emitted graph changes; e.g. ``state=state``.

        Returns:

            The applied operation with any generated replacement records.

        Example:
            ``applied = service._apply_graph_operation(writer, operation, request, state)``."""

        from orchestration.repair_cognition import RepairCognition, project_repair_cognition
        self._assert_graph_world(writer, operation, request)
        cognition = RepairCognition.prepare(writer, operation, request)
        result = self._apply_operation(writer, operation, request)
        self._ensure_write_succeeded(operation, result)
        changes = list((result or {}).get("changes", []))
        cognition.apply(changes)
        state.graph_changes.extend(changes)
        if operation.op == "entity.merge":
            merge = next((item for item in changes if type(item).__name__ == "EntitiesMerged"), None)
            if merge is None:
                raise ValueError("entity merge Writer returned no verified merge record")
            return merge_projections(self.workspace, request, operation, merge)
        projected = self._project_targeted_time_move(
            operation, changes, novel_id=request.novel_id
        )
        if operation.op == "fact.update":
            projected = self._project_fact_metadata(operation, changes, novel_id=request.novel_id)
        if (
            operation.op in self._TIME_PROJECTION_OPS
            and operation.target_change_ids
            and projected is operation
        ):
            raise ValueError(
                f"repair operation {operation.operation_id} has no current "
                "effective target record"
            )
        if projected is operation and self._needs_emitted_projection(operation):
            projected = self._with_emitted_projection(operation, changes)
        projected = project_repair_cognition(projected, changes)
        related = self._cross_chapter_time_projection_operations(
            operation,
            changes,
            novel_id=request.novel_id,
            allowed_chapters=request.allowed_chapters,
        )
        if include_related and related:
            return (projected, *related)
        return projected

    def _project_fact_metadata(self, operation, changes, *, novel_id: str):
        """Keep the effective extract consistent with a fact metadata correction.

        A same-chapter edit keeps the target envelope's type and identity fields.
        A later disclosure adds a change in the effective chapter and keeps the
        original fact record in its origin chapter.

        Returns:
            The correction operation with its derived replacement records.

        Raises:
            ValueError: A targeted change is stale or belongs to another fact.
        """
        if operation.replacement_records:
            return operation
        if not operation.target_change_ids or operation.effective_chapter != operation.origin_chapter:
            return self._with_emitted_projection(replace(operation, target_change_ids=()), changes)

        effective = self._effective_stored_changes(operation.origin_chapter, operation, novel_id=novel_id)
        fact_uid = operation.arguments.get("uid") or operation.target_uid
        replacements = []
        for change_id in operation.target_change_ids:
            record = effective.get(change_id)
            if record is None or record.payload.get("uid") != fact_uid:
                raise ValueError(f"fact.update targets a stale or unrelated change: {change_id}")
            payload = dict(record.payload)
            prefixes = {"EdgeCreated": "", "EdgeUpdated": "new_"}
            prefix = prefixes.get(payload.get("_type"))
            if prefix is None:
                raise ValueError(f"fact.update requires an edge metadata record: {change_id}")
            updated_fields = list(payload.get("updated_fields") or ())
            for name in ("role", "description"):
                if operation.arguments.get(name) is not None:
                    payload[f"{prefix}{name}"] = operation.arguments[name]
                    if name not in updated_fields:
                        updated_fields.append(name)
            if prefix:
                payload["updated_fields"] = updated_fields
            replacements.append(payload)
        return replace(operation, replacement_records=tuple(replacements))

    @staticmethod
    def _ensure_write_succeeded(operation, result) -> None:
        """Fail closed before Workspace commit when a graph write is stale.

        Graph writers use ``ok=False`` for hard failures.  Property writers also
        deliberately return ``ok=True, status='unresolved'`` for a stale slot so
        ordinary extraction can continue; a correction cannot silently commit
        its Workspace projection in that case.
        """
        if not isinstance(result, dict):
            return
        if result.get("ok") is False:
            raise ValueError(
                f"repair operation {operation.operation_id} graph write failed: "
                f"{result.get('error') or result.get('status') or 'unknown error'}"
            )
        unresolved = {
            "unresolved", "version_not_found", "not_found", "ambiguous",
            "missing", "error", "stale", "conflict", "version_selector_required",
            "same_start_conflict", "no_rank_gap",
        }
        statuses = []
        status = result.get("status")
        if status and (
            operation.op.startswith("property.")
            or str(status).lower() in unresolved
        ):
            statuses.append(str(status).lower())
        data = result.get("data")
        if isinstance(data, dict):
            outcome = data.get("property_outcome")
            if isinstance(outcome, dict) and outcome.get("status"):
                statuses.append(str(outcome["status"]).lower())
            for item in data.get("property_outcomes") or ():
                if isinstance(item, dict) and item.get("status"):
                    statuses.append(str(item["status"]).lower())
        if any(item in unresolved for item in statuses):
            raise ValueError(
                f"repair operation {operation.operation_id} property selector is "
                f"stale or unresolved: {', '.join(statuses)}"
            )

    def _needs_emitted_projection(self, operation) -> bool:
        """Return whether an operation needs generated replacement records.

        Args:
            operation: Applied correction operation; e.g. ``operation=operation``.

        Returns:

            ``True`` when graph changes should be copied into the projection.

        Example:
            ``required = MemoryRepairOrchestrator._needs_emitted_projection(operation)``."""

        return self._auto_project(operation) and not operation.replacement_records

    @staticmethod
    def _with_emitted_projection(operation, changes):
        """Attach serialized graph changes to an applied operation.

        Args:
            operation: Applied correction operation; e.g. ``operation=operation``.
            changes: Change records emitted by its writer call; e.g. ``changes=[]``.

        Returns:

            A copy of the operation containing replacement records.

        Example:
            ``projected = MemoryRepairOrchestrator._with_emitted_projection(operation, changes)``."""

        replacements = []
        for change in changes:
            payload = asdict(change) if is_dataclass(change) else dict(change)
            payload["_type"] = type(change).__name__
            replacements.append(payload)
        return replace(operation, replacement_records=tuple(replacements))

    def _commit_repair_workspace(
        self,
        request: MemoryEditRequest,
        patch: MemoryPatch,
        repair_key: str,
        correction_id: str,
        detected_at: str,
        applied_operations: list,
        state: _RepairExecutionState,
    ) -> None:
        """Commit correction projections and the Workspace Git revision.

        Args:
            request: Request providing tenant and world scope; e.g. ``request=request``.
            patch: Validated correction patch; e.g. ``patch=patch``.
            repair_key: Stable repair idempotency identity; e.g. ``repair_key="林越"``.
            correction_id: Deterministic correction record identity; e.g. ``correction_id="change-ch0012-01"``.
            detected_at: Stable correction detection timestamp; e.g. ``detected_at="林越"``.
            applied_operations: Operations with effective replacement records; e.g. ``applied_operations=[]``.
            state: Saga state receiving the Workspace checkpoint; e.g. ``state=state``.

        Returns:

            None. The correction ledger, Workspace commit, and journal are updated.

        Example:
            ``service._commit_repair_workspace(request, patch, key, correction_id, detected_at, operations, state)``."""

        def observe(target, temporary):
            self.checkpoints.record_replacement(repair_key, target, temporary)

        with self.workspace.vfs.observe_atomic_writes(observe):
            self._write_repair_workspace(request, patch, correction_id, detected_at, applied_operations, state)
        state.checkpoint = self.checkpoints.commit(
            repair_key,
            f"Zhijuan memory repair {patch.patch_id}",
            verified_writes=True,
        )

    def _write_repair_workspace(self, request, patch, correction_id, detected_at, applied_operations, state):
        """Write correction evidence and derived files through the scoped VFS."""
        wiki_operations = self._apply_wiki_patches(patch, request, detected_at, state.graph_changes)
        _, wiki_references = self.workspace.sync_novel_merge_references(
            state.graph_changes, novel_id=request.novel_id,
        )
        if wiki_references:
            chapter = max(op.effective_chapter for op in applied_operations if op.op == "entity.merge")
            wiki_operations.extend(
                CorrectionOperation(
                    operation_id=f"wiki-entity-reference-{index}", op="wiki.correct",
                    origin_chapter=chapter, effective_chapter=chapter,
                    world_id=request.primary_world_id,
                    before={"revision": item["before_revision"]}, after=item,
                    replacement_records=({
                        "_type": "WikiMemoryChanged", "timestamp": detected_at,
                        "novel_id": request.novel_id, "world_id": "",
                        "operation": "identity_reference_rebound", "entry_id": item["item_id"],
                        "source_range": {"chapter": chapter},
                    },),
                )
                for index, item in enumerate(wiki_references)
            )
        self.workspace.corrections.commit(
            self._correction_record(
                patch,
                correction_id,
                detected_at,
                [*applied_operations, *wiki_operations],
            )
        )
        self._refresh_repair_workspace(request)

    @staticmethod
    def _correction_record(
        patch: MemoryPatch,
        correction_id: str,
        detected_at: str,
        applied_operations: list,
    ) -> CorrectionRecord:
        """Build the immutable committed correction ledger record.

        Args:
            patch: Validated correction patch; e.g. ``patch=patch``.
            correction_id: Deterministic correction identity; e.g. ``correction_id="change-ch0012-01"``.
            detected_at: Stable detection timestamp; e.g. ``detected_at="林越"``.
            applied_operations: Operations with effective projections; e.g. ``applied_operations=[]``.

        Returns:

            The committed correction record.

        Example:
            ``record = MemoryRepairOrchestrator._correction_record(patch, correction_id, detected_at, operations)``."""

        evidence_refs = (
            patch.evidence_bundle.prose_refs
            if patch.evidence_bundle is not None
            else patch.evidence_refs
        )
        bundle_digest = (
            patch.evidence_bundle.bundle_id
            if patch.evidence_bundle is not None
            else ""
        )
        return CorrectionRecord(
            correction_id=correction_id,
            novel_id=patch.novel_id,
            reason_kind=patch.reason_kind,
            detected_at=detected_at,
            operations=tuple(applied_operations),
            evidence_refs=evidence_refs,
            status="committed",
            request_digest=patch.request_digest,
            evidence_bundle_digest=bundle_digest,
            wiki_patches=patch.wiki_patches,
        )

    def _refresh_repair_workspace(self, request: MemoryEditRequest) -> None:
        """Refresh derived Workspace memory and the durable Agent window.

        Args:
            request: Request providing novel and primary-world identity; e.g. ``request=request``.

        Returns:

            None. Derived memory and the durable per-world prompt window are refreshed.

        Example:
            ``service._refresh_repair_workspace(request)``."""

        latest = self.workspace.chapters.latest_chapter() or 0
        if latest:
            self.workspace.step_refresh_memory(latest)
        self.memory_sessions.rebuild(request.novel_id, request.primary_world_id)

    def _prepare_repair_graph_commit(
        self,
        graph,
        request: MemoryEditRequest,
        patch: MemoryPatch,
        repair_key: str,
        correction_id: str,
        detected_at: str,
        state: _RepairExecutionState,
    ) -> None:
        """Persist FINALIZING and write the matching graph marker.

        Args:
            graph: Open repair GraphMemory unit of work; e.g. ``graph=chapter_graph``.
            request: Request providing tenant and world scope; e.g. ``request=request``.
            patch: Validated correction patch; e.g. ``patch=patch``.
            repair_key: Stable repair idempotency identity; e.g. ``repair_key="林越"``.
            correction_id: Deterministic correction identity; e.g. ``correction_id="change-ch0012-01"``.
            detected_at: Stable correction detection timestamp; e.g. ``detected_at="林越"``.
            state: Saga state containing the Workspace checkpoint and changes; e.g. ``state=state``.

        Returns:

            None. The repair journal enters FINALIZING and the graph marker is staged.

        Example:
            ``service._prepare_repair_graph_commit(graph, request, patch, key, correction_id, detected_at, state)``."""

        checkpoint = state.checkpoint
        if checkpoint is None:
            raise RuntimeError("repair Workspace commit is missing")
        self._transition_journal(
            repair_key,
            RepairPhase.FINALIZING,
            {
                "version": 1,
                "request": request.to_dict(),
                "patch": patch.to_dict(),
                "correction_id": correction_id,
                "detected_at": detected_at,
                "checkpoint": checkpoint,
            },
        )
        self._repair_commit_marker(
            request,
            patch,
            repair_key,
            checkpoint,
            state.graph_changes,
        ).write(graph)

    @staticmethod
    def _repair_commit_marker(
        request: MemoryEditRequest,
        patch: MemoryPatch,
        repair_key: str,
        checkpoint: dict,
        changes: list,
    ) -> GraphCommitMarker:
        """Build graph commit evidence for one repair.

        Args:
            request: Request providing tenant and world scope; e.g. ``request=request``.
            patch: Validated correction patch; e.g. ``patch=patch``.
            repair_key: Stable repair idempotency identity; e.g. ``repair_key="林越"``.
            checkpoint: Workspace base and committed Git identities; e.g. ``checkpoint={}``.
            changes: Graph changes produced by the repair; e.g. ``changes=[]``.

        Returns:

            The marker bound to the Workspace and graph projections.

        Example:
            ``marker = MemoryRepairOrchestrator._repair_commit_marker(request, patch, key, checkpoint, changes)``."""

        return GraphCommitMarker(
            idempotency_key=repair_key,
            run_id=patch.patch_id,
            chapter_id=f"repair:{patch.patch_id}",
            novel_id=request.novel_id,
            primary_world_id=request.primary_world_id,
            active_world_ids=request.active_world_ids,
            workspace_base=checkpoint["base_commit"],
            workspace_commit=checkpoint["workspace_commit"],
            change_digest=_digest(
                [
                    asdict(change) if is_dataclass(change) else repr(change)
                    for change in changes
                ]
            ),
        )

    @staticmethod
    def _commit_repair_graph(graph, state: _RepairExecutionState) -> None:
        """Commit graph truth and record the known commit outcome.

        Args:
            graph: Open repair GraphMemory unit of work; e.g. ``graph=chapter_graph``.
            state: Saga state receiving warnings and commit status; e.g. ``state=state``.

        Returns:

            None. ``state.graph_committed`` records the confirmed commit outcome.

        Example:
            ``service._commit_repair_graph(graph, state)``."""

        state.warnings = graph.commit()
        state.graph_committed = True

    def _complete_repair(
        self,
        request: MemoryEditRequest,
        patch: MemoryPatch,
        repair_key: str,
        correction_id: str,
        affected: tuple[int, ...],
        detected_at: str,
        state: _RepairExecutionState,
    ) -> MemoryRepairReport:
        """Build and persist the finalized repair report and journal entry.

        Args:
            request: Evidence-bound correction request; e.g. ``request=request``.
            patch: Validated correction patch; e.g. ``patch=patch``.
            repair_key: Digest identifying the repair journal and marker; e.g. ``repair_key="林越"``.
            correction_id: Deterministic correction identifier; e.g. ``correction_id="change-ch0012-01"``.
            affected: Chapters touched by the patch; e.g. ``affected=12``.
            detected_at: Stable detection timestamp for the correction record; e.g. ``detected_at="林越"``.
            state: Completed saga state; e.g. ``state=state``.

        Returns:

            The finalized repair report.

        Example:
            ``report = service._complete_repair(request, patch, key, correction_id, affected, detected_at, state)``."""

        counts = {}
        for change in state.graph_changes:
            name = type(change).__name__
            counts[name] = counts.get(name, 0) + 1
        report = MemoryRepairReport(
            patch.patch_id, correction_id, request.novel_id, "completed", "FINALIZED",
            graph_changes=counts, **self._committed_details(correction_id, affected),
            workspace_commit=state.checkpoint["workspace_commit"],
            warnings=tuple(state.warnings),
        )
        self._transition_journal(
            repair_key,
            RepairPhase.FINALIZED,
            {
                "version": 1, "request": request.to_dict(),
                "patch": patch.to_dict(), "correction_id": correction_id,
                "detected_at": detected_at, "report": asdict(report),
            },
        )
        return report

    def _repair_failure(
        self,
        request: MemoryEditRequest,
        patch: MemoryPatch,
        repair_key: str,
        correction_id: str,
        affected: tuple[int, ...],
        state: _RepairExecutionState,
        exc: Exception,
    ) -> MemoryRepairReport:
        """Classify a failed repair and restore only when marker state is known safe.

        Args:
            request: Evidence-bound correction request; e.g. ``request=request``.
            patch: Validated correction patch; e.g. ``patch=patch``.
            repair_key: Digest identifying the repair journal and marker; e.g. ``repair_key="林越"``.
            correction_id: Deterministic correction identifier; e.g. ``correction_id="change-ch0012-01"``.
            affected: Chapters touched by the patch; e.g. ``affected=12``.
            state: Partial saga state used for marker and checkpoint decisions; e.g. ``state=state``.
            exc: Original failure raised by the saga; e.g. ``exc=exc``.

        Returns:

            A failed or recovery-required repair report.

        Example:
            ``report = service._repair_failure(request, patch, key, correction_id, affected, state, exc)``."""

        recovery = []
        marker_uncertain = False
        restore_failed = False
        if not state.graph_committed:
            try:
                state.graph_committed = (
                    self.memory.get_orchestration_commit(
                        request.novel_id,
                        repair_key,
                    ) is not None
                )
            except Exception as marker_exc:
                marker_uncertain = True
                recovery.append(
                    f"graph_marker_check_failed:{type(marker_exc).__name__}"
                )
        if (
            not state.graph_committed
            and not marker_uncertain
            and state.checkpoint is not None
        ):
            try:
                self.checkpoints.restore(repair_key)
                recovery.append("workspace_restored")
                self.memory_sessions.rebuild(request.novel_id, request.primary_world_id)
            except Exception as restore_exc:
                restore_failed = True
                if isinstance(restore_exc, WorkspaceRestoreConflict):
                    recovery.append(
                        f"workspace_restore_conflict:{restore_exc.reason}"
                    )
                else:
                    recovery.append(
                        f"workspace_restore_failed:{type(restore_exc).__name__}"
                    )
        if isinstance(exc, WorkspaceRestoreConflict):
            restore_failed = True
            recovery.append(f"workspace_restore_conflict:{exc.reason}")
        recovery_required = state.graph_committed or marker_uncertain or restore_failed
        return MemoryRepairReport(
            patch.patch_id, correction_id, request.novel_id,
            "recovery_required" if recovery_required else "failed", "FAILED",
            affected_chapters=affected, warnings=tuple(state.warnings),
            recovery_actions=tuple(recovery),
            error=f"{type(exc).__name__}: {exc}",
        )
