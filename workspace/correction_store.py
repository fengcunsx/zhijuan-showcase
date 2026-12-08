"""Append-only correction ledger and deterministic effective-extract folding."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, replace

from graphMemory.models.change_records import EntitiesMerged
from graphMemory.models.correction_records import (
    CorrectionRecord,
    StoredChange,
)
from graphMemory.models.merge_projection import merged_reference_maps, project_merged_change
from workspace.extract_store import deserialize_change_record


_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
_NOVEL_MERGE_DIR = "corrections/novel-merges"


def _canonical(value) -> str:
    """Serialize a JSON-compatible correction value with stable key order.

    Args:
        value: JSON-compatible correction data, such as ``{"novel_id": "tcjbf", "chapter": 12}``.

    Returns:
        Compact JSON ``str`` with sorted mapping keys and no extra whitespace; the example becomes ``'{"chapter":12,"novel_id":"tcjbf"}'``.

    Example:
        ``_canonical({"novel_id": "tcjbf", "chapter": 12})`` returns the same text as the mapping with those keys inserted in the opposite order, allowing correction content comparisons to be deterministic."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def deterministic_change_id(chapter: int, sequence: int, payload: dict) -> str:
    """Derive a stable ID for one change at a chapter position.

    Args:
        chapter: One-based origin chapter number, such as ``12``.
        sequence: Zero-based position in that chapter's extract; use ``0`` for its first change.
        payload: Serialized change mapping with a ``_type`` discriminator and record fields; for example, ``{"_type": "EntityCreated", "timestamp": "2026-10-08T09:00:00+08:00", "novel_id": "tcjbf", "uid": "entity-linyue", "name": "林越", "type": "人物", "world_id": "W0", "story_from": 12000000, "story_until": "", "aliases": [], "properties": [], "summary": "记者调查旧城谜案。"}``.

    Returns:
        Deterministic ``str`` beginning with ``"chg-"`` and followed by a digest of the chapter, sequence, and canonical payload.

    Example:
        For the chapter-12 ``EntityCreated`` payload below,
        ``deterministic_change_id(12, 0, payload)`` returns
        ``"chg-b01a55656e913848ffa7ddeca107c846e048e053a0b24063789686643159eb4b"``.
        Reusing the same chapter, sequence, and payload gives the same ID;
        changing the sequence or entity UID gives another correction target.

        ``payload = {"_type": "EntityCreated", "timestamp": "2026-10-08T09:00:00+08:00", "novel_id": "tcjbf", "uid": "entity-linyue", "name": "林越", "type": "人物", "world_id": "W0", "story_from": 12000000, "story_until": "", "aliases": [], "properties": [], "summary": "记者调查旧城谜案。"}"""
    material = f"{chapter}\0{sequence}\0{_canonical(payload)}".encode("utf-8")
    return "chg-" + hashlib.sha256(material).hexdigest()


class CorrectionStore:
    """Store immutable correction records and fold committed operations over raw extracts.

    The store does not rewrite the source extract. A committed correction identifies target change IDs and may add replacement records to an effective chapter projection.

    Args:
        vfs: Novel-scoped VFS that stores this novel's ``corrections/*.json`` alongside its immutable raw chapter extracts; reuse the WorkspaceManager VFS.

    Example:
        The memory-edit workflow stores committed correction ``chg-review-12`` once, then reads the effective chapter-12 projection by folding it over ``ExtractStore.read_stored(12)`` for novel ``tcjbf``."""

    def __init__(self, vfs):
        """Bind the append-only correction ledger to a novel's VFS.

        Args:
            vfs: Workspace VFS used for correction paths and JSON; pass the same instance used by the novel's ``ExtractStore``.

        Returns:
            ``None``. The store retains this VFS for correction reads and writes.

        Example:
            ``store = CorrectionStore(vfs)`` persists a correction ID as ``corrections/<id>.json`` beneath the same novel root as its raw extracts."""
        self._vfs = vfs

    def commit(self, record: CorrectionRecord) -> None:
        """Persist a committed correction idempotently by its correction ID.

        Args:
            record: CorrectionRecord whose status is ``"committed"`` and whose ID is safe for a filename.

        Returns:
            ``None``. Recommitting byte-equivalent canonical content at the same ID is a no-op.

        Raises:
            ValueError: If the record is not committed or its ID contains unsafe filename characters.
            FileExistsError: If the same ID already stores different correction content.

        Example:
            When recovery retries committing ``chg-review-12`` with the same committed patch, ``commit`` leaves the existing file unchanged. Reusing that ID for a changed patch raises ``FileExistsError`` instead of replacing audit history."""
        if record.status != "committed":
            raise ValueError("CorrectionStore accepts committed records only")
        if not _SAFE_ID.fullmatch(record.correction_id):
            raise ValueError("correction_id contains unsafe characters")
        target_ids = [
            change_id
            for operation in record.operations
            for change_id in operation.target_change_ids
        ]
        if len(target_ids) != len(set(target_ids)):
            raise ValueError(
                "a committed correction cannot target one effective change ID "
                "more than once"
            )
        path = self._vfs.correction_path(record.correction_id)
        if self._vfs.exists(path):
            existing = self._vfs.read_json(path)
            if _canonical(existing) == _canonical(record.to_dict()):
                return
            raise FileExistsError(f"Correction already exists: {record.correction_id}")
        self._vfs.write_json(path, record.to_dict())

    def read(self, correction_id: str) -> CorrectionRecord:
        """Read and decode one correction record by its safe ID.

        Args:
            correction_id: Filename-safe correction ID. The focused correction-store fixture uses ``"corr-001"``.

        Returns:
            ``CorrectionRecord`` decoded from ``corrections/corr-001.json``, including its correction ID, committed status, detection metadata, and patch operations.

        Raises:
            ValueError: The ID contains characters outside the safe filename alphabet.
            FileNotFoundError: No record exists for that ID.

        Example:
            Given the committed ``corr-001`` fixture record, ``store.read("corr-001")`` returns a record with ``correction_id == "corr-001"`` whose operations can be folded over the matching chapter's stable extract IDs."""
        if not _SAFE_ID.fullmatch(correction_id):
            raise ValueError("correction_id contains unsafe characters")
        return CorrectionRecord.from_dict(
            self._vfs.read_json(self._vfs.correction_path(correction_id))
        )

    def list_ids(self) -> list[str]:
        """List correction IDs represented by JSON filenames.

        Returns:
            Sorted ``list[str]`` with the ``.json`` suffix removed; files ``chg-review-12.json`` and ``chg-review-14.json`` yield ``["chg-review-12", "chg-review-14"]``.

        Example:
            The memory-edit workflow calls ``list_ids()`` before loading correction records to build the set of available patch identities."""
        return [
            path.rsplit("/", 1)[-1][:-5]
            for path in self._vfs.list_dir("corrections", "*.json")
        ]

    def list_records(self, *, novel_id: str | None = None) -> list[CorrectionRecord]:
        """Load correction records and optionally restrict them to one novel.

        Args:
            novel_id: Optional novel scope; e.g. ``novel_id="tcjbf"``.

        Returns:
            ``list[CorrectionRecord]`` ordered by ``(detected_at, correction_id)`` so replay order is deterministic.

        Example:
            ``store.list_records(novel_id="tcjbf")`` returns the chapter-review patches for this novel in detection order and excludes corrections owned by another novel in the same storage root."""
        records = [self.read(correction_id) for correction_id in self.list_ids()]
        if novel_id is not None:
            records = [record for record in records if record.novel_id == novel_id]
        return sorted(records, key=lambda record: (record.detected_at, record.correction_id))

    def record_novel_merges(self, changes, *, novel_id: str) -> tuple[str, ...]:
        """Record committed-identity projections inside the caller's Workspace saga.

        Returns:
            VFS paths of the recorded merge evidence, including idempotent replays.

        Raises:
            ValueError: A merge belongs to another novel or reuses a retired UID
                with different evidence.
        """
        paths = []
        for merge in changes:
            if not isinstance(merge, EntitiesMerged) or not merge.novel_wide:
                continue
            if merge.novel_id != novel_id:
                raise ValueError("entity merge belongs to a different novel")
            identity = hashlib.sha256(_canonical([novel_id, merge.absorbed_uid]).encode()).hexdigest()
            path = f"{_NOVEL_MERGE_DIR}/{identity}.json"
            payload = asdict(merge)
            if self._vfs.exists(path):
                if _canonical(self._vfs.read_json(path)) != _canonical(payload):
                    raise ValueError("retired entity UID already has a different merge record")
            else:
                self._vfs.write_json(path, payload)
            paths.append(path)
        return tuple(paths)

    def novel_merges(self, novel_id: str) -> list[EntitiesMerged]:
        """Load merge evidence for the novel in deterministic commit order."""
        payloads = (self._vfs.read_json(path) for path in self._vfs.list_dir(_NOVEL_MERGE_DIR, "*.json"))
        return sorted(
            (EntitiesMerged(**payload) for payload in payloads if payload["novel_id"] == novel_id),
            key=lambda merge: (merge.timestamp, merge.absorbed_uid),
        )

    def revision(self, novel_id: str) -> str:
        """Return a digest of the selected novel's ordered correction ledger.

        Args:
            novel_id: Novel scope string; e.g. ``novel_id="tcjbf"``.

        Returns:
            Lowercase 64-character SHA-256 hex digest of that novel's ordered correction records. An empty ledger still has a deterministic digest.

        Example:
            A correction planner records ``store.revision("tcjbf")`` before presenting an edit proposal; if a correction is committed before apply, the newly computed revision differs and the stale plan can be rejected."""
        payload = [record.to_dict() for record in self.list_records(novel_id=novel_id)]
        payload.extend(asdict(merge) for merge in self.novel_merges(novel_id))
        return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()

    def fold(self, chapter: int, stored: list[StoredChange], *, novel_id: str) -> list[StoredChange]:
        """Apply committed correction operations to a chapter's in-memory effective projection.

        Raw ``StoredChange`` input and its extract file are not modified. Removed target IDs disappear from the projection; replacement records for the selected effective chapter are appended in correction order.

        Args:
            chapter: One-based chapter whose corrected view is requested, such as ``12``.
            stored: Raw ``StoredChange`` envelopes from ``ExtractStore.read_stored(chapter)``; they retain each original change ID and sequence.
            novel_id: Exact novel scope whose committed correction records may affect the projection, such as ``"tcjbf"``.

        Returns:
            Effective ``list[StoredChange]`` in surviving/insertion order. Original untargeted records retain their IDs; replacements receive IDs derived from correction ID, operation ID, and replacement index.

        Example:
            If a committed correction targets one mistaken chapter-12 entity change and supplies a replacement, ``fold(12, extracts.read_stored(12), novel_id="tcjbf")`` returns the replacement in the effective view while the raw extract still contains the original record."""

        current = {item.change_id: item for item in stored}
        order = [item.change_id for item in sorted(stored, key=lambda item: item.sequence)]
        for correction in self.list_records(novel_id=novel_id):
            if correction.status != "committed":
                continue
            for operation in correction.operations:
                for target in operation.target_change_ids:
                    current.pop(target, None)
                    if target in order:
                        order.remove(target)
                if operation.effective_chapter != chapter:
                    continue
                for index, payload in enumerate(operation.replacement_records):
                    data = dict(payload)
                    change_id = f"{correction.correction_id}:{operation.operation_id}:{index}"
                    item = StoredChange(
                        change_id=change_id,
                        chapter=chapter,
                        sequence=len(order),
                        payload=data,
                        source=correction.correction_id,
                    )
                    current[change_id] = item
                    order.append(change_id)
        folded = [current[change_id] for change_id in order if change_id in current]
        return self._project_novel_merges(folded, novel_id)

    def _project_novel_merges(self, records: list[StoredChange], novel_id: str) -> list[StoredChange]:
        """Apply current identity to effective payloads while retaining their change IDs."""
        maps = merged_reference_maps(self.novel_merges(novel_id), "")
        if not maps:
            return records
        projected = []
        for item in records:
            if item.payload.get("novel_id") != novel_id:
                projected.append(item)
                continue
            original = deserialize_change_record(item.payload)
            resolved = project_merged_change(original, maps, "")
            if resolved is not None:
                projected.append(item if resolved == original else replace(
                    item, payload={"_type": type(resolved).__name__, **asdict(resolved)},
                ))
        return projected

    def effective_records(self, chapter: int, extract_store, *, novel_id: str):
        """Return decoded ChangeRecord instances after applying committed corrections.

        Args:
            chapter: One-based chapter whose corrected view is requested, such as ``12``.
            extract_store: The novel's ``ExtractStore`` instance, which supplies immutable raw envelopes through ``read_stored(chapter)``.
            novel_id: Novel scope used to select correction records; e.g. ``novel_id="tcjbf"``.

        Returns:
            ``list[ChangeRecord]`` decoded from the folded effective envelopes. Replaced raw records are absent and valid replacement records are returned as their registered dataclass types.

        Example:
            ``store.effective_records(12, extracts, novel_id="tcjbf")`` gives memory repair the corrected chapter-12 graph delta without mutating ``extracts/0012.json``."""
        return [
            deserialize_change_record(dict(item.payload))
            for item in self.effective_stored(
                chapter, extract_store, novel_id=novel_id
            )
        ]

    def effective_stored(self, chapter: int, extract_store, *, novel_id: str):
        """Return folded ``StoredChange`` envelopes, including synthetic IDs.

        The decoded ``effective_records`` view intentionally drops envelope
        identity.  Repair planning needs that identity when a later correction
        targets a replacement emitted by an earlier correction, so this method
        exposes the same fold before deserialization.

        Args:
            chapter: One-based chapter whose effective projection is requested.
            extract_store: Immutable raw extract store for this workspace.
            novel_id: Novel scope used to select committed corrections.

        Returns:
            Ordered effective ``StoredChange`` values. Raw records keep their
            deterministic IDs and replacement records use their stable
            ``correction_id:operation_id:index`` IDs.

        Example:
            ``store.effective_stored(2, extracts, novel_id="novel-a")`` lets a
            second correction resolve and replace the synthetic projection
            created in chapter 2 by the first correction.
        """
        return self.fold(
            chapter,
            extract_store.read_stored(chapter),
            novel_id=novel_id,
        )
