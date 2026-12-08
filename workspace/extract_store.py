"""ExtractStore — commit, read, and list graph extraction increment files.

Each extract file = a JSON-serialized list of ChangeRecord objects.
A ``_type`` discriminator is injected during serialization so the
correct ChangeRecord subclass can be reconstructed on read.
"""

from dataclasses import asdict
import hashlib
import json

from graphMemory.models.change_records import ChangeRecord
from graphMemory.models.correction_records import StoredChange

from workspace.vfs import NovelVFS


def _payload_digest(payload: dict) -> str:
    """Authenticate final net content separately from its original mutation identity."""
    material = {k: v for k, v in payload.items() if k != "_payload_digest"}
    return hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _build_registry() -> dict[str, type[ChangeRecord]]:
    """Build the discriminator registry for directly registered ChangeRecord subclasses.

    Returns:
        ``dict[str, type[ChangeRecord]]`` keyed by each concrete record class name; for example, the ``"EntityCreated"`` key resolves to the ``EntityCreated`` class used to decode stored extracts.

    Example:
        ``deserialize_change_record`` uses this registry to select the constructor for a serialized chapter extraction record."""
    registry: dict[str, type[ChangeRecord]] = {}
    for cls in ChangeRecord.__subclasses__():
        registry[cls.__name__] = cls
    return registry


_record_registry = _build_registry()


def deserialize_change_record(payload: dict) -> ChangeRecord:
    """Decode one serialized ChangeRecord without mutating the payload.

    Args:
        payload: Serialized record mapping with a registered ``_type`` discriminator and that dataclass's fields; for example, an ``EntityCreated`` envelope for 林越 includes ``_type="EntityCreated"``, ``novel_id="tcjbf"``, ``uid="entity-linyue"``, ``name="林越"``, and ``world_id="W0"``.

    Returns:
        Instance of the registered ChangeRecord subclass; the example becomes an ``EntityCreated`` for 林越 first recorded in chapter 12.

    Raises:
        ValueError: If ``_type`` is missing or names no registered record class.
        TypeError: If the selected dataclass rejects the supplied fields.

    Example:
        Reading chapter 12's extract decodes each stored ``_type`` envelope through this function; the caller's dictionary remains unchanged because envelope keys are removed from a copy."""

    data = dict(payload)
    data.pop("_change_id", None)
    data.pop("_chapter", None)
    data.pop("_sequence", None)
    data.pop("_payload_digest", None)
    type_name = data.pop("_type", None)
    if type_name is None:
        raise ValueError("Missing _type discriminator")
    cls = _record_registry.get(type_name)
    if cls is None:
        raise ValueError(f"Unknown ChangeRecord type {type_name!r}")
    return cls(**data)


class ExtractStore:
    """Persist immutable raw extraction increments and verify their stable record envelopes.

    Args:
        vfs: Novel VFS used to store ``extracts/<chapter>.json`` files.

    Example:
        After MemoryAgent extracts chapter 12, ``store.commit(12, records)`` stores the raw records once; ``read_stored(12)`` supplies stable IDs to correction folding."""

    def __init__(self, vfs: NovelVFS):
        """Bind extraction persistence to a novel-scoped VFS.

        Args:
            vfs: Novel-scoped Workspace VFS used to resolve extraction paths and JSON files; pass the same VFS held by this novel's ``WorkspaceManager``.

        Returns:
            ``None``. The store uses this VFS for all chapter extraction files.

        Example:
            ``store = ExtractStore(vfs)`` makes chapter 12's immutable raw extract live at ``extracts/0012.json`` within that novel root."""
        self._vfs = vfs

    def commit(self, chapter: int, records: list[ChangeRecord]) -> None:
        """Write the raw ChangeRecord batch for a chapter exactly once.

        Args:
            chapter: Origin chapter number; e.g. ``chapter=12``.
            records: Ordered ``ChangeRecord`` instances emitted by extraction; for chapter 12 this can include an ``EntityCreated`` for 林越 in world ``W0``.

        Returns:
            ``None``. Each serialized record receives ``_type``, ``_chapter``, zero-based ``_sequence``, and deterministic ``_change_id`` fields.

        Raises:
            FileExistsError: If an extraction file already exists for the chapter.

        Example:
            Committing chapter 12's newly discovered 林越 entity writes one immutable record envelope. A later correction changes the effective projection through the correction ledger, not by overwriting this raw file."""
        vpath = self._vfs.extract_path(chapter)
        if self._vfs.exists(vpath):
            raise FileExistsError(f"Extract for chapter {chapter} already exists: {vpath!r}")
        data: list[dict] = []
        from workspace.correction_store import deterministic_change_id

        for sequence, r in enumerate(records):
            d = asdict(r)
            d["_type"] = type(r).__name__
            d["_chapter"] = chapter
            d["_sequence"] = sequence
            d["change_id"] = r.change_id or deterministic_change_id(chapter, sequence, d)
            r.change_id = d["change_id"]
            d["_change_id"] = d["change_id"]
            d["_payload_digest"] = _payload_digest(d)
            data.append(d)
        self._vfs.write_json(vpath, data)

    def read(self, chapter: int) -> list[ChangeRecord]:
        """Read and decode the ordered ChangeRecord values stored for one chapter.

        Args:
            chapter: Origin chapter number; e.g. ``chapter=12``.

        Returns:
            Ordered ``list[ChangeRecord]`` decoded from that chapter's raw extraction file; an entity-created record remains an ``EntityCreated`` instance.

        Raises:
            ValueError: If a stored record has a missing or unknown discriminator.
            FileNotFoundError: If the chapter extract file does not exist.

        Example:
            ``store.read(12)`` returns the original chapter-12 extraction records before any correction operations are folded over them."""
        try:
            return [deserialize_change_record(dict(item.payload)) for item in self.read_stored(chapter)]
        except ValueError as exc:
            raise ValueError(f"Invalid extract {chapter}: {exc}") from exc

    def read_stored(self, chapter: int) -> list[StoredChange]:
        """Read stable envelopes for correction folding and validate their positional identity.

        Args:
            chapter: Chapter expected in every stored envelope; e.g. ``chapter=12``.

        Returns:
            Ordered envelopes with original IDs and separately verified final-content digests.
            Old envelopes without the content digest are rejected; there is no compatibility path.

        Raises:
            ValueError: If stored chapter/sequence values or an existing ID disagree with the file position/payload.
            FileNotFoundError: If the chapter extract does not exist.

        Example:
            ``CorrectionStore.fold(12, extracts.read_stored(12), novel_id="tcjbf")`` uses these stable envelopes to remove only the targeted chapter-12 change while preserving the immutable raw extract."""

        from workspace.correction_store import deterministic_change_id

        raw = self._vfs.read_json(self._vfs.extract_path(chapter))
        result = []
        for sequence, item in enumerate(raw):
            payload = dict(item)
            digest = payload.pop("_payload_digest", "")
            if not digest or _payload_digest(payload) != digest:
                raise ValueError(f"Extract payload digest mismatch at chapter {chapter}, sequence {sequence}")
            change_id = payload.pop("_change_id", "")
            stored_chapter = int(payload.pop("_chapter", chapter))
            stored_sequence = int(payload.pop("_sequence", sequence))
            if stored_chapter != chapter or stored_sequence != sequence:
                raise ValueError(
                    f"Extract envelope mismatch at chapter {chapter}, sequence {sequence}"
                )
            if not change_id or change_id != payload.get("change_id"):
                raise ValueError(f"Extract change_id mismatch at chapter {chapter}, sequence {sequence}")
            result.append(StoredChange(
                change_id=change_id,
                chapter=stored_chapter,
                sequence=stored_sequence,
                payload=payload,
            ))
        return result


    def list_extracts(self) -> list[int]:
        """List chapter numbers with a stored raw extraction JSON file.

        Returns:
            Sorted ``list[int]``; if extract files exist for chapters 1 and 12, returns ``[1, 12]``.

        Example:
            Workspace rollback planning uses ``store.list_extracts()`` to include every extraction at or after its chapter boundary."""
        vpaths = self._vfs.list_dir("extracts", "*.json")
        chapters: list[int] = []
        for vp in vpaths:
            stem = vp.rsplit("/", 1)[-1].replace(".json", "")
            chapters.append(int(stem))
        return sorted(chapters)
