"""ForeshadowingStore — manage the foreshadowing/foreshadowing.yaml file."""

from workspace.vfs import NovelVFS
from workspace.dataclasses import Foreshadow


class ForeshadowingStore:
    """Read and update the Workspace YAML registry of planted narrative hooks.

    This store persists the complete foreshadowing list through ``NovelVFS``. Lifecycle
    changes use ``pay``, ``abandon``, ``reopen``, or ``rollback_to``; ``update`` is
    limited to descriptive fields and cannot change status.

    Example:
        When chapter 12 reveals that 林越 found an unfamiliar brass key, add an open
        hook with a payoff window of chapters 18–24. Later, query it with
        ``store.query(status="open", entity_uid="entity-linyue")`` before drafting
        the payoff chapter.

    Args:
        vfs (NovelVFS): Novel-scoped VFS used to read and replace the YAML registry. The same instance is shared with the novel's ``WorkspaceManager``."""

    def __init__(self, vfs: NovelVFS):
        """Bind foreshadowing registry operations to a novel-scoped VFS.

        Args:
            vfs (NovelVFS): The VFS that owns this novel's ``foreshadowing.yaml`` path.
            In the chapter commit flow, pass the same VFS used by the related
            ``WorkspaceManager``.

        Returns:
            ``None``; Stores the supplied novel-scoped VFS as the backing filesystem for later registry reads and writes.

        Example:
            ``store = ForeshadowingStore(vfs)`` binds this store to that novel; ``store._vfs is vfs``."""
        self._vfs = vfs

    # ── Read ──────────────────────────────────────────────────

    def load_all(self) -> list[Foreshadow]:
        """Load all foreshadowing records from the Workspace YAML registry.

        Returns:
            list[Foreshadow]: Every stored hook as a dataclass. For example, a registry
            containing 林越's old-key hook returns ``[Foreshadow(id="f-key-12",
            description="旧宅钥匙能打开什么？", planted_chapter=12,
            expected_payoff_start=18, expected_payoff_end=24, status="open",
            entities=["entity-linyue"], paid_chapter=None, abandoned_chapter=None,
            notes="林越在旧宅发现") ]``.

        Example:
            ``hooks = store.load_all()`` provides the full list before a lifecycle update
            rewrites the registry."""
        data = self._vfs.read_yaml(self._vfs.foreshadowing_path())
        return [_dict_to_foreshadow(d) for d in (data or [])]

    def query(
        self,
        status: str | None = None,
        entity_uid: str | None = None,
        planted_range: tuple[int, int] | None = None,
    ) -> list[Foreshadow]:
        """Filter hooks by any supplied status, entity UID, and planted-chapter range.

        All provided filters are combined with AND. ``planted_range`` endpoints are
        inclusive; omitted filters leave that dimension unrestricted.

        Args:
            status (str | None): Exact lifecycle status, such as ``"open"``; ``None``
            keeps all statuses.
            entity_uid (str | None): Exact related graph UID, such as ``"entity-linyue"``; ``None`` keeps hooks for every entity.
            planted_range (tuple[int, int] | None): Inclusive ``(first_chapter, last_chapter)`` bounds, such as ``(10, 14)``; ``None`` keeps every chapter.

        Returns:
            list[Foreshadow]: Records matching every supplied filter. If the registry has
            an open key hook planted in chapter 12 for 林越, querying
            ``status="open", entity_uid="entity-linyue", planted_range=(10, 14)`` returns
            ``[Foreshadow(id="f-key-12", description="旧宅钥匙能打开什么？", planted_chapter=12, expected_payoff_start=18, expected_payoff_end=24, status="open", entities=["entity-linyue"], paid_chapter=None, abandoned_chapter=None, notes="林越在旧宅发现")]``;
            an unrelated entity's hook is excluded.

        Example:
            ``open_linyue_hooks = store.query(status="open", entity_uid="entity-linyue", planted_range=(10, 14))``
            selects unresolved chapter 10–14 hooks for the chapter planner."""
        result = self.load_all()
        if status is not None:
            result = [f for f in result if f.status == status]
        if entity_uid is not None:
            result = [f for f in result if entity_uid in f.entities]
        if planted_range is not None:
            lo, hi = planted_range
            result = [f for f in result if lo <= f.planted_chapter <= hi]
        return result

    def query_overdue(self, current_chapter: int) -> list[Foreshadow]:
        """Return open hooks whose expected payoff window ended before the current chapter.

        A hook is overdue only when ``current_chapter > expected_payoff_end``; a hook
        whose window ends in the current chapter is not overdue yet.

        Args:
            current_chapter (int): One-based chapter currently being planned; for example, ``25`` when the editor is planning the next arc.

        Returns:
            list[Foreshadow]: Open hooks with ``expected_payoff_end < current_chapter``.
            At chapter 25, 林越's open hook with end chapter 24 is included as
            ``Foreshadow(id="f-key-12", description="旧宅钥匙能打开什么？", planted_chapter=12, expected_payoff_start=18, expected_payoff_end=24, status="open", entities=["entity-linyue"], paid_chapter=None, abandoned_chapter=None, notes="林越在旧宅发现")``;
            paid or abandoned hooks are excluded.

        Example:
            ``overdue = store.query_overdue(25)`` gives the editor a list of open hooks
            whose planned payoff window has passed."""
        return [
            f for f in self.load_all()
            if f.status == "open" and current_chapter > f.expected_payoff_end
        ]

    def get(self, foreshadow_id: str) -> Foreshadow | None:
        """Find one hook by stable ID, or return ``None`` if it is absent.

        Args:
            foreshadow_id (str): Exact hook ID, such as ``"f-key-12"`` for the key planted in chapter 12.

        Returns:
            Foreshadow | None: The matching dataclass, such as
            ``Foreshadow(id="f-key-12", description="旧宅钥匙能打开什么？", planted_chapter=12, expected_payoff_start=18, expected_payoff_end=24, status="open", entities=["entity-linyue"], paid_chapter=None, abandoned_chapter=None, notes="林越在旧宅发现")``, or ``None`` when no
            registry entry uses that ID.

        Example:
            ``key_hook = store.get("f-key-12")`` lets the chapter 24 payoff handler
            confirm the hook's current status before marking it paid."""
        for f in self.load_all():
            if f.id == foreshadow_id:
                return f
        return None

    # ── Write ─────────────────────────────────────────────────

    def add(self, foreshadow: Foreshadow) -> None:
        """Append a new hook and persist the complete registry.

        Args:
            foreshadow (Foreshadow): New hook with a unique ID, planting chapter, payoff window, and related entity UIDs; for example, an open key hook planted in chapter 12 with payoff chapters 18–24.

        Returns:
            None: Appends the record in memory and rewrites the YAML registry through
            the VFS.

        Raises:
            ValueError: If the registry already contains the supplied ID; no duplicate
            record is written.

        Example:
            ``store.add(key_hook)`` records the chapter 12 extraction's unresolved key
            question so later chapter planning can track its payoff window."""
        all_fs = self.load_all()
        if any(f.id == foreshadow.id for f in all_fs):
            raise ValueError(f"Foreshadow {foreshadow.id!r} already exists")
        all_fs.append(foreshadow)
        self._save_all(all_fs)

    def pay(self, foreshadow_id: str, paid_chapter: int) -> None:
        """Mark an existing hook paid and record the chapter that resolves it.

        Args:
            foreshadow_id (str): Existing hook ID, such as ``"f-key-12"``.
            paid_chapter (int): One-based chapter where the story resolves the hook, such as chapter ``24``.

        Returns:
            None: Persists ``status="paid"`` and ``paid_chapter`` in the YAML registry.

        Raises:
            ValueError: If the hook ID is absent; no registry update is written.

        Example:
            After chapter 24 shows that the key opens the old dock archive,
            ``store.pay("f-key-12", 24)`` closes the tracked chapter 12 hook."""
        all_fs = self.load_all()
        f = _find(all_fs, foreshadow_id)
        f.status = "paid"
        f.paid_chapter = paid_chapter
        self._save_all(all_fs)

    def abandon(self, foreshadow_id: str, abandoned_chapter: int,
                reason: str = "") -> None:
        """Mark a hook abandoned and optionally append an explanation to its notes.

        Args:
            foreshadow_id (str): Existing hook ID, such as ``"f-key-12"``.
            abandoned_chapter (int): One-based chapter where the story drops the hook, such as ``20``.
            reason (str): Optional explanation appended to the existing notes, such as ``"旧码头线改由另一把钥匙触发"``.

        Returns:
            None: Persists ``status="abandoned"``, the abandonment chapter, and any
            appended reason.

        Raises:
            ValueError: If the hook ID is absent.

        Example:
            If chapter 20 replaces the old-key plot with a different clue,
            ``store.abandon("f-key-12", 20, reason="旧码头线改由另一把钥匙触发")``
            preserves why the original hook was dropped."""
        all_fs = self.load_all()
        f = _find(all_fs, foreshadow_id)
        f.status = "abandoned"
        f.abandoned_chapter = abandoned_chapter
        if reason:
            f.notes = (f.notes + "; " + reason) if f.notes else reason
        self._save_all(all_fs)

    def reopen(self, foreshadow_id: str) -> None:
        """Reopen a paid or abandoned hook and clear its resolution chapter.

        An already-open hook is left unchanged and does not require a registry rewrite.

        Args:
            foreshadow_id (str): Existing hook ID, such as ``"f-key-12"``.

        Returns:
            None: For a resolved hook, persists ``status="open"`` and clears both
            ``paid_chapter`` and ``abandoned_chapter``. An already-open hook is a no-op.

        Raises:
            ValueError: If the hook ID is absent.

        Example:
            If chapter 24 was rolled back outside the normal manager flow after the key
            hook was paid, ``store.reopen("f-key-12")`` restores it to open status."""
        all_fs = self.load_all()
        f = _find(all_fs, foreshadow_id)
        if f.status == "open":
            return
        f.status = "open"
        f.paid_chapter = None
        f.abandoned_chapter = None
        self._save_all(all_fs)

    def update(self, foreshadow_id: str, **fields) -> None:
        """Update descriptive fields without changing a hook's lifecycle status.

        Allowed fields are ``description``, ``expected_payoff_start``,
        ``expected_payoff_end``, ``entities``, ``notes``, and ``planted_chapter``. Use
        ``pay``, ``abandon``, or ``reopen`` for status transitions.

        Args:
            foreshadow_id (str): Existing hook ID, such as ``"f-key-12"``.
            **fields (Any): One or more allowed field/value pairs.

        Examples:
            ``description="钥匙可开启旧码头档案室"`` changes the hook text;
            ``expected_payoff_end=26`` extends its planned window; and
            ``entities=["entity-linyue", "entity-dockkeeper"]`` updates its linked
            cast. The keyword values retain their field shapes (string, chapter int,
            or list of entity UID strings).

        Returns:
            None: Saves the modified record in the complete YAML registry.

        Raises:
            ValueError: If the hook ID is absent or any keyword names a forbidden field,
            including ``status``; use a lifecycle method for status changes.

        Example:
            ``store.update("f-key-12", expected_payoff_end=26, notes="旧码头线索尚未核实")``
            extends the hook window after chapter planning moves the payoff to chapter 26."""
        allowed = {
            "description", "expected_payoff_start", "expected_payoff_end",
            "entities", "notes", "planted_chapter",
        }
        bad = set(fields) - allowed
        if bad:
            raise ValueError(
                f"Cannot update fields: {bad}. Use pay/abandon/reopen for status changes."
            )
        all_fs = self.load_all()
        f = _find(all_fs, foreshadow_id)
        for key, value in fields.items():
            setattr(f, key, value)
        self._save_all(all_fs)

    # ── Rollback ──────────────────────────────────────────────

    def rollback_to(self, chapter: int) -> None:
        """Remove hooks planted at or after ``chapter`` and undo later resolutions.

        Hooks planted before the boundary remain. If a retained hook was paid or
        abandoned at or after the boundary, it is restored to ``status="open"`` and its
        resolution chapter is cleared. The full resulting list is persisted.

        Args:
            chapter (int): Inclusive one-based chapter rollback boundary; ``24`` removes hooks planted in chapter 24 or later and reverses later resolutions.

        Returns:
            None: Rewrites the YAML registry with retained and reopened records.

        Example:
            When rolling chapter 24 back, ``store.rollback_to(24)`` keeps the chapter 12
            key hook but reopens it if its payoff had been recorded in chapter 24."""
        all_fs = self.load_all()
        kept: list[Foreshadow] = []
        for f in all_fs:
            if f.planted_chapter >= chapter:
                continue
            if f.paid_chapter is not None and f.paid_chapter >= chapter:
                f.status = "open"
                f.paid_chapter = None
            if f.abandoned_chapter is not None and f.abandoned_chapter >= chapter:
                f.status = "open"
                f.abandoned_chapter = None
            kept.append(f)
        self._save_all(kept)

    # ── Internal ──────────────────────────────────────────────

    def _save_all(self, all_fs: list[Foreshadow]) -> None:
        """Serialize the supplied hook records and replace the YAML registry through the VFS.

        This is the common persistence boundary used after add, lifecycle changes, and
        rollback; callers must pass the complete desired registry, not only changed rows.

        Args:
            all_fs (list[Foreshadow]): Complete post-update registry, not only changed records; for example, the list returned by ``load_all()`` after the chapter-12 key hook has been marked paid.

        Returns:
            None: Converts each dataclass to YAML-ready fields and writes the list to the
            VFS registry path.

        Example:
            ``store._save_all(updated_hooks)`` is called after ``pay`` has changed the
            chapter 12 key hook to paid in the in-memory list."""
        data = [_foreshadow_to_dict(f) for f in all_fs]
        self._vfs.write_yaml(self._vfs.foreshadowing_path(), data)


def _find(all_fs: list[Foreshadow], fs_id: str) -> Foreshadow:
    """Return a hook from an already-loaded registry, raising if its ID is absent.

    Args:
        all_fs (list[Foreshadow]): Candidate records. For example, the loaded; e.g. ``all_fs=[]``.
        registry may contain ``[Foreshadow(id="f-key-12", description="旧宅钥匙能打开什么？", planted_chapter=12, expected_payoff_start=18, expected_payoff_end=24, status="open", entities=["entity-linyue"], paid_chapter=None, abandoned_chapter=None, notes="林越在旧宅发现")]``.
        fs_id (str): ID to match exactly.

    Example: ``"f-key-12"``.

    Returns:
        Foreshadow: The same object from ``all_fs`` whose ID matches, allowing the
        caller to mutate it before saving the complete list.

    Raises:
        ValueError: If no candidate has the requested ID; lifecycle methods then
        leave the YAML registry untouched.

    Example:
        ``key_hook = _find(store.load_all(), "f-key-12")`` obtains the loaded record
        that ``pay`` updates before calling ``_save_all``."""
    for f in all_fs:
        if f.id == fs_id:
            return f
    raise ValueError(f"Foreshadow {fs_id!r} not found")


def _foreshadow_to_dict(f: Foreshadow) -> dict:
    """Convert a hook dataclass to fields suitable for YAML serialization.

    Unset ``paid_chapter`` and ``abandoned_chapter`` keys are omitted; other fields,
    including the default ``status`` and empty ``notes``, are retained.

    Args:
        f (Foreshadow): Hook to serialize; for example, the open ``f-key-12`` hook planted by chapter 12 and linked to ``entity-linyue``.

    Returns:
        dict: YAML-ready mapping. For that open hook, the result includes
        ``{"id": "f-key-12", "description": "旧宅钥匙能打开什么？",
        "planted_chapter": 12, "expected_payoff_start": 18,
        "expected_payoff_end": 24, "status": "open", "entities": ["entity-linyue"],
        "notes": ""}`` and omits both unset resolution-chapter keys.

    Example:
        ``payload = _foreshadow_to_dict(key_hook)`` prepares the item that
        ``_save_all`` places in the novel's YAML list."""
    d = {}
    for field_name, value in f.__dict__.items():
        if value is None and field_name in ("paid_chapter", "abandoned_chapter"):
            continue
        d[field_name] = value
    return d


def _dict_to_foreshadow(d: dict) -> Foreshadow:
    """Build a hook dataclass from one YAML mapping, applying model defaults.

    The mapping must contain ``id``; absent descriptive fields use the defaults
    shown by ``Foreshadow`` (empty description/notes/entities, chapter zero, and open
    status where applicable).

    Args:
        d (dict): One registry mapping containing at least ``id``; for example, ``{"id": "f-key-12", "description": "旧宅钥匙能打开什么？", "planted_chapter": 12, "expected_payoff_start": 18, "expected_payoff_end": 24, "entities": ["entity-linyue"]}``.

    Returns:
        Foreshadow: Dataclass populated from the mapping; the example becomes
        ``Foreshadow(id="f-key-12", description="旧宅钥匙能打开什么？",
        planted_chapter=12, expected_payoff_start=18, expected_payoff_end=24,
        status="open", entities=["entity-linyue"], paid_chapter=None,
        abandoned_chapter=None, notes="")``.

    Example:
        ``hook = _dict_to_foreshadow(registry_row)`` is the conversion used by
        ``load_all`` before returning hooks to chapter planning."""
    return Foreshadow(
        id=d["id"],
        description=d.get("description", ""),
        planted_chapter=d.get("planted_chapter", 0),
        expected_payoff_start=d.get("expected_payoff_start", 0),
        expected_payoff_end=d.get("expected_payoff_end", 0),
        status=d.get("status", "open"),
        entities=d.get("entities", []),
        paid_chapter=d.get("paid_chapter"),
        abandoned_chapter=d.get("abandoned_chapter"),
        notes=d.get("notes", ""),
    )
