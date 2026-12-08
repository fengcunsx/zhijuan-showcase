"""Deterministic Catalog snapshots for controlled local Skill roots."""

from __future__ import annotations

from pathlib import Path

from agent.skills.models import CatalogDiagnostic, SkillError, SkillRecord
from agent.skills.parser import scan_skill_metadata


_FAILURE_POLICIES = frozenset({"strict", "isolate"})


class SkillCatalog:
    """Publish deterministic snapshots of Skills discovered under local roots.

    A refresh builds records and diagnostics off to the side, then publishes the
    whole snapshot only if the source files stayed stable. ``failure_policy="strict"``
    rejects a bad entry; ``"isolate"`` keeps valid Skills and records diagnostics.

    Args:
        roots: Directories searched recursively for ``SKILL.md``. Shape: list or
            tuple of filesystem paths; example:
            ``roots=[project_skills, installed_skills]`` when combining project and
            installer-managed packages.
        failure_policy: Handling for invalid package metadata. Shape: ``"strict"``
            or ``"isolate"``; example: ``failure_policy="isolate"`` when the
            Catalog should keep a valid planner despite a malformed neighboring
            Skill.

    Example:
        ``catalog = SkillCatalog([project_skills, installed_skills], failure_policy="isolate")``
    """

    def __init__(
        self,
        roots: list[str | Path] | tuple[str | Path, ...],
        *,
        failure_policy: str = "strict",
    ):
        """Resolve configured roots, initialize empty snapshot state, and scan once.

        Args:
            roots: Local directories to scan recursively. Shape: list or tuple of
                ``str | Path`` values; example:
                ``roots=[tmp_path / "project-skills", tmp_path / "installed-skills"]``.
            failure_policy: Invalid-entry handling mode. Shape: ``"strict"`` or
                ``"isolate"``; example: ``failure_policy="isolate"`` for a workspace
                where one malformed ``SKILL.md`` should not hide a valid planner.

        Raises:
            ValueError: If ``failure_policy`` is not ``strict`` or ``isolate``.
            SkillError: If strict scanning finds an invalid root, invalid metadata,
                duplicate identity, or a source change during refresh.

        Returns:
            None. The initial scan is available through ``records`` and ``diagnostics``.

        Example:
            ``catalog = SkillCatalog([tmp_path / "skills"], failure_policy="isolate")``
        """
        if failure_policy not in _FAILURE_POLICIES:
            raise ValueError(
                f"failure_policy must be one of {sorted(_FAILURE_POLICIES)}"
            )
        self.roots = tuple(Path(root).resolve() for root in roots)
        self.failure_policy = failure_policy
        self._records: dict[tuple[str, str], SkillRecord] = {}
        self._diagnostics: tuple[CatalogDiagnostic, ...] = ()
        self._fingerprint: tuple = ()
        self.refresh()

    @property
    def records(self) -> tuple[SkillRecord, ...]:
        """Return the current records ordered by canonical ID and version.

        Returns:
            Immutable tuple of ``SkillRecord`` values. After installing the fixture
            package, the tuple contains the ``tests.install/planner`` record for
            version ``1.0.0``; disabled or rejected packages are not returned by
            ``resolve`` as usable Skills.

        Example:
            ``records = catalog.records; assert records[0].skill_id == "tests.install/planner"``
        """
        return tuple(sorted(
            self._records.values(),
            key=lambda record: (record.skill_id, record.manifest.version),
        ))

    @property
    def diagnostics(self) -> tuple[CatalogDiagnostic, ...]:
        """Return rejections recorded during the last successfully published scan.

        Returns:
            Immutable tuple of ``CatalogDiagnostic`` values. In the isolation test, a
            neighboring manifest missing its required version contributes one entry
            with ``error_code="invalid_skill_manifest"`` while the valid planner
            remains in ``records``.

        Example:
            ``diagnostic = catalog.diagnostics[0]; diagnostic.error_code == "invalid_skill_manifest"``
        """
        return self._diagnostics

    def source_fingerprint(self) -> tuple:
        """Capture inexpensive path and stat metadata for every root entry.

        The fingerprint lets callers avoid reparsing package contents when nothing
        changed; it is not the content digest used to identify a package.

        Returns:
            Tuple of per-entry tuples. A file entry is
            ``(absolute_path, st_mode, st_mtime_ns, st_size)``; a missing root is
            ``(root_path, "missing")``. For the planner package, one row identifies
            its ``SKILL.md`` and another identifies ``references/guide.md``.

        Example:
            ``before = catalog.source_fingerprint(); catalog.has_changes() is False``
        """
        parts: list[tuple] = []
        for root in self.roots:
            if not root.exists():
                parts.append((str(root), "missing"))
                continue
            if not root.is_dir():
                parts.append((str(root), "not_directory"))
                continue
            for entry in sorted(root.rglob("*")):
                try:
                    entry_stat = entry.lstat()
                    if entry.is_dir() and not entry.is_symlink():
                        continue
                    parts.append((
                        str(entry.absolute()),
                        entry_stat.st_mode,
                        entry_stat.st_mtime_ns,
                        entry_stat.st_size,
                    ))
                except OSError as exc:
                    parts.append((
                        str(entry),
                        "stat_error",
                        type(exc).__name__,
                    ))
        return tuple(parts)

    def has_changes(self) -> bool:
        """Check whether root paths or file stat metadata changed since the last refresh.

        Returns:
            ``True`` when the current path/stat fingerprint differs from the published
            one, otherwise ``False``. Editing the planner's ``references/guide.md``
            makes this return ``True`` until ``refresh()`` publishes the new snapshot.

        Example:
            ``(package_root / "references/guide.md").write_text("updated guide", encoding="utf-8"); catalog.has_changes()``
        """
        return self.source_fingerprint() != self._fingerprint

    def refresh(self) -> tuple[SkillRecord, ...]:
        """Build a complete Catalog snapshot and publish it atomically.

        Strict mode propagates the first invalid Skill. Isolation mode skips invalid
        records and publishes their diagnostics together with valid records. If any
        source changes during the scan, the previous snapshot remains published.

        Returns:
            Tuple of newly published records sorted by Skill ID and version. Scanning
            the installer fixture yields a record for
            ``tests.install/planner@1.0.0`` whose trust level is ``"installed"``.

        Raises:
            SkillError: If a root is not a directory, strict validation fails, duplicate
                identities are found, or the source fingerprint changes during scan.

        Example:
            ``records = catalog.refresh(); catalog.resolve("tests.install/planner", "1.0.0")``
        """
        before = self.source_fingerprint()
        scanned: list[SkillRecord] = []
        diagnostics: list[CatalogDiagnostic] = []

        for root in self.roots:
            if not root.exists():
                continue
            if not root.is_dir():
                raise SkillError(
                    "invalid_skill_root",
                    f"Skill root is not a directory: {root}",
                )
            for skill_file in sorted(root.rglob("SKILL.md")):
                try:
                    scanned.append(scan_skill_metadata(skill_file, root))
                except SkillError as exc:
                    if self.failure_policy == "strict":
                        raise
                    diagnostics.append(CatalogDiagnostic(
                        path=skill_file.absolute(),
                        error_code=exc.code,
                        message=exc.message,
                    ))

        grouped: dict[tuple[str, str], list[SkillRecord]] = {}
        for record in scanned:
            key = (record.skill_id, record.manifest.version)
            grouped.setdefault(key, []).append(record)

        discovered: dict[tuple[str, str], SkillRecord] = {}
        for key, records in grouped.items():
            if len(records) == 1:
                discovered[key] = records[0]
                continue
            message = (
                f"Duplicate {key[0]}@{key[1]}: "
                + " and ".join(str(record.skill_file) for record in records)
            )
            if self.failure_policy == "strict":
                raise SkillError("duplicate_skill", message)
            diagnostics.extend(
                CatalogDiagnostic(
                    path=record.skill_file,
                    error_code="duplicate_skill",
                    message=message,
                )
                for record in records
            )

        after = self.source_fingerprint()
        if before != after:
            raise SkillError(
                "catalog_changed_during_refresh",
                "Skill files changed while the Catalog snapshot was being built",
            )

        # Atomic snapshot publication: no partial records or diagnostics leak.
        self._records = discovered
        self._diagnostics = tuple(diagnostics)
        self._fingerprint = after
        return self.records

    def list(self, query: str | None = None) -> tuple[SkillRecord, ...]:
        """List all records or filter by canonical ID and description text.

        Args:
            query: Optional case-insensitive substring. Shape: ``str`` or ``None``;
                example: ``query="planner"`` matches the fixture identity
                ``tests.install/planner``; ``query=None`` returns all records.

        Returns:
            Immutable tuple sorted by canonical ID and version. With the installed
            fixture, ``list("planner")`` contains its ``1.0.0`` record, while a query
            matching no ID or description returns an empty tuple.

        Example:
            ``planners = catalog.list("planner")``
        """
        if not query:
            return self.records
        needle = query.casefold()
        return tuple(
            record for record in self.records
            if needle in record.skill_id.casefold()
            or needle in record.manifest.description.casefold()
        )

    def resolve(
        self,
        reference: str,
        version: str | None = None,
    ) -> SkillRecord:
        """Resolve one enabled package by canonical ID or unique short name.

        Args:
            reference: Canonical ``namespace/name`` ID or manifest name. Shape: one
                string; example: ``reference="tests.install/planner"``.
            version: Optional exact version. Shape: version string or ``None``;
                example: ``version="1.0.0"`` selects the installed fixture release,
                while ``None`` is valid only when the reference resolves uniquely.

        Returns:
            The matching enabled ``SkillRecord``. For the fixture,
            ``resolve("tests.install/planner", "1.0.0")`` returns a record with
            ``trust_level="installed"`` and package files ``SKILL.md`` and
            ``references/guide.md``.

        Raises:
            SkillError: ``skill_not_found`` if no record matches,
                ``ambiguous_skill`` if a short name matches multiple versions/owners, or
                ``skill_disabled`` if the exact installed record is disabled.

        Example:
            ``record = catalog.resolve("tests.install/planner", "1.0.0")``
        """
        matches = [
            record for record in self.records
            if (
                record.skill_id == reference
                or record.manifest.name == reference
            )
            and (version is None or record.manifest.version == version)
        ]
        if not matches:
            suffix = f"@{version}" if version else ""
            raise SkillError(
                "skill_not_found",
                f"Skill {reference}{suffix} was not found",
            )
        if len(matches) > 1:
            choices = [
                f"{record.skill_id}@{record.manifest.version}"
                for record in matches
            ]
            raise SkillError(
                "ambiguous_skill",
                f"Skill reference {reference!r} is ambiguous: {choices}",
            )
        record = matches[0]
        if not record.enabled:
            raise SkillError(
                "skill_disabled",
                f"Skill {record.skill_id}@{record.manifest.version} is disabled",
            )
        return record
