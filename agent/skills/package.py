"""Deterministic, portable identity for a Skill package directory.

Package identity covers every source regular file. Paths are Unicode-NFC,
POSIX-separated, casefold-collision checked, and sorted by UTF-8 bytes. File
timestamps, absolute locations, and host installation metadata are excluded.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from agent.skills.models import (
    PackageFile,
    SkillError,
    SkillInstallReceipt,
    SkillPackageManifest,
)
from agent.skills.filesystem_policy import is_reparse_point


PACKAGE_FORMAT_VERSION = "1"
INSTALL_RECEIPT_FORMAT_VERSION = "1"
PACKAGE_DIGEST_DOMAIN = b"novelagi.skill.package.v1\0"
INSTALL_RECEIPT_NAME = "install-record.json"
UNINSTALL_RECEIPT_NAME = "uninstall-record.json"

_WINDOWS_RESERVED_STEMS = frozenset({
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{index}" for index in range(1, 10)),
    *(f"lpt{index}" for index in range(1, 10)),
})
_FORBIDDEN_ENTRY_NAMES = frozenset({
    INSTALL_RECEIPT_NAME.casefold(),
    UNINSTALL_RECEIPT_NAME.casefold(),
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
})


@dataclass(frozen=True)
class PackageLimits:
    """Set shared host caps for package scans, copies, and revalidation.

    Args:
        max_files: File-count cap; positive integer, default 1024. Example:
            ``max_files=1`` rejects the planner fixture containing ``SKILL.md`` and
            ``references/guide.md``.
        max_total_bytes: Combined-byte cap; positive integer, default 16 MiB.
            Example: ``max_total_bytes=1048576`` for small local Skills.
        max_file_bytes: Per-file byte cap; positive integer, default 4 MiB.
            Example: ``max_file_bytes=65536`` for markdown assets.
        max_depth: Relative path depth cap; positive integer, default 16.
            Example: ``max_depth=4`` for ``references/guide.md``.
        max_path_bytes: UTF-8 relative-path cap; positive integer, default 1024.
            Example: ``max_path_bytes=512``.
        max_component_bytes: UTF-8 segment cap; positive integer, default 255.
            Example: ``max_component_bytes=128``.
        read_chunk_bytes: Streaming hash chunk size; positive integer, default
            128 KiB. Example: ``read_chunk_bytes=4096`` for fixture files.

    Example:
        ``limits = PackageLimits(max_files=32, max_total_bytes=2 * 1024 * 1024)``
    """

    max_files: int = 1_024
    max_total_bytes: int = 16 * 1024 * 1024
    max_file_bytes: int = 4 * 1024 * 1024
    max_depth: int = 16
    max_path_bytes: int = 1_024
    max_component_bytes: int = 255
    read_chunk_bytes: int = 128 * 1024

    def __post_init__(self):
        """Reject a configuration that disables any package safety limit.

        Returns:
            None when every limit is positive. ``PackageLimits(max_files=0)`` raises
            ``ValueError`` before scanning the planner fixture.

        Example:
            ``PackageLimits(max_files=0)  # raises ValueError``
        """

        values = (
            self.max_files,
            self.max_total_bytes,
            self.max_file_bytes,
            self.max_depth,
            self.max_path_bytes,
            self.max_component_bytes,
            self.read_chunk_bytes,
        )
        if min(values) <= 0:
            raise ValueError("package limits must all be positive")


@dataclass(frozen=True)
class ScannedPackageFile:
    """Bind one normalized manifest descriptor to its physical source file.

    Args:
        descriptor: Portable path, size, and digest. Shape: ``PackageFile``;
            example: ``descriptor=manifest.file("references/guide.md")``.
        source_path: Physical hashed file under the source root. Shape: ``Path``;
            example: ``source_path=Path("source/references/guide.md")``.

    Example:
        ``item = ScannedPackageFile(manifest.file("references/guide.md"), Path("source/references/guide.md"))``
    """

    descriptor: PackageFile
    source_path: Path


@dataclass(frozen=True)
class SkillPackageSnapshot:
    """Hold one atomic package scan for identity checks and controlled copying.

    Args:
        root: Strictly resolved source directory. Shape: absolute ``Path``;
            example: ``root=Path("source").resolve()``.
        manifest: Deterministic content inventory. Shape: ``SkillPackageManifest``;
            example: ``manifest=build_package_manifest(root)``.
        source_files: Descriptor/source-path bindings. Shape: tuple of
            ``ScannedPackageFile``; example: ``source_files=tuple(scanned)`` for
            ``SKILL.md`` and ``references/guide.md``.

    Example:
        ``snapshot = scan_skill_package(Path("source"))``
    """

    root: Path
    manifest: SkillPackageManifest
    source_files: tuple[ScannedPackageFile, ...]


def normalize_package_component(component: str) -> str:
    """Normalize one path segment for portable Windows and Unix installation.

    Args:
        component: One untrusted filename segment. Shape: string without a path
            separator; example: ``component="guide.md"``.

    Returns:
        NFC-normalized segment, ``"guide.md"`` for the package guide path.

    Raises:
        SkillError: ``invalid_package_path`` for traversal, control characters,
            Windows-reserved names, or nonportable punctuation;
            ``reserved_package_entry`` for installer metadata.

    Example:
        ``normalize_package_component("guide.md")``
    """

    normalized = unicodedata.normalize("NFC", component)
    if (
        not normalized
        or normalized in {".", ".."}
        or normalized.endswith((" ", "."))
        or any(ord(char) < 32 for char in normalized)
        or any(char in normalized for char in '<>:"/\\|?*\0')
    ):
        raise SkillError(
            "invalid_package_path",
            f"Invalid or non-portable package path component: {component!r}",
        )
    stem = normalized.split(".", 1)[0].casefold()
    if stem in _WINDOWS_RESERVED_STEMS:
        raise SkillError(
            "invalid_package_path",
            f"Windows-reserved package path component: {component!r}",
        )
    if normalized.casefold() in _FORBIDDEN_ENTRY_NAMES:
        raise SkillError(
            "reserved_package_entry",
            f"Reserved package entry is not allowed: {component!r}",
        )
    return normalized


def normalize_package_path(
    parts: tuple[str, ...] | list[str],
    *,
    limits: PackageLimits,
) -> str:
    """Normalize path components and enforce package path quotas.

    Args:
        parts: Components relative to package root. Shape: list or tuple of path
            segments; example: ``parts=("references", "guide.md")``.
        limits: Host quota policy. Shape: ``PackageLimits``; example:
            ``limits=PackageLimits()``.

    Returns:
        Portable forward-slash path; the fixture path becomes
        ``"references/guide.md"`` on Windows and Unix.

    Raises:
        SkillError: For empty, too-deep, too-long, or nonportable paths.

    Example:
        ``normalize_package_path(("references", "guide.md"), limits=PackageLimits())``
    """

    if not parts or len(parts) > limits.max_depth:
        raise SkillError(
            "package_path_depth_exceeded",
            f"Package path depth exceeds {limits.max_depth}",
        )
    normalized_parts = []
    for part in parts:
        normalized = normalize_package_component(part)
        if len(normalized.encode("utf-8")) > limits.max_component_bytes:
            raise SkillError(
                "package_path_too_long",
                f"Package path component exceeds {limits.max_component_bytes} bytes",
            )
        normalized_parts.append(normalized)
    value = "/".join(normalized_parts)
    if len(value.encode("utf-8")) > limits.max_path_bytes:
        raise SkillError(
            "package_path_too_long",
            f"Package path exceeds {limits.max_path_bytes} bytes",
        )
    return value


def _hash_regular_file(
    path: Path,
    *,
    limits: PackageLimits,
) -> tuple[int, str]:
    """Hash one regular file in bounded chunks and detect replacement or growth.

    Args:
        path: File to read without following links. Shape: ``Path``;
            example: ``path=Path("source/references/guide.md")``.
        limits: File-size cap and chunk policy. Shape: ``PackageLimits``;
            example: ``limits=PackageLimits()``.

    Returns:
        Pair ``(bytes_read, sha256_digest)``. The package test guide is five bytes
        (``"guide"``); its computed ``sha256:`` digest enters its PackageFile.

    Raises:
        SkillError: For missing, linked, special, oversized, unreadable, or
            concurrently changed files.

    Example:
        ``size, digest = _hash_regular_file(Path("source/references/guide.md"), limits=PackageLimits())``
    """

    try:
        before = path.lstat()
    except OSError as exc:
        raise SkillError(
            "package_read_error",
            f"Cannot stat package file {path}: {exc}",
        ) from exc
    if is_reparse_point(before) or not stat.S_ISREG(before.st_mode):
        raise SkillError(
            "unsupported_package_entry",
            f"Package entry is not a regular file: {path}",
        )
    if before.st_size > limits.max_file_bytes:
        raise SkillError(
            "package_file_too_large",
            f"{path} exceeds the {limits.max_file_bytes}-byte file limit",
        )

    digest = hashlib.sha256()
    read_size = 0
    try:
        with path.open("rb") as stream:
            while True:
                chunk = stream.read(limits.read_chunk_bytes)
                if not chunk:
                    break
                read_size += len(chunk)
                if read_size > limits.max_file_bytes:
                    raise SkillError(
                        "package_file_too_large",
                        f"{path} changed beyond the configured file limit",
                    )
                digest.update(chunk)
        after = path.lstat()
    except SkillError:
        raise
    except OSError as exc:
        raise SkillError(
            "package_read_error",
            f"Cannot read package file {path}: {exc}",
        ) from exc

    stable_fields_before = (
        before.st_size,
        before.st_mtime_ns,
        getattr(before, "st_ino", None),
    )
    stable_fields_after = (
        after.st_size,
        after.st_mtime_ns,
        getattr(after, "st_ino", None),
    )
    if (
        stable_fields_before != stable_fields_after
        or read_size != before.st_size
        or is_reparse_point(after)
        or not stat.S_ISREG(after.st_mode)
    ):
        raise SkillError(
            "package_changed_during_scan",
            f"Package file changed while being hashed: {path}",
        )
    return read_size, "sha256:" + digest.hexdigest()


def _package_digest(files: tuple[PackageFile, ...]) -> str:
    """Compute the stable whole-package digest from sorted file descriptors.

    Args:
        files: Sorted descriptors. Shape: tuple of ``PackageFile``; example:
            ``files=manifest.files`` for ``SKILL.md`` and ``references/guide.md``.

    Returns:
        ``sha256:``-prefixed digest. Touching mtimes leaves it unchanged; editing
        guide content or renaming the guide changes it.

    Example:
        ``digest = _package_digest(manifest.files)``
    """

    digest = hashlib.sha256()
    digest.update(PACKAGE_DIGEST_DOMAIN)
    digest.update(len(files).to_bytes(8, "big"))
    for item in files:
        path_bytes = item.path.encode("utf-8")
        digest.update(len(path_bytes).to_bytes(4, "big"))
        digest.update(path_bytes)
        digest.update(item.size.to_bytes(8, "big"))
        digest.update(bytes.fromhex(item.sha256.removeprefix("sha256:")))
    return "sha256:" + digest.hexdigest()


def _resolve_package_root(requested_root: Path) -> Path:
    """Resolve a package directory while checking filesystem identity.

    Args:
        requested_root: Caller-selected package directory. Shape: ``Path``;
            example: ``requested_root=Path("source")`` containing root
            ``SKILL.md``.

    Returns:
        Absolute resolved directory whose device/inode identity stayed stable.

    Raises:
        SkillError: For missing, linked, non-directory, or concurrently replaced
            roots.

    Example:
        ``root = _resolve_package_root(Path("source"))``
    """
    try:
        root_lstat = requested_root.lstat()
    except OSError as exc:
        raise SkillError(
            "package_not_found",
            f"Cannot stat package root {requested_root}: {exc}",
        ) from exc
    if requested_root.is_symlink() or is_reparse_point(root_lstat):
        raise SkillError(
            "unsupported_package_entry",
            f"Package root must not be a link or reparse point: {requested_root}",
        )
    if not stat.S_ISDIR(root_lstat.st_mode):
        raise SkillError(
            "invalid_package_root",
            f"Package root is not a directory: {requested_root}",
        )
    root = requested_root.resolve(strict=True)
    resolved_root_stat = root.lstat()
    original_identity = (root_lstat.st_dev, getattr(root_lstat, "st_ino", None))
    resolved_identity = (
        resolved_root_stat.st_dev,
        getattr(resolved_root_stat, "st_ino", None),
    )
    if (
        is_reparse_point(resolved_root_stat)
        or not stat.S_ISDIR(resolved_root_stat.st_mode)
        or original_identity != resolved_identity
    ):
        raise SkillError(
            "package_changed_during_scan",
            f"Package root changed while being resolved: {requested_root}",
        )
    return root


def _package_directory_entries(directory: Path) -> list[os.DirEntry[str]]:
    """Validate one package directory and enumerate its children in stable order.

    Args:
        directory: Directory reached without following package links. Shape:
            ``Path``; example: ``directory=Path("source")``.

    Returns:
        ``os.DirEntry`` list sorted by normalized UTF-8 names. In the fixture,
        root ``SKILL.md`` precedes the ``references`` directory.

    Raises:
        SkillError: For linked/special directories or read failures.

    Example:
        ``entries = _package_directory_entries(Path("source"))``
    """
    try:
        directory_stat = directory.lstat()
        if is_reparse_point(directory_stat) or not stat.S_ISDIR(directory_stat.st_mode):
            raise SkillError(
                "unsupported_package_entry",
                f"Package directory is a link or special entry: {directory}",
            )
        with os.scandir(directory) as iterator:
            return sorted(
                iterator,
                key=lambda entry: unicodedata.normalize(
                    "NFC", entry.name
                ).encode("utf-8"),
            )
    except SkillError:
        raise
    except OSError as exc:
        raise SkillError(
            "package_read_error",
            f"Cannot enumerate package directory {directory}: {exc}",
        ) from exc


def _claim_package_path(
    normalized_path: str,
    source_display: str,
    collision_owners: dict[str, str],
) -> None:
    """Reserve a normalized path and reject case-folded collisions.

    Args:
        normalized_path: Portable relative path. Shape: slash-separated string;
            example: ``normalized_path="references/guide.md"``.
        source_display: Original relative spelling for errors. Shape: string;
            example: ``source_display="references/guide.md"``.
        collision_owners: Mutable path-owner map. Shape: string mapping;
            example: ``collision_owners={}`` before the guide is scanned.

    Raises:
        SkillError: ``package_path_collision`` when an earlier entry owns the same
            normalized path, including case-only collisions.

    Returns:
        None; a successful guide claim records its path and original spelling.

    Example:
        ``_claim_package_path("references/guide.md", "references/guide.md", owners)``
    """
    collision_key = normalized_path.casefold()
    previous = collision_owners.get(collision_key)
    if previous is not None:
        raise SkillError(
            "package_path_collision",
            "Package paths collide after normalization: "
            f"{previous!r} and {source_display!r}",
        )
    collision_owners[collision_key] = source_display


def _stat_package_entry(entry, source_path: Path) -> os.stat_result:
    """Stat a directory entry without following links or reparse points.

    Args:
        entry: Value returned by ``os.scandir``. Shape: ``os.DirEntry``;
            example: ``entry=next(e for e in os.scandir(Path("source")) if e.name == "SKILL.md")``.
        source_path: Path for diagnostics and hashing. Shape: ``Path``;
            example: ``source_path=Path("source/SKILL.md")``.

    Returns:
        Non-following ``os.stat_result`` for the accepted regular file/directory.

    Raises:
        SkillError: For unstatable entries or links/reparse points.

    Example:
        ``entry_stat = _stat_package_entry(entry, Path("source/SKILL.md"))``
    """
    try:
        entry_stat = entry.stat(follow_symlinks=False)
    except OSError as exc:
        raise SkillError(
            "package_read_error",
            f"Cannot stat package entry {source_path}: {exc}",
        ) from exc
    if entry.is_symlink() or is_reparse_point(entry_stat):
        raise SkillError(
            "unsupported_package_entry",
            f"Links and reparse points are not allowed: {source_path}",
        )
    return entry_stat


def _append_scanned_file(
    source_path: Path,
    normalized_path: str,
    *,
    limits: PackageLimits,
    found: list[ScannedPackageFile],
    total_size: int,
) -> int:
    """Hash one accepted file, append its descriptor, and update package bytes.

    Args:
        source_path: Physical source file. Shape: ``Path``; example:
            ``source_path=Path("source/references/guide.md")``.
        normalized_path: Manifest-relative path. Shape: string; example:
            ``normalized_path="references/guide.md"``.
        limits: Shared host quotas. Shape: ``PackageLimits``; example:
            ``limits=PackageLimits()``.
        found: Files already accepted. Shape: ``list[ScannedPackageFile]``;
            example: ``found=[]`` at scan start.
        total_size: Bytes already accepted. Shape: non-negative integer;
            example: ``total_size=0`` for the first file.

    Returns:
        New aggregate size. Adding the five-byte fixture guide first returns 5 and
        stores its computed digest descriptor.

    Raises:
        SkillError: If file-count or total-byte quotas would be exceeded.

    Example:
        ``total = _append_scanned_file(Path("source/references/guide.md"), "references/guide.md", limits=PackageLimits(), found=[], total_size=0)``
    """
    if len(found) >= limits.max_files:
        raise SkillError(
            "package_file_count_exceeded",
            f"Package contains more than {limits.max_files} files",
        )
    size, sha256 = _hash_regular_file(source_path, limits=limits)
    updated_total = total_size + size
    if updated_total > limits.max_total_bytes:
        raise SkillError(
            "package_total_size_exceeded",
            f"Package exceeds the {limits.max_total_bytes}-byte total limit",
        )
    found.append(
        ScannedPackageFile(
            descriptor=PackageFile(
                path=normalized_path,
                size=size,
                sha256=sha256,
            ),
            source_path=source_path,
        )
    )
    return updated_total


def _scan_package_directory(
    directory: Path,
    relative_parts: tuple[str, ...],
    *,
    limits: PackageLimits,
    found: list[ScannedPackageFile],
    collision_owners: dict[str, str],
    total_size: int,
) -> int:
    """Recursively scan one subtree into shared package snapshot state.

    Args:
        directory: Physical directory. Shape: ``Path``; example:
            ``directory=Path("source/references")``.
        relative_parts: Components relative to package root. Shape: tuple of
            strings; example: ``relative_parts=("references",)``.
        limits: Shared quota policy. Shape: ``PackageLimits``; example:
            ``limits=PackageLimits()``.
        found: Mutable files discovered so far. Shape: list;
            example: ``found=[]`` before scanning references.
        collision_owners: Mutable case-folded ownership map. Shape: mapping;
            example: ``collision_owners={"skill.md": "SKILL.md"}`` after registering
            the root manifest.
        total_size: Bytes accepted before this subtree. Shape: integer;
            example: running total returned by the previous scan step.

    Returns:
        Aggregate bytes after this subtree, including the fixture's
        ``references/guide.md`` size.

    Raises:
        SkillError: For unsafe entries, collisions, quotas, or read errors.

    Example:
        ``total_size = _scan_package_directory(Path("source/references"), ("references",), limits=PackageLimits(), found=found, collision_owners=owners, total_size=total_size)``
    """
    for entry in _package_directory_entries(directory):
        parts = (*relative_parts, entry.name)
        normalized_path = normalize_package_path(parts, limits=limits)
        _claim_package_path(
            normalized_path,
            "/".join(parts),
            collision_owners,
        )
        source_path = Path(entry.path)
        entry_stat = _stat_package_entry(entry, source_path)
        if stat.S_ISDIR(entry_stat.st_mode):
            total_size = _scan_package_directory(
                source_path,
                parts,
                limits=limits,
                found=found,
                collision_owners=collision_owners,
                total_size=total_size,
            )
            continue
        if not stat.S_ISREG(entry_stat.st_mode):
            raise SkillError(
                "unsupported_package_entry",
                f"Unsupported package entry type: {source_path}",
            )
        total_size = _append_scanned_file(
            source_path,
            normalized_path,
            limits=limits,
            found=found,
            total_size=total_size,
        )
    return total_size


def scan_skill_package(
    package_root: str | Path,
    *,
    limits: PackageLimits | None = None,
) -> SkillPackageSnapshot:
    """Scan a package into a deterministic, portable content snapshot.

    The scan refuses links/special files, normalizes paths before collision checks,
    and excludes absolute paths, mtimes, and install receipts from its digest.

    Args:
        package_root: Directory with a root ``SKILL.md``. Shape: ``str | Path``;
            example: ``package_root=Path("source")`` with
            ``references/guide.md``.
        limits: Optional host quota policy. Shape: ``PackageLimits | None``;
            example: ``limits=PackageLimits(max_files=10)`` for a constrained import.

    Returns:
        ``SkillPackageSnapshot`` with resolved root, sorted manifest, and physical
        source bindings. The fixture paths are ``("SKILL.md", "references/guide.md")``;
        its guide entry is 5 bytes.

    Raises:
        SkillError: For invalid roots, missing root manifest, unsafe entries,
            collisions, quota failures, or files changed during scanning.

    Example:
        ``snapshot = scan_skill_package(Path("source")); snapshot.manifest.file("references/guide.md").size == 5``
    """

    limits = limits or PackageLimits()
    root = _resolve_package_root(Path(package_root))
    found: list[ScannedPackageFile] = []
    collision_owners: dict[str, str] = {}
    total_size = _scan_package_directory(
        root,
        (),
        limits=limits,
        found=found,
        collision_owners=collision_owners,
        total_size=0,
    )
    found.sort(key=lambda item: item.descriptor.path.encode("utf-8"))
    files = tuple(item.descriptor for item in found)
    if not any(item.path == "SKILL.md" for item in files):
        raise SkillError(
            "invalid_package_root",
            f"Package root {root} must contain a root-level SKILL.md",
        )
    manifest = SkillPackageManifest(
        format_version=PACKAGE_FORMAT_VERSION,
        files=files,
        total_size=total_size,
        package_digest=_package_digest(files),
    )
    return SkillPackageSnapshot(
        root=root,
        manifest=manifest,
        source_files=tuple(found),
    )


def build_package_manifest(
    package_root: str | Path,
    *,
    limits: PackageLimits | None = None,
) -> SkillPackageManifest:
    """Return only the deterministic manifest from a complete package scan.

    Args:
        package_root: Directory with root ``SKILL.md``. Shape: ``str | Path``;
            example: ``package_root=Path("source")`` from the digest fixture.
        limits: Optional quota policy. Shape: ``PackageLimits | None``;
            example: ``limits=PackageLimits(max_files=10)``.

    Returns:
        ``SkillPackageManifest`` with sorted entries and digest. The fixture has two
        files; ``manifest.file("references/guide.md").size`` is 5.

    Raises:
        SkillError: If root, entries, or quotas fail validation.

    Example:
        ``manifest = build_package_manifest(Path("source")); manifest.file("references/guide.md").size == 5``
    """

    return scan_skill_package(package_root, limits=limits).manifest


def instruction_digest_from_manifest(
    manifest: SkillPackageManifest,
) -> str:
    """Return the root ``SKILL.md`` digest from a package manifest.

    Args:
        manifest: Complete package inventory. Shape: ``SkillPackageManifest``;
            example: ``manifest=build_package_manifest(Path("source"))``.

    Returns:
        Digest equal to ``manifest.file("SKILL.md").sha256``; this covers only the
        instruction file, distinct from the digest that also covers the guide.

    Raises:
        SkillError: ``invalid_package_root`` if the root manifest entry is absent.

    Example:
        ``instruction_digest_from_manifest(manifest) == manifest.file("SKILL.md").sha256``
    """

    skill_file = manifest.file("SKILL.md")
    if skill_file is None:
        raise SkillError(
            "invalid_package_root",
            "Package manifest has no root-level SKILL.md",
        )
    return skill_file.sha256


def install_receipt_path(package_root: str | Path) -> Path | None:
    """Find the sibling receipt for an installed ``<version>/package`` directory.

    Args:
        package_root: Installed package path or another path. Shape: ``str | Path``;
            example: ``package_root=installed.install_path`` from
            ``installer.install_directory(source)``.

    Returns:
        Existing sibling ``install-record.json`` path for the installed
        ``tests.install/planner@1.0.0`` package; otherwise ``None``.

    Example:
        ``receipt_path = install_receipt_path(installed.install_path)``
    """

    root = Path(package_root)
    if root.name != "package":
        return None
    receipt = root.parent / INSTALL_RECEIPT_NAME
    return receipt if receipt.is_file() else None


def read_install_receipt(
    package_root: str | Path,
) -> SkillInstallReceipt | None:
    """Read and strictly validate a managed package's persistent receipt.

    Invalid receipts fail closed instead of being treated as project Skills.

    Args:
        package_root: Managed package directory. Shape: ``str | Path``;
            example: ``package_root=installed.install_path`` for
            ``tests.install/planner@1.0.0``.

    Returns:
        ``SkillInstallReceipt`` or ``None`` for an unmanaged layout/missing file.
        The directory-install fixture yields ``source_kind="directory"`` and
        ``enabled=True``.

    Raises:
        SkillError: For malformed JSON, invalid fields, unsupported format, or
            source kinds other than ``directory`` and ``zip``.

    Example:
        ``receipt = read_install_receipt(installed.install_path); receipt.skill_id == "tests.install/planner"``
    """

    receipt_path = install_receipt_path(package_root)
    if receipt_path is None:
        return None
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SkillError(
            "invalid_install_receipt",
            f"Cannot read install receipt {receipt_path}: {exc}",
        ) from exc
    if not isinstance(data, dict):
        raise SkillError(
            "invalid_install_receipt",
            f"Install receipt {receipt_path} must be a JSON object",
        )
    required_text = (
        "format_version",
        "skill_id",
        "version",
        "package_digest",
        "instruction_digest",
        "source_kind",
        "installed_at",
    )
    if any(
        not isinstance(data.get(key), str) or not data[key]
        for key in required_text
    ) or not isinstance(data.get("enabled"), bool):
        raise SkillError(
            "invalid_install_receipt",
            f"Install receipt {receipt_path} has invalid fields",
        )
    if data["format_version"] != INSTALL_RECEIPT_FORMAT_VERSION:
        raise SkillError(
            "unsupported_install_receipt",
            f"Unsupported install receipt format {data['format_version']!r}",
        )
    if data["source_kind"] not in {"directory", "zip"}:
        raise SkillError(
            "invalid_install_receipt",
            f"Unsupported source kind {data['source_kind']!r}",
        )
    return SkillInstallReceipt(
        format_version=data["format_version"],
        skill_id=data["skill_id"],
        version=data["version"],
        package_digest=data["package_digest"],
        instruction_digest=data["instruction_digest"],
        source_kind=data["source_kind"],
        installed_at=data["installed_at"],
        enabled=data["enabled"],
    )
