"""ActiveSkill 声明资源的限额读取器。

这里不提供任意 package 文件读取。每次读取都重新确认 ActiveSkill、
Catalog Record 和磁盘整包摘要属于同一版本，然后才返回 UTF-8 文本。
"""

from __future__ import annotations

import hashlib
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agent.context import ContextManager
from agent.context_budget import TokenCount
from agent.skills.catalog import SkillCatalog
from agent.skills.models import (
    ActiveSkill,
    PackageFile,
    SkillError,
    SkillRecord,
    SkillResource,
)
from agent.skills.parser import load_skill_document


@dataclass(frozen=True)
class _ResolvedResource:
    """Bind one active Skill, its Catalog version, declaration, and file descriptor.

    The four records must describe the same verified package revision before a
    resource read is allowed.

    Attributes:
        active: Session ``ActiveSkill`` for ``project.skills/secure-helper@1.0.0``.
        record: Catalog record revalidated before disk access.
        resource: Declared ``guide`` resource at ``references/guide.md``.
        descriptor: Package entry holding its size and computed SHA-256 digest.

    Example:
        ``resolved = reader._resolve_declared_resource("project.skills/secure-helper", "guide")``
    """

    active: ActiveSkill
    record: SkillRecord
    resource: SkillResource
    descriptor: PackageFile


class SkillResourceReader:
    """Read only declared resources of active Skills under byte and token budgets.

    Each read revalidates active session identity, Catalog metadata, the full package
    and the resource file digest before returning text. This is not an arbitrary
    package-file reader.

    Args:
        catalog: Catalog used to resolve the exact active package version. Shape:
            ``SkillCatalog``; example: ``catalog=SkillCatalog([tmp_path])`` for the
            ``project.skills/secure-helper`` fixture.
        active_resolver: Runtime callback that returns the matching ActiveSkill.
            Shape: ``Callable[[str], ActiveSkill]``; example:
            ``active_resolver=runtime._resolve_active``.
        max_bytes: Host cap on resource bytes. Shape: positive integer; example:
            ``max_bytes=512 * 1024``.
        max_tokens: Host cap on resource token count. Shape: positive integer;
            example: ``max_tokens=128 * 1024``.

    Example:
        ``reader = SkillResourceReader(catalog, runtime._resolve_active, max_bytes=65536, max_tokens=8192)``
    """

    def __init__(
        self,
        catalog: SkillCatalog,
        active_resolver: Callable[[str], ActiveSkill],
        *,
        max_bytes: int = 512 * 1024,
        max_tokens: int = 128 * 1024,
    ):
        """Store the Catalog and Runtime resolver and wait for context binding.

        Args:
            catalog: Source of the package record. Shape: ``SkillCatalog``;
                example: ``catalog=runtime.catalog``.
            active_resolver: Callback resolving only loaded session Skills. Shape:
                ``Callable[[str], ActiveSkill]``; example:
                ``active_resolver=runtime._resolve_active``.
            max_bytes: Host per-read byte limit. Shape: positive integer;
                example: ``max_bytes=65536`` for the small secure-helper guide.
            max_tokens: Host per-read token limit. Shape: positive integer;
                example: ``max_tokens=8192`` for a short reference file.

        Raises:
            ValueError: If either configured limit is not positive.

        Returns:
            None. ``bind_context`` must be called before token counting/read.

        Example:
            ``reader = SkillResourceReader(catalog, runtime._resolve_active, max_bytes=65536, max_tokens=8192)``
        """

        if min(max_bytes, max_tokens) <= 0:
            raise ValueError("resource limits must be positive")
        self.catalog = catalog
        self.active_resolver = active_resolver
        self.max_bytes = max_bytes
        self.max_tokens = max_tokens
        self._context: ContextManager | None = None

    def bind_context(self, context: ContextManager) -> None:
        """Bind the session ContextManager that owns the shared token counter.

        Args:
            context: Runtime's active context and budget. Shape: ``ContextManager``;
                example: ``context=runtime._context`` after ``SkillRuntime.start``.

        Returns:
            None. Later reads use ``context.budget.count_text`` for the admitted guide.

        Example:
            ``reader.bind_context(context)``
        """

        self._context = context

    @staticmethod
    def _read_verified(path: Path, expected_size: int, expected_digest: str) -> bytes:
        """Read one declared file and verify type, size, stable stat identity, and digest.

        Args:
            path: Resolved file under the exact package root. Shape: ``Path``;
                example: ``path=record.skill_root / "references/guide.md"``.
            expected_size: Size from the package manifest. Shape: byte count;
                example: ``expected_size=descriptor.size`` for the guide.
            expected_digest: Manifest digest for those exact bytes. Shape:
                ``sha256:``-prefixed string; example:
                ``expected_digest=descriptor.sha256``.

        Returns:
            Exact verified file bytes. The secure-helper guide bytes decode to
            ``"# Guide\\n\\nKeep the outline deterministic."``.

        Raises:
            SkillError: For unreadable/unsafe files, size or digest mismatch, or a file
                changed during the read.

        Example:
            ``raw = reader._read_verified(path, descriptor.size, descriptor.sha256)``
        """

        try:
            before = path.lstat()
        except OSError as exc:
            raise SkillError(
                "skill_resource_read_error",
                f"Cannot stat declared resource {path.name}: {exc}",
            ) from exc
        reparse = bool(
            getattr(before, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        )
        if reparse or not stat.S_ISREG(before.st_mode):
            raise SkillError(
                "skill_resource_unsafe",
                "Declared resource is not a regular package file",
            )
        if before.st_size != expected_size:
            raise SkillError(
                "skill_package_changed",
                "Declared resource size no longer matches the package manifest",
            )
        try:
            raw = path.read_bytes()
            after = path.lstat()
        except OSError as exc:
            raise SkillError(
                "skill_resource_read_error",
                f"Cannot read declared resource {path.name}: {exc}",
            ) from exc
        if (
            (before.st_size, before.st_mtime_ns, getattr(before, "st_ino", None))
            != (after.st_size, after.st_mtime_ns, getattr(after, "st_ino", None))
        ):
            raise SkillError(
                "skill_package_changed",
                "Declared resource changed while it was being read",
            )
        digest = "sha256:" + hashlib.sha256(raw).hexdigest()
        if digest != expected_digest:
            raise SkillError(
                "skill_package_changed",
                "Declared resource digest no longer matches the package manifest",
            )
        return raw

    def _resolve_declared_resource(
        self,
        skill_id: str,
        resource_id: str,
    ) -> _ResolvedResource:
        """Resolve the active Skill and revalidate one declared resource before I/O.

        Args:
            skill_id: Exact active session identity. Shape: ``namespace/name``;
                example: ``skill_id="project.skills/secure-helper"``.
            resource_id: Declared stable ID or its normalized package path. Shape:
                string; example: ``resource_id="guide"`` or
                ``resource_id="references/guide.md"``.

        Returns:
            ``_ResolvedResource`` tying the active version, Catalog record, ``guide``
            declaration, and manifest file descriptor to the same package digest.

        Raises:
            SkillError: If the Skill is not active/current, the resource was not
                declared, the file is missing, or its declared size exceeds the
                smaller of the resource and host byte caps.

        Example:
            ``resolved = reader._resolve_declared_resource("project.skills/secure-helper", "guide")``
        """
        # Resolve Session state before consulting the Catalog.  A Catalog entry
        # that is not active has no authority to read package files.
        active = self.active_resolver(skill_id)
        if active.stale:
            raise SkillError(
                "active_skill_stale",
                f"Active Skill {active.skill_id} is stale: {active.stale_reason}",
            )
        record = self.catalog.resolve(active.skill_id, active.version)
        document = load_skill_document(record)
        # Rebuild package identity between Catalog resolution and file I/O.
        if document.package_digest != active.package_digest:
            raise SkillError(
                "active_skill_stale",
                "Active Skill package identity changed before resource read",
            )
        resource = next(
            (
                item
                for item in record.manifest.resources
                if item.id == resource_id or item.path == resource_id
            ),
            None,
        )
        if resource is None:
            raise SkillError(
                "skill_resource_not_declared",
                f"Resource {resource_id!r} is not declared by {active.skill_id}",
            )
        descriptor = document.package_manifest.file(resource.path)
        if descriptor is None:
            raise SkillError(
                "declared_package_file_missing",
                f"Declared resource {resource.path!r} is missing",
            )
        byte_limit = min(self.max_bytes, resource.max_bytes)
        if descriptor.size > byte_limit:
            raise SkillError(
                "skill_resource_too_large",
                f"Resource exceeds the {byte_limit}-byte read limit",
            )
        return _ResolvedResource(
            active=active,
            record=record,
            resource=resource,
            descriptor=descriptor,
        )

    @staticmethod
    def _resolve_resource_path(
        record: SkillRecord,
        resource: SkillResource,
    ) -> Path:
        """Resolve a resource's package-relative path and enforce root containment.

        Args:
            record: Exact Catalog package record. Shape: ``SkillRecord``;
                example: ``record=catalog.resolve("project.skills/secure-helper", "1.0.0")``.
            resource: Validated declaration from that record. Shape: ``SkillResource``;
                example: ``resource=record.manifest.resources[0]`` for ``guide``.

        Returns:
            Resolved ``Path`` inside ``record.skill_root``; for the fixture it ends in
            ``secure-helper/references/guide.md``.

        Raises:
            SkillError: ``skill_resource_path_escape`` if resolution escapes the exact
                package root.

        Example:
            ``path = reader._resolve_resource_path(record, record.manifest.resources[0])``
        """
        root = record.skill_root.resolve(strict=True)
        path = root.joinpath(*resource.path.split("/")).resolve(strict=True)
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise SkillError(
                "skill_resource_path_escape",
                "Declared resource escaped its exact package root",
            ) from exc
        return path

    @staticmethod
    def _decode_resource(resource: SkillResource, raw: bytes) -> str:
        """Decode already verified resource bytes as UTF-8, removing a BOM if present.

        Args:
            resource: Declaration used to identify decode errors. Shape:
                ``SkillResource``; example: ``resource=record.manifest.resources[0]``
                for ID ``guide``.
            raw: Bytes whose manifest size and digest were verified. Shape: ``bytes``;
                example: ``raw=Path("secure-helper/references/guide.md").read_bytes()``.

        Returns:
            Text from the guide file, beginning ``"# Guide"`` and containing
            ``"Keep the outline deterministic."``.

        Raises:
            SkillError: ``skill_resource_not_text`` if the declared text resource is
                not valid UTF-8.

        Example:
            ``text = reader._decode_resource(resource, raw)``
        """
        try:
            return raw.decode("utf-8-sig")
        except UnicodeError as exc:
            raise SkillError(
                "skill_resource_not_text",
                f"Resource {resource.id!r} is not valid UTF-8 text",
            ) from exc

    def _count_resource_tokens(self, text: str) -> TokenCount:
        """Measure decoded resource text with the session's shared ContextManager counter.

        Args:
            text: UTF-8 resource content to admit. Shape: string; example:
                ``text="# Guide\\n\\nKeep the outline deterministic."`` from the
                secure-helper reference.

        Returns:
            ``TokenCount`` carrying token total, count quality, counter identity, and
            model ID. The actual count depends on the configured context tokenizer.

        Raises:
            SkillError: ``skill_runtime_not_started`` before context binding, or
                ``skill_resource_token_budget_exceeded`` when the measured text exceeds
                ``max_tokens``.

        Example:
            ``count = reader._count_resource_tokens(text)``
        """
        if self._context is None:
            raise SkillError(
                "skill_runtime_not_started",
                "ResourceReader is not bound to a ContextManager",
            )
        token_count = self._context.budget.count_text(text)
        # The counter may be provider-exact or an estimator; return its quality
        # to callers rather than treating every count as provider-authoritative.
        if token_count.tokens > self.max_tokens:
            raise SkillError(
                "skill_resource_token_budget_exceeded",
                f"Resource exceeds the {self.max_tokens}-token read limit",
            )
        return token_count

    @staticmethod
    def _read_result(
        resolved: _ResolvedResource,
        raw: bytes,
        text: str,
        token_count: TokenCount,
    ) -> dict:
        """Build the public success payload after package, byte, text, and token checks.

        Args:
            resolved: Verified active identity and guide metadata. Shape:
                ``_ResolvedResource`` from resolving ``project.skills/secure-helper``
                and resource ``guide``.
            raw: Verified on-disk bytes. Shape: bytes for
                ``references/guide.md``; example: ``raw=raw`` from ``_read_verified``.
            text: Decoded guide contents. Shape: string starting with ``# Guide``;
                example: ``text=text`` from ``_decode_resource``.
            token_count: Shared ContextManager measurement. Shape: ``TokenCount``;
                example: ``token_count=count`` from ``_count_resource_tokens``.

        Returns:
            Mapping with ``skill_id``, ``version``, ``package_digest``, ``resource_id``,
            ``path``, ``media_type``, ``content_digest``, ``bytes``, ``tokens``,
            ``token_count_quality``, ``token_counter``, and ``content``. For the fixture
            identity/path are ``project.skills/secure-helper`` and
            ``references/guide.md``; digest and count come from the validated runtime.

        Example:
            ``payload = reader._read_result(resolved, raw, text, count); payload["resource_id"] == "guide"``
        """
        return {
            "skill_id": resolved.active.skill_id,
            "version": resolved.active.version,
            "package_digest": resolved.active.package_digest,
            "resource_id": resolved.resource.id,
            "path": resolved.resource.path,
            "media_type": resolved.resource.media_type,
            "content_digest": resolved.descriptor.sha256,
            "bytes": len(raw),
            "tokens": token_count.tokens,
            "token_count_quality": token_count.quality,
            "token_counter": token_count.counter,
            "content": text,
        }

    def read(self, skill_id: str, resource_id: str) -> dict:
        """Read one declared resource from a currently active Skill.

        Args:
            skill_id: Active session Skill identity. Shape: ``namespace/name``;
                example: ``skill_id="project.skills/secure-helper"``.
            resource_id: Declared ID or exact normalized relative path. Shape: string;
                example: ``resource_id="guide"``.

        Returns:
            JSON-compatible result with the exact package and content digests, byte and
            token counts, media type, and UTF-8 content. The tested result has
            ``resource_id="guide"``, ``path="references/guide.md"``, and content
            starting with ``"# Guide"``.

        Raises:
            SkillError: If the Skill is not active, is stale, the resource is not
                declared, containment/digest/text checks fail, or a byte/token budget is
                exceeded. Requesting ``"SKILL.md"`` fails with
                ``skill_resource_not_declared``.

        Example:
            ``result = reader.read("project.skills/secure-helper", "guide")``
        """
        resolved = self._resolve_declared_resource(skill_id, resource_id)
        path = self._resolve_resource_path(resolved.record, resolved.resource)
        raw = self._read_verified(
            path,
            resolved.descriptor.size,
            resolved.descriptor.sha256,
        )
        text = self._decode_resource(resolved.resource, raw)
        token_count = self._count_resource_tokens(text)
        return self._read_result(resolved, raw, text, token_count)
