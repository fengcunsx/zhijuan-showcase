"""Trusted-host Installer for local Skill directories and ZIP archives."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING
from uuid import uuid4

from agent.skills.catalog import SkillCatalog
from agent.skills.filesystem_policy import is_reparse_point
from agent.skills.models import (
    SkillError,
    SkillInstallReceipt,
    SkillInstallResult,
)
from agent.skills.package import (
    INSTALL_RECEIPT_FORMAT_VERSION,
    INSTALL_RECEIPT_NAME,
    PackageLimits,
    build_package_manifest,
    instruction_digest_from_manifest,
    normalize_package_component,
    normalize_package_path,
    read_install_receipt,
    scan_skill_package,
)
from agent.skills.parser import load_skill_document, scan_skill_metadata

if TYPE_CHECKING:
    from agent.skills.runtime import SkillRuntime


_TRASH_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class InstallerLimits:
    """安装 ZIP archive 时在通用 package 限额之外使用的宿主输入限制。

    Attributes:
        package: 通用 package 文件数、大小、深度和路径限制；例如测试使用默认 ``PackageLimits()``。
        max_archive_bytes: ZIP 文件总字节上限；例如 ``33554432``（32 MiB）。
        max_compression_ratio: 单个 ZIP entry 允许的最大压缩比；例如 ``200``。

    Example:
        ``InstallerLimits(package=PackageLimits(), max_archive_bytes=32 * 1024 * 1024, max_compression_ratio=200)`` 允许测试中的 planner ZIP，但拒绝压缩比超过 200 的 archive。

    Args:
        package: 复用的 ``PackageLimits``；例如 catalog 重扫也使用的默认 package 规则。
        max_archive_bytes: 正整数 ZIP 输入上限；例如 ``32 * 1024 * 1024``。
        max_compression_ratio: 正整数压缩比上限；例如 ``200``。
    """

    package: PackageLimits = field(default_factory=PackageLimits)
    max_archive_bytes: int = 32 * 1024 * 1024
    max_compression_ratio: int = 200

    def __post_init__(self):
        """拒绝可关闭 archive 大小或压缩比防线的非正配置。

        Returns:
            ``None``；两个 Installer-specific limit 均为正时构造成功。

        Raises:
            ValueError: ``max_archive_bytes`` 或 ``max_compression_ratio`` 不大于零。

        Example:
            ``InstallerLimits(max_archive_bytes=32 * 1024 * 1024, max_compression_ratio=200)`` 可接受；把 ZIP 大小设为 ``0`` 会抛 ``ValueError``。
        """

        if self.max_archive_bytes <= 0 or self.max_compression_ratio <= 0:
            raise ValueError("Installer limits must all be positive")


@dataclass(frozen=True)
class _PreparedPackage:
    """Represent a prepared planner installation before it is published.

    Preparation copies the package into quarantine, parses metadata, computes both
    digests, and writes the install receipt. The stage remains private until the
    installer commits it and the Catalog validates the result.

    Attributes:
        stage_root: Same-volume transaction directory under quarantine; the exact
            generated path is available as ``prepared.stage_root``.
        package_root: Staged package containing ``SKILL.md`` and
            ``references/guide.md``.
        skill_id: Canonical identity, ``"tests.install/planner"`` in the fixture.
        namespace: Manifest namespace, ``"tests.install"`` in the fixture.
        name: Manifest name, ``"planner"`` in the fixture.
        version: Manifest version, ``"1.0.0"`` in the fixture.
        package_digest: Digest binding every package file, used for same-version
            idempotence and tamper detection.
        instruction_digest: Digest binding the exact ``SKILL.md`` body used by
            runtime activation.
        source_kind: Import source label, ``"directory"`` or ``"zip"``.

    Example:
        ``prepared = installer._prepare(source, "directory"); prepared.package_root / "references/guide.md"``
    """

    stage_root: Path
    package_root: Path
    skill_id: str
    namespace: str
    name: str
    version: str
    package_digest: str
    instruction_digest: str
    source_kind: str


@dataclass(frozen=True)
class _RestorePlan:
    """完成 trash/tombstone/receipt/package 预检后形成的不可变恢复计划；恢复与补偿阶段共用同一组已验证路径。

    Attributes:
        trash_id: 宿主生成的恢复身份；来自先前 ``uninstall`` 返回的 ``trash_id``。
        trash_dir: Installer 控制根下对应 trash 目录。
        payload: trash 中待恢复的 package payload 目录。
        target: 根据 receipt 的 namespace/name/version 解析出的 install 目标。
        receipt: 卸载时保存的 ``SkillInstallReceipt``，绑定 planner package 的 digest 和 enabled 状态。

    Example:
        ``plan = installer._prepare_restore(uninstall_result.trash_id)`` 先验证已卸载的 ``tests.install/planner@1.0.0``；计划中的 target 指回 ``installed/tests.install/planner/1.0.0``，移动尚未发生。
    """

    trash_id: str
    trash_dir: Path
    payload: Path
    target: Path
    receipt: SkillInstallReceipt


class SkillInstaller:
    """把本地 directory/ZIP Skill package 作为不可变版本安装到宿主管理的 Catalog root；该对象不暴露为 LLM Tool。若附加 SkillRuntime，Catalog 变更通过 runtime refresh 发布，已激活版本标 stale，不会热替换。

    Example:
        测试先创建 ``catalog = SkillCatalog([install_root])``，再用 ``installer = SkillInstaller(install_root, catalog)`` 安装包含 ``tests.install/planner@1.0.0`` 的 source directory；第二次安装相同内容返回 ``already_installed``。

    Args:
        install_root: Catalog 管理的根目录；例如 ``tmp_path / "installed"``，且必须是 ``catalog.roots`` 中的 root。
        catalog: 扫描该 root 的 ``SkillCatalog``。
        runtime: 可选共享该 Catalog 的 ``SkillRuntime``；提供时 catalog refresh 会标记 active records stale。
        limits: ZIP 限制；例如 ``InstallerLimits(max_archive_bytes=32 * 1024 * 1024)``，省略时使用默认限制。
    """

    def __init__(
        self,
        install_root: str | Path,
        catalog: SkillCatalog,
        *,
        runtime: "SkillRuntime | None" = None,
        limits: InstallerLimits | None = None,
    ):
        """绑定宿主管理的 install root、对应 Catalog、可选 SkillRuntime 和输入限制；同时创建隔离 quarantine/trash 控制目录。

        Args:
            install_root: Catalog 管理的 directory；例如 ``tmp_path / "installed"``。
            catalog: 必须包含该 root 的 ``SkillCatalog``；测试构造 ``SkillCatalog([install_root])``。
            runtime: 可选运行中的 ``SkillRuntime``；若提供必须引用同一个 catalog。
            limits: 可选 ``InstallerLimits``；例如测试 ZIP 用 ``max_archive_bytes=1024``。

        Returns:
            ``None``；检查 root/runtime 一致性，创建锁和事务目录，并确认 quarantine 与 install root 位于同一文件系统。

        Raises:
            ValueError: install_root 不属于 catalog、runtime 使用不同 catalog，或事务控制目录/文件系统布局不安全。

        Example:
            ``installer = SkillInstaller(tmp_path / "installed", SkillCatalog([tmp_path / "installed"]))`` 创建本地测试安装器；``installer.quarantine_root`` 用于暂存 planner，不会在 prepare 阶段发布到安装目录。
        """

        self.install_root = Path(install_root).resolve()
        self.catalog = catalog
        self.runtime = runtime
        self.limits = limits or InstallerLimits()
        self._lock = RLock()
        if self.install_root not in catalog.roots:
            raise ValueError("install_root must be one of the SkillCatalog roots")
        if runtime is not None and runtime.catalog is not catalog:
            raise ValueError("Installer and SkillRuntime must share one SkillCatalog")

        self.install_root.mkdir(parents=True, exist_ok=True)
        self.control_root = (
            self.install_root.parent
            / f".{self.install_root.name}.novelagi"
        ).resolve()
        if self.control_root == self.install_root:
            raise ValueError("Installer control root must differ from install_root")
        self.quarantine_root = self.control_root / "quarantine"
        self.trash_root = self.control_root / "trash"
        self.quarantine_root.mkdir(parents=True, exist_ok=True)
        self.trash_root.mkdir(parents=True, exist_ok=True)
        if (
            self.install_root.stat().st_dev
            != self.quarantine_root.stat().st_dev
        ):
            raise ValueError(
                "quarantine and install_root must be on the same filesystem"
            )

    @staticmethod
    def _utc_now() -> str:
        """返回用于 install receipt/tombstone 的 UTC ISO-8601 时间戳。

        Returns:
            带 UTC offset 的 ISO-8601 ``str``；例如同一格式 ``"2026-10-08T03:20:00+00:00"``。

        Example:
            卸载 ``tests.install/planner@1.0.0`` 时 ``installer._utc_now()`` 生成写入 tombstone 的 UTC 时间；该时间不是本机本地时区字符串。
        """

        return datetime.now(timezone.utc).isoformat()

    def _refresh_catalog(self):
        """通过已启动的 SkillRuntime 发布 Catalog 更新；没有已启动 runtime 时直接刷新 Catalog。

        Returns:
            被刷新 Catalog 的 snapshot/result；具体返回值由 runtime/catalog refresh 端口提供。

        Example:
            安装 planner 1.0.0 后，带 started runtime 的 installer 调用 runtime.refresh_catalog()，使 catalog snapshot 看见新版本并让旧 active records 标 stale；无 runtime 时调用同一 catalog 的 refresh。
        """

        if self.runtime is not None and self.runtime.started:
            return self.runtime.refresh_catalog()
        return self.catalog.refresh()

    def _refresh_after_rollback(self):
        """磁盘补偿后重新发布与已恢复磁盘状态一致的 Catalog snapshot。

        Returns:
            runtime 或 catalog refresh 返回的 snapshot/result。

        Example:
            rename planner package 成功但 Catalog 验证失败后，rollback 把 package 移回 quarantine；本方法刷新 Catalog，使可见列表回到发布前状态。
        """

        if self.runtime is not None and self.runtime.started:
            return self.runtime.refresh_catalog()
        return self.catalog.refresh()

    def _new_stage(self) -> Path:
        """Create a unique installer transaction directory under quarantine.

        The stage is created on the install volume so publication can use an atomic
        rename. It is private until commit publishes its prepared package.

        Returns:
            Resolved ``Path`` for this operation's new stage directory under
            ``installer.quarantine_root``.

        Example:
            ``stage_root = installer._new_stage(); stage_root.parent == installer.quarantine_root``
        """

        return Path(tempfile.mkdtemp(
            prefix="install-",
            dir=self.quarantine_root,
        )).resolve()

    @staticmethod
    def _assert_under(path: Path, root: Path) -> Path:
        """在递归删除或恢复移动前解析路径，并确认它严格位于指定 root 内而不是 root 本身。

        Args:
            path: 要操作的 resolved target；例如 ``control_root / "trash" / trash_id``。
            root: 允许操作的控制根；例如 ``installer.control_root``。

        Returns:
            已解析且严格位于 root 下的 ``Path``。

        Raises:
            RuntimeError: path 逃逸 root 或正好等于 root。

        Example:
            为恢复 ``planner`` 验证 ``trash/planner-restore-1`` 时返回该 resolved payload path；若 tombstone 拼出 ``control_root.parent / "victim"``，则抛 RuntimeError，避免递归删出控制目录。
        """

        resolved_path = path.resolve()
        resolved_root = root.resolve()
        try:
            resolved_path.relative_to(resolved_root)
        except ValueError as exc:
            raise RuntimeError(
                f"Refusing filesystem mutation outside {resolved_root}: "
                f"{resolved_path}"
            ) from exc
        if resolved_path == resolved_root:
            raise RuntimeError(f"Refusing to mutate control root {resolved_root}")
        return resolved_path

    def _remove_control_tree(self, path: Path) -> None:
        """仅删除通过 containment 校验、严格位于 Installer control_root 内的事务目录。

        Args:
            path: quarantine/trash 下待删除事务目录；例如已清理的 ``control_root / "quarantine" / "install-old"``。

        Returns:
            ``None``；目标不存在时静默返回，存在时递归删除经过解析的目录。

        Example:
            Catalog rollback 已确认 planner stage 在 quarantine 内后调用 ``installer._remove_control_tree(stage_root)`` 清理该 stage；若传入 install root 本身或外部路径则 containment 校验拒绝。
        """

        if not path.exists():
            return
        target = self._assert_under(path, self.control_root)
        shutil.rmtree(target)

    def _identity_target(
        self,
        namespace: str,
        name: str,
        version: str,
    ) -> Path:
        """把已规范化的 Skill namespace/name/version 三元组映射到 install root 下的托管路径。

        Args:
            namespace: manifest namespace；例如 ``"tests.install"``。
            name: Skill 名；例如 ``"planner"``。
            version: 不可变版本字符串；例如 ``"1.0.0"``。

        Returns:
            resolved ``Path``，形状为 ``install_root / "tests.install" / "planner" / "1.0.0"``。

        Example:
            ``installer._identity_target("tests.install", "planner", "1.0.0")`` 返回测试 Catalog 中该精确版本的安装路径；2.0.0 映射到 sibling version directory，不覆盖 1.0.0。
        """

        segments = tuple(
            normalize_package_component(value)
            for value in (namespace, name, version)
        )
        target = (
            self.install_root / segments[0] / segments[1] / segments[2]
        ).resolve()
        try:
            target.relative_to(self.install_root)
        except ValueError as exc:
            raise SkillError(
                "invalid_skill_identity",
                "Skill identity escapes the configured install root",
            ) from exc
        return target

    def _copy_directory_source(self, source: Path, package_root: Path) -> None:
        """按 package 扫描快照将 directory source 逐文件复制到 quarantine；复制前后复验元数据与摘要，拒绝 TOCTOU 变化。

        Args:
            source: 已扫描的 planner source directory，含 SKILL.md 与 references/guide.md。
            package_root: 本次 quarantine stage 内的新 package 目录。

        Returns:
            ``None``；成功时 package_root 包含扫描快照中的普通文件。

        Raises:
            SkillError: 复制中发现 source 文件类型/大小/mtime/inode/digest 改变或文件系统操作失败。

        Example:
            将测试中的 ``_write_package(source)`` 复制到 ``stage_root / "package"`` 后，根 SKILL.md 与 references/guide.md 的内容必须仍与扫描时 digest 一致；source 在复制时被替换会中止提交。
        """

        snapshot = scan_skill_package(
            source,
            limits=self.limits.package,
        )
        package_root.mkdir(parents=True)
        for item in snapshot.source_files:
            destination = package_root.joinpath(*item.descriptor.path.split("/"))
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            try:
                source_stat = item.source_path.lstat()
                if (
                    item.source_path.is_symlink()
                    or is_reparse_point(source_stat)
                    or not stat.S_ISREG(source_stat.st_mode)
                ):
                    raise SkillError(
                        "package_changed_during_copy",
                        f"Source entry changed type: {item.source_path}",
                    )
                with (
                    item.source_path.open("rb") as source_stream,
                    destination.open("xb") as destination_stream,
                ):
                    while True:
                        chunk = source_stream.read(
                            self.limits.package.read_chunk_bytes
                        )
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > item.descriptor.size:
                            raise SkillError(
                                "package_changed_during_copy",
                                f"Source file grew while copying: {item.source_path}",
                            )
                        digest.update(chunk)
                        destination_stream.write(chunk)
                after_stat = item.source_path.lstat()
            except SkillError:
                raise
            except OSError as exc:
                raise SkillError(
                    "package_copy_failed",
                    f"Cannot copy package file {item.source_path}: {exc}",
                ) from exc
            actual_digest = "sha256:" + digest.hexdigest()
            if (
                size != item.descriptor.size
                or actual_digest != item.descriptor.sha256
                or is_reparse_point(after_stat)
                or not stat.S_ISREG(after_stat.st_mode)
                or (
                    source_stat.st_size,
                    source_stat.st_mtime_ns,
                    getattr(source_stat, "st_ino", None),
                )
                != (
                    after_stat.st_size,
                    after_stat.st_mtime_ns,
                    getattr(after_stat, "st_ino", None),
                )
            ):
                raise SkillError(
                    "package_changed_during_copy",
                    f"Source file changed while copying: {item.source_path}",
                )
        copied = build_package_manifest(
            package_root,
            limits=self.limits.package,
        )
        if copied != snapshot.manifest:
            raise SkillError(
                "package_changed_during_copy",
                "Copied directory package does not match the source snapshot",
            )

    @staticmethod
    def _zip_entry_kind(info: zipfile.ZipInfo) -> str:
        """根据 ZIP Unix mode 判断 entry 是普通文件、目录或不支持的链接/特殊类型。

        Args:
            info: ``zipfile.ZipInfo``；例如根 ``SKILL.md`` entry，或带 symlink external_attr 的伪造 entry。

        Returns:
            ``"file"``、``"directory"`` 或 ``"unsupported"``。

        Example:
            planner archive 的普通 ``references/guide.md`` 返回 ``"file"``，references/ directory entry 返回 ``"directory"``，symlink mode 返回 ``"unsupported"`` 并由 ZIP preflight 拒绝。
        """

        mode = (info.external_attr >> 16) & 0xFFFF
        file_type = stat.S_IFMT(mode)
        if info.is_dir():
            if file_type not in {0, stat.S_IFDIR}:
                return "unsupported"
            return "directory"
        if file_type not in {0, stat.S_IFREG}:
            return "unsupported"
        return "file"

    def _normalized_zip_entry(self, info: zipfile.ZipInfo) -> tuple[str, str]:
        """拒绝加密或不安全 ZIP path，并返回原 entry 名和规范化 portable package path。

        Args:
            info: archive 中一个 ``ZipInfo``；例如合法 ``references/guide.md`` 或路径逃逸 entry ``../outside.txt``。

        Returns:
            ``tuple[str, str]``：原始文件名与规范化相对路径；合法目录尾斜杠会按 package 路径规范化。

        Raises:
            SkillError: entry 加密、空路径、反斜线、绝对路径、`.`/`..` 或路径不符合 portable package 规则。

        Example:
            ``references/guide.md`` 返回 ``("references/guide.md", "references/guide.md")``；``../outside.txt`` 在解压前抛 path error，不会写出 package_root。
        """
        raw_name = info.filename
        if (
            not raw_name
            or "\\" in raw_name
            or raw_name.startswith("/")
            or info.flag_bits & 0x1
        ):
            raise SkillError(
                "unsafe_zip_entry",
                f"Unsafe or encrypted ZIP entry: {raw_name!r}",
            )
        stripped = raw_name[:-1] if raw_name.endswith("/") else raw_name
        parts = stripped.split("/")
        if not stripped or any(part in {"", ".", ".."} for part in parts):
            raise SkillError(
                "unsafe_zip_entry",
                f"Unsafe ZIP entry path: {raw_name!r}",
            )
        normalized = normalize_package_path(
            tuple(parts),
            limits=self.limits.package,
        )
        return raw_name, normalized

    @staticmethod
    def _claim_zip_path(
        normalized: str,
        raw_name: str,
        owners: dict[str, str],
    ) -> None:
        """将规范化 ZIP 路径登记为唯一 owner，阻止大小写折叠后碰撞或重复项。

        Args:
            normalized: portable package path；例如 ``"references/guide.md"``。
            raw_name: archive 原名，用于报错；例如 ``"References/Guide.md"``。
            owners: 本 archive 已占用的 case-folded path 到原名映射；例如 ``{"references/guide.md": "references/guide.md"}``。

        Returns:
            ``None``；成功时把新路径写入 owners。

        Raises:
            SkillError: 两个 archive entries 归一化到同一大小写不敏感路径。

        Example:
            archive 先登记 ``references/Guide.md`` 后再登记 ``references/guide.md``，第二次 claim 抛 collision error，避免平台大小写语义差异导致覆盖。
        """
        collision_key = normalized.casefold()
        if collision_key in owners:
            raise SkillError(
                "package_path_collision",
                "ZIP entries collide after normalization: "
                f"{owners[collision_key]!r} and {raw_name!r}",
            )
        owners[collision_key] = raw_name

    def _validate_zip_file_limits(
        self,
        info: zipfile.ZipInfo,
        *,
        file_count: int,
        total_size: int,
    ) -> int:
        """检查当前 ZIP 普通文件的单文件/总包大小、文件数和压缩比上限。

        Args:
            info: 普通文件 ``ZipInfo``；例如压缩包内 ``SKILL.md`` 的 file_size/compress_size。
            file_count: 已接纳普通文件数量；例如根 manifest 已计入时为 ``1``。
            total_size: 已接纳文件的未压缩字节总数；例如 manifest 和 guide 已累计的值。

        Returns:
            更新后的 aggregate uncompressed byte count ``int``。

        Raises:
            SkillError: 单文件/总包/文件数量或压缩比超出 InstallerLimits/PackageLimits。

        Example:
            planner ZIP 的下一项 ``references/guide.md`` 未超限时返回 ``total_size + info.file_size``；一个 10 MB 展开到 1 KB 的 entry 在 compression ratio limit 200 下被拒绝。
        """
        if file_count >= self.limits.package.max_files:
            raise SkillError(
                "package_file_count_exceeded",
                f"ZIP contains more than {self.limits.package.max_files} files",
            )
        if info.file_size > self.limits.package.max_file_bytes:
            raise SkillError(
                "package_file_too_large",
                f"ZIP entry {info.filename!r} exceeds the file limit",
            )
        updated_total = total_size + info.file_size
        if updated_total > self.limits.package.max_total_bytes:
            raise SkillError(
                "package_total_size_exceeded",
                "ZIP uncompressed content exceeds the package limit",
            )
        if (
            info.file_size > 0
            and (
                info.compress_size == 0
                or info.file_size
                > info.compress_size * self.limits.max_compression_ratio
            )
        ):
            raise SkillError(
                "zip_compression_ratio_exceeded",
                f"ZIP entry {info.filename!r} exceeds the compression ratio limit",
            )
        return updated_total

    @staticmethod
    def _validate_zip_tree(
        found: list[tuple[str, zipfile.ZipInfo]],
    ) -> None:
        """确认归档包含根级 ``SKILL.md``，且没有文件作为另一个 entry 的父目录造成 file/directory 冲突。

        Args:
            found: 通过 name/type/size 检查的 ``list[tuple[str, ZipInfo]]``；例如根 manifest 与 ``references/guide.md``。

        Returns:
            ``None``；文件树可安全解压时正常返回。

        Raises:
            SkillError: 缺少 root-level SKILL.md，或一个文件路径同时被用作子文件路径前缀。

        Example:
            ``[("SKILL.md", manifest_info), ("references/guide.md", guide_info)]`` 通过；只有 ``references/guide.md`` 而没有根 ``SKILL.md`` 的 archive 抛 ``invalid_package_root``。
        """
        if not any(path == "SKILL.md" for path, _ in found):
            raise SkillError(
                "invalid_package_root",
                "ZIP must contain a root-level SKILL.md",
            )
        file_paths = {path for path, _ in found}
        for path in file_paths:
            parts = path.split("/")
            for index in range(1, len(parts)):
                parent = "/".join(parts[:index])
                if parent in file_paths:
                    raise SkillError(
                        "package_path_collision",
                        f"ZIP file path {parent!r} is also used as a directory",
                    )

    def _safe_zip_entries(
        self,
        archive: zipfile.ZipFile,
    ) -> tuple[tuple[str, zipfile.ZipInfo], ...]:
        """Preflight every ZIP entry and return sorted normalized regular files.

        Directory entries participate in tree/collision checks but are not returned
        for extraction.

        Args:
            archive: Open ``zipfile.ZipFile`` for the planner package. Shape: archive
                containing ``SKILL.md`` and ``references/guide.md``; example:
                ``archive=zipfile.ZipFile(planner_zip)``.

        Returns:
            Tuple of ``(normalized_relative_path, ZipInfo)`` pairs sorted by path. A
            valid planner archive returns entries for ``SKILL.md`` and
            ``references/guide.md``.

        Raises:
            SkillError: For zip-slip, encrypted/special entries, normalized path
                collisions, file/directory conflicts, compression-ratio violations, or
                configured ZIP quotas.

        Example:
            ``with zipfile.ZipFile(planner_zip) as archive: entries = installer._safe_zip_entries(archive)``
        """

        found: list[tuple[str, zipfile.ZipInfo]] = []
        owners: dict[str, str] = {}
        total_size = 0
        for info in archive.infolist():
            raw_name, normalized = self._normalized_zip_entry(info)
            self._claim_zip_path(normalized, raw_name, owners)
            kind = self._zip_entry_kind(info)
            if kind == "unsupported":
                raise SkillError(
                    "unsupported_package_entry",
                    f"Unsupported ZIP entry type: {raw_name!r}",
                )
            if kind == "directory":
                continue
            total_size = self._validate_zip_file_limits(
                info,
                file_count=len(found),
                total_size=total_size,
            )
            found.append((normalized, info))
        self._validate_zip_tree(found)
        found.sort(key=lambda item: item[0].encode("utf-8"))
        return tuple(found)

    def _extract_zip_source(self, source: Path, package_root: Path) -> None:
        """把预检通过的 ZIP entries 流式解压到 quarantine，再对解压内容重建 manifest，避免使用不受控路径抽取。

        Args:
            source: 宿主提供的本地 archive path；例如 ``tmp_path / "planner.zip"``。
            package_root: 当前 quarantine transaction 中的 package 目标目录。

        Returns:
            ``None``；所有预检普通文件写入 package_root，最终扫描摘要用于与 archive snapshot 校验。

        Raises:
            SkillError: source 不存在/为 symlink、entry 变化、解压失败或重扫摘要不一致。

        Example:
            将由 planner source directory 构造的 ZIP 解压到 stage package 后，重建的 package digest 应等于 directory 安装计算值；entry 内容在读取中变化会清理 stage 并失败。
        """

        try:
            source_stat = source.lstat()
        except OSError as exc:
            raise SkillError(
                "archive_not_found",
                f"Cannot stat ZIP source {source}: {exc}",
            ) from exc
        if (
            source.is_symlink()
            or is_reparse_point(source_stat)
            or not stat.S_ISREG(source_stat.st_mode)
            or source_stat.st_size > self.limits.max_archive_bytes
        ):
            raise SkillError(
                "invalid_archive",
                f"ZIP source is not a permitted regular archive: {source}",
            )
        package_root.mkdir(parents=True)
        try:
            with zipfile.ZipFile(source) as archive:
                entries = self._safe_zip_entries(archive)
                for normalized, info in entries:
                    destination = package_root.joinpath(*normalized.split("/"))
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    written = 0
                    with (
                        archive.open(info, "r") as source_stream,
                        destination.open("xb") as destination_stream,
                    ):
                        while True:
                            chunk = source_stream.read(
                                self.limits.package.read_chunk_bytes
                            )
                            if not chunk:
                                break
                            written += len(chunk)
                            if written > info.file_size:
                                raise SkillError(
                                    "archive_size_mismatch",
                                    f"ZIP entry expanded beyond declared size: "
                                    f"{info.filename!r}",
                                )
                            destination_stream.write(chunk)
                    if written != info.file_size:
                        raise SkillError(
                            "archive_size_mismatch",
                            f"ZIP entry size mismatch: {info.filename!r}",
                        )
        except SkillError:
            raise
        except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
            raise SkillError(
                "invalid_archive",
                f"Cannot safely extract ZIP {source}: {exc}",
            ) from exc
        build_package_manifest(package_root, limits=self.limits.package)

    def _write_receipt(
        self,
        path: Path,
        receipt: SkillInstallReceipt,
    ) -> None:
        """将 install receipt 编码为稳定 JSON，写入 sibling 临时文件后通过 ``os.replace`` 原子替换目标回执。

        Args:
            path: package 下的 ``install-record.json`` 路径；例如 quarantine planner package receipt path。
            receipt: 已绑定 ``tests.install/planner@1.0.0``、package digest、instruction digest 和 enabled 状态的 ``SkillInstallReceipt``。

        Returns:
            ``None``；原子发布完整 receipt 文件。

        Example:
            prepare planner package 时调用 ``_write_receipt(package_root / "install-record.json", receipt)``；Catalog 只会看到完整 JSON，不会读到半写入 receipt。
        """

        temp = path.parent / f".{path.name}.{uuid4().hex}.tmp"
        payload = json.dumps(
            receipt.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        try:
            temp.write_text(payload + "\n", encoding="utf-8")
            os.replace(temp, path)
        except OSError as exc:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            raise SkillError(
                "install_receipt_write_failed",
                f"Cannot write install receipt {path}: {exc}",
            ) from exc

    def _prepare(
        self,
        source: Path,
        source_kind: str,
    ) -> _PreparedPackage:
        """在 quarantine 隔离区复制/展开 package、验证 manifest/files、计算内容摘要并写 receipt；此阶段不修改公开 install root，异常时清理 stage。

        Args:
            source: 宿主明确选择的本地 directory 或 ZIP ``Path``；例如含 planner SKILL.md 与 references/guide.md 的 source directory。
            source_kind: ``"directory"`` 或 ``"zip"``，描述复制/展开入口。

        Returns:
            ``_PreparedPackage``，带 ``tests.install/planner@1.0.0`` 身份、package/instruction digests、stage/package roots 和回执写入状态。

        Raises:
            SkillError: package manifest/身份/路径/大小/内容无效。

        Example:
            ``prepared = installer._prepare(source_dir, "directory")`` 解析显式 namespace/version 后在 quarantine 准备 planner 1.0.0；未提供稳定 namespace/version 时失败，install root 保持不变。
        """

        stage_root = self._new_stage()
        package_root = stage_root / "package"
        try:
            if source_kind == "directory":
                self._copy_directory_source(source, package_root)
            elif source_kind == "zip":
                self._extract_zip_source(source, package_root)
            else:
                raise ValueError(f"unsupported source kind: {source_kind}")

            record = scan_skill_metadata(package_root / "SKILL.md", package_root)
            if record.manifest.synthetic_identity:
                raise SkillError(
                    "install_identity_required",
                    "Installed Skills must explicitly declare namespace and version",
                )
            document = load_skill_document(record)
            receipt = SkillInstallReceipt(
                format_version=INSTALL_RECEIPT_FORMAT_VERSION,
                skill_id=record.skill_id,
                version=record.manifest.version,
                package_digest=document.package_digest,
                instruction_digest=document.instruction_digest,
                source_kind=source_kind,
                installed_at=self._utc_now(),
                enabled=True,
            )
            self._write_receipt(
                stage_root / INSTALL_RECEIPT_NAME,
                receipt,
            )
            return _PreparedPackage(
                stage_root=stage_root,
                package_root=package_root,
                skill_id=record.skill_id,
                namespace=record.manifest.namespace,
                name=record.manifest.name,
                version=record.manifest.version,
                package_digest=document.package_digest,
                instruction_digest=document.instruction_digest,
                source_kind=source_kind,
            )
        except Exception:
            self._remove_control_tree(stage_root)
            raise

    def _result(
        self,
        status: str,
        prepared: _PreparedPackage,
        *,
        install_path: Path | None = None,
        trash_id: str | None = None,
    ) -> SkillInstallResult:
        """从 prepared package identity 和当前动作状态构造对外 ``SkillInstallResult``。

        Args:
            status: 当前命令状态字符串；例如首次提交 ``"installed"``，幂等重试 ``"already_installed"``。
            prepared: ``tests.install/planner@1.0.0`` 的 ``_PreparedPackage``，提供 IDs 和 digests。
            install_path: 已提交版本的 package path，或卸载结果中为 ``None``。
            trash_id: 卸载产生的可恢复条目 ID；其他安装结果为 ``None``。

        Returns:
            ``SkillInstallResult``，携带本次操作 status、skill/version、摘要及可选 install_path/trash_id。

        Example:
            首次安装后 ``installer._result("installed", prepared, install_path=target / "package")`` 返回 ``skill_id="tests.install/planner"``、version ``"1.0.0"`` 且 status ``"installed"``。
        """

        return SkillInstallResult(
            status=status,
            skill_id=prepared.skill_id,
            version=prepared.version,
            package_digest=prepared.package_digest,
            instruction_digest=prepared.instruction_digest,
            install_path=install_path,
            trash_id=trash_id,
        )

    def _validate_installed_package(
        self,
        package_root: Path,
        receipt: SkillInstallReceipt,
    ) -> None:
        """Re-scan an installed package and verify it still matches its install receipt.

        Args:
            package_root: Installed version's package directory. Shape: directory
                beneath the version folder; example:
                ``package_root=install_root / "tests.install" / "planner" / "1.0.0" / "package"``.
            receipt: Receipt written during installation. Shape:
                ``SkillInstallReceipt`` for ``tests.install/planner@1.0.0``;
                example: ``receipt=read_install_receipt(package_root)``.

        Returns:
            None when package and instruction digests still match the receipt.

        Raises:
            SkillError: If files were added, removed, changed, or the instruction
                digest no longer matches the installed receipt.

        Example:
            ``installer._validate_installed_package(package_root, receipt)``
        """

        manifest = build_package_manifest(
            package_root,
            limits=self.limits.package,
        )
        if (
            manifest.package_digest != receipt.package_digest
            or instruction_digest_from_manifest(manifest)
            != receipt.instruction_digest
        ):
            raise SkillError(
                "install_receipt_mismatch",
                f"Installed package does not match its receipt: {package_root}",
            )

    def _verify_catalog_record(
        self,
        target: Path,
        receipt: SkillInstallReceipt,
    ) -> None:
        """确认 Catalog 中只有与 receipt 身份、安装路径、digest 和 enabled 状态完全匹配的记录。

        Args:
            target: 已发布的精确版本目录；例如 ``installed/tests.install/planner/1.0.0``。
            receipt: 与该版本绑定的 ``SkillInstallReceipt``。

        Returns:
            ``None``；找到并核对唯一匹配记录时正常返回。

        Raises:
            SkillError: Catalog 缺记录、重复身份，或 path/digest/enabled 投影不匹配。

        Example:
            planner 1.0.0 原子发布并 refresh 后，本方法确认 ``catalog.resolve("tests.install/planner", "1.0.0").skill_root`` 对应 target，且 package_manifest digest 等于 receipt；不一致会触发 commit compensation。
        """

        matches = [
            record
            for record in self.catalog.records
            if (
                record.skill_id == receipt.skill_id
                and record.manifest.version == receipt.version
                and record.skill_root == target / "package"
            )
        ]
        if len(matches) != 1:
            raise SkillError(
                "skill_install_catalog_mismatch",
                "Catalog did not publish the expected installed package",
            )
        record = matches[0]
        if (
            record.package_manifest.package_digest != receipt.package_digest
            or record.enabled != receipt.enabled
        ):
            raise SkillError(
                "skill_install_catalog_mismatch",
                "Catalog record does not match the install receipt",
            )

    def _resolve_existing_install(
        self,
        target: Path,
        prepared: _PreparedPackage,
    ) -> SkillInstallResult:
        """将占用的 namespace/name/version 路径判定为同内容幂等安装或内容冲突；先验证已有目录 receipt/package 完整性。

        Args:
            target: 已存在的托管版本目录；例如 planner 1.0.0 install path。
            prepared: 刚准备的同一 Skill identity package。

        Returns:
            ``SkillInstallResult(status="already_installed")``，仅当已有且新 package 均验证通过并且 digest 相同。

        Raises:
            SkillError: 已安装内容损坏，或相同版本但新旧 package digest 不同。

        Example:
            连续安装相同 ``Use the installed planner.`` source 返回 already_installed；同身份/版本但 body 改为 ``Different body.`` 抛 ``skill_install_conflict``，已安装 digest 保持原值。
        """
        receipt = read_install_receipt(target / "package")
        if (
            receipt is not None
            and receipt.skill_id == prepared.skill_id
            and receipt.version == prepared.version
            and receipt.package_digest == prepared.package_digest
        ):
            self._validate_installed_package(target / "package", receipt)
            self._remove_control_tree(prepared.stage_root)
            return self._result(
                "already_installed",
                prepared,
                install_path=target / "package",
            )
        self._remove_control_tree(prepared.stage_root)
        raise SkillError(
            "skill_install_conflict",
            f"{prepared.skill_id}@{prepared.version} already exists with "
            "different content",
        )

    def _publish_prepared_package(
        self,
        target: Path,
        prepared: _PreparedPackage,
    ) -> None:
        """把 quarantine package directory 原子 rename 到规范 managed identity target。

        Args:
            target: final ``namespace/name/version`` 目录；例如 planner 1.0.0 的 target。
            prepared: 已完整准备的 quarantine package。

        Returns:
            ``None``；成功后 package directory 位于 target 下。

        Raises:
            SkillError: parent 创建或 atomic ``os.replace`` 失败。

        Example:
            发布 planner 1.0.0 时，从 quarantine 的 ``prepared.package_root`` rename 至 ``target / "package"``；在此之前 Catalog 不会扫描到半成品版本。
        """
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(prepared.stage_root, target)
        except OSError as exc:
            self._remove_control_tree(prepared.stage_root)
            raise SkillError(
                "skill_install_commit_failed",
                f"Cannot atomically install {prepared.skill_id}: {exc}",
            ) from exc

    def _verify_published_package(
        self,
        target: Path,
        prepared: _PreparedPackage,
    ) -> None:
        """刷新 Catalog，读取新发布 package receipt，并校验精确身份、摘要和磁盘路径。

        Args:
            target: 刚完成 rename 的版本目录；例如 planner 1.0.0 target。
            prepared: 此次 commit 预期发布的 Skill/version/package/instruction digest。

        Returns:
            ``None``；Catalog snapshot 与 prepared package 完全匹配时正常返回。

        Raises:
            SkillError: 回执、Catalog record 或 package identity 不匹配；调用方随后回滚 publication。

        Example:
            ``_publish_prepared_package`` 后若 Catalog 对 planner 1.0.0 返回同 digest record，本方法通过；刷新却看不到该版本时抛错并进入 rollback。
        """
        self._refresh_catalog()
        receipt = read_install_receipt(target / "package")
        if receipt is None:
            raise SkillError(
                "invalid_install_receipt",
                "Committed package has no install receipt",
            )
        self._verify_catalog_record(target, receipt)
        record = self.catalog.resolve(
            prepared.skill_id,
            prepared.version,
        )
        if (
            record.skill_root != target / "package"
            or record.package_manifest.package_digest != prepared.package_digest
        ):
            raise SkillError(
                "skill_install_catalog_mismatch",
                "Catalog did not publish the newly installed package",
            )

    def _rollback_failed_publication(
        self,
        target: Path,
        cause: Exception,
    ) -> None:
        """在 package rename 后 Catalog refresh/verification 失败时补偿撤回已发布目录并抛稳定 SkillError。

        Args:
            target: 刚发布但未通过验证的 package 目录。
            cause: 原始 receipt/refresh/verification ``Exception``，用于异常链和诊断。

        Returns:
            不返回；总是抛 ``SkillError``，并区分 rollback 成功与补偿失败。

        Example:
            Catalog 拒绝 planner 1.0.0 snapshot 时，以原刷新异常为 cause 调用 rollback；成功补偿后 target 被移回 quarantine，原始未发布 Catalog 状态保持一致。
        """
        rollback = self.quarantine_root / f"rollback-{uuid4().hex}"
        rollback_errors: list[Exception] = []
        try:
            os.replace(target, rollback)
        except OSError as rollback_exc:
            rollback_errors.append(rollback_exc)
        if not rollback_errors:
            try:
                self._refresh_after_rollback()
            except Exception as rollback_exc:
                rollback_errors.append(rollback_exc)
        if not rollback_errors:
            try:
                self._remove_control_tree(rollback)
            except OSError as rollback_exc:
                rollback_errors.append(rollback_exc)
        if rollback_errors:
            detail = "; ".join(str(error) for error in rollback_errors)
            raise SkillError(
                "skill_install_rollback_failed",
                f"Catalog refresh failed ({cause}); rollback failed: {detail}",
            ) from cause
        raise SkillError(
            "skill_install_catalog_failed",
            f"Catalog refresh failed; installation was rolled back: {cause}",
        ) from cause

    def _commit(self, prepared: _PreparedPackage) -> SkillInstallResult:
        """原子发布已准备 package，并把 Catalog refresh/验证纳入补偿事务；相同 ID/version/digest 幂等，相同版本不同内容视为冲突。

        Args:
            prepared: 已隔离、已验证并带 receipt 的 ``_PreparedPackage``；例如 directory source 得到的 ``tests.install/planner@1.0.0``。

        Returns:
            ``SkillInstallResult``；首次发布状态为 ``"installed"``，完全相同内容重试为 ``"already_installed"``，并包含确定身份/digests/install path。

        Raises:
            SkillError: 同版本内容冲突、已安装目录损坏，或 Catalog 发布失败；发布后刷新失败会尝试把目录移回 quarantine 并恢复 Catalog。

        Example:
            对测试 package 首次 ``installer._commit(prepared)`` 返回 ``status="installed"``；重复准备相同 planner 1.0.0 后再 commit 返回 ``"already_installed"``，若 body 变为 ``"Different body."`` 则抛 ``skill_install_conflict`` 且旧 digest 不变。
        """

        target = self._identity_target(
            prepared.namespace,
            prepared.name,
            prepared.version,
        )
        if target.exists():
            return self._resolve_existing_install(target, prepared)

        self._publish_prepared_package(target, prepared)
        try:
            self._verify_published_package(target, prepared)
        except Exception as exc:
            self._rollback_failed_publication(target, exc)

        return self._result(
            "installed",
            prepared,
            install_path=target / "package",
        )

    def install_directory(
        self,
        source: str | Path,
    ) -> SkillInstallResult:
        """安装宿主明确指定的本地目录版本；执行 prepare、身份冲突检查、原子 commit 和 Catalog 验证。

        Args:
            source: 本地 Skill directory 的 ``str | Path``；例如测试写出的 source 目录，包含 namespace ``tests.install``、name ``planner``、version ``1.0.0`` 和 references/guide.md。

        Returns:
            ``SkillInstallResult``；首次成功 ``status="installed"``，同 digest 重复调用 ``"already_installed"``。

        Example:
            第一次 ``installer.install_directory(source)`` 安装 planner 1.0.0 返回安装路径 ``installed/tests.install/planner/1.0.0``；再用同 source 调用，返回相同 package_digest、status ``"already_installed"``，不覆盖 package。
        """

        with self._lock:
            prepared = self._prepare(Path(source), "directory")
            return self._commit(prepared)

    def install_zip(
        self,
        source: str | Path,
    ) -> SkillInstallResult:
        """按 ZIP 专用和 package 通用限制验证并安装宿主明确指定的本地 ZIP。

        Args:
            source: 本地 ZIP archive 的 ``str | Path``；例如 ``_zip_package(source_dir, tmp_path / "planner.zip")`` 生成的 planner 1.0.0 archive。

        Returns:
            ``SkillInstallResult``；成功为 installed 或相同 digest 重复安装时 already_installed。

        Raises:
            SkillError: ZIP 路径逃逸/分隔符混淆、重复大小写路径、symlink、文件目录前缀冲突、压缩比过高或 package 内容无效。

        Example:
            对由 planner directory 打包得到的 ``planner.zip`` 调用 ``installer.install_zip(archive)``，与安装相同 directory 得到相同 package_digest；含 ``../outside`` 的 entry 在发布前拒绝。
        """

        with self._lock:
            prepared = self._prepare(Path(source), "zip")
            return self._commit(prepared)

    def _installed(
        self,
        skill_id: str,
        version: str,
    ) -> tuple[Path, SkillInstallReceipt]:
        """按 ``namespace/name`` 与 version 定位托管 package，读取 receipt 并复验整包内容后返回路径/回执。

        Args:
            skill_id: ``namespace/name`` 格式；例如 ``"tests.install/planner"``。
            version: 精确安装版本；例如 ``"1.0.0"``。

        Returns:
            ``tuple[Path, SkillInstallReceipt]``；路径为已验证 package root，receipt 与该目录身份对应。

        Raises:
            SkillError: identity/version 无效、包不存在、receipt 缺失或内容摘要已变化。

        Example:
            ``installer._installed("tests.install/planner", "1.0.0")`` 返回 planner 1.0.0 package path 和记录其 package digest 的 receipt；改过文件的 package 不会被视为 installed。
        """

        if "/" not in skill_id:
            raise SkillError(
                "invalid_skill_identity",
                "Installed Skill id must be namespace/name",
            )
        namespace, name = skill_id.rsplit("/", 1)
        target = self._identity_target(namespace, name, version)
        receipt = read_install_receipt(target / "package")
        if receipt is None:
            raise SkillError(
                "installed_skill_not_found",
                f"Installed Skill {skill_id}@{version} was not found",
            )
        if receipt.skill_id != skill_id or receipt.version != version:
            raise SkillError(
                "install_receipt_mismatch",
                f"Install receipt does not match {skill_id}@{version}",
            )
        self._validate_installed_package(target / "package", receipt)
        return target, receipt

    def set_enabled(
        self,
        skill_id: str,
        version: str,
        enabled: bool,
    ) -> SkillInstallResult:
        """原子切换已安装版本的持久 enabled 状态并刷新/验证 Catalog；enabled 不代表 Session 已 load。

        Args:
            skill_id: ``namespace/name`` 身份；例如 ``"tests.install/planner"``。
            version: 目标不可变版本；例如 ``"1.0.0"``。
            enabled: 是否由 Catalog 发布该版本；例如 ``False`` 暂停新 Session 选择。

        Returns:
            ``SkillInstallResult``；状态描述本次 enable/disable 操作，并保留该版本 identity。

        Example:
            ``installer.set_enabled("tests.install/planner", "1.0.0", False)`` 返回 disabled；Catalog 不再将该版本作为 enabled 选项，但包目录仍存在，可随后重新启用。若它已在 session active，runtime 将其标记 stale，不从 prompt 中热移除。
        """

        with self._lock:
            target, receipt = self._installed(skill_id, version)
            status = "enabled" if enabled else "disabled"
            if receipt.enabled == enabled:
                status = f"already_{status}"
                return SkillInstallResult(
                    status=status,
                    skill_id=skill_id,
                    version=version,
                    package_digest=receipt.package_digest,
                    instruction_digest=receipt.instruction_digest,
                    install_path=target / "package",
                )

            receipt_path = target / INSTALL_RECEIPT_NAME
            self._write_receipt(
                receipt_path,
                replace(receipt, enabled=enabled),
            )
            try:
                self._refresh_catalog()
                self._verify_catalog_record(
                    target,
                    replace(receipt, enabled=enabled),
                )
            except Exception as exc:
                rollback_errors = []
                try:
                    self._write_receipt(receipt_path, receipt)
                except Exception as rollback_exc:
                    rollback_errors.append(rollback_exc)
                if not rollback_errors:
                    try:
                        self._refresh_after_rollback()
                    except Exception as rollback_exc:
                        rollback_errors.append(rollback_exc)
                if rollback_errors:
                    raise SkillError(
                        "skill_state_rollback_failed",
                        f"Catalog refresh failed ({exc}); receipt rollback failed: "
                        f"{rollback_errors[0]}",
                    ) from exc
                raise SkillError(
                    "skill_state_change_failed",
                    f"Catalog refresh failed; enabled state was rolled back: {exc}",
                ) from exc
            return SkillInstallResult(
                status=status,
                skill_id=skill_id,
                version=version,
                package_digest=receipt.package_digest,
                instruction_digest=receipt.instruction_digest,
                install_path=target / "package",
            )

    def _is_active(self, receipt: SkillInstallReceipt) -> bool:
        """通过附加 SkillRuntime 中的 active Skill 身份三元组判断 receipt 对应版本是否仍被 Session 使用。

        Args:
            receipt: 已安装版本 receipt；例如 planner 1.0.0 且含其当前 package digest 的记录。

        Returns:
            ``bool``；只有 skill_id、version 和 package_digest 同时匹配 active record 时为 ``True``。

        Raises:
            SkillError: 没有附加 SkillRuntime，无法安全确认卸载前的 active 状态。

        Example:
            当 runtime active list 中存在 planner 1.0.0 且 digest 匹配时返回 ``True``，uninstall 会拒绝移动；加载的是 planner 2.0.0 或旧 digest 时，planner 1.0.0 返回 ``False``。
        """

        if self.runtime is None:
            raise SkillError(
                "active_state_unavailable",
                "Uninstall requires an attached SkillRuntime",
            )
        return any(
            active.skill_id == receipt.skill_id
            and active.version == receipt.version
            and active.package_digest == receipt.package_digest
            for active in self.runtime.active_skills
        )

    def uninstall(
        self,
        skill_id: str,
        version: str,
    ) -> SkillInstallResult:
        """把未激活的托管版本移动到可恢复 trash，并更新 tombstone/Catalog；不是永久删除。

        Args:
            skill_id: 被卸载的 ``namespace/name``；例如 ``"tests.install/planner"``。
            version: 被移除的精确版本；例如 ``"1.0.0"``。

        Returns:
            ``SkillInstallResult``，status ``"uninstalled"``，包含用于恢复的 trash_id 和 package identity。

        Raises:
            SkillError: 版本不存在、回执/包损坏，或版本仍在 active session 中。

        Example:
            对未激活的 planner 1.0.0 调用 ``installer.uninstall("tests.install/planner", "1.0.0")`` 后，Catalog 不再解析该版本，SkillInstallResult.trash_id 可传给 ``restore_uninstalled``；若 Skill 仍 active，操作先拒绝，不移动文件。
        """

        with self._lock:
            target, receipt = self._installed(skill_id, version)
            if self._is_active(receipt):
                raise SkillError(
                    "active_skill_uninstall_denied",
                    f"Unload {skill_id}@{version} before uninstalling it",
                )
            trash_id = (
                datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                + "-"
                + uuid4().hex
            )
            trash_dir = (self.trash_root / trash_id).resolve()
            trash_dir.mkdir()
            payload = trash_dir / "payload"
            tombstone = {
                "target_relative": target.relative_to(
                    self.install_root
                ).as_posix(),
                "uninstalled_at": self._utc_now(),
            }
            (trash_dir / "uninstall-record.json").write_text(
                json.dumps(
                    tombstone,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ) + "\n",
                encoding="utf-8",
            )
            try:
                os.replace(target, payload)
                self._refresh_catalog()
            except Exception as exc:
                rollback_errors = []
                if payload.exists():
                    try:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(payload, target)
                    except OSError as rollback_exc:
                        rollback_errors.append(rollback_exc)
                if not rollback_errors:
                    try:
                        self._refresh_after_rollback()
                    except Exception as rollback_exc:
                        rollback_errors.append(rollback_exc)
                if not rollback_errors:
                    self._remove_control_tree(trash_dir)
                if rollback_errors:
                    raise SkillError(
                        "skill_uninstall_rollback_failed",
                        f"Uninstall failed ({exc}); rollback failed: "
                        f"{rollback_errors[0]}",
                    ) from exc
                raise SkillError(
                    "skill_uninstall_failed",
                    f"Uninstall failed and was rolled back: {exc}",
                ) from exc
            return SkillInstallResult(
                status="uninstalled",
                skill_id=skill_id,
                version=version,
                package_digest=receipt.package_digest,
                instruction_digest=receipt.instruction_digest,
                trash_id=trash_id,
            )

    def _prepare_restore(self, trash_id: str) -> _RestorePlan:
        """验证 trash ID/tombstone、payload 路径、receipt、package digest 和目标路径，并在移动前构造 immutable restore plan。

        Args:
            trash_id: 先前成功 uninstall 返回的主机生成 ID；例如 ``uninstall_result.trash_id``。

        Returns:
            ``_RestorePlan``，携带通过 preflight 的 trash dir、payload、原 planner 1.0.0 target 和 receipt。

        Raises:
            SkillError: ID 格式/tombstone/target/receipt/package 内容无效，或目标已被占用。

        Example:
            ``plan = installer._prepare_restore(uninstall_result.trash_id)`` 验证 payload digest 仍与 receipt 相同后返回 plan；如果 trash 中 SKILL.md 被篡改，preflight 失败且不会移动它。
        """
        if not _TRASH_ID_RE.fullmatch(trash_id):
            raise SkillError(
                "invalid_trash_id",
                f"Invalid Installer trash id: {trash_id!r}",
            )
        trash_dir = self._assert_under(
            self.trash_root / trash_id,
            self.trash_root,
        )
        payload = trash_dir / "payload"
        record_path = trash_dir / "uninstall-record.json"
        try:
            tombstone = json.loads(record_path.read_text(encoding="utf-8"))
            relative = tombstone["target_relative"]
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
        ) as exc:
            raise SkillError(
                "invalid_uninstall_record",
                f"Cannot read Installer trash record {trash_id}: {exc}",
            ) from exc
        if not isinstance(relative, str):
            raise SkillError(
                "invalid_uninstall_record",
                f"Installer trash record {trash_id} has no target path",
            )
        target = (self.install_root / Path(relative)).resolve()
        try:
            target.relative_to(self.install_root)
        except ValueError as exc:
            raise SkillError(
                "invalid_uninstall_record",
                "Installer trash record escapes install_root",
            ) from exc
        if target.exists():
            raise SkillError(
                "skill_install_conflict",
                f"Cannot restore because target already exists: {target}",
            )
        receipt = read_install_receipt(payload / "package")
        if receipt is None:
            raise SkillError(
                "invalid_uninstall_record",
                f"Installer trash {trash_id} has no valid package receipt",
            )
        self._validate_installed_package(payload / "package", receipt)
        return _RestorePlan(
            trash_id=trash_id,
            trash_dir=trash_dir,
            payload=payload,
            target=target,
            receipt=receipt,
        )

    def _rollback_restore(
        self,
        plan: _RestorePlan,
        error: Exception,
    ) -> None:
        """恢复发布失败后把已移动 payload 退回 trash、恢复 tombstone/Catalog，并以稳定 SkillError 报告原失败与补偿情况。

        Args:
            plan: preflight 通过的 planner restore ``_RestorePlan``。
            error: rename/catalog refresh/verification 的原始 ``Exception``。

        Returns:
            不返回；始终抛 stable restore ``SkillError``，区分成功补偿和未完成回滚。

        Example:
            planner 1.0.0 已从 trash 移到 install root，但 Catalog verify 失败时，rollback 使用同一 plan 将目录移回 trash；若移动成功，异常明确说明恢复未提交而非丢失 package。
        """
        rollback_errors: list[Exception] = []
        if plan.target.exists():
            try:
                os.replace(plan.target, plan.payload)
            except OSError as rollback_exc:
                rollback_errors.append(rollback_exc)
        if not rollback_errors:
            try:
                self._refresh_after_rollback()
            except Exception as rollback_exc:
                rollback_errors.append(rollback_exc)
        if rollback_errors:
            raise SkillError(
                "skill_restore_rollback_failed",
                f"Restore failed ({error}); rollback failed: "
                f"{rollback_errors[0]}",
            ) from error
        raise SkillError(
            "skill_restore_failed",
            f"Restore failed and was rolled back: {error}",
        ) from error

    def _publish_restore(self, plan: _RestorePlan) -> None:
        """原子移动预检通过的 payload 回 install target，刷新 Catalog 并核对恢复记录；失败则执行恢复补偿。

        Args:
            plan: ``_prepare_restore`` 生成的 validated ``_RestorePlan``；例如 planner 1.0.0 的原目标路径和 receipt。

        Returns:
            ``None``；成功后 package 回到受管 install root 且 Catalog 可解析。

        Raises:
            SkillError: rename/Catalog refresh/verification 失败；异常说明补偿是否完成。

        Example:
            对 planner 1.0.0 的有效 plan 调用 ``installer._publish_restore(plan)`` 后 Catalog resolve 返回恢复的版本；若 Catalog 发布失败，payload 会按补偿逻辑回到 trash。
        """
        plan.target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(plan.payload, plan.target)
            self._refresh_catalog()
            self._verify_catalog_record(plan.target, plan.receipt)
        except Exception as exc:
            self._rollback_restore(plan, exc)

    @staticmethod
    def _restore_result(plan: _RestorePlan) -> SkillInstallResult:
        """在 package 已发布且 Catalog 验证成功后构造 restored 操作结果。

        Args:
            plan: 已提交的 ``_RestorePlan``；其 receipt 标识恢复的 planner 1.0.0，target 是最终版本目录。

        Returns:
            ``SkillInstallResult``，status ``"restored"``，包含 receipt 的 skill/version/digests 和 ``plan.target / "package"`` install path。

        Example:
            ``_restore_result(plan)`` 对 planner 1.0.0 返回 ``status="restored"`` 与已验证的 package 路径，供调用方再查询 Catalog。
        """
        return SkillInstallResult(
            status="restored",
            skill_id=plan.receipt.skill_id,
            version=plan.receipt.version,
            package_digest=plan.receipt.package_digest,
            instruction_digest=plan.receipt.instruction_digest,
            install_path=plan.target / "package",
        )

    def restore_uninstalled(self, trash_id: str) -> SkillInstallResult:
        """按 validate → publish → result 阶段恢复一个先前 uninstall 的 package。

        Args:
            trash_id: 先前 ``uninstall`` 返回的 trash entry ID；例如 ``uninstall_result.trash_id``。

        Returns:
            ``SkillInstallResult``，status ``"restored"``，包含 planner 1.0.0 identity、package digests 和 install path。

        Raises:
            SkillError: trash preflight、目录发布、Catalog 验证或补偿失败。

        Example:
            ``restored = installer.restore_uninstalled(uninstalled.trash_id)`` 后 ``restored.status == "restored"``，且 ``catalog.resolve("tests.install/planner", "1.0.0")`` 指向恢复的 install path。
        """
        with self._lock:
            plan = self._prepare_restore(trash_id)
            self._publish_restore(plan)
            self._remove_control_tree(plan.trash_dir)
            return self._restore_result(plan)
