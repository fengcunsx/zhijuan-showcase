"""Data contracts for local Skill packages, installation, and activation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class SkillError(ValueError):
    """Represent a Skill-domain failure with a stable machine-readable code.

    The message is for people; callers should branch on ``code`` rather than parse
    message wording. A missing installed planner version raises the concrete error
    shown below.

    Args:
        code: Stable error identifier. Shape: one snake-case string; example:
            ``code="skill_not_found"`` when Catalog cannot resolve the installed
            ``tests.install/planner@1.0.0`` version.
        message: Human-readable explanation. Shape: one sentence naming the failed
            operation; example: ``message="Skill tests.install/planner@1.0.0 was not found"``.

    Example:
        ``SkillError("skill_not_found", "Skill tests.install/planner@1.0.0 was not found")``
    """

    def __init__(self, code: str, message: str):
        """Store the stable code and human-readable message on the exception.

        Args:
            code: Stable Skill error code. Shape: one snake-case string; example,
                the catalog lookup for the removed planner version uses
                ``code="skill_not_found"``.
            message: Explanation suitable for a caller or log. Shape: one sentence;
                example: ``message="Skill tests.install/planner@1.0.0 was not found"``.

        Returns:
            None. The instance is initialized as a ``ValueError`` and exposes both
            ``code`` and ``message``.

        Example:
            ``error = SkillError("skill_not_found", "Skill tests.install/planner@1.0.0 was not found")``
        """

        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict:
        """Serialize a Skill failure for a Tool or host API response.

        Returns:
            A JSON-compatible mapping with ``status="failed"``, the stable code under
            ``error_code``, and the original human-readable message. For a failed
            lookup of ``tests.install/planner@1.0.0``, the mapping is
            ``{"status": "failed", "error_code": "skill_not_found", "message": "Skill tests.install/planner@1.0.0 was not found"}``.

        Example:
            ``SkillError("skill_not_found", "Skill tests.install/planner@1.0.0 was not found").to_dict()``
        """

        return {
            "status": "failed",
            "error_code": self.code,
            "message": self.message,
        }


@dataclass(frozen=True)
class CatalogDiagnostic:
    """Describe one Skill entry that an isolated Catalog scan rejected.

    A diagnostic stays outside the published ActiveSkill set and explains why its
    ``SKILL.md`` did not enter the catalog snapshot.

    Args:
        path: Path to the rejected entry file. Shape: a ``Path`` to ``SKILL.md``;
            example: ``path=Path("project/skills/planner/SKILL.md")``.
        error_code: Stable parser or package error code. Shape: one snake-case
            string; example: ``error_code="invalid_manifest"``.
        message: Human-readable reason for the rejection. Shape: one sentence;
            example: ``message="Skill manifest is missing required field 'version'"``.

    Example:
        ``CatalogDiagnostic(Path("project/skills/planner/SKILL.md"), "invalid_manifest", "Skill manifest is missing required field 'version'")``
    """

    path: Path
    error_code: str
    message: str

    def to_dict(self) -> dict:
        """Return the JSON-compatible diagnostic included in Catalog status output.

        Returns:
            A mapping with the path converted to a string and the original error code
            and message. A rejected planner entry is represented as
            ``{"path": "project/skills/planner/SKILL.md", "error_code": "invalid_manifest", "message": "Skill manifest is missing required field 'version'"}``.

        Example:
            ``CatalogDiagnostic(Path("project/skills/planner/SKILL.md"), "invalid_manifest", "Skill manifest is missing required field 'version'").to_dict()``
        """

        return {
            "path": str(self.path),
            "error_code": self.error_code,
            "message": self.message,
        }


@dataclass(frozen=True)
class SkillResource:
    """Declare a read-only text file that a Skill may expose by stable ID.

    The relative path is resolved within the package root, and the runtime applies
    the smaller of this declaration's byte limit and its host limit.

    Args:
        id: Stable identifier used by the Skill resource Tool. Shape: one
            package-local name; example: ``id="plot-guide"``.
        path: Portable path relative to the package root. Shape: normalized
            forward-slash path; example: ``path="references/guide.md"``.
        media_type: Text media type for the resource reader. Shape: a ``text/*``
            string; example: ``media_type="text/markdown"``.
        max_bytes: Skill-declared upper bound for this resource. Shape: positive
            byte count; example: ``max_bytes=32768`` for a short writing guide.

    Example:
        ``SkillResource(id="plot-guide", path="references/guide.md", media_type="text/markdown", max_bytes=32768)``
    """

    id: str
    path: str
    media_type: str = "text/plain"
    max_bytes: int = 256 * 1024


@dataclass(frozen=True)
class ScriptEntrypoint:
    """Declare a package script and the effects the host must authorize.

    This is metadata only: it does not execute the script or grant the listed
    capabilities. The runtime intersects the declaration with available backends
    and the Agent profile before registering a Tool.

    Args:
        id: Stable script ID within the package. Shape: one package-local name;
            example: ``id="echo"``.
        path: Python entrypoint relative to the package root. Shape: a normalized
            path under ``scripts/``; example: ``path="scripts/echo.py"``.
        runtime: Requested script runtime. Shape: currently ``"python"``;
            example: ``runtime="python"``.
        description: Tool description shown to the model. Shape: one sentence;
            example: ``description="Echo the text supplied to the story helper"``.
        args_schema: JSON Schema object used to validate input. Shape: object
            schema; example: ``args_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}``.
        output_schema: Optional JSON Schema used to validate output. Shape: an
            object schema or ``None``; example: ``output_schema={"type": "object", "properties": {"text": {"type": "string"}}}``.
        possible_effects: Declared effect names, not observed effects. Shape: a
            frozen set; example: ``possible_effects=frozenset({"execute"})``.
        filesystem_read: Declared readable path patterns. Shape: tuple of
            package/workspace path patterns; example: ``filesystem_read=("references/*.md",)``.
        filesystem_write: Declared writable path patterns. Shape: tuple of
            path patterns; example: ``filesystem_write=("drafts/*.md",)``.
        network: Whether the script requests network access. Shape: boolean;
            example: ``network=False`` for the local echo helper.
        subprocess: Whether the script requests child processes. Shape: boolean;
            example: ``subprocess=False`` for the local echo helper.
        environment: Names of explicitly requested environment variables. Shape:
            tuple of names; example: ``environment=("LANG",)``.
        timeout_ms: Wall-clock execution limit. Shape: positive milliseconds;
            example: ``timeout_ms=2000`` for a small echo operation.
        memory_mb: Memory limit for a killable sandbox. Shape: positive MiB;
            example: ``memory_mb=128``.
        output_bytes: Combined stdout/stderr cap. Shape: positive byte count;
            example: ``output_bytes=16384`` for a short text result.
        reversibility: Declared rollback classification. Shape: policy string;
            example: ``reversibility="not_applicable"`` for a read-only echo.
        idempotency: Declared retry classification. Shape: policy string;
            example: ``idempotency="idempotent"`` when repeated input only repeats the same echo.

    Example:
        ``ScriptEntrypoint(id="echo", path="scripts/echo.py", runtime="python", description="Echo the text supplied to the story helper", args_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})``
    """

    id: str
    path: str
    runtime: str
    description: str
    args_schema: dict[str, Any]
    output_schema: dict[str, Any] | None = None
    possible_effects: frozenset[str] = frozenset({"execute"})
    filesystem_read: tuple[str, ...] = ()
    filesystem_write: tuple[str, ...] = ()
    network: bool = False
    subprocess: bool = False
    environment: tuple[str, ...] = ()
    timeout_ms: int = 10_000
    memory_mb: int = 256
    output_bytes: int = 1_048_576
    reversibility: str = "unknown"
    idempotency: str = "unknown"


@dataclass(frozen=True)
class SkillManifest:
    """Hold the static identity and requested features parsed from ``SKILL.md``.

    A manifest records what the package declares; it does not prove that the
    package is installed, enabled, loaded into a prompt, or authorized to execute.

    Args:
        name: Short Skill name. Shape: package identifier; example:
            ``name="planner"``.
        namespace: Owner namespace used to avoid identity collisions. Shape:
            dotted namespace; example: ``namespace="tests.install"``.
        version: Explicit package version. Shape: semantic version string;
            example: ``version="1.0.0"``.
        description: Catalog summary. Shape: one sentence; example:
            ``description="Plan the next chapter before drafting."``.
        requested_capabilities: Capabilities declared by the package. Shape: tuple
            of canonical IDs; example: ``requested_capabilities=("notes.read", "notes.write")``.
        resources: Declared package-local text resources. Shape: tuple of
            ``SkillResource`` records; example:
            ``resources=(SkillResource("plot-guide", "references/guide.md", "text/markdown"),)``.
        scripts: Declared scripts, whether or not the host can register them.
            Shape: tuple of ``ScriptEntrypoint`` records; example:
            ``scripts=(echo_entrypoint,)``.
        synthetic_identity: Whether a legacy parser synthesized the package
            identity. Shape: boolean; example: ``synthetic_identity=False`` for an
            installable package with explicit namespace and version.
        extra: Unrecognized frontmatter preserved for compatibility. Shape: a
            mapping of YAML keys to parsed values; example:
            ``extra={"audience": "chapter editors"}``.

    Example:
        ``manifest = SkillManifest(name="planner", namespace="tests.install", version="1.0.0", description="Plan the next chapter before drafting", requested_capabilities=("notes.read", "notes.write"))``
    """

    name: str
    namespace: str
    version: str
    description: str
    requested_capabilities: tuple[str, ...] = ()
    resources: tuple[SkillResource, ...] = ()
    scripts: tuple[ScriptEntrypoint, ...] = ()
    synthetic_identity: bool = False
    extra: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def skill_id(self) -> str:
        """Return the stable identity shared by Catalog lookup and Skill tools.

        Returns:
            Namespace and name joined by one slash. The fixture manifest for the
            installed planner returns ``"tests.install/planner"``.

        Example:
            ``SkillManifest(name="planner", namespace="tests.install", version="1.0.0", description="Plan the next chapter").skill_id``
        """

        return f"{self.namespace}/{self.name}"

    @property
    def declared_script_count(self) -> int:
        """Count scripts declared in frontmatter, including scripts the host cannot run.

        Returns:
            The number of ``ScriptEntrypoint`` declarations. A package declaring one
            ``scripts/echo.py`` entry returns ``1`` even if no eligible executor is
            configured.

        Example:
            ``manifest.declared_script_count``  # 1 when the manifest declares echo_entrypoint
        """

        return len(self.scripts)


@dataclass(frozen=True)
class SkillRecord:
    """Represent one package version in an immutable Catalog snapshot.

    The record combines parsed metadata with resolved package paths and a digest
    manifest. It is not session state; loading it creates an ``ActiveSkill``.

    Args:
        manifest: Parsed static package metadata. Shape: ``SkillManifest``;
            example: ``manifest=manifest`` where the fixture identity is
            ``tests.install/planner@1.0.0``.
        catalog_root: Root whose scan discovered the package. Shape: ``Path``;
            example: ``catalog_root=Path("project/skills")``.
        skill_root: Package directory. Shape: ``Path`` containing ``SKILL.md``;
            example: ``skill_root=Path("project/skills/planner")``.
        skill_file: Root manifest file. Shape: path ending in ``SKILL.md``;
            example: ``skill_file=Path("project/skills/planner/SKILL.md")``.
        package_manifest: Content-addressed inventory for the package. Shape:
            ``SkillPackageManifest``; example: ``package_manifest=package_manifest``
            after scanning ``SKILL.md`` and ``references/guide.md``.
        trust_level: Catalog origin classification. Shape: trust label;
            example: ``trust_level="installed"`` for an installer-managed package.
        enabled: Whether the install receipt allows activation. Shape: boolean;
            example: ``enabled=True`` for the newly installed planner.

    Example:
        ``record = catalog.resolve("tests.install/planner", "1.0.0")``
    """

    manifest: SkillManifest
    catalog_root: Path
    skill_root: Path
    skill_file: Path
    package_manifest: "SkillPackageManifest"
    trust_level: str = "project"
    enabled: bool = True

    @property
    def skill_id(self) -> str:
        """Return this record's canonical package identity from its manifest.

        Returns:
            The ``namespace/name`` identity used by ``SkillCatalog.resolve`` and
            runtime load calls; the fixture record returns
            ``"tests.install/planner"``.

        Example:
            ``catalog.resolve("tests.install/planner", "1.0.0").skill_id``
        """

        return self.manifest.skill_id


@dataclass(frozen=True)
class SkillDocument:
    """Pair a Catalog record with the validated instruction text for loading.

    Unlike ``SkillRecord``, this value contains the instruction body and its digest;
    package scanning and identity checks happen before the document is published.

    Args:
        record: Catalog record whose package was revalidated. Shape:
            ``SkillRecord`` for one exact version; example:
            ``record=catalog.resolve("tests.install/planner", "1.0.0")``.
        instructions: UTF-8 instruction body read from ``SKILL.md``. Shape: text;
            example: ``instructions="Use the installed planner."``.
        package_manifest: Validated inventory for every package file. Shape:
            ``SkillPackageManifest``; example:
            ``package_manifest=record.package_manifest`` for the planner fixture.
        instruction_digest: Digest binding this exact body to its package identity.
            Shape: digest string produced by the package loader; example:
            ``instruction_digest=loaded_digest``.

    Example:
        ``document = load_skill_document(catalog.resolve("tests.install/planner", "1.0.0"))``
    """

    record: SkillRecord
    instructions: str
    instruction_digest: str
    package_manifest: "SkillPackageManifest"

    @property
    def package_digest(self) -> str:
        """Expose the package digest carried by the validated package manifest.

        Returns:
            The package-wide digest, which changes when a file path or file content
            changes. For the planner package it is the same value as
            ``document.record.package_manifest.package_digest``.

        Example:
            ``document.package_digest == document.record.package_manifest.package_digest``
        """

        return self.package_manifest.package_digest


@dataclass(frozen=True)
class PackageFile:
    """Describe one normalized file included in a Skill package digest.

    Args:
        path: Normalized path relative to the package root. Shape: forward-slash
            relative path; example: ``path="references/guide.md"`` for the
            installer's fixture guide.
        size: File length in bytes. Shape: non-negative integer; example:
            ``size=len("guide\\n".encode("utf-8"))`` for the six-byte fixture
            guide content.
        sha256: Content hash with the package format prefix. Shape: generated
            digest string; example:
            ``sha256=package_manifest.file("references/guide.md").sha256`` uses
            the digest computed for that fixture file.

    Example:
        ``guide_file = package_manifest.file("references/guide.md")``
    """

    path: str
    size: int
    sha256: str

    def to_dict(self) -> dict:
        """Serialize this package entry for the stable package-manifest format.

        Returns:
            A mapping containing the normalized path, byte size, and digest. For the
            fixture guide, the path is ``"references/guide.md"`` and the size is 6;
            the hash is the computed SHA-256 value, not a caller-supplied label.

        Example:
            ``package_manifest.file("references/guide.md").to_dict()``
        """

        return {
            "path": self.path,
            "size": self.size,
            "sha256": self.sha256,
        }

@dataclass(frozen=True)
class SkillPackageManifest:
    """Summarize every package file and bind the inventory to one digest.

    The file tuple is sorted by normalized relative path so filesystem traversal
    order and modification times do not change the result.

    Args:
        format_version: Package-manifest schema version. Shape: version string;
            example: ``format_version="1"``.
        files: Sorted package file entries. Shape: tuple of ``PackageFile``;
            example: ``files=(skill_file, guide_file)`` for ``SKILL.md`` and
            ``references/guide.md``.
        total_size: Sum of included file sizes. Shape: non-negative byte count;
            example: ``total_size=package_manifest.total_size`` reuses the builder's
            byte total for the fixture package.
        package_digest: Digest over the normalized inventory. Shape: generated
            digest string; example: ``package_digest=package_manifest.package_digest``.

    Example:
        ``package_manifest = build_package_manifest(Path("source"))``  # contains SKILL.md and references/guide.md
    """

    format_version: str
    files: tuple[PackageFile, ...]
    total_size: int
    package_digest: str

    def file(self, path: str) -> PackageFile | None:
        """Find the package entry for one normalized relative path.

        Args:
            path: Exact package-relative path to look up. Shape: normalized path;
                example: ``path="references/guide.md"``.

        Returns:
            The matching ``PackageFile`` or ``None`` when the path is absent. In the
            installer fixture, looking up ``"references/guide.md"`` returns its six-
            byte file record; looking up ``"references/missing.md"`` returns ``None``.

        Example:
            ``guide = manifest.file("references/guide.md")``
        """

        return next((item for item in self.files if item.path == path), None)

    def to_dict(self) -> dict:
        """Return a deterministic JSON-compatible package summary for audits and APIs.

        Returns:
            A mapping with ``format_version``, serialized ``files``, ``file_count``,
            ``total_size``, and ``package_digest``. The two-file planner fixture has
            ``file_count == 2`` and includes both ``SKILL.md`` and
            ``references/guide.md`` in ``files``.

        Example:
            ``summary = manifest.to_dict(); assert summary["file_count"] == 2``
        """

        return {
            "format_version": self.format_version,
            "files": [item.to_dict() for item in self.files],
            "file_count": len(self.files),
            "total_size": self.total_size,
            "package_digest": self.package_digest,
        }

@dataclass(frozen=True)
class SkillInstallReceipt:
    """Record the installer-owned identity and state beside an installed package.

    The receipt is written as ``install-record.json``; source package manifests
    must not provide that reserved file themselves.

    Args:
        format_version: Receipt schema version. Shape: version string; example:
            ``format_version="1"``.
        skill_id: Canonical package identity. Shape: ``namespace/name``;
            example: ``skill_id="tests.install/planner"``.
        version: Installed package version. Shape: version string; example:
            ``version="1.0.0"``.
        package_digest: Digest of all installed package files. Shape: generated
            digest string; example: ``package_digest=installed.package_digest``.
        instruction_digest: Digest of the exact ``SKILL.md`` body. Shape:
            generated digest string; example:
            ``instruction_digest=installed.instruction_digest``.
        source_kind: How the package entered the installer. Shape: supported
            source label; example: ``source_kind="directory"`` for
            ``install_directory(source)``.
        installed_at: UTC timestamp assigned by the installer. Shape: ISO-8601
            timestamp string; example: ``installed_at=receipt_time``.
        enabled: Whether Catalog may activate the package. Shape: boolean;
            example: ``enabled=True`` immediately after install.

    Example:
        ``receipt = read_install_receipt(installed.install_path)``
    """

    format_version: str
    skill_id: str
    version: str
    package_digest: str
    instruction_digest: str
    source_kind: str
    installed_at: str
    enabled: bool = True

    def to_dict(self) -> dict:
        """Serialize the receipt fields written to ``install-record.json``.

        Returns:
            A JSON-compatible mapping containing the schema version, exact Skill
            identity/version, both digests, source kind, UTC installation time, and
            enabled flag. For the installed fixture, ``skill_id`` is
            ``"tests.install/planner"``, ``version`` is ``"1.0.0"``, and
            ``source_kind`` is ``"directory"``.

        Example:
            ``receipt.to_dict()["enabled"] is True``
        """

        return {
            "format_version": self.format_version,
            "skill_id": self.skill_id,
            "version": self.version,
            "package_digest": self.package_digest,
            "instruction_digest": self.instruction_digest,
            "source_kind": self.source_kind,
            "installed_at": self.installed_at,
            "enabled": self.enabled,
        }


@dataclass(frozen=True)
class SkillInstallResult:
    """Report the outcome and package identity of one installer operation.

    Args:
        status: Operation outcome such as ``installed``, ``already_installed``,
            ``uninstalled``, or ``restored``. Shape: one lifecycle status string;
            example: ``status="installed"`` after the first directory install.
        skill_id: Canonical package identity. Shape: ``namespace/name``;
            example: ``skill_id="tests.install/planner"``.
        version: Affected package version. Shape: version string; example:
            ``version="1.0.0"``.
        package_digest: Digest of the affected package. Shape: generated digest;
            example: ``package_digest=installed.package_digest``.
        instruction_digest: Digest of its instruction body. Shape: generated
            digest; example: ``instruction_digest=installed.instruction_digest``.
        install_path: Installed package directory when the operation leaves a
            package installed. Shape: ``Path`` or ``None``; example:
            ``install_path=Path("installed/tests.install/planner/1.0.0/package")``
            for an installation result.
        trash_id: Quarantine identity for an uninstall result. Shape: string or
            ``None``; example: ``trash_id=uninstalled.trash_id`` after
            ``uninstall("tests.install/planner", "1.0.0")``.

    Example:
        ``installed = installer.install_directory(source); installed.status == "installed"``
    """

    status: str
    skill_id: str
    version: str
    package_digest: str
    instruction_digest: str
    install_path: Path | None = None
    trash_id: str | None = None

    def to_dict(self) -> dict:
        """Serialize the install operation result, omitting fields that do not apply.

        Returns:
            A JSON-compatible mapping with status, Skill identity/version, and both
            digests. ``install_path`` appears only when present, and ``trash_id`` only
            for an uninstall result. A first planner install includes
            ``{"status": "installed", "skill_id": "tests.install/planner", "version": "1.0.0", "package_digest": installed.package_digest, "instruction_digest": installed.instruction_digest, "install_path": str(installed.install_path)}``.

        Example:
            ``payload = installed.to_dict(); assert payload["install_path"] == str(installed.install_path)``
        """

        value = {
            "status": self.status,
            "skill_id": self.skill_id,
            "version": self.version,
            "package_digest": self.package_digest,
            "instruction_digest": self.instruction_digest,
        }
        if self.install_path is not None:
            value["install_path"] = str(self.install_path)
        if self.trash_id is not None:
            value["trash_id"] = self.trash_id
        return value


@dataclass(frozen=True)
class ActiveSkill:
    """Represent a Skill currently attached to one Agent session.

    This is live session state, unlike a Catalog record or serializable load
    result. A stale active Skill keeps its instruction block visible but cannot
    continue using revoked package resources or scripts.

    Args:
        skill_id: Canonical package identity. Shape: ``namespace/name``;
            example: ``skill_id="tests.install/planner"``.
        name: Short Skill name from the manifest. Shape: one name; example:
            ``name="planner"``.
        version: Exact active version. Shape: version string; example:
            ``version="1.0.0"``.
        instruction_digest: Digest of the instruction text in the prompt. Shape:
            generated digest string; example: ``instruction_digest=document.instruction_digest``.
        package_digest: Digest of the package currently bound to this session.
            Shape: generated digest string; example:
            ``package_digest=document.package_digest``.
        instruction_block_id: ContextManager ID used to remove the prompt block on
            unload. Shape: stable block ID; example:
            ``instruction_block_id=active.instruction_block_id``.
        enabled_capabilities: Authorized capabilities contributed by this Skill.
            Shape: tuple of capability IDs; example:
            ``enabled_capabilities=("notes.write",)``.
        denied_capabilities: Requested capabilities rejected by profile policy.
            Shape: tuple of capability IDs; example:
            ``denied_capabilities=("notes.delete", "skill.script.execute")``.
        unavailable_capabilities: Requested IDs with no registered implementation.
            Shape: tuple of capability IDs; example:
            ``unavailable_capabilities=("missing.external.tool",)``.
        requested_extensible_capabilities: Extensible capability requests
            contributed to ToolRuntime. Shape: tuple of IDs; example:
            ``requested_extensible_capabilities=("notes.task",)``.
        load_order: Session activation order. Shape: non-negative integer;
            example: ``load_order=0`` for the first loaded Skill.
        resource_ids: Declared resources currently exposed by ID. Shape: tuple of
            resource IDs; example: ``resource_ids=("plot-guide",)``.
        script_capability_ids: Script capabilities currently registered. Shape:
            tuple of capability IDs; example: ``script_capability_ids=()`` when no
            eligible script backend is available.
        stale: Whether current catalog validation invalidated the active package.
            Shape: boolean; example: ``stale=True`` after disabling the installed
            version.
        stale_reason: Stable reason for the stale state. Shape: reason string or
            empty string; example: ``stale_reason="skill_disabled"``.

    Example:
        ``active = runtime.active_skills[0]  # tests.install/planner after load_skill``
    """

    skill_id: str
    name: str
    version: str
    instruction_digest: str
    package_digest: str
    instruction_block_id: str
    enabled_capabilities: tuple[str, ...]
    denied_capabilities: tuple[str, ...]
    unavailable_capabilities: tuple[str, ...]
    requested_extensible_capabilities: tuple[str, ...]
    load_order: int
    resource_ids: tuple[str, ...] = ()
    script_capability_ids: tuple[str, ...] = ()
    stale: bool = False
    stale_reason: str = ""


@dataclass(frozen=True)
class SkillLoadResult:
    """Return the public outcome of loading, reloading, or unloading a Skill.

    The result is safe to serialize; it does not contain the live context-block
    handle used by ``ActiveSkill``.

    Args:
        status: Lifecycle outcome, including ``loaded``, ``degraded``,
            ``already_loaded``, or ``unloaded``. Shape: one status string;
            example: ``status="degraded"`` when planner instructions load but a
            declared script has no eligible executor.
        skill_id: Canonical package identity. Shape: ``namespace/name``;
            example: ``skill_id="project.story/planner"``.
        version: Exact version used for the operation. Shape: version string;
            example: ``version="1.0.0"``.
        instruction_digest: Digest of the instruction body. Shape: generated
            digest string; example: ``instruction_digest=active.instruction_digest``.
        package_digest: Digest of the validated package files. Shape: generated
            digest string; example: ``package_digest=active.package_digest``.
        prompt_loaded: Whether the instruction block remains in ContextManager
            after the operation. Shape: boolean; example: ``prompt_loaded=True``
            after load, and ``False`` after unload.
        enabled_capabilities: Requested capabilities accepted by the profile.
            Shape: tuple of IDs; example: ``enabled_capabilities=("notes.write",)``.
        denied_capabilities: Requested capabilities denied by profile policy.
            Shape: tuple of IDs; example:
            ``denied_capabilities=("notes.delete", "skill.script.execute")``.
        unavailable_capabilities: Requested capabilities without an available
            implementation. Shape: tuple of IDs; example:
            ``unavailable_capabilities=("missing.external.tool",)``.
        warnings: Non-fatal reasons that made a load degraded. Shape: tuple of
            messages; example: ``warnings=("1 declared script(s) were not registered because no eligible backend and Agent authorization combination was available",)``.
        stale: Whether the result describes an invalidated active package. Shape:
            boolean; example: ``stale=True`` after its installed version is
            disabled while the prompt block remains present.

    Example:
        ``result = runtime.load_skill("project.story/planner"); result.status == "degraded"``
    """

    status: str
    skill_id: str
    version: str
    instruction_digest: str
    package_digest: str
    prompt_loaded: bool
    enabled_capabilities: tuple[str, ...] = ()
    denied_capabilities: tuple[str, ...] = ()
    unavailable_capabilities: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    stale: bool = False

    def to_dict(self) -> dict:
        """Serialize the load outcome for ToolResult and host API payloads.

        Returns:
            A JSON-compatible mapping with lifecycle status, exact package identity,
            digests, prompt state, capability outcome lists, warnings, and stale flag.
            The tested planner load returns ``status="degraded"``,
            ``skill_id="project.story/planner"``, ``prompt_loaded=True``, and
            ``enabled_capabilities=["notes.write"]``; tuple fields are converted to
            lists.

        Example:
            ``payload = result.to_dict(); assert payload["prompt_loaded"] is True``
        """

        return {
            "status": self.status,
            "skill_id": self.skill_id,
            "version": self.version,
            "instruction_digest": self.instruction_digest,
            "package_digest": self.package_digest,
            "prompt_loaded": self.prompt_loaded,
            "enabled_capabilities": list(self.enabled_capabilities),
            "denied_capabilities": list(self.denied_capabilities),
            "unavailable_capabilities": list(self.unavailable_capabilities),
            "warnings": list(self.warnings),
            "stale": self.stale,
        }
