"""SKILL.md 的严格、无代码执行解析器。

解析阶段只产生声明性数据；即使 manifest 声明了脚本，也不会 import 或运行
package 内容。所有路径、权限和限额字段在进入 Catalog 前规范化。
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from agent.skills.models import (
    ScriptEntrypoint,
    SkillDocument,
    SkillError,
    SkillManifest,
    SkillPackageManifest,
    SkillRecord,
    SkillResource,
)
from agent.skills.package import (
    PackageLimits,
    build_package_manifest,
    instruction_digest_from_manifest,
    normalize_package_path,
    read_install_receipt,
)
from agent.tools import EFFECTS, REVERSIBILITIES


_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_ENVIRONMENT_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_RESOURCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_KNOWN_FIELDS = frozenset({
    "name",
    "namespace",
    "version",
    "description",
    "allowed_tools",
    "allowed-tools",
    "compatibility",
    "resources",
    "scripts",
    "dependencies",
})

def _ensure_within(path: Path, root: Path) -> None:
    """Require a resolved Skill path to remain under its configured Catalog root.

    Args:
        path: Resolved file or directory path to check. Shape: absolute ``Path``;
            example: ``path=Path("project/skills/planner/SKILL.md").resolve()``.
        root: Resolved Catalog root. Shape: absolute ``Path``; example:
            ``root=Path("project/skills").resolve()``.

    Raises:
        SkillError: ``path_escape`` when the resolved manifest lies outside the
            root; for example, a sibling ``private/SKILL.md`` cannot be scanned
            through the ``project/skills`` root.

    Returns:
        None when the path is contained.

    Example:
        ``_ensure_within(Path("project/skills/planner/SKILL.md").resolve(), Path("project/skills").resolve())``
    """

    try:
        path.relative_to(root)
    except ValueError as exc:
        raise SkillError(
            "path_escape",
            f"Skill path {path} escapes catalog root {root}",
        ) from exc


def _load_yaml(header: str, skill_file: Path) -> dict[str, Any]:
    """Parse one bounded frontmatter string with PyYAML's safe loader.

    Args:
        header: YAML text between the opening and closing delimiters. Shape: text;
            example: ``header="name: planner\\nnamespace: project.story\\nversion: 1.0.0\\ndescription: planner description\\n"``.
        skill_file: Manifest path included in parse errors. Shape: path ending in
            ``SKILL.md``; example: ``skill_file=Path("skills/planner/SKILL.md")``.

    Returns:
        Ordinary mapping of the declared frontmatter keys and parsed values; for
        the example above it has ``name="planner"`` and ``version="1.0.0"``.

    Raises:
        SkillError: ``invalid_skill_manifest`` when YAML is malformed or the
            top-level YAML value is not a mapping.

    Example:
        ``data = _load_yaml(header, Path("skills/planner/SKILL.md"))``
    """

    try:
        value = yaml.safe_load(header) or {}
    except yaml.YAMLError as exc:
        raise SkillError(
            "invalid_skill_manifest",
            f"Invalid YAML frontmatter in {skill_file}: {exc}",
        ) from exc
    if not isinstance(value, Mapping):
        raise SkillError(
            "invalid_skill_manifest",
            f"Frontmatter in {skill_file} must be a YAML object",
        )
    return dict(value)


def _frontmatter_from_stream(
    skill_file: Path,
    *,
    max_header_chars: int,
) -> dict[str, Any]:
    """Read only the bounded YAML header during Catalog metadata scanning.

    The instruction body is deliberately left unread here; activation later reads
    and verifies the complete document.

    Args:
        skill_file: ``SKILL.md`` to scan. Shape: readable UTF-8 ``Path``;
            example: ``skill_file=Path("skills/planner/SKILL.md")``.
        max_header_chars: Maximum number of frontmatter characters admitted.
            Shape: positive integer; example: ``max_header_chars=64000`` for the
            default Catalog metadata limit.

    Returns:
        Mapping containing the planner fields ``name``, ``namespace``,
        ``version``, and ``description`` without loading its instruction body.

    Raises:
        SkillError: For unreadable/invalid UTF-8 files, missing delimiters,
            malformed YAML, or a header exceeding the configured cap.

    Example:
        ``metadata = _frontmatter_from_stream(Path("skills/planner/SKILL.md"), max_header_chars=64000)``
    """

    try:
        stream = skill_file.open("r", encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise SkillError(
            "skill_read_error",
            f"Cannot read {skill_file}: {exc}",
        ) from exc

    try:
        with stream:
            if stream.readline().strip() != "---":
                raise SkillError(
                    "invalid_skill_manifest",
                    f"{skill_file} must begin with YAML frontmatter",
                )
            lines: list[str] = []
            size = 0
            for line in stream:
                if line.strip() == "---":
                    return _load_yaml("".join(lines), skill_file)
                size += len(line)
                if size > max_header_chars:
                    raise SkillError(
                        "skill_metadata_too_large",
                        f"Frontmatter in {skill_file} exceeds "
                        f"{max_header_chars} characters",
                    )
                lines.append(line)
    except UnicodeError as exc:
        raise SkillError(
            "skill_read_error",
            f"{skill_file} is not valid UTF-8 text",
        ) from exc
    raise SkillError(
        "invalid_skill_manifest",
        f"{skill_file} has no closing frontmatter delimiter",
    )


def _normalize_capabilities(value: Any, skill_file: Path) -> tuple[str, ...]:
    """Normalize legacy text or list capability declarations and remove duplicates.

    Args:
        value: Parsed ``allowed_tools`` / ``allowed-tools`` value. Shape: string,
            list of strings, or ``None``; example:
            ``value=["notes.write", "notes.delete", "notes.write"]``.
        skill_file: Source manifest path for validation errors. Shape: ``Path``;
            example: ``skill_file=Path("skills/planner/SKILL.md")``.

    Returns:
        Tuple of unique capability IDs in first-declaration order. The example
        becomes ``("notes.write", "notes.delete")``.

    Raises:
        SkillError: If the value is neither text/list nor a list of non-empty
            strings.

    Example:
        ``_normalize_capabilities(["notes.write", "notes.delete", "notes.write"], Path("skills/planner/SKILL.md"))``
    """

    if value is None:
        return ()
    if isinstance(value, str):
        values = value.replace(",", " ").split()
    elif isinstance(value, list):
        values = value
    else:
        raise SkillError(
            "invalid_skill_manifest",
            f"allowed_tools in {skill_file} must be text or a list",
        )
    if any(not isinstance(item, str) or not item.strip() for item in values):
        raise SkillError(
            "invalid_skill_manifest",
            f"allowed_tools in {skill_file} contains a non-text or empty value",
        )
    return tuple(dict.fromkeys(item.strip() for item in values))


def _declared_package_path(value: Any, field: str, skill_file: Path) -> str:
    """Validate a manifest-declared path and normalize it as a portable package path.

    Args:
        value: Untrusted path value from a resource or script declaration. Shape:
            non-empty relative string; example:
            ``value="references/guide.md"``.
        field: Manifest field name used in diagnostics. Shape: path-like field
            label; example: ``field="resources[0].path"``.
        skill_file: Manifest path used in diagnostics. Shape: ``Path``;
            example: ``skill_file=Path("secure-helper/SKILL.md")``.

    Returns:
        Normalized forward-slash package path; the example remains
        ``"references/guide.md"``.

    Raises:
        SkillError: ``invalid_skill_manifest`` for empty, absolute, drive-qualified,
            backslash, traversal, or otherwise invalid package paths.

    Example:
        ``_declared_package_path("references/guide.md", "resources[0].path", Path("secure-helper/SKILL.md"))``
    """

    if not isinstance(value, str) or not value.strip():
        raise SkillError(
            "invalid_skill_manifest",
            f"{field} in {skill_file} must be a non-empty package-relative path",
        )
    raw = value.strip()
    if "\\" in raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise SkillError(
            "invalid_skill_manifest",
            f"{field} in {skill_file} must use a portable relative path",
        )
    return normalize_package_path(
        raw.split("/"),
        limits=PackageLimits(),
    )

def _positive_int(
    value: Any,
    *,
    field: str,
    default: int,
    maximum: int,
    skill_file: Path,
) -> int:
    """Read a positive bounded integer from one manifest field.

    Booleans are rejected even though Python treats ``bool`` as an ``int``.

    Args:
        value: Parsed YAML value, or ``None`` to select the default. Shape: integer
            or ``None``; example: ``value=4096`` for the guide resource byte cap.
        field: Field path used in diagnostics. Shape: string; example:
            ``field="resources[0].max_bytes"``.
        default: Value used when omitted. Shape: positive integer; example:
            ``default=262144`` for an undeclared resource limit.
        maximum: Inclusive upper bound. Shape: positive integer; example:
            ``maximum=4194304`` for the resource cap.
        skill_file: Manifest path for errors. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.

    Returns:
        The provided value when valid, otherwise ``default``. For the secure-helper
        fixture it returns ``4096``.

    Raises:
        SkillError: ``invalid_skill_manifest`` if the value is boolean, non-integer,
            non-positive, or larger than ``maximum``.

    Example:
        ``_positive_int(4096, field="resources[0].max_bytes", default=262144, maximum=4194304, skill_file=Path("secure-helper/SKILL.md"))``
    """

    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= maximum:
        raise SkillError(
            "invalid_skill_manifest",
            f"{field} in {skill_file} must be an integer from 1 to {maximum}",
        )
    return value

def _mapping(value: Any, field: str, skill_file: Path) -> dict[str, Any]:
    """Convert an optional parsed YAML object into a plain dictionary.

    Args:
        value: Parsed manifest value. Shape: mapping or ``None``; example:
            ``value={"network": False, "subprocess": False}`` from a script
            permissions block.
        field: Field path used in validation errors. Shape: string; example:
            ``field="scripts[0].permissions"``.
        skill_file: Manifest path for errors. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.

    Returns:
        Plain dictionary containing the mapping entries, or ``{}`` when the field
        is omitted. The fixture's omitted script permissions normalize to ``{}``.

    Raises:
        SkillError: ``invalid_skill_manifest`` when the value is not a mapping.

    Example:
        ``permissions = _mapping(None, "scripts[0].permissions", Path("secure-helper/SKILL.md"))``
    """

    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SkillError(
            "invalid_skill_manifest",
            f"{field} in {skill_file} must be an object",
        )
    return dict(value)


def _string_list(value: Any, field: str, skill_file: Path) -> tuple[str, ...]:
    """Validate a manifest list of non-empty strings and preserve first occurrence.

    Args:
        value: Parsed list value. Shape: list of strings or ``None``; example:
            ``value=["execute"]`` from the secure-helper script effects.
        field: Field path used in errors. Shape: string; example:
            ``field="scripts[0].possible_effects"``.
        skill_file: Manifest path for errors. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.

    Returns:
        Tuple of unique, stripped strings; the script effect example returns
        ``("execute",)``. An omitted field returns ``()``.

    Raises:
        SkillError: ``invalid_skill_manifest`` if the value contains a non-string
            or blank entry, or is not a list.

    Example:
        ``_string_list(["execute", "execute"], "scripts[0].possible_effects", Path("secure-helper/SKILL.md"))``
    """

    if value is None:
        return ()
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise SkillError(
            "invalid_skill_manifest",
            f"{field} in {skill_file} must be a list of non-empty strings",
        )
    return tuple(dict.fromkeys(item.strip() for item in value))


def _validate_script_scope(
    scope: str,
    *,
    writable: bool,
    script_id: str,
) -> None:
    """Reject script filesystem scopes that escape or mutate the Skill package.

    Version 1 accepts workspace or Skill-directory prefixes for reads, but writes
    must target the workspace so an approved package digest cannot be changed.

    Args:
        scope: Declared logical filesystem prefix. Shape: ``${WORKSPACE}/`` or
            ``${SKILL_DIR}/`` plus a relative path; example:
            ``scope="${WORKSPACE}/drafts/ch.00012.md"``.
        writable: Whether the declaration grants writes. Shape: boolean;
            example: ``writable=True`` for a script that may update the active
            draft.
        script_id: Validated entrypoint identifier. Shape: package-local name;
            example: ``script_id="echo"``.

    Raises:
        SkillError: ``invalid_script_scope`` when a path traverses upward, uses an
            unsupported prefix, or declares a write under ``${SKILL_DIR}/``.

    Returns:
        None when the scope is safe.

    Example:
        ``_validate_script_scope("${WORKSPACE}/drafts/ch.00012.md", writable=True, script_id="echo")``
    """

    if (
        "\\" in scope
        or ".." in scope.split("/")
        or not scope.startswith(("${WORKSPACE}/", "${SKILL_DIR}/"))
        or (writable and scope.startswith("${SKILL_DIR}/"))
    ):
        raise SkillError(
            "invalid_script_scope",
            f"Script {script_id!r} declares an unsafe or unsupported "
            f"{'write' if writable else 'read'} scope {scope!r}",
        )

def _parse_resources(value: Any, skill_file: Path) -> tuple[SkillResource, ...]:
    """Parse resource declarations from the package frontmatter.

    Args:
        value: Parsed ``resources`` field. Shape: list of strings or resource
            mappings; example:
            ``value=[{"id": "guide", "path": "references/guide.md", "media_type": "text/markdown", "max_bytes": 4096}]``.
        skill_file: Source ``SKILL.md`` path. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.

    Returns:
        Tuple of immutable ``SkillResource`` entries. The fixture returns one
        resource with ID ``"guide"`` and path ``"references/guide.md"``; an
        omitted field returns ``()``.

    Raises:
        SkillError: For unknown keys, duplicate IDs/paths, unsafe paths, invalid
            limits, or non-text media types.

    Example:
        ``resources = _parse_resources(frontmatter["resources"], Path("secure-helper/SKILL.md"))``
    """

    if value is None:
        return ()
    if not isinstance(value, list):
        raise SkillError(
            "invalid_skill_manifest",
            f"resources in {skill_file} must be a list",
        )
    resources: list[SkillResource] = []
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for index, raw in enumerate(value):
        if isinstance(raw, str):
            path = _declared_package_path(
                raw,
                f"resources[{index}]",
                skill_file,
            )
            resource_id = path
            media_type = "text/plain"
            max_bytes = 256 * 1024
        else:
            item = _mapping(raw, f"resources[{index}]", skill_file)
            unknown = set(item) - {"id", "path", "media_type", "max_bytes"}
            if unknown:
                raise SkillError(
                    "invalid_skill_manifest",
                    f"resources[{index}] in {skill_file} has unknown fields "
                    f"{sorted(unknown)}",
                )
            path = _declared_package_path(
                item.get("path"),
                f"resources[{index}].path",
                skill_file,
            )
            resource_id = item.get("id", path)
            if not isinstance(resource_id, str) or not resource_id.strip():
                raise SkillError(
                    "invalid_skill_manifest",
                    f"resources[{index}].id in {skill_file} must be text",
                )
            resource_id = resource_id.strip()
            media_type = item.get("media_type", "text/plain")
            if not isinstance(media_type, str) or not media_type.startswith("text/"):
                raise SkillError(
                    "unsupported_skill_resource",
                    f"Resource {resource_id!r} must use a text/* media type",
                )
            max_bytes = _positive_int(
                item.get("max_bytes"),
                field=f"resources[{index}].max_bytes",
                default=256 * 1024,
                maximum=4 * 1024 * 1024,
                skill_file=skill_file,
            )
        if not _RESOURCE_ID_RE.fullmatch(resource_id) and resource_id != path:
            raise SkillError(
                "invalid_skill_manifest",
                f"Invalid resource id {resource_id!r} in {skill_file}",
            )
        if resource_id in seen_ids or path.casefold() in seen_paths:
            raise SkillError(
                "invalid_skill_manifest",
                f"Duplicate resource id or path in {skill_file}: {resource_id!r}",
            )
        seen_ids.add(resource_id)
        seen_paths.add(path.casefold())
        resources.append(SkillResource(
            id=resource_id,
            path=path,
            media_type=media_type,
            max_bytes=max_bytes,
        ))
    return tuple(resources)


_SCRIPT_FIELDS = frozenset({
    "id", "path", "runtime", "description", "args_schema", "output_schema",
    "possible_effects", "permissions", "timeout_ms", "memory_mb",
    "output_bytes", "reversibility", "idempotency",
})


def _parse_script_identity(item: Mapping[str, Any], index: int, skill_file: Path):
    """Validate one script's ID, path, runtime, description, and JSON schemas.

    Args:
        item: One parsed script mapping from ``scripts``. Shape: fields from the
            secure-helper ``echo`` declaration; example: ``item=frontmatter["scripts"][0]``.
        index: Zero-based position for field-specific errors. Shape: integer;
            example: ``index=0`` for the first script.
        skill_file: Source manifest path. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.

    Returns:
        Six-tuple ``(id, path, runtime, description, args_schema, output_schema)``.
        For the fixture these begin with ``("echo", "scripts/echo.py", "python")``;
        the schemas require a string ``text`` input and string ``echo`` output.

    Raises:
        SkillError: For unsupported runtimes, invalid identities/paths, missing
            descriptions, or non-object schemas.

    Example:
        ``identity = _parse_script_identity(frontmatter["scripts"][0], 0, Path("secure-helper/SKILL.md"))``
    """
    unknown = set(item) - _SCRIPT_FIELDS
    if unknown:
        raise SkillError(
            "invalid_skill_manifest",
            f"scripts[{index}] in {skill_file} has unknown fields {sorted(unknown)}",
        )
    script_id = item.get("id")
    if (
        not isinstance(script_id, str)
        or not _RESOURCE_ID_RE.fullmatch(script_id.strip())
    ):
        raise SkillError(
            "invalid_skill_manifest",
            f"scripts[{index}].id in {skill_file} is invalid",
        )
    script_id = script_id.strip()
    path = _declared_package_path(
        item.get("path"), f"scripts[{index}].path", skill_file
    )
    runtime = item.get("runtime")
    if runtime != "python":
        raise SkillError(
            "unsupported_script_runtime",
            f"Script {script_id!r} uses unsupported runtime {runtime!r}",
        )
    if not path.casefold().endswith(".py"):
        raise SkillError(
            "invalid_skill_manifest",
            f"Python script {script_id!r} must reference a .py file",
        )
    description = item.get("description", f"Run Skill script {script_id}")
    if not isinstance(description, str) or not description.strip():
        raise SkillError(
            "invalid_skill_manifest",
            f"Script {script_id!r} description must be non-empty text",
        )
    args_schema = item.get("args_schema", {"type": "object"})
    if not isinstance(args_schema, Mapping) or args_schema.get("type") != "object":
        raise SkillError(
            "invalid_skill_manifest",
            f"Script {script_id!r} args_schema must have type='object'",
        )
    output_schema = item.get("output_schema")
    if output_schema is not None and not isinstance(output_schema, Mapping):
        raise SkillError(
            "invalid_skill_manifest",
            f"Script {script_id!r} output_schema must be an object",
        )
    return script_id, path, runtime, description, args_schema, output_schema


def _parse_script_permissions(
    item: Mapping[str, Any], index: int, script_id: str, skill_file: Path
):
    """Validate one script's filesystem and host permission declarations.

    Version 1 fails closed on network and subprocess requests.

    Args:
        item: Parsed script declaration. Shape: mapping; example:
            ``item=frontmatter["scripts"][0]`` for the secure-helper echo script.
        index: Zero-based script index. Shape: integer; example: ``index=0``.
        script_id: Validated script ID. Shape: package-local string;
            example: ``script_id="echo"``.
        skill_file: Manifest path. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.

    Returns:
        Five-tuple ``(read_scopes, write_scopes, network, subprocess, environment)``.
        The fixture omits permissions, so the result is ``((), (), False, False, ())``.

    Raises:
        SkillError: For unknown permission fields, unsafe scopes, invalid
            environment names, non-boolean flags, or requested network/subprocess.

    Example:
        ``permissions = _parse_script_permissions(frontmatter["scripts"][0], 0, "echo", Path("secure-helper/SKILL.md"))``
    """
    permissions = _mapping(
        item.get("permissions"), f"scripts[{index}].permissions", skill_file
    )
    unknown_permissions = set(permissions) - {
        "filesystem", "network", "subprocess", "environment",
    }
    if unknown_permissions:
        raise SkillError(
            "invalid_skill_manifest",
            f"Script {script_id!r} has unknown permission fields "
            f"{sorted(unknown_permissions)}",
        )
    filesystem = _mapping(
        permissions.get("filesystem"),
        f"scripts[{index}].permissions.filesystem",
        skill_file,
    )
    unknown_filesystem = set(filesystem) - {"read", "write"}
    if unknown_filesystem:
        raise SkillError(
            "invalid_skill_manifest",
            f"Script {script_id!r} has unknown filesystem fields "
            f"{sorted(unknown_filesystem)}",
        )
    read_scopes = _string_list(
        filesystem.get("read"),
        f"scripts[{index}].permissions.filesystem.read",
        skill_file,
    )
    write_scopes = _string_list(
        filesystem.get("write"),
        f"scripts[{index}].permissions.filesystem.write",
        skill_file,
    )
    for scope in read_scopes:
        _validate_script_scope(scope, writable=False, script_id=script_id)
    for scope in write_scopes:
        _validate_script_scope(scope, writable=True, script_id=script_id)
    network = permissions.get("network", False)
    child_process = permissions.get("subprocess", False)
    if not isinstance(network, bool) or not isinstance(child_process, bool):
        raise SkillError(
            "invalid_skill_manifest",
            f"Script {script_id!r} network/subprocess permissions must be booleans",
        )
    if network or child_process:
        raise SkillError(
            "unsupported_script_permission",
            f"Script {script_id!r} requests network or subprocess, disabled in v1",
        )
    environment = _string_list(
        permissions.get("environment"),
        f"scripts[{index}].permissions.environment",
        skill_file,
    )
    if any(not _ENVIRONMENT_RE.fullmatch(name) for name in environment):
        raise SkillError(
            "invalid_skill_manifest",
            f"Script {script_id!r} has an invalid environment variable name",
        )
    return read_scopes, write_scopes, network, child_process, environment


def _parse_script_effects(
    item: Mapping[str, Any],
    index: int,
    script_id: str,
    skill_file: Path,
    read_scopes,
    write_scopes,
) -> frozenset[str]:
    """Derive the script's complete effects from declarations and filesystem scopes.

    Execution is always included; read/write effects must have matching scopes.

    Args:
        item: Parsed script declaration. Shape: mapping; example:
            ``item=frontmatter["scripts"][0]`` with ``possible_effects: [execute]``.
        index: Zero-based script index. Shape: integer; example: ``index=0``.
        script_id: Validated script ID. Shape: string; example: ``script_id="echo"``.
        skill_file: Manifest path. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.
        read_scopes: Validated filesystem read prefixes. Shape: tuple of strings;
            example: ``read_scopes=()`` for the fixture.
        write_scopes: Validated filesystem write prefixes. Shape: tuple of
            strings; example: ``write_scopes=()`` for the fixture.

    Returns:
        Frozen set of effective effects. The fixture produces
        ``frozenset({"execute"})``.

    Raises:
        SkillError: For unknown effects, network effects, or read/write effects
            without their corresponding scopes.

    Example:
        ``_parse_script_effects(frontmatter["scripts"][0], 0, "echo", Path("secure-helper/SKILL.md"), (), ())``
    """
    raw_effects = item.get("possible_effects")
    effects = (
        set(
            _string_list(
                raw_effects,
                f"scripts[{index}].possible_effects",
                skill_file,
            )
        )
        if raw_effects is not None
        else {"execute"}
    )
    effects.add("execute")
    if read_scopes:
        effects.add("read")
    if write_scopes:
        effects.add("write")
    unknown_effects = effects - EFFECTS
    if unknown_effects:
        raise SkillError(
            "invalid_skill_manifest",
            f"Script {script_id!r} has unknown effects {sorted(unknown_effects)}",
        )
    if "network" in effects:
        raise SkillError(
            "unsupported_script_permission",
            f"Script {script_id!r} declares network effects, disabled in v1",
        )
    if "write" in effects and not write_scopes:
        raise SkillError(
            "invalid_script_scope",
            f"Script {script_id!r} declares write without a write scope",
        )
    if "read" in effects and not read_scopes:
        raise SkillError(
            "invalid_script_scope",
            f"Script {script_id!r} declares read without a read scope",
        )
    return frozenset(effects)


def _parse_script_retry_semantics(
    item: Mapping[str, Any],
    script_id: str,
) -> tuple[str, str]:
    """Validate and return the script's rollback and retry declarations.

    Args:
        item: Parsed script declaration. Shape: mapping; example:
            ``item=frontmatter["scripts"][0]`` where the echo script declares
            ``not_applicable`` and ``idempotent``.
        script_id: Validated ID used in errors. Shape: string; example:
            ``script_id="echo"``.

    Returns:
        Pair ``(reversibility, idempotency)``. The fixture returns
        ``("not_applicable", "idempotent")``.

    Raises:
        SkillError: ``invalid_skill_manifest`` if either value is outside the
            supported policy vocabulary.

    Example:
        ``_parse_script_retry_semantics(frontmatter["scripts"][0], "echo")``
    """

    reversibility = item.get("reversibility", "unknown")
    if reversibility not in REVERSIBILITIES:
        raise SkillError(
            "invalid_skill_manifest",
            f"Script {script_id!r} has invalid reversibility {reversibility!r}",
        )
    idempotency = item.get("idempotency", "unknown")
    if idempotency not in {"idempotent", "non_idempotent", "unknown"}:
        raise SkillError(
            "invalid_skill_manifest",
            f"Script {script_id!r} has invalid idempotency {idempotency!r}",
        )
    return reversibility, idempotency


def _reserve_script_identity(
    script_id: str,
    path: str,
    *,
    seen_ids: set[str],
    seen_paths: set[str],
    skill_file: Path,
) -> None:
    """Reject a repeated script ID or package path and reserve a new pair.

    Args:
        script_id: Validated script identifier. Shape: package-local string;
            example: ``script_id="echo"``.
        path: Normalized package path. Shape: relative ``.py`` path;
            example: ``path="scripts/echo.py"``.
        seen_ids: IDs already accepted from this manifest. Shape: mutable string
            set; example: ``seen_ids=set()`` before reserving the first entry.
        seen_paths: Case-folded paths already accepted. Shape: mutable string set;
            example: ``seen_paths=set()`` before reserving the first entry.
        skill_file: Source manifest path. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.

    Raises:
        SkillError: ``invalid_skill_manifest`` if the ID or case-folded path was
            already declared.

    Returns:
        None. On success, the example sets contain ``"echo"`` and
        ``"scripts/echo.py"`` respectively.

    Example:
        ``_reserve_script_identity("echo", "scripts/echo.py", seen_ids=set(), seen_paths=set(), skill_file=Path("secure-helper/SKILL.md"))``
    """

    portable_path = path.casefold()
    if script_id in seen_ids or portable_path in seen_paths:
        raise SkillError(
            "invalid_skill_manifest",
            f"Duplicate script id or path in {skill_file}: {script_id!r}",
        )
    seen_ids.add(script_id)
    seen_paths.add(portable_path)


def _parse_script_limits(
    item: Mapping[str, Any],
    index: int,
    skill_file: Path,
) -> tuple[int, int, int]:
    """Read the bounded execution limits declared for one script.

    Args:
        item: Parsed script mapping. Shape: mapping; example:
            ``item=frontmatter["scripts"][0]`` with limits omitted.
        index: Zero-based script index. Shape: integer; example: ``index=0``.
        skill_file: Source ``SKILL.md`` path. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.

    Returns:
        Tuple ``(timeout_ms, memory_mb, output_bytes)``. With no overrides in the
        fixture it is ``(10000, 256, 1048576)``; larger values are capped by
        120000 ms, 4096 MiB, and 8388608 bytes.

    Raises:
        SkillError: If a declared value is not a positive integer within its cap.

    Example:
        ``_parse_script_limits(frontmatter["scripts"][0], 0, Path("secure-helper/SKILL.md"))``
    """

    return (
        _positive_int(
            item.get("timeout_ms"),
            field=f"scripts[{index}].timeout_ms",
            default=10_000,
            maximum=120_000,
            skill_file=skill_file,
        ),
        _positive_int(
            item.get("memory_mb"),
            field=f"scripts[{index}].memory_mb",
            default=256,
            maximum=4_096,
            skill_file=skill_file,
        ),
        _positive_int(
            item.get("output_bytes"),
            field=f"scripts[{index}].output_bytes",
            default=1_048_576,
            maximum=8 * 1024 * 1024,
            skill_file=skill_file,
        ),
    )


def _parse_script_entry(
    raw: Any,
    index: int,
    skill_file: Path,
    *,
    seen_ids: set[str],
    seen_paths: set[str],
) -> ScriptEntrypoint:
    """Validate one untrusted script mapping and build its immutable contract.

    Args:
        raw: Parsed item from the ``scripts`` list. Shape: mapping containing the
            secure-helper ``echo`` declaration; example:
            ``raw=frontmatter["scripts"][0]``.
        index: Zero-based position in that list. Shape: integer; example:
            ``index=0``.
        skill_file: Source manifest path. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.
        seen_ids: IDs accepted earlier in the same list. Shape: mutable string
            set; example: ``seen_ids=set()`` for the first declaration.
        seen_paths: Case-folded paths accepted earlier. Shape: mutable string set;
            example: ``seen_paths=set()`` for the first declaration.

    Returns:
        Validated ``ScriptEntrypoint``. The fixture becomes ID ``"echo"`` at
        ``scripts/echo.py`` with ``possible_effects=frozenset({"execute"})``,
        ``timeout_ms=10000``, and idempotent retry semantics.

    Raises:
        SkillError: If schema, permission, scope, effects, uniqueness, retry
            semantics, or execution limits are invalid.

    Example:
        ``entry = _parse_script_entry(frontmatter["scripts"][0], 0, Path("secure-helper/SKILL.md"), seen_ids=set(), seen_paths=set())``
    """

    item = _mapping(raw, f"scripts[{index}]", skill_file)
    (
        script_id,
        path,
        runtime,
        description,
        args_schema,
        output_schema,
    ) = _parse_script_identity(item, index, skill_file)
    (
        read_scopes,
        write_scopes,
        network,
        child_process,
        environment,
    ) = _parse_script_permissions(item, index, script_id, skill_file)
    effects = _parse_script_effects(
        item, index, script_id, skill_file, read_scopes, write_scopes
    )
    reversibility, idempotency = _parse_script_retry_semantics(item, script_id)
    _reserve_script_identity(
        script_id,
        path,
        seen_ids=seen_ids,
        seen_paths=seen_paths,
        skill_file=skill_file,
    )
    timeout_ms, memory_mb, output_bytes = _parse_script_limits(
        item, index, skill_file
    )
    return ScriptEntrypoint(
        id=script_id,
        path=path,
        runtime=runtime,
        description=description.strip(),
        args_schema=dict(args_schema),
        output_schema=dict(output_schema) if output_schema is not None else None,
        possible_effects=effects,
        filesystem_read=read_scopes,
        filesystem_write=write_scopes,
        network=network,
        subprocess=child_process,
        environment=environment,
        timeout_ms=timeout_ms,
        memory_mb=memory_mb,
        output_bytes=output_bytes,
        reversibility=reversibility,
        idempotency=idempotency,
    )


def _parse_scripts(value: Any, skill_file: Path) -> tuple[ScriptEntrypoint, ...]:
    """Validate the complete ``scripts`` list and enforce uniqueness across entries.

    Args:
        value: Parsed ``scripts`` field. Shape: list of entry mappings or ``None``;
            example: ``value=frontmatter["scripts"]`` containing the ``echo`` entry.
        skill_file: Source manifest path. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.

    Returns:
        Tuple of validated ``ScriptEntrypoint`` values. The secure-helper fixture
        returns one entry named ``echo``; an omitted field returns ``()``.

    Raises:
        SkillError: If the field is not a list or any entry fails validation.

    Example:
        ``scripts = _parse_scripts(frontmatter["scripts"], Path("secure-helper/SKILL.md"))``
    """

    if value is None:
        return ()
    if not isinstance(value, list):
        raise SkillError(
            "invalid_skill_manifest",
            f"scripts in {skill_file} must be a list",
        )
    scripts: list[ScriptEntrypoint] = []
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for index, raw in enumerate(value):
        scripts.append(
            _parse_script_entry(
                raw,
                index,
                skill_file,
                seen_ids=seen_ids,
                seen_paths=seen_paths,
            )
        )
    return tuple(scripts)


def _validate_declared_package_files(
    manifest: SkillManifest,
    package_manifest,
    skill_file: Path,
) -> None:
    """Require every declared resource and script to exist in the same package snapshot.

    Args:
        manifest: Parsed Skill metadata. Shape: ``SkillManifest``;
            example: ``manifest`` with resource ``references/guide.md`` and script
            ``scripts/echo.py``.
        package_manifest: Inventory built from the package directory. Shape:
            ``SkillPackageManifest``; example: ``package_manifest`` containing
            ``SKILL.md``, ``references/guide.md``, and ``scripts/echo.py``.
        skill_file: Manifest path used in errors. Shape: ``Path``; example:
            ``skill_file=Path("secure-helper/SKILL.md")``.

    Raises:
        SkillError: ``declared_package_file_missing`` if any declared path is
            absent from the inventory.

    Returns:
        None when all declared files are present.

    Example:
        ``_validate_declared_package_files(manifest, package_manifest, Path("secure-helper/SKILL.md"))``
    """

    for kind, items in (
        ("resource", manifest.resources),
        ("script", manifest.scripts),
    ):
        for item in items:
            if package_manifest.file(item.path) is None:
                raise SkillError(
                    "declared_package_file_missing",
                    f"Declared {kind} {item.path!r} is missing from {skill_file.parent}",
                )


def _manifest_from_mapping(
    data: dict[str, Any],
    skill_file: Path,
) -> SkillManifest:
    """Convert validated frontmatter values into a canonical SkillManifest.

    Args:
        data: Parsed YAML mapping. Shape: manifest fields; example:
            ``data={"name": "planner", "namespace": "project.story", "version": "1.0.0", "description": "planner description", "allowed_tools": ["notes.write"]}``.
        skill_file: Source path used in validation errors. Shape: ``Path``;
            example: ``skill_file=Path("skills/planner/SKILL.md")``.

    Returns:
        ``SkillManifest`` with normalized identity and deduplicated capability
        requests. The example has ``skill_id="project.story/planner"`` and
        ``requested_capabilities=("notes.write",)``.

    Raises:
        SkillError: For missing required fields, invalid identity/version,
            unsupported resource declarations, or invalid script metadata.

    Example:
        ``manifest = _manifest_from_mapping(frontmatter, Path("skills/planner/SKILL.md"))``
    """

    name = data.get("name")
    description = data.get("description")
    if not isinstance(name, str) or not name.strip():
        raise SkillError(
            "invalid_skill_manifest",
            f"{skill_file} must declare a non-empty name",
        )
    if not isinstance(description, str) or not description.strip():
        raise SkillError(
            "invalid_skill_manifest",
            f"{skill_file} must declare a non-empty description",
        )
    name = name.strip()
    if not _IDENTIFIER_RE.fullmatch(name):
        raise SkillError(
            "invalid_skill_identity",
            f"Invalid Skill name {name!r} in {skill_file}",
        )

    raw_namespace = data.get("namespace")
    namespace = "local" if raw_namespace is None else str(raw_namespace).strip()
    namespace_parts = namespace.split(".")
    if not namespace_parts or any(
        not _IDENTIFIER_RE.fullmatch(part) for part in namespace_parts
    ):
        raise SkillError(
            "invalid_skill_identity",
            f"Invalid Skill namespace {namespace!r} in {skill_file}",
        )

    raw_version = data.get("version")
    version = "0.0.0" if raw_version is None else str(raw_version).strip()
    if not _VERSION_RE.fullmatch(version):
        raise SkillError(
            "invalid_skill_identity",
            f"Invalid Skill version {version!r} in {skill_file}",
        )

    requested = _normalize_capabilities(
        data.get("allowed_tools", data.get("allowed-tools")),
        skill_file,
    )
    return SkillManifest(
        name=name,
        namespace=namespace,
        version=version,
        description=description.strip(),
        requested_capabilities=requested,
        resources=_parse_resources(data.get("resources"), skill_file),
        scripts=_parse_scripts(data.get("scripts"), skill_file),
        synthetic_identity=raw_namespace is None or raw_version is None,
        extra={key: value for key, value in data.items() if key not in _KNOWN_FIELDS},
    )


def scan_skill_metadata(
    skill_file: str | Path,
    catalog_root: str | Path,
    *,
    max_header_chars: int = 64_000,
) -> SkillRecord:
    """Scan one ``SKILL.md`` into a Catalog record without loading prompt instructions.

    The package inventory and installer receipt are verified during this scan;
    only a later runtime load reads the instruction body.

    Args:
        skill_file: Manifest to scan. Shape: ``str | Path`` ending in
            ``SKILL.md``; example: ``skill_file=secure_helper_root / "SKILL.md"``.
        catalog_root: Root that must contain the resolved manifest. Shape:
            ``str | Path``; example: ``catalog_root=tmp_path`` for a project Skill.
        max_header_chars: Frontmatter character cap. Shape: positive integer;
            example: ``max_header_chars=64000`` for the default scan limit.

    Returns:
        ``SkillRecord`` with parsed identity and package digest. Scanning the
        secure-helper fixture returns ``skill_id="project.skills/secure-helper"``
        and includes its guide and echo script in the package manifest, without an
        ``instructions`` field.

    Raises:
        SkillError: For an outside-root path, invalid frontmatter/package,
            mismatched install receipt, or unreadable manifest.

    Example:
        ``record = scan_skill_metadata(secure_helper_root / "SKILL.md", tmp_path)``
    """

    root = Path(catalog_root).resolve()
    try:
        path = Path(skill_file).resolve(strict=True)
    except OSError as exc:
        raise SkillError(
            "skill_not_found",
            f"Cannot resolve Skill file {skill_file}: {exc}",
        ) from exc
    _ensure_within(path, root)
    if path.name != "SKILL.md":
        raise SkillError("invalid_skill_path", f"Expected SKILL.md, got {path.name}")

    data = _frontmatter_from_stream(path, max_header_chars=max_header_chars)
    manifest = _manifest_from_mapping(data, path)
    package_manifest = build_package_manifest(path.parent)
    _validate_declared_package_files(manifest, package_manifest, path)
    receipt = read_install_receipt(path.parent)
    if receipt is not None and (
        receipt.skill_id != manifest.skill_id
        or receipt.version != manifest.version
        or receipt.package_digest != package_manifest.package_digest
        or receipt.instruction_digest
        != instruction_digest_from_manifest(package_manifest)
    ):
        raise SkillError(
            "install_receipt_mismatch",
            f"Install receipt does not match package {manifest.skill_id}"
            f"@{manifest.version}",
        )
    return SkillRecord(
        manifest=manifest,
        catalog_root=root,
        skill_root=path.parent,
        skill_file=path,
        package_manifest=package_manifest,
        trust_level="installed" if receipt is not None else "project",
        enabled=receipt.enabled if receipt is not None else True,
    )


def _read_skill_document_source(
    record: SkillRecord,
    *,
    max_bytes: int,
) -> tuple[Path, bytes, list[str]]:
    """Resolve and read the complete manifest bytes for a runtime activation check.

    Args:
        record: Catalog snapshot naming the exact package and root. Shape:
            ``SkillRecord``; example:
            ``record=catalog.resolve("project.skills/secure-helper", "1.0.0")``.
        max_bytes: Maximum complete ``SKILL.md`` byte size. Shape: positive
            integer; example: ``max_bytes=256000`` for the default runtime cap.

    Returns:
        Tuple ``(resolved_path, raw_bytes, lines_with_endings)``. For the fixture,
        the path ends with ``secure-helper/SKILL.md``, the bytes start with
        ``b"---\\n"``, and decoded lines include the ``# Workflow`` body.

    Raises:
        SkillError: For missing/outside-root/unreadable files, excessive size, or
            invalid UTF-8.

    Example:
        ``path, raw, lines = _read_skill_document_source(record, max_bytes=256000)``
    """

    root = record.catalog_root.resolve()
    try:
        path = record.skill_file.resolve(strict=True)
    except OSError as exc:
        raise SkillError(
            "skill_not_found",
            f"Cannot resolve Skill file {record.skill_file}: {exc}",
        ) from exc
    _ensure_within(path, root)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise SkillError("skill_read_error", f"Cannot read {path}: {exc}") from exc
    if len(raw) > max_bytes:
        raise SkillError(
            "skill_prompt_too_large",
            f"{path} exceeds the {max_bytes}-byte instruction limit",
        )
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeError as exc:
        raise SkillError(
            "skill_read_error",
            f"{path} is not valid UTF-8 text",
        ) from exc
    return path, raw, text.splitlines(keepends=True)


def _parse_complete_frontmatter(
    lines: list[str],
    path: Path,
) -> tuple[SkillManifest, int]:
    """Parse a complete loaded document's YAML header and return its closing line index.

    Args:
        lines: Decoded document lines with line endings preserved. Shape: list of
            strings; example: ``lines=Path("secure-helper/SKILL.md").read_text(encoding="utf-8").splitlines(keepends=True)``.
        path: Manifest path used in diagnostics. Shape: ``Path``; example:
            ``path=Path("secure-helper/SKILL.md")``.

    Returns:
        Pair ``(SkillManifest, closing_index)``. The secure-helper frontmatter
        produces the ``project.skills/secure-helper`` manifest and the index of the
        closing ``---`` immediately before ``# Workflow``.

    Raises:
        SkillError: If the opening or closing delimiter or any manifest field is
            invalid.

    Example:
        ``manifest, closing = _parse_complete_frontmatter(lines, path)``
    """

    if not lines or lines[0].strip() != "---":
        raise SkillError(
            "invalid_skill_manifest",
            f"{path} must begin with YAML frontmatter",
        )
    closing = next(
        (
            index
            for index, line in enumerate(lines[1:], start=1)
            if line.strip() == "---"
        ),
        None,
    )
    if closing is None:
        raise SkillError(
            "invalid_skill_manifest",
            f"{path} has no closing frontmatter delimiter",
        )
    data = _load_yaml("".join(lines[1:closing]), path)
    return _manifest_from_mapping(data, path), closing


def _verify_loaded_manifest(record: SkillRecord, manifest: SkillManifest) -> None:
    """Ensure the complete document still matches its Catalog metadata snapshot.

    Args:
        record: Previously scanned Catalog record. Shape: ``SkillRecord``;
            example: ``catalog.resolve("project.skills/secure-helper", "1.0.0")``.
        manifest: Manifest parsed from the current document. Shape:
            ``SkillManifest``; example: the manifest parsed from that record's
            current ``SKILL.md``.

    Raises:
        SkillError: ``skill_metadata_changed`` if namespace, version, declared
            capabilities, resources, scripts, or other parsed metadata changed
            after the Catalog scan.

    Returns:
        None when the current manifest equals the recorded one.

    Example:
        ``_verify_loaded_manifest(record, current_manifest)``
    """

    if manifest != record.manifest:
        raise SkillError(
            "skill_metadata_changed",
            f"{record.skill_id}@{record.manifest.version} changed after Catalog scan",
        )


def _verify_loaded_package(
    record: SkillRecord,
    manifest: SkillManifest,
    path: Path,
) -> SkillPackageManifest:
    """Rebuild the package inventory and compare it with the Catalog snapshot.

    Args:
        record: Scanned package identity and expected file inventory. Shape:
            ``SkillRecord`` for ``project.skills/secure-helper@1.0.0``.
        manifest: Current validated manifest. Shape: ``SkillManifest`` with the
            fixture's ``guide`` resource and ``echo`` script.
        path: Resolved ``SKILL.md`` path used in errors. Shape: ``Path``;
            example: ``path=record.skill_file``.

    Returns:
        Current ``SkillPackageManifest`` after the package digest and declarations
        match the snapshot; the inventory includes ``references/guide.md`` and
        ``scripts/echo.py``.

    Raises:
        SkillError: ``skill_package_changed`` if any path/content digest changed;
            ``declared_package_file_missing`` if a resource or script is absent.

    Example:
        ``package_manifest = _verify_loaded_package(record, record.manifest, record.skill_file)``
    """

    package_manifest = build_package_manifest(record.skill_root)
    if package_manifest != record.package_manifest:
        raise SkillError(
            "skill_package_changed",
            f"{record.skill_id}@{record.manifest.version} package changed "
            "after Catalog scan",
        )
    _validate_declared_package_files(manifest, package_manifest, path)
    return package_manifest


def _read_instruction_body(
    lines: list[str],
    closing: int,
    record: SkillRecord,
) -> str:
    """Extract non-empty instruction text after the closing frontmatter delimiter.

    Args:
        lines: Complete decoded document. Shape: list of strings with line
            endings; example: the ``lines`` returned by
            ``_read_skill_document_source(record, max_bytes=256000)``.
        closing: Zero-based index of the closing ``---`` line. Shape: integer;
            example: the index returned for secure-helper's frontmatter.
        record: Catalog identity used in empty-body errors. Shape: ``SkillRecord``;
            example: ``record=catalog.resolve("project.skills/secure-helper", "1.0.0")``.

    Returns:
        Trimmed instruction body. The fixture returns text starting with
        ``"# Workflow"`` and containing ``"Read guide"``.

    Raises:
        SkillError: ``empty_skill_instructions`` if the document has no body.

    Example:
        ``instructions = _read_instruction_body(lines, closing, record)``
    """

    instructions = "".join(lines[closing + 1:]).strip()
    if not instructions:
        raise SkillError(
            "empty_skill_instructions",
            f"{record.skill_id}@{record.manifest.version} has no instruction body",
        )
    return instructions


def _verify_instruction_digest(
    raw: bytes,
    package_manifest: SkillPackageManifest,
    record: SkillRecord,
) -> str:
    """Match the bytes read for ``SKILL.md`` to its package inventory entry.

    Args:
        raw: Exact complete manifest bytes read for activation. Shape: ``bytes``;
            example: ``raw=Path("secure-helper/SKILL.md").read_bytes()``.
        package_manifest: Inventory already matched to the Catalog record. Shape:
            ``SkillPackageManifest``; example: ``package_manifest=record.package_manifest``.
        record: Scanned identity used in mismatch errors. Shape: ``SkillRecord``;
            example: ``record=catalog.resolve("project.skills/secure-helper", "1.0.0")``.

    Returns:
        SHA-256 digest string for the complete ``SKILL.md`` bytes. It equals
        ``package_manifest.file("SKILL.md").sha256`` when the file is unchanged.

    Raises:
        SkillError: ``skill_package_changed`` if the indexed ``SKILL.md`` entry is
            absent or its digest differs from the bytes being loaded.

    Example:
        ``instruction_digest = _verify_instruction_digest(raw, record.package_manifest, record)``
    """

    instruction_digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    indexed_skill = package_manifest.file("SKILL.md")
    if indexed_skill is None or indexed_skill.sha256 != instruction_digest:
        raise SkillError(
            "skill_package_changed",
            f"{record.skill_id}@{record.manifest.version} changed while loading",
        )
    return instruction_digest


def load_skill_document(
    record: SkillRecord,
    *,
    max_bytes: int = 256_000,
) -> SkillDocument:
    """Load the instruction body only after identity, package, and digest revalidation.

    Args:
        record: Catalog snapshot selecting one exact Skill version. Shape:
            ``SkillRecord``; example:
            ``record=catalog.resolve("project.skills/secure-helper", "1.0.0")``.
        max_bytes: Maximum full ``SKILL.md`` size admitted for prompt loading.
            Shape: positive integer; example: ``max_bytes=256000``.

    Returns:
        ``SkillDocument`` containing the validated ``# Workflow`` instruction
        body, its instruction digest, and the current package inventory. The
        package digest still includes the guide and echo script.

    Raises:
        SkillError: If the file, parsed metadata, package inventory, declared
            files, instruction body, or instruction digest no longer matches the
            Catalog snapshot.

    Example:
        ``document = load_skill_document(catalog.resolve("project.skills/secure-helper", "1.0.0"))``
    """

    path, raw, lines = _read_skill_document_source(record, max_bytes=max_bytes)
    current_manifest, closing = _parse_complete_frontmatter(lines, path)
    _verify_loaded_manifest(record, current_manifest)
    current_package_manifest = _verify_loaded_package(
        record, current_manifest, path
    )
    instructions = _read_instruction_body(lines, closing, record)
    instruction_digest = _verify_instruction_digest(
        raw, current_package_manifest, record
    )
    return SkillDocument(
        record=record,
        instructions=instructions,
        instruction_digest=instruction_digest,
        package_manifest=current_package_manifest,
    )
