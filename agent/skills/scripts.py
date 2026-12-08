"""Session 级 Skill 脚本 ToolBinding 与 fail-closed 执行后端。

ToolRuntime 负责“是否允许这次调用”；SandboxBackend 负责“如何执行以及能否
落实批准的权限包络”。两者不能互相替代。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from agent.skills.models import (
    PackageFile,
    ScriptEntrypoint,
    SkillError,
    SkillRecord,
)
from agent.skills.parser import load_skill_document
from agent.tools import (
    ActionAssessment,
    ToolBinding,
    ToolCallContext,
    ToolDefinition,
    ToolPolicy,
    validate_json_schema,
)


SKILL_SCRIPT_EXECUTE_CAPABILITY = "skill.script.execute"


@dataclass(frozen=True)
class ScriptExecutionRequest:
    """Carry a validated project Skill invocation from the host to a backend.

    Args:
        record: Exact Catalog version being executed. Shape: ``SkillRecord``;
            example: ``record=catalog.resolve("project.skills/secure-helper", "1.0.0")``.
        entrypoint: Manifest script contract. Shape: ``ScriptEntrypoint``;
            example: ``entrypoint=record.manifest.scripts[0]`` for ``echo``.
        script_path: Resolved package file. Shape: ``Path`` under the record root;
            example: ``script_path=record.skill_root / "scripts/echo.py"``.
        arguments: Schema-validated JSON object. Shape: mapping with required text;
            example: ``arguments={"text": "next-turn"}``.
        environment: Explicit intersection of host values and declared names.
            Shape: string mapping; example: ``environment={}`` when echo declares
            no variables.

    Example:
        ``request = ScriptExecutionRequest(record, entrypoint, script_path, {"text": "next-turn"}, {})``
    """

    record: SkillRecord
    entrypoint: ScriptEntrypoint
    script_path: Path
    arguments: dict[str, Any]
    environment: Mapping[str, str]


@dataclass(frozen=True)
class _VerifiedScript:
    """Pair the resolved entrypoint path with its manifest file descriptor.

    Args:
        path: Resolved ``.py`` file inside the exact Skill package. Shape: ``Path``;
            example: ``path=record.skill_root / "scripts/echo.py"``.
        descriptor: Scanned path, size, and SHA-256. Shape: ``PackageFile``;
            example: ``descriptor=record.package_manifest.file("scripts/echo.py")``.

    Example:
        ``verified = executor._resolve_script(record, record.manifest.scripts[0])``
    """

    path: Path
    descriptor: PackageFile


class SandboxBackend(Protocol):
    """Port for an explicit script execution backend.

    A backend must report its real security level; installed/user/external Skills
    require ``security_level="strong"``. Merely claiming support is not an OS
    sandbox guarantee.

    Attributes:
        name: Stable backend label; the trusted process backend uses
            ``"trusted-python-process"``.
        security_level: Enforced isolation level; the trusted process backend uses
            ``"trusted_process"`` and is limited to builtin/project code.

    Example:
        ``backend = TrustedPythonProcessBackend(enabled=True)``
    """

    name: str
    security_level: str

    def supports(self, trust_level: str, entrypoint: ScriptEntrypoint) -> bool:
        """Report whether this backend can enforce the requested Skill contract.

        Args:
            trust_level: Catalog origin classification. Shape: trust label;
                example: ``trust_level="project"`` for secure-helper.
            entrypoint: Parsed Python script declaration. Shape: ``ScriptEntrypoint``;
                example: ``entrypoint=record.manifest.scripts[0]`` for echo.

        Returns:
            Boolean eligibility. The explicitly enabled trusted process backend accepts
            the project echo entry; it cannot authorize an installed package.

        Example:
            ``backend.supports("project", record.manifest.scripts[0])``
        """

        ...

    async def execute(self, request: ScriptExecutionRequest) -> Any:
        """Execute one verified request and return its JSON-compatible result.

        Args:
            request: Exact package/script/arguments bundle. Shape:
                ``ScriptExecutionRequest``; example:
                ``request.arguments == {"text": "next-turn"}`` for secure-helper echo.

        Returns:
            JSON-compatible backend value; echo returns ``{"echo": "next-turn"}``.

        Raises:
            SkillError: For unavailable backends or execution/protocol failures.

        Example:
            ``result = await backend.execute(request)``
        """

        ...


class DisabledSandboxBackend:
    """Default inert backend used when the host configures no executor.

    It never claims a script is executable and never falls back to running code in
    the Agent process.

    Example:
        ``backend = DisabledSandboxBackend(); backend.name == "disabled"``
    """

    name = "disabled"
    security_level = "none"

    def supports(self, trust_level: str, entrypoint: ScriptEntrypoint) -> bool:
        """Always report that this backend cannot execute a script.

        Args:
            trust_level: Package origin. Shape: trust label; example:
                ``trust_level="project"``.
            entrypoint: Parsed script contract. Shape: ``ScriptEntrypoint``;
                example: ``entrypoint=record.manifest.scripts[0]``.

        Returns:
            Always ``False``, including for the secure-helper echo script.

        Example:
            ``DisabledSandboxBackend().supports("project", entrypoint) is False``
        """

        del trust_level, entrypoint
        return False

    async def execute(self, request: ScriptExecutionRequest) -> Any:
        """Fail closed instead of running code without a configured backend.

        Args:
            request: Verified invocation that cannot be served. Shape:
                ``ScriptExecutionRequest``; example: secure-helper echo with
                ``{"text": "next-turn"}``.

        Raises:
            SkillError: Always ``sandbox_unavailable``.

        Returns:
            No value; execution raises before any script process starts.

        Example:
            ``await DisabledSandboxBackend().execute(request)  # raises sandbox_unavailable``
        """

        del request
        raise SkillError(
            "sandbox_unavailable",
            "No eligible Script SandboxBackend is configured",
        )


class TrustedPythonProcessBackend:
    """Run explicitly trusted builtin/project Python scripts in a separate process.

    This is a trusted-code convenience backend, not an OS security sandbox: it does
    not constrain filesystem, network, child processes, or the complete process
    tree. Untrusted installed/user/external packages remain ineligible.

    Args:
        enabled: Host opt-in. Shape: boolean; example: ``enabled=True`` in the
            script-execution test stack.

    Example:
        ``backend = TrustedPythonProcessBackend(enabled=True)``
    """

    name = "trusted-python-process"
    security_level = "trusted_process"

    def __init__(self, *, enabled: bool = False):
        """Store whether the host explicitly opted in to trusted process execution.

        Args:
            enabled: Opt-in flag. Shape: boolean; example:
                ``enabled=True`` for the tested project-owned echo script.

        Returns:
            None. A false value leaves the backend ineligible.

        Example:
            ``backend = TrustedPythonProcessBackend(enabled=True)``
        """

        self.enabled = enabled

    def supports(self, trust_level: str, entrypoint: ScriptEntrypoint) -> bool:
        """Accept only enabled Python entries from builtin or project packages.

        Args:
            trust_level: Catalog origin. Shape: string; example:
                ``trust_level="project"`` for ``project.skills/secure-helper``.
            entrypoint: Declared script. Shape: ``ScriptEntrypoint``; example:
                ``entrypoint=record.manifest.scripts[0]`` with ``runtime="python"``.

        Returns:
            ``True`` only when enabled, trust level is builtin/project, and runtime is
            Python. An installed secure-helper record returns ``False``.

        Example:
            ``TrustedPythonProcessBackend(enabled=True).supports("project", entrypoint)``
        """

        return (
            self.enabled
            and trust_level in {"builtin", "project"}
            and entrypoint.runtime == "python"
        )

    @staticmethod
    def _run(request: ScriptExecutionRequest) -> Any:
        """Run one synchronous JSON stdin/stdout script process.

        Args:
            request: Verified request with exact source path, limits, input, and
                filtered environment. Shape: ``ScriptExecutionRequest``;
                example: echo receives ``{"text": "next-turn"}``.

        Returns:
            Parsed JSON value from stdout; the echo fixture returns
            ``{"echo": "next-turn"}``.

        Raises:
            SkillError: ``script_timeout``, ``script_output_limit_exceeded``,
                ``script_failed``, or ``invalid_script_output`` for the corresponding
                process/protocol failure.

        Example:
            ``TrustedPythonProcessBackend._run(request)``
        """

        entrypoint = request.entrypoint
        payload = json.dumps(
            request.arguments,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        environment = {
            # 不继承 os.environ，避免把宿主 token/secret 无意传入脚本。
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            **dict(request.environment),
        }
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(request.script_path)],
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=request.record.skill_root,
                env=environment,
                timeout=entrypoint.timeout_ms / 1000,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SkillError(
                "script_timeout",
                f"Script {entrypoint.id!r} exceeded {entrypoint.timeout_ms}ms",
            ) from exc
        if (
            len(completed.stdout) > entrypoint.output_bytes
            or len(completed.stderr) > entrypoint.output_bytes
        ):
            raise SkillError(
                "script_output_limit_exceeded",
                f"Script {entrypoint.id!r} exceeded its output limit",
            )
        if completed.returncode != 0:
            stderr = completed.stderr.decode("utf-8", errors="replace")
            raise SkillError(
                "script_failed",
                f"Script {entrypoint.id!r} exited {completed.returncode}: "
                f"{stderr[:2_000]}",
            )
        try:
            return json.loads(completed.stdout.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise SkillError(
                "invalid_script_output",
                f"Script {entrypoint.id!r} must emit one JSON value",
            ) from exc

    async def execute(self, request: ScriptExecutionRequest) -> Any:
        """Move the blocking process run off the Agent event loop.

        Args:
            request: Verified JSON script request. Shape: ``ScriptExecutionRequest``;
                example: secure-helper echo with ``{"text": "next-turn"}``.

        Returns:
            Awaitable resolving to the backend JSON value, ``{"echo": "next-turn"}``
            for the fixture.

        Raises:
            SkillError: Propagates the structured process timeout/output/exit/JSON
                errors from ``_run``.

        Example:
            ``result = await backend.execute(request)``
        """

        return await asyncio.to_thread(self._run, request)


class ScriptExecutor:
    """Revalidate package identity, select an eligible backend, and build script Tools.

    ToolBinding still passes through ToolRuntime permission and approval policy;
    direct ``execute`` calls repeat schema, package, and file checks.

    Args:
        backend: Optional execution port. Shape: ``SandboxBackend | None``;
            example: ``backend=TrustedPythonProcessBackend(enabled=True)`` for the
            trusted project fixture; omission selects the disabled backend.
        environment: Host values that may be passed only when declared by a script.
            Shape: string mapping or ``None``; example:
            ``environment={"LANG": "C.UTF-8"}``.

    Example:
        ``executor = ScriptExecutor(TrustedPythonProcessBackend(enabled=True))``
    """

    def __init__(
        self,
        backend: SandboxBackend | None = None,
        *,
        environment: Mapping[str, str] | None = None,
    ):
        """Configure the backend and explicit host environment values.

        Args:
            backend: Backend port or ``None``. Shape: ``SandboxBackend | None``;
                example: ``backend=TrustedPythonProcessBackend(enabled=True)``.
            environment: Host variables eligible for manifest-declared injection.
                Shape: string mapping or ``None``; example:
                ``environment={"LANG": "C.UTF-8"}``.

        Returns:
            None. If no backend is supplied, scripts remain disabled.

        Example:
            ``executor = ScriptExecutor(TrustedPythonProcessBackend(enabled=True), environment={"LANG": "C.UTF-8"})``
        """

        self.backend = backend or DisabledSandboxBackend()
        self.environment = dict(environment or {})

    def can_execute(
        self,
        record: SkillRecord,
        entrypoint: ScriptEntrypoint,
    ) -> bool:
        """Check trust-level and backend eligibility without executing the script.

        Args:
            record: Catalog package record. Shape: ``SkillRecord``; example:
                ``record=catalog.resolve("project.skills/secure-helper", "1.0.0")``.
            entrypoint: Script declaration from that record. Shape:
                ``ScriptEntrypoint``; example: ``entrypoint=record.manifest.scripts[0]``.

        Returns:
            Boolean eligibility. The enabled trusted process backend accepts this
            project entry; the same backend rejects an installed record.

        Example:
            ``executor.can_execute(record, entrypoint) is True``
        """

        if record.trust_level in {"installed", "user", "external"}:
            return (
                self.backend.security_level == "strong"
                and self.backend.supports(record.trust_level, entrypoint)
            )
        return self.backend.supports(record.trust_level, entrypoint)

    def _require_backend(
        self,
        record: SkillRecord,
        entrypoint: ScriptEntrypoint,
    ) -> None:
        """Enforce backend eligibility before validating or reading script files.

        Args:
            record: Package whose trust label constrains execution. Shape:
                ``SkillRecord``; example: secure-helper with ``trust_level="project"``.
            entrypoint: Declared Python script. Shape: ``ScriptEntrypoint``;
                example: the fixture's ``echo`` entry.

        Raises:
            SkillError: ``sandbox_unavailable`` when the backend cannot serve that
                trust level; this happens before script file access.

        Returns:
            None when execution is eligible.

        Example:
            ``executor._require_backend(record, entrypoint)``
        """
        if not self.can_execute(record, entrypoint):
            raise SkillError(
                "sandbox_unavailable",
                f"Backend {self.backend.name!r} is not eligible for "
                f"{record.trust_level!r} Skill code",
            )

    @staticmethod
    def _validate_arguments(
        entrypoint: ScriptEntrypoint,
        arguments: dict[str, Any],
    ) -> None:
        """Validate normalized invocation input against the script's JSON Schema.

        Args:
            entrypoint: Script contract with required string ``text`` input. Shape:
                ``ScriptEntrypoint``; example: secure-helper's ``echo`` declaration.
            arguments: JSON object for this call. Shape: mapping with string ``text``;
                example: ``arguments={"text": "next-turn"}``.

        Raises:
            SkillError: ``invalid_script_arguments`` if ``text`` is absent or has a
                non-string value.

        Returns:
            None when the input matches the declaration.

        Example:
            ``ScriptExecutor._validate_arguments(entrypoint, {"text": "next-turn"})``
        """
        try:
            validate_json_schema(arguments, entrypoint.args_schema)
        except ValueError as exc:
            raise SkillError(
                "invalid_script_arguments",
                f"Arguments for {entrypoint.id!r} do not match its schema: {exc}",
            ) from exc

    @staticmethod
    def _resolve_script(
        record: SkillRecord,
        entrypoint: ScriptEntrypoint,
    ) -> _VerifiedScript:
        """Revalidate the whole package and resolve one declared script file.

        Args:
            record: Catalog snapshot for the package. Shape: ``SkillRecord``;
                example: ``project.skills/secure-helper@1.0.0``.
            entrypoint: Script path declared in that record. Shape:
                ``ScriptEntrypoint``; example: ``path="scripts/echo.py"``.

        Returns:
            ``_VerifiedScript`` with resolved path and package descriptor for
            ``scripts/echo.py``.

        Raises:
            SkillError: If package digest changed, script is absent, or resolution
                escapes the package root.

        Example:
            ``verified = ScriptExecutor._resolve_script(record, entrypoint)``
        """
        document = load_skill_document(record)
        # Re-scan the whole package instead of trusting the Catalog snapshot.
        if document.package_digest != record.package_manifest.package_digest:
            raise SkillError(
                "skill_package_changed",
                "Script package changed before execution",
            )
        descriptor = document.package_manifest.file(entrypoint.path)
        if descriptor is None:
            raise SkillError(
                "declared_package_file_missing",
                f"Script {entrypoint.path!r} is missing",
            )
        root = record.skill_root.resolve(strict=True)
        script_path = root.joinpath(*entrypoint.path.split("/")).resolve(strict=True)
        try:
            script_path.relative_to(root)
        except ValueError as exc:
            raise SkillError(
                "script_path_escape",
                "Script entrypoint escaped its exact package root",
            ) from exc
        return _VerifiedScript(path=script_path, descriptor=descriptor)

    @staticmethod
    def _verify_script_file(
        verified: _VerifiedScript,
        entrypoint: ScriptEntrypoint,
    ) -> None:
        """Verify the script remains a regular file with its recorded package digest.

        Args:
            verified: Resolved path and package descriptor. Shape: ``_VerifiedScript``;
                example: the result of resolving ``scripts/echo.py``.
            entrypoint: Contract used in diagnostics. Shape: ``ScriptEntrypoint``;
                example: secure-helper's ``echo`` entry.

        Raises:
            SkillError: For unreadable/unsafe files, changes during read, or size/hash
                mismatch against the package inventory.

        Returns:
            None when the file still matches the Catalog package.

        Example:
            ``ScriptExecutor._verify_script_file(verified, entrypoint)``
        """
        try:
            before = verified.path.lstat()
            raw = verified.path.read_bytes()
            after = verified.path.lstat()
        except OSError as exc:
            raise SkillError(
                "script_read_error",
                f"Cannot verify script {entrypoint.id!r}: {exc}",
            ) from exc
        reparse = bool(
            getattr(before, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        )
        if reparse or not stat.S_ISREG(before.st_mode):
            raise SkillError(
                "script_unsafe_entry",
                "Script entrypoint is not a regular package file",
            )
        if (
            (before.st_size, before.st_mtime_ns, getattr(before, "st_ino", None))
            != (after.st_size, after.st_mtime_ns, getattr(after, "st_ino", None))
            or len(raw) != verified.descriptor.size
            or "sha256:" + hashlib.sha256(raw).hexdigest()
            != verified.descriptor.sha256
        ):
            raise SkillError(
                "skill_package_changed",
                "Script entrypoint changed while it was being verified",
            )

    def _select_environment(
        self,
        entrypoint: ScriptEntrypoint,
    ) -> dict[str, str]:
        """Pass only variables both declared by the script and supplied by the host.

        Args:
            entrypoint: Manifest list of allowed environment names. Shape:
                ``ScriptEntrypoint``; example: echo declares no environment names.

        Returns:
            Mapping containing only the declaration/host intersection. It is ``{}``
            for secure-helper echo, even when the host has unrelated variables.

        Example:
            ``environment = executor._select_environment(entrypoint)``
        """
        # A manifest declaration and a host value are both required; neither
        # side alone can inject an environment variable.
        return {
            name: self.environment[name]
            for name in entrypoint.environment
            if name in self.environment
        }

    async def _run_backend(
        self,
        record: SkillRecord,
        entrypoint: ScriptEntrypoint,
        verified: _VerifiedScript,
        arguments: dict[str, Any],
        environment: Mapping[str, str],
    ) -> Any:
        """Send one already-validated request to the selected execution backend.

        Args:
            record: Package identity and trust context. Shape: ``SkillRecord``;
                example: ``project.skills/secure-helper@1.0.0``.
            entrypoint: Validated script contract. Shape: ``ScriptEntrypoint``;
                example: ``echo`` at ``scripts/echo.py``.
            verified: Resolved manifest-bound path. Shape: ``_VerifiedScript``;
                example: descriptor for ``scripts/echo.py``.
            arguments: Input after schema validation. Shape: JSON object;
                example: ``arguments={"text": "next-turn"}``.
            environment: Filtered host variables. Shape: string mapping;
                example: ``environment={}`` for this script.

        Returns:
            Backend JSON result; the test echo script returns
            ``{"echo": "next-turn"}``.

        Example:
            ``result = await executor._run_backend(record, entrypoint, verified, {"text": "next-turn"}, {})``
        """
        return await self.backend.execute(ScriptExecutionRequest(
            record=record,
            entrypoint=entrypoint,
            script_path=verified.path,
            arguments=arguments,
            environment=environment,
        ))

    @staticmethod
    def _validate_output(
        entrypoint: ScriptEntrypoint,
        value: Any,
    ) -> None:
        """Validate backend JSON against the optional declared output schema.

        Args:
            entrypoint: Contract whose schema requires string ``echo``. Shape:
                ``ScriptEntrypoint``; example: secure-helper's echo entry.
            value: Backend JSON value. Shape: object with string ``echo``;
                example: ``value={"echo": "next-turn"}``.

        Raises:
            SkillError: ``invalid_script_output`` when the value violates the schema.

        Returns:
            None when output is valid or no output schema was declared.

        Example:
            ``ScriptExecutor._validate_output(entrypoint, {"echo": "next-turn"})``
        """
        if entrypoint.output_schema is None:
            return
        try:
            validate_json_schema(value, entrypoint.output_schema)
        except ValueError as exc:
            raise SkillError(
                "invalid_script_output",
                f"Output from {entrypoint.id!r} does not match its schema: {exc}",
            ) from exc

    async def execute(
        self,
        record: SkillRecord,
        entrypoint: ScriptEntrypoint,
        arguments: dict[str, Any],
    ) -> Any:
        """Execute a declared entry through eligibility, schema, package, file, and output checks.

        Args:
            record: Catalog record whose package and trust are revalidated. Shape:
                ``SkillRecord``; example:
                ``catalog.resolve("project.skills/secure-helper", "1.0.0")``.
            entrypoint: Declared Python script. Shape: ``ScriptEntrypoint``;
                example: ``record.manifest.scripts[0]`` for ``echo``.
            arguments: JSON arguments. Shape: required string field ``text``;
                example: ``arguments={"text": "next-turn"}``.

        Returns:
            Backend JSON value after output-schema validation. The tested echo call
            returns ``{"echo": "next-turn"}``.

        Raises:
            SkillError: For backend ineligibility, bad input, package/file changes,
                execution timeout/output/exit failures, or invalid output.

        Example:
            ``result = await executor.execute(record, entrypoint, {"text": "next-turn"})``
        """
        self._require_backend(record, entrypoint)
        self._validate_arguments(entrypoint, arguments)
        verified = self._resolve_script(record, entrypoint)
        self._verify_script_file(verified, entrypoint)
        environment = self._select_environment(entrypoint)
        value = await self._run_backend(
            record,
            entrypoint,
            verified,
            arguments,
            environment,
        )
        self._validate_output(entrypoint, value)
        return value

    def binding(
        self,
        record: SkillRecord,
        entrypoint: ScriptEntrypoint,
    ) -> ToolBinding:
        """Create a ToolBinding tied to the exact package digest and script entry.

        Args:
            record: Catalog package record. Shape: ``SkillRecord``;
                example: ``project.skills/secure-helper@1.0.0``.
            entrypoint: Declared script contract. Shape: ``ScriptEntrypoint``;
                example: ``echo`` with input ``text`` and output ``echo``.

        Returns:
            Session-scoped ``ToolBinding`` whose generated name/capability identity
            includes the package digest, preventing old approvals from being reused for
            a changed package. Its handler still routes through ToolRuntime policy.

        Example:
            ``binding = executor.binding(record, record.manifest.scripts[0])``
        """

        package_digest = record.package_manifest.package_digest
        identity = (
            f"{record.skill_id}@{record.manifest.version}:"
            f"{package_digest}:{entrypoint.id}"
        )
        suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
        safe_id = "".join(
            char if char.isalnum() or char == "_" else "_"
            for char in entrypoint.id
        )
        tool_name = f"skill_script_{safe_id}_{suffix}"
        capability_id = f"skill.script:{identity}"
        resource_domains = {"skill_package"}
        if entrypoint.filesystem_read or entrypoint.filesystem_write:
            resource_domains.add("local_filesystem")

        def analyze(
            arguments: dict,
            context: ToolCallContext,
        ) -> ActionAssessment:
            """Assess this script call using its declared effects, targets, and Session.

            Args:
                arguments: Normalized model input. Shape: object with string ``text``;
                    example: ``arguments={"text": "next-turn"}``.
                context: Host-created Tool call identity. Shape: ``ToolCallContext``;
                    example: a call in session ``"session"`` for the dynamic echo Tool.

            Returns:
                ``ActionAssessment`` with execute effect, ``skill_package`` resource domain,
                and a fingerprint bound to package identity, session, and normalized input.

            Example:
                ``assessment = analyze({"text": "next-turn"}, call_context)``
            """

            payload = json.dumps(
                arguments,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            fingerprint = hashlib.sha256(
                # 审批指纹绑定入口身份、Session 与规范化参数。
                (
                    identity
                    + "\0"
                    + context.session_id
                    + "\0"
                    + payload
                ).encode("utf-8")
            ).hexdigest()
            untrusted = record.trust_level not in {"builtin", "project"}
            resources = tuple(dict.fromkeys(
                (*entrypoint.filesystem_read, *entrypoint.filesystem_write)
            ))
            lowered_targets = " ".join(resources).casefold()
            secret_target = any(
                marker in lowered_targets
                for marker in (".env", "secret", "credential", "private_key")
            )
            unresolved_target = any(
                not scope.startswith(("${WORKSPACE}/", "${SKILL_DIR}/"))
                for scope in resources
            )
            sensitive_environment = any(
                marker in name.casefold()
                for name in entrypoint.environment
                for marker in ("secret", "token", "password", "key")
            )
            risk_flags = set()
            if untrusted:
                risk_flags.add("untrusted_code")
            if secret_target:
                risk_flags.add("protected_path")
            if unresolved_target:
                risk_flags.add("unresolved_target")
            return ActionAssessment(
                effects=entrypoint.possible_effects,
                resource_domains=frozenset(resource_domains),
                resolved_resources=resources,
                sensitivity=(
                    "secret"
                    if secret_target or sensitive_environment
                    else "normal"
                ),
                reversibility=entrypoint.reversibility,
                risk_flags=frozenset(risk_flags),
                risk_level=(
                    "high"
                    if untrusted or secret_target or sensitive_environment
                    else "medium"
                    if entrypoint.filesystem_write
                    else "low"
                ),
                requested_permissions=tuple(sorted(
                    f"filesystem.read:{scope}"
                    for scope in entrypoint.filesystem_read
                )) + tuple(sorted(
                    f"filesystem.write:{scope}"
                    for scope in entrypoint.filesystem_write
                )) + tuple(sorted(
                    f"environment:{name}"
                    for name in entrypoint.environment
                )),
                summary=f"Run {record.skill_id} script {entrypoint.id}",
                assessment_fingerprint=fingerprint,
            )

        async def handler(**arguments):
            """Adapt an authorized ToolRuntime call to the validated script executor.

            Args:
                arguments: Keyword arguments normalized by ToolRuntime. Shape: required
                    string ``text`` field; example: ``arguments={"text": "next-turn"}``.

            Returns:
                The script backend JSON result; secure-helper echo returns
                ``{"echo": "next-turn"}``.

            Raises:
                SkillError: Propagates schema, package verification, backend, and execution
                    failures from ``ScriptExecutor.execute``.

            Example:
                ``result = await handler(text="next-turn")``
            """

            return await self.execute(record, entrypoint, arguments)

        return ToolBinding(
            capability_id=capability_id,
            definition=ToolDefinition(
                name=tool_name,
                description=entrypoint.description,
                input_schema=entrypoint.args_schema,
                output_schema=entrypoint.output_schema,
                schema_version="skill-script-v1",
            ),
            handler=handler,
            policy=ToolPolicy(
                possible_effects=entrypoint.possible_effects,
                resource_domains=frozenset(resource_domains),
                default_risk="medium",
                reversibility=entrypoint.reversibility,
                analyzer=analyze,
                sandbox_profile=self.backend.name,
                timeout_ms=entrypoint.timeout_ms,
                idempotency=entrypoint.idempotency,
            ),
            provider=f"skill:{record.skill_id}",
            authorization_capability_id=SKILL_SCRIPT_EXECUTE_CAPABILITY,
            owner_skill_id=record.skill_id,
            owner_skill_digest=package_digest,
        )
