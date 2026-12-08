"""Per-novel Git checkpoints for the filesystem Workspace.

Only changed files are stored by Git.  Neo4j keeps its independent transaction
boundary; ``.novelagi`` remains an ignored control-plane directory containing the
chapter journal and small checkpoint manifests."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4


class WorkspaceRestoreConflict(RuntimeError):
    """Refuse a Git restore when the repository is no longer checkpoint-owned.

    A restore requires a recorded HEAD, an unchanged index and ownership
    evidence for every changed workspace file. The exception carries the
    conflicting observation so a caller can report what needs to be verified.

    Args:
        checkpoint_id: Checkpoint whose restore was requested.
        reason: Stable conflict reason, such as ``"head_changed"`` or
            ``"worktree_or_index_dirty"``.
        current_head: Current full HEAD SHA, or ``None`` for an unborn branch.
        expected_heads: Checkpoint-owned full SHAs accepted by the preflight.
        status: Porcelain status lines observed before the refusal.
    """

    def __init__(
        self,
        checkpoint_id: str,
        *,
        reason: str,
        current_head: str | None,
        expected_heads: tuple[str, ...],
        status: tuple[str, ...] = (),
    ) -> None:
        self.checkpoint_id = checkpoint_id
        self.reason = reason
        self.current_head = current_head
        self.expected_heads = expected_heads
        self.status = status
        detail = {
            "checkpoint_id": checkpoint_id,
            "reason": reason,
            "current_head": current_head,
            "expected_heads": expected_heads,
            "status": status,
        }
        super().__init__(f"workspace restore refused: {detail}")


class GitWorkspaceCheckpointStore:
    """Create, commit, and restore exact revisions for one novel Workspace.

    The Workspace root is one novel. The first checkpoint creates a local Git
    repository and stores its baseline revision; checkpoint manifests and journals
    under ``.novelagi`` remain outside chapter commits. The store never contacts a
    remote repository.

    Args:
        workspace_root: Root of one novel Workspace, such as
            ``Path("novels/tcjbf")`` containing ``chapters/``, ``outline/``, and
            the hidden ``.novelagi/`` control directory.

    Returns:
        A store bound to the resolved Workspace root. Its checkpoints identify
        immutable base commits and optional verified output commits.

    Example:
        ``store = GitWorkspaceCheckpointStore(Path("novels/tcjbf")); base = store.create("a1b2c3")``
        records the current chapter-writing state before the chapter-12 saga writes
        approved text."""

    def __init__(self, workspace_root: str | Path):
        """Set the per-novel root and ignored checkpoint-manifest directory.

        Args:
            workspace_root: Workspace directory path; e.g. ``Path("novels/demo")``.

        Returns:
            None. The resolved root is stored on the instance.

        Example:
            ``store = GitWorkspaceCheckpointStore("novels/demo")``."""
        self.workspace_root = Path(workspace_root).resolve()
        self.checkpoint_root = self.workspace_root / ".novelagi" / "checkpoints"

    def _manifest_path(self, checkpoint_id: str) -> Path:
        """Validate a lowercase hexadecimal ID and locate its JSON manifest.

        Args:
            checkpoint_id: Non-empty lowercase hex string; e.g. ``"a1b2c3"``.

        Returns:
            Resolved manifest ``Path`` below ``.novelagi/checkpoints``.

        Raises:
            ValueError: If the ID is empty or includes a non-lowercase-hex character.

        Example:
            ``store = GitWorkspaceCheckpointStore(Path("novels/tcjbf")); path = store._manifest_path("a1b2c3")`` resolves to the ignored control manifest for that checkpoint ID."""
        if not checkpoint_id or any(char not in "0123456789abcdef" for char in checkpoint_id):
            raise ValueError("checkpoint_id must be a lowercase hex digest")
        path = (self.checkpoint_root / f"{checkpoint_id}.json").resolve()
        path.relative_to(self.checkpoint_root.resolve())
        return path

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        """Run Git in the Workspace root and optionally raise on failure.

        Args:
            *args: Git command arguments; e.g. ``"status", "--porcelain"``.
            check: Whether a non-zero exit code raises RuntimeError; defaults true; e.g. ``check=True``.

        Returns:
            CompletedProcess with captured UTF-8 stdout/stderr; for
            ``git status --porcelain``, empty ``stdout`` means the Workspace tree
            has no tracked changes.

        Raises:
            RuntimeError: If ``check`` is true and Git exits non-zero.

        Example:
            ``store = GitWorkspaceCheckpointStore(Path("novels/tcjbf")); result = store._git("status", "--porcelain")`` checks for uncommitted Workspace changes before a checkpoint commit."""
        result = subprocess.run(
            ["git", *args],
            cwd=self.workspace_root,
            # Git never consumes interactive input. In a SERVICE Worker the
            # inherited stdin is the control pipe, not a terminal; inheriting
            # it can block Git startup before any repository operation runs.
            stdin=subprocess.DEVNULL,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if check and result.returncode != 0:
            message = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"workspace git {' '.join(args)} failed: {message}")
        return result

    def _ensure_repository(self) -> None:
        """Initialize local Git metadata and exclude checkpoint control data.

        Args:
            None; the configured Workspace root is used.

        Returns:
            None. Existing repositories keep their history; local identity is set and
            ``.novelagi/`` is added to the repository's exclude file if missing.

        Example:
            ``store = GitWorkspaceCheckpointStore(Path("novels/tcjbf")); store._ensure_repository()``
            prepares the novel-local repository without staging its journal or checkpoint
            manifests."""
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        if not (self.workspace_root / ".git").exists():
            self._git("init", "--quiet")
        # Repository-local identity avoids depending on a developer's global Git
        # configuration and clearly identifies machine-created checkpoint commits.
        self._git("config", "user.name", "Zhijuan Workspace")
        self._git("config", "user.email", "workspace@novelagi.local")
        info = self.workspace_root / ".git" / "info"
        info.mkdir(parents=True, exist_ok=True)
        exclude = info / "exclude"
        current = exclude.read_text(encoding="utf-8") if exclude.is_file() else ""
        if ".novelagi/" not in current.splitlines():
            with exclude.open("a", encoding="utf-8") as handle:
                if current and not current.endswith("\n"):
                    handle.write("\n")
                handle.write(".novelagi/\n")

    def _head(self) -> str | None:
        """Read HEAD without raising when the repository has no commit yet.

        Args:
            None.

        Returns:
            Full Git commit hash, or ``None`` when no checkpoint baseline commit has been created in this Workspace repository yet.

        Example:
            ``store = GitWorkspaceCheckpointStore(Path("novels/tcjbf")); head = store._head()`` reads the Workspace repository's current commit, if any."""
        result = self._git("rev-parse", "--verify", "HEAD", check=False)
        return result.stdout.strip() if result.returncode == 0 else None

    def _status_lines(self) -> tuple[str, ...]:
        """Return all tracked, staged, and untracked worktree status lines.

        Returns:
            Tuple of Git porcelain-v1 lines.  Ignored ``.novelagi`` control
            files are intentionally absent, while user-created untracked files
            remain visible to the restore guard.
        """
        output = self._git(
            "status", "--porcelain=v1", "--untracked-files=all"
        ).stdout
        return tuple(line for line in output.splitlines() if line)

    def read(self, checkpoint_id: str) -> dict:
        """Read and validate one checkpoint manifest without changing Git.

        Args:
            checkpoint_id: Lowercase hexadecimal checkpoint identifier.

        Returns:
            The JSON manifest containing the immutable base and optional
            committed Workspace revision.

        Raises:
            FileNotFoundError: If the checkpoint manifest is absent.
            ValueError: If the manifest identity or required base revision is
                malformed.
        """
        manifest_path = self._manifest_path(checkpoint_id)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Workspace checkpoint not found: {checkpoint_id}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("checkpoint_id") != checkpoint_id:
            raise ValueError("Workspace checkpoint manifest identity mismatch")
        base_commit = manifest.get("base_commit")
        if not isinstance(base_commit, str) or not base_commit:
            raise ValueError("Workspace checkpoint has no base commit")
        workspace_commit = manifest.get("workspace_commit")
        if workspace_commit is not None and not isinstance(workspace_commit, str):
            raise ValueError("Workspace checkpoint has an invalid workspace commit")
        return manifest

    def _check_head(self, checkpoint_id: str, manifest: dict) -> str:
        """Return the current HEAD only if the checkpoint owns that revision.

        Args:
            checkpoint_id: Checkpoint being restored.
            manifest: Validated checkpoint manifest.

        Raises:
            WorkspaceRestoreConflict: If the current repository is not an exact
                checkpoint-owned state.
        """
        current_head = self._head() if (self.workspace_root / ".git").exists() else None
        expected_heads = tuple(
            commit
            for commit in (manifest.get("base_commit"), manifest.get("workspace_commit"))
            if isinstance(commit, str) and commit
        )
        if current_head not in expected_heads:
            raise WorkspaceRestoreConflict(
                checkpoint_id,
                reason="head_changed",
                current_head=current_head,
                expected_heads=expected_heads,
            )
        return current_head

    def _write_manifest(self, manifest: dict) -> None:
        path = self._manifest_path(manifest["checkpoint_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as file:
                json.dump(manifest, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _file_token(path: Path) -> str | None:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"expected a regular workspace file: {path.name}")
        if not path.exists():
            return None
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    def record_replacement(self, checkpoint_id: str, target: Path, temporary: Path) -> None:
        """Record the exact bytes of a VFS replacement before it becomes visible.

        Args:
            checkpoint_id: Active saga's checkpoint.
            target: Existing or new VFS destination.
            temporary: Complete sibling file prepared by the VFS.

        Raises:
            WorkspaceRestoreConflict: HEAD moved or the destination differs from
                the last recorded result (or from Git on the first replacement).
        """
        path = target.relative_to(self.workspace_root)
        if path.parts[0] == ".novelagi":
            return
        manifest = self.read(checkpoint_id)
        head = self._check_head(checkpoint_id, manifest)
        name = path.as_posix()
        writes = manifest.setdefault("replacements", {})
        old = self._file_token(target)
        previous = writes.get(name)
        if previous is None:
            indexed = self._git("rev-parse", "--verify", f"HEAD:{name}", check=False)
            actual = self._git("hash-object", "--path", name, "--", str(target)).stdout if old is not None else ""
            clean = indexed.stdout.strip() == actual.strip()
        else:
            clean = old == previous["after"]
        clean = clean and self._git("--literal-pathspecs", "diff", "--cached", "--quiet", "HEAD", "--", name,
                                    check=False).returncode == 0
        if not clean:
            raise WorkspaceRestoreConflict(checkpoint_id, reason="worktree_or_index_dirty",
                                           current_head=head, expected_heads=(head,), status=(name,))
        writes[name] = {"baseline": old if previous is None else previous["baseline"],
                        "before": old, "after": self._file_token(temporary)}
        self._write_manifest(manifest)
        if self._file_token(target) != old:
            self._refuse_dirty(manifest, head, {name: "M"})

    def _owned_changes(self, manifest: dict, head: str, *, committing: bool) -> tuple[tuple[str, str], ...]:
        changes = dict((name, state) for state, name in self._pending_paths())
        writes = manifest.get("replacements", {})
        at_base = head == manifest["base_commit"]
        if any(state not in {" M", "??"} or not at_base or name not in writes for name, state in changes.items()):
            self._refuse_dirty(manifest, head, changes)
        for name, intent in writes.items():
            token = self._file_token(self.workspace_root / name)
            allowed = {intent["after"]}
            if at_base and not committing:
                allowed.update((intent["baseline"], intent["before"]))
            if token not in allowed:
                self._refuse_dirty(manifest, head, changes | {name: "M"})
            if at_base and token != intent["baseline"]:
                changes[name] = "??" if intent["baseline"] is None else " M"
        return tuple((state, name) for name, state in changes.items())

    @staticmethod
    def _refuse_dirty(manifest: dict, head: str, changes: dict[str, str]) -> None:
        raise WorkspaceRestoreConflict(
            manifest["checkpoint_id"], reason="worktree_or_index_dirty", current_head=head,
            expected_heads=(head,), status=tuple(f"{state} {name}" for name, state in changes.items()),
        )

    def _pending_paths(self) -> tuple[tuple[str, str], ...]:
        status = self._git("status", "--porcelain=v1", "--untracked-files=all", "--no-renames", "-z").stdout
        return tuple((entry[:2], entry[3:]) for entry in status.split("\0") if entry)

    def _commit_all(self, message: str, paths: tuple[str, ...] | None = None) -> str:
        """Stage the selected Workspace changes and create a local commit.

        Args:
            message: Git commit message; e.g. ``"chapter checkpoint"``.
            paths: Exact verified paths, or ``None`` for an initial baseline.

        Returns:
            Full hash of the new local Workspace commit.

        Raises:
            RuntimeError: If any required Git command fails.

        Example:
            ``store = GitWorkspaceCheckpointStore(Path("novels/tcjbf")); commit = store._commit_all("chapter 12 pre-write checkpoint")`` records the current Workspace files before chapter 12 is written."""
        if paths is None:
            self._git("add", "--all")
        elif paths:
            self._git("--literal-pathspecs", "add", "--all", "--", *paths)
        self._git("commit", "--quiet", "--allow-empty", "-m", message)
        return self._git("rev-parse", "HEAD").stdout.strip()

    def create(self, checkpoint_id: str) -> dict:
        """Return or create an immutable base revision for one chapter attempt.

        Args:
            checkpoint_id: Lowercase hexadecimal checkpoint ID; e.g. ``"a1b2c3"``.

        Returns:
            Manifest mapping with ``checkpoint_id``, ``backend``, ``base_commit``,
            ``workspace_commit`` and ``directories``; ``base_commit`` is the full Git commit at the
            checkpoint boundary, while ``workspace_commit`` remains ``None`` until
            a verified Workspace revision is committed.

        Raises:
            ValueError: If the checkpoint ID is unsafe.
            WorkspaceRestoreConflict: If an existing repository has an
                uncommitted baseline and cannot be safely captured.
            RuntimeError: If Git setup or baseline commit fails.

        Example:
            ``manifest = store.create("a1b2c3")`` records the current Git HEAD as the rollback base for that chapter attempt; repeated creation returns the existing manifest rather than moving its base."""
        manifest_path = self._manifest_path(checkpoint_id)
        if manifest_path.is_file():
            return json.loads(manifest_path.read_text(encoding="utf-8"))

        self._ensure_repository()
        head = self._head()
        changes = self._pending_paths()
        if any(state != "??" and state[0] != " " for state, _ in changes):
            raise WorkspaceRestoreConflict(
                checkpoint_id,
                reason="checkpoint_baseline_index_dirty",
                current_head=head,
                expected_heads=(head,) if head else (),
                status=tuple(f"{state} {path}" for state, path in changes),
            )
        if head is None or changes:
            head = self._commit_all(f"Zhijuan checkpoint base {checkpoint_id[:12]}",
                                    tuple(path for _, path in changes))
        manifest = {
            "checkpoint_id": checkpoint_id,
            "backend": "git",
            "base_commit": head,
            "workspace_commit": None,
            "directories": self._directory_snapshot(),
        }
        self._write_manifest(manifest)
        return manifest

    def read_committed_json(self, revision: str, path: str) -> dict:
        """Read a JSON object from the exact recorded Workspace revision.

        Args:
            revision: Full Git commit ID stored in a checkpoint manifest.
            path: Normalized, repository-relative path to the required record.

        Returns:
            JSON content from the commit, independent of later working files.

        Raises:
            ValueError: The commit ID or JSON object is invalid.
            RuntimeError: Git cannot read the requested record.
        """
        if len(revision) not in {40, 64} or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("invalid Workspace revision")
        result = json.loads(self._git("show", f"{revision}:{path}").stdout)
        if not isinstance(result, dict):
            raise ValueError("committed Workspace record is not a JSON object")
        return result

    def _directory_snapshot(self) -> list[str]:
        """Capture non-control directories that Git cannot retain when empty."""
        result = []
        for root, directories, _ in os.walk(self.workspace_root, followlinks=False):
            directories[:] = sorted(name for name in directories if name not in {".git", ".novelagi"}
                                    and not (Path(root) / name).is_symlink())
            result.extend((Path(root) / name).relative_to(self.workspace_root).as_posix() for name in directories)
        return result

    def _restore_directories(self, directories: list[str]) -> None:
        """Recreate captured layout after Git cleanup, rejecting scope escapes.

        No document or starter file is synthesized here. For legacy manifests,
        the caller supplies the pre-clean layout because Git has no directory
        history; newer manifests supply the exact captured checkpoint layout.
        """
        paths = [(self.workspace_root / name).resolve() for name in directories]
        for path in paths:
            relative = path.relative_to(self.workspace_root)
            if not relative.parts or relative.parts[0] in {".git", ".novelagi"}:
                raise ValueError("checkpoint directory is outside workspace content")
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)

    def commit(self, checkpoint_id: str, message: str, *, verified_writes: bool = False) -> dict:
        """Commit the verified Workspace projection and record its commit hash.

        Args:
            checkpoint_id: Existing checkpoint ID; e.g. ``"a1b2c3"``.
            message: Commit message; e.g. ``"chapter 12 committed"``.

        Returns:
            Updated manifest mapping with a string ``workspace_commit`` hash.

        Raises:
            ValueError: If the checkpoint ID is unsafe.
            FileNotFoundError: If no checkpoint manifest exists.
            WorkspaceRestoreConflict: If HEAD has moved outside the checkpoint
                revision set.
            RuntimeError: If Git fails to create the commit.

        Example:
            ``manifest = store.commit("a1b2c3", "chapter 12 verified outputs")`` records the verified chapter-output commit for the existing checkpoint."""
        manifest = self.read(checkpoint_id)
        current_head = self._check_head(checkpoint_id, manifest)
        paths = (tuple(name for _, name in self._owned_changes(manifest, current_head, committing=True))
                 if verified_writes else None)
        manifest["workspace_commit"] = self._commit_all(message, paths)
        self._write_manifest(manifest)
        return manifest

    def restore(self, checkpoint_id: str) -> dict:
        """Restore Workspace files and the captured directory layout.

        New manifests restore the exact checkpoint directory set. Git never
        recorded empty directories in legacy manifests, so those preserve the
        observed directory skeleton without synthesizing document contents.

        Args:
            checkpoint_id: Existing checkpoint ID; e.g. ``"a1b2c3"``.

        Returns:
            Mapping ``{"checkpoint_id": str, "backend": "git", "restored_commit": str}`` containing the restored full Git commit identity.

        Raises:
            ValueError: If the checkpoint ID or a directory escapes content scope.
            FileNotFoundError: If no checkpoint manifest exists.
            WorkspaceRestoreConflict: If HEAD, the index, or the worktree has
                changes outside the checkpoint's evidence.
            RuntimeError: If Git reset/cleanup fails.

        Example:
            ``result = store.restore("a1b2c3")`` resets tracked Workspace files to that attempt's immutable base commit and returns the restored commit identity."""
        manifest = self.read(checkpoint_id)
        base_commit = manifest["base_commit"]
        directories = manifest.get("directories")
        if directories is None:
            directories = self._directory_snapshot()
        head = self._check_head(checkpoint_id, manifest)
        changes = self._owned_changes(manifest, head, committing=False)
        if head != base_commit:
            self._git("reset", "--keep", base_commit)
        else:
            tracked = [name for state, name in changes if state == " M"]
            if tracked:
                self._git("--literal-pathspecs", "restore", "--source=HEAD", "--worktree", "--", *tracked)
            for state, name in changes:
                if state == "??":
                    (self.workspace_root / name).unlink()
        manifest.pop("replacements", None)
        self._write_manifest(manifest)
        self._restore_directories(directories)
        return {
            "checkpoint_id": checkpoint_id,
            "backend": "git",
            "restored_commit": base_commit,
        }


__all__ = ["GitWorkspaceCheckpointStore", "WorkspaceRestoreConflict"]
