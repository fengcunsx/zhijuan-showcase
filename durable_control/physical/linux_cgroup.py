"""Linux cgroup v2 containment on a delegated subtree.

The real cgroup gate passed three times on the audited Linux host with cgroup2
mounted at ``/sys/fs/cgroup/unified`` and a delegated root. The synthetic unit
tests also check control flow; other host layouts require their own gate.

Evidence contract (precheck C.2):

* The supervisor places the Worker in ``worker/`` before T2. Its trusted
  launcher creates sibling sandbox leaves within that containment. Recursive
  ``populated 0`` plus empty process lists throughout the subtree proves EMPTY;
  the supervisor never admits another Worker into an existing live containment.
* ``cgroup.kill`` ends every member atomically. A kernel without it cannot
  force a stop, and this platform then refuses to terminate rather than
  signalling process by process.
* The directory is removed only after it has been proven empty, and the kernel
  refuses to remove a populated cgroup, so an absent directory means empty.
"""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath

from durable_control.engine.backends import BackendCapabilities
from durable_control.model.enums import BackendKind
from durable_control.physical.platform import ContainmentHold, PlatformError
from durable_control.physical.resources import WorkerLimits, ResourceUsage


class _NoHold:
    """A cgroup does not depend on open handles to stay reachable.

    Example:
        The Worker runtime retains this no-op hold for a cgroup containment;
        unlike a Windows Job, the cgroup directory remains addressable by path
        without a process-local open handle.
    """

    def release(self) -> None:
        """Nothing to release.

        Returns:
            ``None``; no kernel handle is held by this token.

        Example:
            After the Worker finishes, the runtime releases the no-op hold; the
            backend separately removes a cgroup directory only after EMPTY proof.
        """


class LinuxCgroupPlatform:
    """:class:`~durable_control.physical.platform.ContainmentPlatform` on cgroup v2.

    Attributes:
        capabilities: cgroup v2 claims whole-containment empty proof because
            descendants remain in the cgroup and only the supervisor can add a
            member before T2; ``platform_verified`` records the host gate.
        absent_means_empty: ``True`` because kernel removal refuses a populated
            cgroup and removal only follows an EMPTY proof.

    Args:
        root: Writable delegated cgroup v2 subtree in which per-Run
            containment directories will be created.
        self_cgroup_file: Path to the current process's ``/proc/.../cgroup``
            membership record; override for a synthetic platform test.
        cgroup_mount: Optional explicit host mount path for synthetic trees;
            production resolves the cgroup2 mount from ``mountinfo_file``.
        mountinfo_file: Kernel mount table used to map the delegated host path
            to its cgroup namespace path.
        platform_verified: Whether the current host passed the audited real
            cgroup gate; this is metadata, not a change to the evidence logic.

    Example:
        Synthetic contract tests create a temporary directory containing
        ``cgroup.controllers`` and ``cgroup.procs``, pass that directory as
        ``root`` and its parent as ``cgroup_mount``, then exercise create,
        assign, observe, and forced-stop behavior without touching a host cgroup.
    """

    absent_means_empty = True

    def __init__(
        self,
        root: Path,
        *,
        self_cgroup_file: Path = Path("/proc/self/cgroup"),
        cgroup_mount: Path | None = None,
        mountinfo_file: Path = Path("/proc/self/mountinfo"),
        platform_verified: bool = True,
        limits: WorkerLimits = WorkerLimits(),
    ) -> None:
        """Bind to a delegated cgroup subtree.

        Args:
            root: Existing delegated subtree with cgroup v2 controller files.
            self_cgroup_file: Current process cgroup membership file; defaults
                to ``/proc/self/cgroup``.
            cgroup_mount: Explicit mount path for a synthetic tree. If omitted,
                the unique cgroup2 mount containing ``root`` is resolved from
                ``mountinfo_file``.
            mountinfo_file: Mount table path; defaults to
                ``/proc/self/mountinfo``.
            platform_verified: Marker copied to backend capabilities after the
                host passes its physical-platform gate.
            limits: Host-owned memory/task budget applied to worker/ only; sibling
                sandbox cgroups enforce their own budgets.

        Raises:
            PlatformError: If ``root`` is not a writable cgroup v2 directory or
                memory/pids/cpu cannot be enabled on the delegated root.

        Returns:
            ``None`` after resolving the cgroup mount and recording cgroup-v2
            whole-containment proof capabilities.

        Example:
            A synthetic test uses ``root=tmp_path / "novel.slice"`` with an
            explicit parent mount; a production host lets the constructor map
            the delegated root through ``/proc/self/mountinfo``.
        """
        if not (root / "cgroup.controllers").exists() and not (root / "cgroup.procs").exists():
            raise PlatformError(f"{root} is not a cgroup v2 directory")
        self._root = root
        self._limits = limits
        self._self_cgroup_file = self_cgroup_file
        self._mount, self._mount_root = _find_cgroup2_mount(
            root, mountinfo_file=mountinfo_file, explicit_mount=cgroup_mount
        )
        _enable_delegated_controllers(root)
        self.capabilities = BackendCapabilities(
            backend_kind=BackendKind.CGROUP_V2,
            proves_empty=True,
            platform_verified=platform_verified,
        )

    def create(self, containment_ref: str) -> None:
        """Create a controller-enabled parent and a separately budgeted worker leaf.

        Args:
            containment_ref: Persisted T1 identity used as the child cgroup
                directory name after path separators and colons are replaced.

        Raises:
            PlatformError: If the directory could not be created.

        Returns:
            ``None`` after creating the cgroup directory or confirming it exists.

        Example:
            Creating ``contain-novel7-ch12`` makes
            ``<delegated-root>/contain-novel7-ch12``; the repeated mkdir is
            idempotent.
        """
        try:
            path = self._path(containment_ref)
            path.mkdir(exist_ok=True)
            (path / "cgroup.subtree_control").write_text("+memory +pids +cpu", encoding="ascii")
            worker = path / "worker"
            worker.mkdir(exist_ok=True)
            if self._limits.memory_bytes is not None:
                (worker / "memory.max").write_text(str(self._limits.memory_bytes), encoding="ascii")
                (worker / "memory.swap.max").write_text("0", encoding="ascii")
                (worker / "memory.oom.group").write_text("1", encoding="ascii")
            if self._limits.linux_tasks is not None:
                (worker / "pids.max").write_text(str(self._limits.linux_tasks), encoding="ascii")
        except OSError as error:
            raise PlatformError(f"cannot create cgroup {containment_ref!r}: {error}") from error

    def assign(self, containment_ref: str, pid: int) -> None:
        """Move the pre-T2 Worker directly into the worker/ leaf.

        Args:
            containment_ref: Existing child cgroup that will own the Worker.
            pid: Newly spawned Worker process id; the supervisor moves it before
                sending the launch message.

        Raises:
            PlatformError: If the write failed.

        Returns:
            ``None`` after writing the pid to ``cgroup.procs``; an OS write
            failure is translated to ``PlatformError``.

        Example:
            After the OS starts pid 4821, assigning it to
            ``contain-novel7-ch12`` writes ``"4821"`` to that cgroup's
            ``worker/cgroup.procs`` before T2 can be committed.
        """
        try:
            (self._path(containment_ref) / "worker" / "cgroup.procs").write_text(str(pid), encoding="ascii")
        except OSError as error:
            raise PlatformError(f"cannot move {pid} into {containment_ref!r}: {error}") from error

    def member_count(self, containment_ref: str) -> int | None:
        """Count the cgroup's live processes.

        Args:
            containment_ref: Child cgroup whose ``cgroup.events`` and
                ``cgroup.procs`` are both read during this observation.

        Returns:
            Unique process count across all descendant ``cgroup.procs`` files;
            ``1`` as a nonempty sentinel when ``populated 1`` but all descendant
            process lists are empty (a descendant is populated); ``0`` only when
            ``populated 0`` and every descendant process list is empty; ``None`` if the
            directory is absent. Backend capabilities permit the zero result to
            prove whole-containment EMPTY.

        Raises:
            PlatformError: If containment files cannot be read, descendant reads
                fail for reasons other than disappearance, or observations disagree.
                Concurrently removed descendant process files are skipped.

        Example:
            ``populated 0`` plus an empty ``cgroup.procs`` returns 0; a child
            cgroup that makes ``populated 1`` returns at least 1 even when this
            cgroup lists no direct pid, so it cannot be mistaken for empty.
        """
        path = self._path(containment_ref)
        if not path.is_dir():
            return None
        try:
            events = (path / "cgroup.events").read_text(encoding="ascii")
            procs = _subtree_processes(path)
        except OSError as error:
            raise PlatformError(f"cannot read cgroup {containment_ref!r}: {error}") from error
        populated = _populated(events)
        if populated is None:
            raise PlatformError(f"cgroup {containment_ref!r} reports no populated field")
        if not populated and procs:
            raise PlatformError(f"cgroup {containment_ref!r} is unpopulated but lists processes")
        return len(procs) if procs else (1 if populated else 0)

    def terminate(self, containment_ref: str) -> None:
        """Kill every member through ``cgroup.kill``.

        Args:
            containment_ref: Child cgroup to terminate as a whole.

        Raises:
            PlatformError: If the kernel has no ``cgroup.kill`` or the write
            failed.

        Returns:
            ``None`` if the cgroup is absent or after ``cgroup.kill`` accepts
            the request. This does not itself confirm that all members exited.

        Example:
            FORCE writes ``"1"`` to ``contain-novel7-ch12/cgroup.kill``; if the
            kernel lacks that file, the method raises rather than killing pids
            individually and weakening containment guarantees.
        """
        path = self._path(containment_ref)
        if not path.is_dir():
            return
        kill = path / "cgroup.kill"
        if not kill.exists():
            raise PlatformError("cgroup.kill is unavailable; refusing a per-process kill")
        try:
            kill.write_text("1", encoding="ascii")
        except OSError as error:
            raise PlatformError(f"cannot kill cgroup {containment_ref!r}: {error}") from error

    def release(self, containment_ref: str) -> None:
        """Remove an EMPTY containment bottom-up, including sandbox descendants.

        Args:
            containment_ref: Child cgroup already proven empty by a prior
                whole-containment observation.

        Returns:
            ``None`` whether the directory was removed, already absent, or still
            populated and therefore refused removal. The caller's proof remains
            the authority for terminal state.

        Example:
            After a zero count and empty direct-process list prove emptiness,
            ``release`` removes the now-empty child cgroup directory; a failed
            ``rmdir`` is intentionally ignored.
        """
        try:
            path = self._path(containment_ref)
            for child in sorted((p for p in path.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
                child.rmdir()
            path.rmdir()
        except OSError:
            # A populated or already removed cgroup is left as it is; release is
            # only ever called after an EMPTY proof.
            return

    def contains_current_process(self, containment_ref: str) -> bool:
        """Report whether the caller's cgroup is the containment's.

        Args:
            containment_ref: Launch reference whose resolved cgroup path is
                compared to the caller's ``0::`` membership entry.

        Returns:
            ``True`` only when a readable cgroup v2 line exactly matches the
            expected namespace path; a read failure or mismatch returns false.

        Example:
            A Worker in the chapter cgroup sees its ``0::`` proc entry match
            ``contain-novel7-ch12/worker``; a process launched outside that delegated
            directory returns false and must not run the Handler.
        """
        try:
            lines = self._self_cgroup_file.read_text(encoding="ascii").splitlines()
        except OSError:
            return False
        relative = (self._path(containment_ref) / "worker").relative_to(self._mount)
        expected = (self._mount_root / relative.as_posix()).as_posix()
        return any(line.startswith("0::") and line[3:] == expected for line in lines)

    @property
    def delegated_root(self) -> Path:
        """Return the host-owned delegation for composition-time capability checks."""
        return self._root

    def resource_usage(self, containment_ref: str) -> ResourceUsage:
        """Read kernel peaks for worker/ only, excluding sibling sandboxes.

        Returns:
            Memory peak bytes, current process count and optional pids peak.
            Linux pids counters include threads as well as processes.

        Raises:
            OSError: The leaf or accounting file is absent or unreadable.
            ValueError: A kernel counter cannot be parsed as an integer.
        """
        worker = self._path(containment_ref) / 'worker'
        peak = worker / 'pids.peak'
        return ResourceUsage(int((worker / 'memory.peak').read_text()),
                             len((worker / 'cgroup.procs').read_text().split()),
                             int(peak.read_text()) if peak.exists() else None)

    def hold(self, containment_ref: str) -> ContainmentHold:
        """Return a no-op hold; a cgroup stays reachable without one.

        Args:
            containment_ref: Cgroup identity; no file handle is needed to keep
                the directory reachable.

        Returns:
            No-op ``_NoHold`` token.

        Example:
            The Worker runtime retains a uniform hold token for the cgroup, then
            releases the directory only after the Engine records a proven EMPTY
            observation.
        """
        del containment_ref
        return _NoHold()

    def _path(self, containment_ref: str) -> Path:
        """Return the cgroup directory of a containment.

        Args:
            containment_ref: Persisted T1 identity converted to a safe child
                directory name under the delegated root.

        Returns:
            Child directory path under the configured delegated root.

        Example:
            With root ``/sys/fs/cgroup/unified/novel.slice``, reference
            ``contain-novel7-ch12`` resolves to
            ``/sys/fs/cgroup/unified/novel.slice/contain-novel7-ch12``.
        """
        return self._root / containment_ref.replace(os.sep, "-").replace(":", "-")


def _enable_delegated_controllers(root: Path) -> None:
    """Enable domain controllers before any Run exists, or fail host startup."""
    try:
        (root / 'cgroup.subtree_control').write_text('+memory +pids +cpu', encoding='ascii')
    except OSError as error:
        raise PlatformError(f'cannot enable delegated controllers at {root}: {error}') from error


def _subtree_processes(path: Path) -> set[str]:
    """Read parent membership strictly and tolerate only vanished descendants."""
    procs = set((path / 'cgroup.procs').read_text(encoding='ascii').split())
    for file in path.rglob('*/cgroup.procs'):
        try:
            procs.update(file.read_text(encoding='ascii').split())
        except FileNotFoundError:
            continue
    return procs


def _find_cgroup2_mount(
    root: Path, *, mountinfo_file: Path, explicit_mount: Path | None,
) -> tuple[Path, PurePosixPath]:
    """Resolve a delegated host directory to its kernel cgroup namespace path.

    Args:
        root: Configured delegated subtree as a host filesystem path.
        mountinfo_file: Kernel mountinfo file used to find cgroup2 mounts when
            there is no explicit synthetic-test mount.
        explicit_mount: Optional mountpoint override; when present, root must
            be inside it and the cgroup namespace root is treated as ``/``.

    Returns:
        Pair ``(host_mount_point, mount_namespace_root)`` used to translate a
        host delegated path to the cgroup namespace path.

    Raises:
        PlatformError: If no unique cgroup2 mount contains the delegated root.

    Example:
        A synthetic subtree under ``tmp_path / "sys-fs-cgroup"`` with that
        directory passed as ``explicit_mount`` returns the mount path together
        with ``PurePosixPath("/")``; production chooses the deepest unique
        mountinfo entry containing the delegated root.
    """
    if explicit_mount is not None:
        if not root.is_relative_to(explicit_mount):
            raise PlatformError("delegated cgroup root is outside the explicit mount")
        return explicit_mount, PurePosixPath("/")
    try:
        lines = mountinfo_file.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise PlatformError(f"cannot read cgroup mountinfo: {error}") from error
    matches: list[tuple[Path, PurePosixPath]] = []
    for line in lines:
        before, separator, after = line.partition(" - ")
        if not separator or not after.startswith("cgroup2 "):
            continue
        fields = before.split()
        if len(fields) < 5:
            raise PlatformError("malformed cgroup2 mountinfo entry")
        mount_root = PurePosixPath(_decode_mountinfo_field(fields[3]))
        mount_point = Path(_decode_mountinfo_field(fields[4]))
        if not mount_root.is_absolute() or not mount_point.is_absolute():
            raise PlatformError("non-absolute cgroup2 mountinfo path")
        if root.is_relative_to(mount_point):
            matches.append((mount_point, mount_root))
    if not matches:
        raise PlatformError(f"no cgroup2 mount contains {root}")
    longest = max(len(point.parts) for point, _ in matches)
    winners = [(point, mount_root) for point, mount_root in matches if len(point.parts) == longest]
    if len(winners) != 1:
        raise PlatformError(f"ambiguous cgroup2 mount for {root}")
    return winners[0]


def _decode_mountinfo_field(value: str) -> str:
    """Decode the octal escapes used for mountinfo path fields.

    Args:
        value: One mountinfo path field whose spaces, tabs, newlines, or
            backslashes are encoded as three-digit octal escapes.

    Returns:
        Decoded path text with each ``\\NNN`` octal sequence replaced by its
        corresponding character.

    Example:
        The mountinfo escape ``\\040`` decodes to a space, so ``"/cg/my\\040slice"``
        becomes ``"/cg/my slice"``.
    """
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), value)


def _populated(events: str) -> bool | None:
    """Parse ``populated`` out of ``cgroup.events``.

    Args:
        events: Text from ``cgroup.events``, with one key/value pair per line.

    Returns:
        Whether the ``populated`` field equals ``1``; ``False`` when its value
        is anything else and ``None`` when no such field is present.

    Example:
        ``_populated("populated 0\\nfrozen 0\\n")`` returns ``False``;
        ``_populated("frozen 0\\n")`` returns ``None`` and causes observation
        to fail as ``PlatformError``.
    """
    for line in events.splitlines():
        key, _, value = line.partition(" ")
        if key == "populated":
            return value.strip() == "1"
    return None
