"""Linux syscall and cgroup adapters. Only stdlib and ctypes are required."""
from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import os
import signal
import tempfile
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator

if __package__:
    from .contracts import SandboxProfile
    from .policy import DENIED_SYSCALLS, delegated_member
else:
    from contracts import SandboxProfile
    from policy import DENIED_SYSCALLS, delegated_member


def seccomp_filter() -> BinaryIO:
    """Export libseccomp's native/compat deny rules as a rewinded BPF file.

    Raises:
        OSError: Library loading, syscall resolution, rule addition or export
            fails. There is deliberately no unfiltered fallback.
    """
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_arch_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    context = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW; unknown arch is killed.
    if not context:
        raise OSError("seccomp_init failed")
    output = tempfile.TemporaryFile()
    try:
        if os.uname().machine == "x86_64":
            for arch in (0x40000003, 0x4000003E):  # x86 and x32, including int 0x80.
                result = lib.seccomp_arch_add(context, arch)
                if result not in (0, -errno.EEXIST):
                    raise OSError("seccomp compat architecture failed")
        for name in DENIED_SYSCALLS:
            number = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number == -1 or lib.seccomp_rule_add(context, 0x00050000 | errno.EPERM, number, 0) != 0:
                raise OSError(f"seccomp rule failed: {name}")
        if lib.seccomp_export_bpf(context, output.fileno()) != 0:
            raise OSError("seccomp_export_bpf failed")
        output.seek(0)
        return output
    except BaseException:
        output.close()
        raise
    finally:
        lib.seccomp_release(context)


def parent_death_signal(parent_pid: int, sig: int) -> None:
    """Arm Linux parent-death notification and close the prctl/getppid race.

    Raises:
        OSError: prctl fails. If the parent already changed, signal this process.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, sig, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
    if os.getppid() != parent_pid:
        os.kill(os.getpid(), sig)


class CgroupLease:
    """Own one locked sandbox cgroup; the launcher remains outside its budget.

    The root must be a dedicated delegated cgroup v2 subtree with no direct
    processes. Advisory locks live in a private runtime directory because the
    cgroup filesystem cannot store ordinary files. All launchers for a root use
    the same directory. No application persistence transaction is used.
    """
    def __init__(self, root: Path, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.root = root.resolve(strict=True)
        self.clock = clock
        self.sleep = sleep
        digest = hashlib.sha256(str(self.root).encode()).hexdigest()[:20]
        self.state = Path(tempfile.gettempdir()) / f"novelagi-sandbox-{os.getuid()}-{digest}"
        self.state.mkdir(mode=0o700, exist_ok=True)
        if self.state.is_symlink() or self.state.stat().st_uid != os.getuid() or self.state.stat().st_mode & 0o077:
            raise OSError("unsafe sandbox lock directory")
        self.path: Path | None = None
        self.work: Path | None = None
        self.lock: BinaryIO | None = None

    @contextmanager
    def _registry_lock(self) -> Iterator[None]:
        with (self.state / "registry").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def prepare(self) -> None:
        """Enable all required controllers or raise; never fall back to rlimit."""
        membership = Path('/proc/self/cgroup').read_text().split('0::', 1)[-1].strip()
        if not delegated_member(str(self.root), membership, Path('/proc/self/mountinfo').read_text()):
            raise OSError('launcher must already belong to a leaf inside delegated cgroup root')
        controllers = set((self.root / "cgroup.controllers").read_text().split())
        if not {"memory", "pids", "cpu"} <= controllers:
            raise OSError("delegated cgroup lacks memory/pids/cpu")
        if (self.root / "cgroup.procs").read_text().strip():
            raise OSError("delegated cgroup root contains processes; use a leaf")
        (self.root / "cgroup.subtree_control").write_text("+memory +pids +cpu", encoding="ascii")

    def acquire(self, identity: str, profile: SandboxProfile) -> None:
        """Clean unlocked orphans, reserve identity and apply budgets before spawn.

        Raises:
            OSError: Delegation, ownership, cleanup, duplicate identity or a
                budget write fails. Partial acquisition is released by close().
        """
        with self._registry_lock():
            self.prepare()
            self._reap_orphans()
            lock = (self.state / ("sbx-" + identity)).open("a+b")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                lock.close()
                raise
            self.lock = lock
            self.path = self.root / ("sbx-" + identity)
            self.path.mkdir()  # A reused/live identity must never be adopted.
            self._write_limits(profile)
            self.work = self.state / (self.path.name + '.work')
            self._remove_work(self.work)
            self.work.mkdir(mode=0o700)

    def _write_limits(self, profile: SandboxProfile) -> None:
        assert self.path is not None
        values = {"memory.max": str(profile.memory_bytes), "memory.swap.max": "0",
                  "memory.oom.group": "1", "pids.max": str(profile.pids),
                  "cpu.max": f"{profile.cpu_quota} {profile.cpu_period}"}
        for name, value in values.items():
            (self.path / name).write_text(value, encoding="ascii")
        if not (self.path / "cgroup.kill").exists():
            raise OSError("cgroup.kill is unavailable")

    def _reap_orphans(self) -> None:
        for child in self.root.glob("sbx-*"):
            if child.is_symlink() or not child.is_dir():
                raise OSError("unexpected sandbox cgroup entry")
            with (self.state / child.name).open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                self._remove(child)
                self._remove_work(self.state / (child.name + '.work'))
            (self.state / child.name).unlink(missing_ok=True)
        for work in self.state.glob('sbx-*.work'):
            name = work.name.removesuffix('.work')
            if (self.root / name).exists():
                continue
            with (self.state / name).open('a+b') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                self._remove_work(work)
            (self.state / name).unlink(missing_ok=True)

    def _remove_work(self, work: Path) -> None:
        if work.exists():
            if work.is_symlink():
                raise OSError('unexpected work directory symlink')
            (work / 'ready').unlink(missing_ok=True)
            work.rmdir()

    def events(self, name: str) -> dict[str, int]:
        assert self.path is not None
        return {key: int(value) for key, value in
                (line.split() for line in (self.path / name).read_text().splitlines())}

    def kill(self) -> None:
        """Request atomic whole-subtree kill; observation/removal is separate."""
        if self.path is not None and self.path.exists():
            (self.path / "cgroup.kill").write_text("1", encoding="ascii")

    def _remove(self, path: Path) -> None:
        (path / "cgroup.kill").write_text("1", encoding="ascii")
        deadline = self.clock() + 5
        while "populated 1" in (path / "cgroup.events").read_text():
            if self.clock() >= deadline:
                raise OSError("sandbox cgroup did not become empty")
            self.sleep(0.01)
        path.rmdir()

    def close(self) -> None:
        """Kill, prove empty and remove the owned cgroup; cleanup errors propagate."""
        try:
            with self._registry_lock():
                if self.path is not None and self.path.exists():
                    self._remove(self.path)
                if self.path is not None:
                    if self.work is not None:
                        self._remove_work(self.work)
                    (self.state / self.path.name).unlink(missing_ok=True)
        finally:
            if self.lock is not None:
                self.lock.close()
                self.lock = None
