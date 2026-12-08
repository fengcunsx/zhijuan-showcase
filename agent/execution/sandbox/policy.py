"""Deterministic filesystem policy and argv construction; no process launch."""
from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

if __package__:
    from .contracts import LaunchPlan, SandboxRequest
else:
    from contracts import LaunchPlan, SandboxRequest

ENV_ALLOWLIST = frozenset({"LANG", "LC_ALL", "TZ", "PYTHONUTF8"})


def worker_cgroup_root(*, membership_file: Path = Path('/proc/self/cgroup'),
                       mountinfo_file: Path = Path('/proc/self/mountinfo')) -> str:
    """Derive the containment parent from a mapped worker/ leaf; fail closed.

    Supports cgroup namespace/mixed mounts through mountinfo rather than assuming
    that the membership path is relative to /sys/fs/cgroup in every namespace.
    """
    memberships = [line[3:] for line in membership_file.read_text().splitlines() if line.startswith('0::')]
    if len(memberships) != 1:
        raise ValueError('no unique cgroup v2 membership')
    current = PurePosixPath(memberships[0])
    if not current.is_absolute() or current.name != 'worker' or '..' in current.parts:
        raise ValueError('native sandbox requires worker/ cgroup leaf')
    candidates = []
    for line in mountinfo_file.read_text().splitlines():
        before, separator, after = line.partition(' - ')
        if separator and after.startswith('cgroup2 '):
            fields = before.split()
            if len(fields) < 5:
                raise ValueError('malformed cgroup2 mountinfo')
            decode = lambda value: re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), value)
            base, point = PurePosixPath(decode(fields[3])), Path(decode(fields[4]))
            if not base.is_absolute() or not (point.is_absolute() or PurePosixPath(decode(fields[4])).is_absolute()):
                raise ValueError('non-absolute cgroup2 mount')
            if current.is_relative_to(base):
                candidates.append((len(base.parts), point / current.relative_to(base)))
    if not candidates:
        raise ValueError('worker cgroup has no visible cgroup2 mount')
    depth = max(item[0] for item in candidates)
    paths = {path for length, path in candidates if length == depth}
    if len(paths) != 1:
        raise ValueError('ambiguous worker cgroup mount')
    return str(paths.pop().parent)


DENIED_SYSCALLS = (
    "io_uring_setup", "io_uring_enter", "io_uring_register", "ptrace", "bpf",
    "perf_event_open", "userfaultfd", "keyctl", "add_key", "request_key",
    "mount", "umount2", "pivot_root", "move_mount", "open_tree", "fsopen",
    "fsconfig", "fsmount", "fspick", "mount_setattr", "kexec_load", "kexec_file_load",
    "init_module", "finit_module", "delete_module", "swapon", "swapoff", "reboot",
)


def delegated_member(root: str, membership: str, mountinfo: str) -> bool:
    """Map a host root through cgroup2 mountinfo before checking leaf membership.

    Supports mixed mounts and non-root mount namespaces. Missing or ambiguous
    mount evidence fails closed; exact membership in the root is not a leaf.
    """
    root_path = PurePosixPath(root)
    matches = []
    for line in mountinfo.splitlines():
        before, separator, after = line.partition(' - ')
        if not separator or not after.startswith('cgroup2 '):
            continue
        fields = before.split()
        if len(fields) < 5:
            return False
        decode = lambda value: re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), value)
        point, base = PurePosixPath(decode(fields[4])), PurePosixPath(decode(fields[3]))
        if root_path.is_relative_to(point):
            matches.append((len(point.parts), base / root_path.relative_to(point)))
    if not matches:
        return False
    depth = max(item[0] for item in matches)
    winners = [path for length, path in matches if length == depth]
    current = PurePosixPath(membership)
    return len(winners) == 1 and current != winners[0] and current.is_relative_to(winners[0])


def windows_to_wsl(value: str) -> str:
    """Map an absolute drive path without shelling out.

    Raises:
        ValueError: UNC, device, relative, stream, or traversal paths are supplied.
    """
    path = PureWindowsPath(value)
    if (not re.fullmatch(r"[A-Za-z]:", path.drive) or not path.root
            or any(p == ".." or ":" in p for p in path.parts[1:]) or "\x00" in value):
        raise ValueError("expected an absolute Windows drive path without traversal")
    return f"/mnt/{path.drive[0].lower()}/" + "/".join(path.parts[1:])


def relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or "\x00" in value:
        raise ValueError("expected a workspace-relative POSIX path")
    return path


def validate_request(request: SandboxRequest) -> int:
    """Validate business parameters before any OS effect; return the deadline.

    Raises:
        ValueError: Identity, argv, paths, environment, or deadline violate policy.
    """
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", request.execution_id):
        raise ValueError("invalid execution_id")
    if not request.argv or any(not isinstance(v, str) or "\x00" in v for v in request.argv):
        raise ValueError("argv must contain strings without NUL")
    # Count actual UTF-8 bytes, not repr's escaping overhead. Python's fixed
    # interpreter flags must not reduce the existing 50,000-byte source ceiling.
    argv_bytes = sum(len(value.encode('utf-8')) for value in request.argv)
    prefix = ('python3', '-I', '-S', '-c')
    limit = 50_000
    if request.profile.name == 'python' and len(request.argv) == 5 and request.argv[:4] == prefix:
        limit += sum(len(value.encode('utf-8')) for value in prefix)
    if not request.argv[0] or argv_bytes > limit:
        raise ValueError("invalid or oversized argv")
    relative_path(request.cwd)
    deadline = request.profile.default_timeout_ms if request.timeout_ms is None else request.timeout_ms
    if type(deadline) is not int or not 0 < deadline <= request.profile.max_timeout_ms:
        raise ValueError("timeout exceeds host ceiling")
    if request.writable_subdir is not None:
        subdir = relative_path(request.writable_subdir)
        if request.profile.name != "shell" or not subdir.parts:
            raise ValueError("only shell may write one non-root workspace subdirectory")
        if any(p in {".env", ".novelagi", ".git"} for p in subdir.parts):
            raise ValueError("protected writable subdirectory")
    if any(k not in ENV_ALLOWLIST or "\x00" in v for k, v in request.env):
        raise ValueError("environment override is not allowlisted")
    return deadline


def _contained(root: Path, value: str) -> Path:
    candidate = root / relative_path(value)
    # Reject symlink traversal for scopes (not just a final resolved escape).
    current = root
    for part in relative_path(value).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("scope traverses a symlink")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_dir():
        raise ValueError("scope must be an existing workspace directory")
    return resolved


def make_plan(request: SandboxRequest) -> LaunchPlan:
    """Revalidate Linux filesystem scope and discover protected workspace entries.

    Does not read protected file contents. Symlinked secrets are rejected since
    masking their resolved targets could affect unrelated sandbox mount points.
    No caller transaction is held by this kernel.
    """
    validate_request(request)
    root = Path(request.workspace).resolve(strict=True)
    if not root.is_dir() or root == Path("/"):
        raise ValueError("workspace must be a non-root directory")
    cwd = _contained(root, request.cwd)
    writable = _contained(root, request.writable_subdir) if request.writable_subdir else None
    masks: list[tuple[str, bool]] = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in (".env", ".novelagi"):
            if name not in dirs and name not in files:
                continue
            item = Path(directory) / name
            if item.is_symlink():
                raise ValueError("protected entry must not be a symlink")
            masks.append((item.relative_to(root).as_posix(), item.is_dir()))
            if name in dirs:
                dirs.remove(name)
        # Git object trees cannot contain workspace secrets and can be large.
        if ".git" in dirs:
            dirs.remove(".git")
    return LaunchPlan(request, str(root), cwd.relative_to(root).as_posix(),
                      str(writable) if writable else None, tuple(masks))


def bwrap_argv(plan: LaunchPlan, seccomp_fd: int, *, ready_path: str,
               bwrap: str = "bwrap") -> list[str]:
    """Derive mounts from host approval, masking secrets after writable binds.

    A private FIFO mounted under scratch acknowledges sandbox startup. bwrap
    0.9 does not preserve arbitrary command fds. The bootstrap closes the FIFO
    before exec, and the launcher accepts its first acknowledgement only.
    """
    argv = [bwrap, "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
            "--new-session", "--clearenv", "--cap-drop", "ALL"]
    for value in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc"):
        if Path(value).exists():
            argv += ["--ro-bind", value, value]
    argv += ["--dev", "/dev", "--proc", "/proc"]
    for value in ("/tmp", "/home", "/mnt", "/run", "/scratch"):
        argv += ["--tmpfs", value]
    argv += ["--remount-ro", "/home", "--ro-bind", plan.workspace, "/workspace"]
    if plan.writable is not None:
        argv += ["--bind", plan.writable, "/workspace/" + str(plan.request.writable_subdir)]
    for relative, is_dir in plan.masks:
        target = "/workspace/" + relative
        argv += (["--tmpfs", target, "--remount-ro", target] if is_dir
                 else ["--ro-bind", "/dev/null", target])
    environment = {"PATH": "/usr/bin:/bin", "HOME": "/scratch", "LANG": "C.UTF-8",
                   "PYTHONUTF8": "1", "GIT_CONFIG_COUNT": "1",
                   "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "/workspace"}
    environment.update(dict(plan.request.env))
    for key, value in environment.items():
        argv += ["--setenv", key, value]
    argv += ["--bind", ready_path, "/scratch/.ready", "--seccomp", str(seccomp_fd), "--chdir",
             "/workspace" + ("/" + plan.cwd if plan.cwd != "." else ""), "--",
             "/usr/bin/python3", "-I", "-S", "-c",
             "import os,sys; f=os.open('/scratch/.ready',os.O_WRONLY); os.write(f,b'R'); os.close(f); os.execvpe(sys.argv[1],sys.argv[1:],os.environ)",
             *plan.request.argv]
    return argv
