"""Trusted Linux host cleanup of new links/special files, without following links."""
from __future__ import annotations

import os
import stat
from dataclasses import dataclass, replace
from typing import Callable, Protocol

if __package__:
    from .contracts import SandboxRequest, SandboxResult
    from .policy import make_plan
else:
    from contracts import SandboxRequest, SandboxResult
    from policy import make_plan

Identity = tuple[int, int, int]


@dataclass(frozen=True)
class TreeSnapshot:
    """No file contents: root identity plus relative entry device/inode/type."""
    root: str
    prefix: str
    identity: Identity
    entries: dict[str, Identity]


class WritableTree(Protocol):
    """Filesystem effect port; WSL implements it after dropping root identity."""
    def capture(self, request: SandboxRequest) -> TreeSnapshot | None: ...
    def clean(self, before: TreeSnapshot) -> tuple[str, ...]: ...


def _identity(info: os.stat_result) -> Identity:
    return info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode)


def _directory(path: str, parent: int | None = None) -> int:
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)


def _visit(fd: int, prefix: str, action: Callable[[int, str, str, os.stat_result], None]) -> None:
    for name in sorted(os.listdir(fd)):
        relative = prefix + name
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        action(fd, name, relative, info)
        if stat.S_ISDIR(info.st_mode):
            child = _directory(name, fd)
            try:
                if _identity(os.fstat(child)) != _identity(info):
                    raise OSError('writable directory changed while traversing')
                _visit(child, relative + '/', action)
            finally:
                os.close(child)


class LocalWritableTree:
    """Operate as the ordinary host user after all sandbox descendants exit.

    Directories and ordinary files are retained. Existing entries with the same
    path/device/inode/type are untouched. New symlinks/FIFOs/sockets/devices are
    unlinked by dirfd; neither traversal nor deletion follows a symlink.
    """
    def capture(self, request: SandboxRequest) -> TreeSnapshot | None:
        if request.writable_subdir is None:
            return None
        plan = make_plan(request)
        assert plan.writable is not None
        fd = _directory(plan.writable)
        entries: dict[str, Identity] = {}
        try:
            _visit(fd, '', lambda _fd, _name, relative, info: entries.__setitem__(relative, _identity(info)))
            return TreeSnapshot(plan.writable, request.writable_subdir, _identity(os.fstat(fd)), entries)
        finally:
            os.close(fd)

    def clean(self, before: TreeSnapshot) -> tuple[str, ...]:
        """Return removed paths relative to workspace; raise on incomplete cleanup."""
        fd = _directory(before.root)
        removed: list[str] = []

        def remove(parent: int, name: str, relative: str, info: os.stat_result) -> None:
            if stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode):
                return
            if before.entries.get(relative) == _identity(info):
                return
            # Sandbox writers are gone; recheck concurrent host replacement too.
            if _identity(os.stat(name, dir_fd=parent, follow_symlinks=False)) != _identity(info):
                raise OSError('writable entry changed before unlink')
            os.unlink(name, dir_fd=parent)
            removed.append(before.prefix.rstrip('/') + '/' + relative)

        try:
            if _identity(os.fstat(fd)) != before.identity:
                raise OSError('writable root was replaced')
            _visit(fd, '', remove)
            return tuple(removed)
        finally:
            os.close(fd)


def run_with_cleanup(request: SandboxRequest, operation: Callable[[], SandboxResult],
                     tree: WritableTree) -> SandboxResult:
    """Snapshot, execute/reap, then sanitize before publishing any final result.

    operation must reclaim the complete cgroup in its finally clause. Cleanup
    also runs if operation raises; failures propagate as sandbox_error through
    the launcher boundary rather than publishing an unsanitized success.
    """
    before = tree.capture(request)
    removed: tuple[str, ...] = ()
    try:
        result = operation()
    finally:
        if before is not None:
            removed = tree.clean(before)
    return replace(result, removed_entries=removed)
