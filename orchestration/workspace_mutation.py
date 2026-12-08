"""Coordinate canonical Workspace writers across foreground and Worker processes."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import errno
from pathlib import Path

from orchestration.journal_transaction import journal_lock


class WorkspaceMutationBusy(RuntimeError):
    """Another canonical operation is currently writing this novel Workspace."""


@contextmanager
def workspace_mutation(root: Path) -> Iterator[None]:
    """Acquire a novel-local writer lock around a complete mutation and its receipt.

    Args:
        root: The resolved root of the novel's VFS.

    Yields:
        Control while this process owns the write slot. A process exit releases
        the OS lock. Readers and external editors do not use this lock.

    Raises:
        WorkspaceMutationBusy: Another canonical writer already holds the slot.
        OSError: An unrelated filesystem error prevented acquisition.
    """
    with ExitStack() as stack:
        try:
            stack.enter_context(journal_lock(root / '.novelagi' / 'workspace-writer', blocking=False))
        except OSError as error:
            if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            raise WorkspaceMutationBusy('工作区正在更新，请等当前操作完成后再试。') from error
        yield
