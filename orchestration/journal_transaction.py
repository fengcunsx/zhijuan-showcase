"""Recoverable single-writer replacement of an active journal and its archive.

The active-file rename is the commit point. Every public journal load first
recovers a pending intent: an old active generation rolls back its provisional
archive; a new generation retains the exact archive and completes cleanup.
This is process-crash recovery, not a multi-writer or power-loss protocol.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path


@contextmanager
def journal_lock(path: Path, *, blocking: bool = True):
    """Serialize metadata publication/recovery across processes; exit releases the lock.

    The lock file is persistent metadata, never an ownership marker. The OS
    releases byte/file locks on process exit, so a crashed owner cannot block
    recovery. This does not serialize the longer graph/Workspace saga.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + '.lock').open('a+b') as stream:
        if stream.seek(0, os.SEEK_END) == 0:
            stream.write(b'\0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            mode = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(stream.fileno(), mode)
        try:
            yield
        finally:
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def atomic_bytes(path: Path, data: bytes) -> None:
    """Flush a complete sibling before rename; failed publication leaves no partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class JournalReplacement:
    """Own one slot's commit point; callers hold its short metadata lock.

    No graph or prose effect belongs to this transaction. Intent recovery precedes
    journal reads. Archive bytes are immutable and preserve all original metadata.
    """
    root: Path
    active: Path

    @property
    def intent(self) -> Path:
        return self.active.with_name(self.active.name + '.supersede')

    def recover(self) -> None:
        """Resolve a persisted intent from the active generation or fail closed.

        Raises:
            RuntimeError: A foreign generation or incomplete committed archive
                makes automatic recovery unsafe.
            OSError: Cleanup cannot finish; the intent remains for the next load.
        """
        if not self.intent.exists():
            return
        plan = json.loads(self.intent.read_bytes())
        archive = self.root / plan['archive_path']
        if archive.parent.resolve() != (self.root / '.novelagi/journal-archives').resolve():
            raise RuntimeError('invalid journal archive location')
        active = json.loads(self.active.read_bytes())
        if active['run_id'] == plan['new_run_id'] and active['idempotency_key'] == plan['new_key']:
            if hashlib.sha256(archive.read_bytes()).hexdigest() != plan['sha256']:
                raise RuntimeError('committed journal archive is incomplete')
        elif active['run_id'] == plan['old_run_id'] and active['idempotency_key'] == plan['old_key']:
            if not plan['archive_existed']:
                archive.unlink(missing_ok=True)
        else:
            raise RuntimeError('journal generation changed during supersession')
        self.intent.unlink()

    def commit(self, previous: dict, replacement: dict) -> None:
        """Archive exact old bytes and atomically publish the new generation.

        Before the active rename, failures roll back the provisional archive.
        After it, recovery completes the committed operation. BaseException
        intentionally leaves its intent, simulating an abrupt process exit.

        Raises:
            RuntimeError: The caller's snapshot is stale or an archive conflicts.
            OSError: Publication fails; a subsequent load resolves any intent.
        """
        self.recover()
        raw = self.active.read_bytes()
        if json.loads(raw) != previous:
            raise RuntimeError('journal changed before supersession')
        digest = hashlib.sha256(raw).hexdigest()
        archive = self.root / '.novelagi/journal-archives' / (self.active.stem + '.' + digest + '.json')
        existed = archive.exists()
        if existed and archive.read_bytes() != raw:
            raise RuntimeError('journal archive content conflict')
        relative = archive.relative_to(self.root).as_posix()
        replacement['supersedes'] = {'idempotency_key': previous['idempotency_key'],
                                     'archive_path': relative, 'sha256': digest}
        plan = {'old_run_id': previous['run_id'], 'old_key': previous['idempotency_key'],
                'new_run_id': replacement['run_id'], 'new_key': replacement['idempotency_key'],
                'archive_path': relative, 'sha256': digest, 'archive_existed': existed}
        try:
            atomic_bytes(self.intent, json.dumps(plan).encode('utf-8'))
            atomic_bytes(archive, raw)
            atomic_bytes(self.active, json.dumps(replacement, ensure_ascii=False, indent=2).encode('utf-8'))
        except Exception:
            self.recover()
            raise
        self.recover()
