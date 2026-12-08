"""Immutable authorization/index records for novel-owned durable chapter executions."""
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol
import json
from main_agent.commit_dependencies import CommitDependency

DEPENDENCY_NOT_STARTED = 'DEPENDENCY_UNAVAILABLE'


@dataclass(frozen=True)
class CommitAttempt:
    """One execution identity; diagnostics do not replace the durable verdict."""
    number: int
    run_id: str
    key: str
    classification: str = ''
    message: str = ''


@dataclass(frozen=True)
class CommitIntent:
    """Host-derived approval binding, persisted before submitting an exact Run."""
    digest: str
    request: Mapping[str, Any]
    chapter_key: str
    attempts: tuple[CommitAttempt, ...] = field(default_factory=tuple)
    blocked_dependencies: tuple[CommitDependency, ...] = ()

    @property
    def budget_used(self) -> int:
        """Count reserved/executed business attempts, excluding dependency refusals.

        Returns:
            The consumed business budget. A refused pending reservation has not
            created a Run and is reused only after the user's explicit retry.

        Transactions:
            Pure computation over this immutable record; caller owns storage.
        """
        return sum(attempt.classification != DEPENDENCY_NOT_STARTED for attempt in self.attempts)


class CommitRecords(Protocol):
    """A novel-wide short admission lock and atomic authorization index writes."""
    def locked(self) -> AbstractContextManager: ...
    def all(self) -> tuple[CommitIntent, ...]: ...
    def save(self, intent: CommitIntent) -> None: ...


class LocalCommitRecords:
    """Store only authorization, Run links and safe diagnostics, never execution truth.

    The caller holds locked() across read/modify/create. Atomic rename prevents a
    partial index. Phase/result remain journal/marker/receipt facts, not index flags.
    """
    def __init__(self, root: Path):
        self.directory = root.resolve() / '.novelagi' / 'commit-intents'

    def locked(self) -> AbstractContextManager:
        """Serialize novel admission and diagnostic changes across processes."""
        from orchestration.journal_transaction import journal_lock
        return journal_lock(self.directory / 'admission.lock')

    def all(self) -> tuple[CommitIntent, ...]:
        """Read complete atomic indexes; corrupt records fail closed."""
        result = []
        for path in sorted(self.directory.glob('*.json')):
            value = json.loads(path.read_text(encoding='utf-8'))
            result.append(CommitIntent(value['digest'], value['request'], value['chapter_key'],
                tuple(CommitAttempt(**attempt) for attempt in value['attempts']),
                tuple(CommitDependency(item) for item in value.get('blocked_dependencies', ()))))
        return tuple(result)

    def save(self, intent: CommitIntent) -> None:
        """Publish one index while the caller owns the novel admission lock."""
        if len(intent.digest) != 64 or any(char not in '0123456789abcdef' for char in intent.digest):
            raise ValueError('invalid commit digest')
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / (intent.digest + '.json')
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(asdict(intent), ensure_ascii=False, sort_keys=True) + '\n', encoding='utf-8', newline='\n')
        temporary.replace(target)
