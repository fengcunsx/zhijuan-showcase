"""Readable session identities from composition-owned local clock and entropy."""
from dataclasses import dataclass
from datetime import datetime
from typing import Callable


@dataclass(frozen=True)
class ReadableSessionIds:
    """Generate s-YYYYMMDD-HHMMSS-xxxx; callers inject local time and four hex digits."""

    now: Callable[[], datetime]
    suffix: Callable[[], str]

    def __call__(self) -> str:
        """Return one local-time identity; perform no persistence or collision retry."""
        return f's-{self.now():%Y%m%d-%H%M%S}-{self.suffix()}'
