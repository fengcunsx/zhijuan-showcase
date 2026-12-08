"""Host interface for author questions owned by a MainAgent Run."""

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class AuthorQuestion:
    """Question, lifecycle and any accepted answer projected from the Wait."""

    question_id: str
    run_id: str
    turn_id: str
    question: str
    options: tuple[str, ...]
    status: Literal["pending", "answered", "cancelled"]
    answer: str | None = None


class AuthorQuestions(Protocol):
    """Read the author view and submit a decision to the current Wait."""

    def history(self, session_id: str) -> tuple[AuthorQuestion, ...]: ...
    def answer(self, question: AuthorQuestion, answer: str) -> None: ...
    def cancel(self, question: AuthorQuestion, principal_id: str) -> None: ...
