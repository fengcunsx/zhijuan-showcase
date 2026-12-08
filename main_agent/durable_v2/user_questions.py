"""Durable Wait adapter for questions issued by MainAgent."""

from collections.abc import Callable

from durable_control.model.enums import WaitKind
from durable_control.model.wait import Wait
from main_agent.durable_v2.gateway import DurableGateway
from main_agent.user_questions import AuthorQuestion


class DurableAuthorQuestions:
    """Project questions and answers from existing suspension, Wait and result rows."""

    def __init__(self, read_history: Callable[[str], tuple[AuthorQuestion, ...]], gateway: DurableGateway) -> None:
        self._read_history = read_history
        self.gateway = gateway

    def history(self, session_id: str) -> tuple[AuthorQuestion, ...]:
        """Return author questions in creation order, including concluded Waits."""
        return self._read_history(session_id)

    def answer(self, question: AuthorQuestion, answer: str) -> None:
        """Settle one exact question and publish its result in one transaction."""
        self.gateway.answer(self._open_wait(question), decision="respond",
                            payload={"answer": answer}, approved=True)

    def cancel(self, question: AuthorQuestion, principal_id: str) -> None:
        """Cancel the owning Run and its remaining owned child Runs."""
        self._open_wait(question)
        self.gateway.cancel(question.run_id, requested_by=principal_id, reason="author ended question turn")

    def _open_wait(self, question: AuthorQuestion) -> Wait:
        """Reject a stale question even if its Run is waiting for another input."""
        wait_id = f"{question.run_id}:{question.question_id}"
        for wait in self.gateway.reader.open_waits(question.run_id):
            if wait.wait_id == wait_id and wait.kind is WaitKind.HUMAN:
                return wait
        raise ValueError("这个问题已经处理，请查看当前轮次。")
