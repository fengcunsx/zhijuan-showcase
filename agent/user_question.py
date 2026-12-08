"""The Agent-facing request for one author question."""

from dataclasses import dataclass


USER_QUESTION_TOOL = "user.ask"
USER_QUESTION_KIND = "user_question"
USER_QUESTION_PREFIX = "user-question:"
MAX_QUESTION_LENGTH = 1000
MAX_ANSWER_LENGTH = 8000
MAX_OPTIONS = 8
MAX_OPTION_LENGTH = 200


@dataclass(frozen=True)
class UserQuestion:
    """Validated text and optional choices returned by the question tool."""

    question: str
    options: tuple[str, ...] = ()

    @classmethod
    def create(cls, question: str, options: list[str] | None = None) -> "UserQuestion":
        """Normalize a question and its distinct, nonempty choices.

        Raises:
            ValueError: A question or choice is empty, too long, or duplicated.
        """
        question = question.strip()
        choices = tuple(option.strip() for option in options or ())
        if not question or len(question) > MAX_QUESTION_LENGTH:
            raise ValueError("请输入有效的问题。")
        if (
            len(choices) > MAX_OPTIONS
            or any(not choice or len(choice) > MAX_OPTION_LENGTH for choice in choices)
            or len(set(choices)) != len(choices)
        ):
            raise ValueError("选项须简短、非空且互不重复。")
        return cls(question, choices)
