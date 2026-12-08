"""Leaf policy for host chapter review requests and ordinary mailbox decisions."""
from collections.abc import Mapping
from typing import Any

CHAPTER_REVIEW_DECISION_ROUNDS = 6
CHAPTER_REVIEW_RETURN_LIMIT = 2
PENDING_DECISIONS_PREFIX = 'pending-decisions:'


def chapter_review_context(request: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Identify reserved host review evidence without changing a request.

    Args:
        request: Fenced mailbox projection, whose chapter_review context can only
            be published by the host submit_result path, never generic ask.

    Returns:
        Chapter evidence with Task and candidate identity, or None for ordinary
        questions and malformed context. This grants no reply authority.

    Raises:
        None; malformed nested context is treated as an ordinary request.

    Transactions:
        Pure projection; the mailbox publisher owns trust and persistence.
    """
    context = request.get('context')
    review = context.get('chapter_review') if isinstance(context, Mapping) else None
    return review if isinstance(review, Mapping) and review.get('task_id') and review.get('candidate_digest') else None
