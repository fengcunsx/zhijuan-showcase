"""Compression and eviction decisions for the Agent context plane."""

from __future__ import annotations

from typing import Literal, Sequence

from agent.context_budget import ContextBudgetManager
from agent.conversation import ConversationRecord


CompressionDecision = Literal["below", "suppressed", "compress"]


class BudgetPolicy:
    """Decide when to compress and how much recent transcript to retain.

    Usage counts belong to ``ContextBudgetManager``; this policy stores only
    the thresholds and the last successful compression size used for hysteresis.

    Example:
        The policy test compresses at 101 tokens, suppresses another pass at
        110, then allows compression again at 121::

            policy = BudgetPolicy(
                trigger_tokens=100,
                keep_recent_tokens=50,
                compress_gap_tokens=20,
            )
            assert policy.decide(101, compression_enabled=True) == "compress"
            policy.mark_compressed(101)
            assert policy.decide(110, compression_enabled=True) == "suppressed"
            assert policy.decide(121, compression_enabled=True) == "compress"

    Args:
        trigger_tokens: ``int`` threshold above which a measured prompt can
            trigger compression, e.g. ``100`` in the policy test.
        keep_recent_tokens: ``int`` token estimate retained at the transcript
            tail, e.g. ``50`` in that test.
        compress_gap_tokens: ``int`` growth required after a successful
            compression before another compression is allowed, e.g. ``20``.
    """

    def __init__(
        self,
        *,
        trigger_tokens: int = 200_000,
        keep_recent_tokens: int = 80_000,
        compress_gap_tokens: int = 20_000,
    ):
        """Set trigger, hysteresis, and retained-history thresholds.

        Args:
            trigger_tokens: ``int`` non-negative prompt threshold; the test
                uses ``100`` so a measured count of ``101`` is eligible.
            keep_recent_tokens: ``int`` non-negative retained-tail budget;
                the test uses ``50`` tokens.
            compress_gap_tokens: ``int`` non-negative hysteresis gap; after a
                compression at ``101``, the test waits until ``121`` to retry.

        Raises:
            ValueError: If any threshold is negative.

        Returns:
            ``None``; Stores the validated thresholds and initializes ``last_compress_tokens`` to ``None``.

        Example:
            ``policy = BudgetPolicy(trigger_tokens=100, keep_recent_tokens=50, compress_gap_tokens=20)``
            ``(policy.trigger_tokens, policy.keep_recent_tokens, policy.compress_gap_tokens) == (100, 50, 20)``
        """
        if trigger_tokens < 0 or keep_recent_tokens < 0:
            raise ValueError("context token thresholds must be non-negative")
        if compress_gap_tokens < 0:
            raise ValueError("compress_gap_tokens must be non-negative")
        self.trigger_tokens = trigger_tokens
        self.keep_recent_tokens = keep_recent_tokens
        self.compress_gap_tokens = compress_gap_tokens
        self.last_compress_tokens: int | None = None

    def decide(
        self,
        observed_tokens: int | None,
        *,
        compression_enabled: bool,
    ) -> CompressionDecision:
        """Choose whether observed usage permits compression now.

        Args:
            observed_tokens: ``int | None`` current prompt count, e.g.
                ``101`` when the chapter conversation exceeds the 100-token
                trigger, or ``None`` when no measurement is available.
            compression_enabled: ``bool`` indicating whether this Agent has a
                summarizer; the policy test passes ``True``.

        Returns:
            ``CompressionDecision``: ``"below"`` when disabled, unmeasured,
            or at/below threshold; ``"suppressed"`` inside the post-compression
            gap; otherwise ``"compress"``.

        Example:
            ``decision = policy.decide(101, compression_enabled=True)`` returns ``"compress"`` before the first compression.
        """
        if (
            not compression_enabled
            or observed_tokens is None
            or observed_tokens <= self.trigger_tokens
        ):
            self.last_compress_tokens = None
            return "below"
        if (
            self.last_compress_tokens is not None
            and observed_tokens
            < self.last_compress_tokens + self.compress_gap_tokens
        ):
            return "suppressed"
        return "compress"

    def mark_compressed(self, observed_tokens: int) -> None:
        """Record the prompt size used for hysteresis after a successful summary.

        Args:
            observed_tokens: Pre-compression prompt count, such as ``101`` when
                the context policy accepts compression.

        Returns:
            ``None`` after setting ``last_compress_tokens`` to the observed count;
            the next decision uses it as the hysteresis baseline.

        Example:
            With a 20-token gap, after ``policy.mark_compressed(101)`` a count of
            110 is suppressed because it has not exceeded the baseline by the gap.
        """
        self.last_compress_tokens = observed_tokens

    def reset(self) -> None:
        """Clear the previous compression baseline.

        Returns:
            ``None`` after setting ``last_compress_tokens`` to ``None``. The next
            prompt count is evaluated without a prior compression baseline.

        Example:
            When a new chapter conversation replaces the prior one,
            ``policy.reset()`` clears the old count before evaluating the new prompt.
        """
        self.last_compress_tokens = None

    def pick_cut(
        self,
        records: Sequence[ConversationRecord],
        budget: ContextBudgetManager,
        *,
        keep_recent_tokens: int | None = None,
    ) -> int:
        """Find the oldest prefix boundary that retains the configured token tail.

        Args:
            records: ``Sequence[ConversationRecord]`` in transcript order,
                including pinned chapter instructions and ordinary draft/tool
                records.
            budget: ``ContextBudgetManager`` that estimates each message using
                the same counter used for prompt preflight.
            keep_recent_tokens: ``int | None`` optional tail-budget override;
                for example ``3`` keeps only the newest short user turn in the
                deliberately tiny compression example.

        Raises:
            ValueError: If the selected retention budget is negative.

        Returns:
            ``int`` index of the first retained suffix record, in
            ``[0, len(records)]``. If the suffix begins with a Tool result,
            the boundary moves past that result so it is not retained without
            its assistant ToolCall.

        Example:
            The old draft message is cut while the pinned chapter instruction
            and latest user request remain available::

                records = [
                    ConversationRecord(
                        {"role": "user", "content": "Summarize ch.00012."},
                        pinned=True,
                        kind="chapter-task",
                    ),
                    ConversationRecord({"role": "assistant", "content": "old draft"}),
                    ConversationRecord({"role": "user", "content": "Revise the ending."}, kind="user"),
                ]
                budget = ContextBudgetManager(reserved_output_tokens=0, safety_margin_tokens=0)
                policy = BudgetPolicy(trigger_tokens=100, keep_recent_tokens=50)
                cut = policy.pick_cut(records, budget, keep_recent_tokens=3)
                assert cut == 2
        """
        retention = (
            self.keep_recent_tokens
            if keep_recent_tokens is None
            else keep_recent_tokens
        )
        if retention < 0:
            raise ValueError("keep_recent_tokens must be non-negative")
        total, cut = 0, 0
        for index in range(len(records) - 1, -1, -1):
            total += budget.token_counter.count_messages(
                [records[index].message],
                model_id=budget.model_id,
            ).tokens
            if total > retention:
                cut = index + 1
                break
        # A retained Tool message without its assistant ToolCall is invalid.
        while cut < len(records) and records[cut].kind == "tool":
            cut += 1
        return cut

    def partition(
        self,
        records: Sequence[ConversationRecord],
        budget: ContextBudgetManager,
    ) -> tuple[list[ConversationRecord], list[ConversationRecord]]:
        """Split records into evictable prefix and pinned-plus-recent transcript.

        Args:
            records: ``Sequence[ConversationRecord]`` in transcript order,
                including pinned chapter context and evictable older turns.
            budget: ``ContextBudgetManager`` used to find the recent-history
                boundary with the runtime's configured count estimate.

        Returns:
            ``tuple[list[ConversationRecord], list[ConversationRecord]]`` as
            ``(evicted, retained)``. Unpinned records before the cut are
            evicted; pinned prefix records are promoted ahead of the recent
            suffix and remain retained.

        Example:
            Partition the chapter transcript with the tiny tail budget; the
            pinned task survives, the old draft is evicted, and the latest
            request remains at the tail::

                records = [
                    ConversationRecord(
                        {"role": "user", "content": "Summarize ch.00012."},
                        pinned=True,
                        kind="chapter-task",
                    ),
                    ConversationRecord({"role": "assistant", "content": "old draft"}),
                    ConversationRecord({"role": "user", "content": "Revise the ending."}, kind="user"),
                ]
                budget = ContextBudgetManager(reserved_output_tokens=0, safety_margin_tokens=0)
                policy = BudgetPolicy(trigger_tokens=100, keep_recent_tokens=3)
                evicted, retained = policy.partition(records, budget)
                assert [record.message["content"] for record in evicted] == ["old draft"]
                assert [record.message["content"] for record in retained] == [
                    "Summarize ch.00012.", "Revise the ending."
                ]
        """
        cut = self.pick_cut(records, budget)
        evicted = [record for record in records[:cut] if not record.pinned]
        pinned_prefix = [record for record in records[:cut] if record.pinned]
        retained = pinned_prefix + list(records[cut:])
        return evicted, retained
