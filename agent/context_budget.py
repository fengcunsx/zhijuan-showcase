"""Model-aware token counting and one context-budget ledger.

Exact tokenization is model/provider specific.  This module therefore separates:

- ``Tokenizer``: a local exact encoder supplied by an integration;
- ``TokenCounter``: the counting contract consumed by Context/Skill runtimes;
- ``ContextBudgetManager``: admission estimates plus authoritative API usage.

The built-in heuristic is intentionally conservative for Chinese-heavy prompts.
It is a fallback, not a claim about any provider tokenizer.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable


TokenCountQuality = Literal["exact", "provider", "estimated"]


@runtime_checkable
class Tokenizer(Protocol):
    """Port for the model tokenizer used by exact preflight counts.

    Attributes:
        name: ``str`` identifying the tokenizer, such as ``"character-test"``
            in the deterministic budget test.

    Example:
        ``TokenizerTokenCounter`` depends on this port; the test's
        ``CharacterTokenizer`` implements it and records the requested model::

            tokenizer = CharacterTokenizer()
            count = TokenizerTokenCounter(tokenizer).count_text(
                "模型abc", model_id="test-model"
            )
            assert (count.tokens, count.quality, count.model_id) == (5, "exact", "test-model")
    """

    name: str

    def encode(
        self,
        text: str,
        *,
        model_id: str | None = None,
    ) -> Sequence[Any]:
        """Encode text with the requested model's tokenizer.

        Args:
            text: ``str`` to encode, such as the ``"模型abc"`` chapter prompt
                fragment used by the exact-counter acceptance test.
            model_id: ``str | None`` vocabulary selector, e.g. ``"test-model"``
                when the caller needs a model-specific count.

        Returns:
            ``Sequence[Any]`` of token IDs. The test tokenizer returns five
            character IDs for ``"模型abc"``; production tokenizers return their
            model-specific IDs.

        Example:
            ``token_ids = tokenizer.encode("模型abc", model_id="test-model")``
        """
        ...


@dataclass(frozen=True)
class TokenCount:
    """Token count and provenance returned by a counter.

    Attributes:
        tokens: ``int`` count produced for one prompt, such as ``5`` for the
            five-character deterministic tokenizer input ``"模型abc"``.
        quality: ``TokenCountQuality`` provenance: ``"exact"`` for a tokenizer,
            ``"provider"`` for reported usage, or ``"estimated"`` for the fallback.
        counter: ``str`` name identifying the source, e.g.
            ``"tokenizer:character-test"``.
        model_id: ``str | None`` model selected for the count, e.g.
            ``"test-model"`` or ``None`` when no model was selected.

    Example:
        The budget test's exact tokenizer count keeps model provenance beside
        the number, so the caller can distinguish it from the Chinese-heavy
        heuristic::

            count = TokenCount(
                tokens=5,
                quality="exact",
                counter="tokenizer:character-test",
                model_id="test-model",
            )
            assert count.quality == "exact"

    Args:
        tokens: ``int`` count of the exact encoded IDs, here ``5``.
        quality: ``TokenCountQuality`` value, here ``"exact"``.
        counter: ``str`` implementation label, here ``"tokenizer:character-test"``.
        model_id: ``str | None`` selected tokenizer model, here ``"test-model"``.
    """
    tokens: int
    quality: TokenCountQuality
    counter: str
    model_id: str | None = None


class TokenCounter(Protocol):
    """Synchronous port for preflight token counts with provenance.

    Attributes:
        name: ``str`` implementation label, e.g. ``"heuristic:cjk2-other4"``.
        quality: ``TokenCountQuality`` declared by the counter, e.g.
            ``"estimated"`` for the built-in fallback.

    Example:
        The context budget manager uses this port to label its preflight
        estimate before provider usage is known::

            counter = HeuristicTokenCounter()
            estimate = counter.count_text("中文abcd", model_id="novel-editor")
            assert (estimate.tokens, estimate.quality) == (2, "estimated")
    """

    name: str
    quality: TokenCountQuality

    def count_text(
        self,
        text: str,
        *,
        model_id: str | None = None,
    ) -> TokenCount:
        """Count a string using the implementation's declared quality.

        Args:
            text: ``str`` prompt fragment to preflight, e.g. ``"中文abcd"``
                from a mixed Chinese/English novel instruction.
            model_id: ``str | None`` model label passed through to the counter,
                e.g. ``"novel-editor"`` for a report tied to that model.

        Returns:
            ``TokenCount`` with the integer estimate, quality label, counter
            name, and optional model ID; for the example text the heuristic
            returns ``TokenCount(2, "estimated", "heuristic:cjk2-other4", "novel-editor")``.

        Example:
            ``estimate = counter.count_text("中文abcd", model_id="novel-editor")``
        """
        ...

    def count_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        model_id: str | None = None,
    ) -> TokenCount:
        """Count serialized messages and optional tool schemas.

        Args:
            messages: ``Sequence[Mapping[str, Any]]`` in provider chat format,
                e.g. ``[{"role": "user", "content": "Continue chapter 12"}]``.
            tools: ``Sequence[Mapping[str, Any]] | None`` provider tool schemas,
                e.g. the ``notes_write`` function schema passed with the prompt,
                or ``None`` when the request has no tools.
            model_id: ``str | None`` model label attached to the preflight
                count, e.g. ``"model-x"`` in the budget accounting test.

        Returns:
            ``TokenCount`` over the serialized chat messages and tool schemas,
            including the counter provenance and selected model label.

        Example:
            count = counter.count_messages(
                [{"role": "user", "content": "hello"}],
                tools=[{"type": "function", "function": {"name": "notes_write", "description": "write"}}],
                model_id="model-x",
            )
        """
        ...


class BaseTokenCounter:
    """Base deterministic message serialization shared by concrete counters.

    Attributes:
        name: ``str`` implementation label overridden by a concrete counter.
        quality: ``TokenCountQuality`` provenance set by a concrete counter.

    Example:
        Concrete counters reuse ``count_messages`` to serialize the same chat
        request before counting it::

            counter = HeuristicTokenCounter()
            estimate = counter.count_messages(
                [{"role": "user", "content": "Continue chapter 12"}],
                model_id="novel-editor",
            )
            assert estimate.counter == "heuristic:cjk2-other4"
    """

    name = "base"
    quality: TokenCountQuality = "estimated"

    def count_text(
        self,
        text: str,
        *,
        model_id: str | None = None,
    ) -> TokenCount:
        """Reject direct use; concrete counters must define text tokenization.

        Args:
            text: ``str`` prompt payload to count; this abstract method does
                not tokenize it until a subclass supplies an implementation.
            model_id: ``str | None`` optional model label a concrete counter
                may use to select a vocabulary.

        Returns:
            No value. This method raises ``NotImplementedError``; a concrete
            counter returns a ``TokenCount`` for the prompt payload.

        Example:
            Concrete implementation used by the agent runtime::

                estimate = HeuristicTokenCounter().count_text(
                    "中文abcd", model_id="novel-editor"
                )
                assert (estimate.tokens, estimate.quality) == (2, "estimated")
        """
        raise NotImplementedError

    def count_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        model_id: str | None = None,
    ) -> TokenCount:
        """Count deterministic JSON serialization of messages and tool schemas.

        Args:
            messages: ``Sequence[Mapping[str, Any]]`` provider chat history,
                e.g. the user message asking the agent to continue chapter 12.
            tools: ``Sequence[Mapping[str, Any]] | None`` available function
                schemas, such as ``notes_write``, or ``None`` for a text-only turn.
            model_id: ``str | None`` model label passed to ``count_text``, e.g.
                ``"novel-editor"`` for this agent request.

        Returns:
            A ``TokenCount`` for the JSON-serialized request, preserving the
            concrete counter's quality and model provenance.

        Example:
            estimate = HeuristicTokenCounter().count_messages(
                [{"role": "user", "content": "Continue chapter 12"}],
                tools=[{"type": "function", "function": {"name": "notes_write", "description": "write"}}],
                model_id="novel-editor",
            )
        """
        payload: dict[str, Any] = {"messages": list(messages)}
        if tools:
            payload["tools"] = list(tools)
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        return self.count_text(serialized, model_id=model_id)


class TokenizerTokenCounter(BaseTokenCounter):
    """Exact local counter backed by an injected model tokenizer.

    Attributes:
        quality: ``TokenCountQuality`` fixed to ``"exact"`` because token IDs
            come from the injected model tokenizer.

    Args:
        tokenizer: ``Tokenizer`` port that exposes ``name`` and ``encode``; the
            budget test injects ``CharacterTokenizer`` to make counts reproducible.

    Example:
        The context budget test injects its character tokenizer and confirms
        that the chosen model ID reaches the encoder::

            tokenizer = CharacterTokenizer()
            counter = TokenizerTokenCounter(tokenizer)
            count = counter.count_text("模型abc", model_id="test-model")
            assert (count.tokens, tokenizer.model_ids) == (5, ["test-model"])
    """

    quality: TokenCountQuality = "exact"

    def __init__(self, tokenizer: Tokenizer):
        """Wrap an injected tokenizer as an exact counter.

        Args:
            tokenizer: ``Tokenizer`` implementation providing the vocabulary
                used for exact counting, e.g. the test's ``CharacterTokenizer``.

        Raises:
            TypeError: If ``tokenizer`` does not satisfy the runtime protocol.

        Returns:
            ``None``; Stores the tokenizer as the exact counter source and derives ``self.name`` from ``tokenizer.name``.

        Example:
            ``tokenizer = CharacterTokenizer()``
            ``counter = TokenizerTokenCounter(tokenizer)``
            ``counter.tokenizer is tokenizer``
        """
        if not isinstance(tokenizer, Tokenizer):
            raise TypeError("tokenizer must implement the Tokenizer protocol")
        self.tokenizer = tokenizer
        self.name = f"tokenizer:{tokenizer.name}"

    def count_text(
        self,
        text: str,
        *,
        model_id: str | None = None,
    ) -> TokenCount:
        """Count text by the number of encoded token IDs.

        Args:
            text: ``str`` to encode, such as ``"模型abc"`` from the exact
                tokenizer test.
            model_id: ``str | None`` model vocabulary selector; the test passes
                ``"test-model"`` and verifies it was forwarded to ``encode``.

        Returns:
            ``TokenCount`` with exact ID count and provenance; the test input
            produces 5 IDs and ``model_id="test-model"``.

        Example:
            ``count = counter.count_text("模型abc", model_id="test-model")``
        """
        return TokenCount(
            tokens=len(self.tokenizer.encode(text, model_id=model_id)),
            quality=self.quality,
            counter=self.name,
            model_id=model_id,
        )


class HeuristicTokenCounter(BaseTokenCounter):
    """Dependency-free fallback preserving the project's zh-heavy 2-char proxy.

    Attributes:
        quality: ``TokenCountQuality`` fixed to ``"estimated"``; it is a
            deterministic fallback rather than a provider-tokenizer claim.

    Example:
        The fallback counts the mixed string used by its characterization test
        as one CJK token plus one Latin token::

            count = HeuristicTokenCounter().count_text("中文abcd")
            assert (count.tokens, count.quality) == (2, "estimated")
    """

    name = "heuristic:cjk2-other4"
    quality: TokenCountQuality = "estimated"

    @staticmethod
    def _is_cjk(char: str) -> bool:
        """Return whether one character belongs to the supported CJK ranges.

        Args:
            char: One-character ``str`` from the prompt; ``"你"`` is inside
                the supported CJK ranges and ``"A"`` is not.

        Returns:
            ``bool`` classification: ``True`` for ``"你"`` and ``False`` for
            the Latin ``"A"`` in a mixed-language prompt.

        Example:
            ``is_cjk = HeuristicTokenCounter._is_cjk("你")``
        """
        code = ord(char)
        return (
            0x3400 <= code <= 0x4DBF
            or 0x4E00 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF
            or 0x3040 <= code <= 0x30FF
            or 0xAC00 <= code <= 0xD7AF
        )

    def count_text(
        self,
        text: str,
        *,
        model_id: str | None = None,
    ) -> TokenCount:
        """Estimate count using two CJK characters or four other characters per token.

        Args:
            text: ``str`` prompt fragment. For the mixed-language test,
                ``"中文abcd"`` has two CJK and four other characters.
            model_id: ``str | None`` label attached to the estimate, e.g.
                ``"novel-editor"`` when the agent is preparing that model's prompt.

        Returns:
            ``TokenCount`` with ``quality="estimated"`` and the heuristic
            counter label; ``"中文abcd"`` yields 2 tokens by the configured
            two-CJK/four-other character proxy.

        Example:
            ``count = counter.count_text("中文abcd", model_id="novel-editor")``
        """
        cjk_chars = sum(1 for char in text if self._is_cjk(char))
        other = len(text) - cjk_chars
        return TokenCount(
            tokens=math.ceil(cjk_chars / 2) + math.ceil(other / 4),
            quality=self.quality,
            counter=self.name,
            model_id=model_id,
        )


@dataclass(frozen=True)
class BudgetSlice:
    """Character and token counts for one prompt source.

    Attributes:
        chars: ``int`` character count for one named source, such as the four
            characters in the ``"plan"`` skill instruction.
        token_count: ``TokenCount`` for the same source; the test's exact
            tokenizer reports four tokens for ``"plan"``.

    Example:
        The budget report keeps the planner instruction's text length beside
        its exact token count, allowing callers to inspect source contribution::

            source = BudgetSlice(
                chars=4,
                token_count=TokenCount(4, "exact", "tokenizer:character-test", "model-x"),
            )
            assert source.token_count.tokens == source.chars

    Args:
        chars: ``int`` number of characters contributed by this prompt source.
        token_count: ``TokenCount`` estimated or measured for that source.
    """
    chars: int
    token_count: TokenCount


@dataclass(frozen=True)
class ContextBudgetReport:
    """Prompt size, source breakdown, configured limits, and last actual usage.

    Attributes:
        prompt_chars: ``int`` character length of the serialized messages and
            tool schemas sent for this agent turn.
        prompt_token_count: ``TokenCount`` preflight count, including tools,
            with exact/estimated provenance.
        source_breakdown: ``Mapping[str, BudgetSlice]`` keyed by source labels
            such as ``"instruction:skill:planner"`` and ``"tools"``.
        max_context_tokens: ``int | None`` configured model window, e.g.
            ``80`` in the small budget acceptance scenario.
        reserved_output_tokens: ``int`` tokens held for the model response,
            e.g. ``10`` in that scenario.
        safety_margin_tokens: ``int`` capacity kept in reserve, e.g. ``5``.
        actual_prompt_tokens: ``int | None`` latest provider-reported prompt
            usage, e.g. ``57`` after the test records the completed turn.

    Example:
        The budget acceptance case reports a skill instruction separately
        while reserving 10 output tokens and 5 safety tokens from an 80-token
        window::

            manager = ContextBudgetManager(
                token_counter=TokenizerTokenCounter(CharacterTokenizer()),
                model_id="model-x",
                max_context_tokens=80,
                reserved_output_tokens=10,
                safety_margin_tokens=5,
            )
            report = manager.measure(
                [{"role": "user", "content": "hello"}],
                tools=[{"type": "function", "function": {"name": "notes_write", "description": "write"}}],
                source_texts={"instruction:skill:planner": "plan"},
            )
            assert report.available_prompt_tokens == 65
            assert report.source_breakdown["instruction:skill:planner"].chars == 4
            assert report.over_budget

    Args:
        prompt_chars: ``int`` length of the serialized user message and tool schema.
        prompt_token_count: ``TokenCount`` preflight result including the
            request's tool schema and model provenance.
        source_breakdown: ``Mapping[str, BudgetSlice]`` keyed by prompt source;
            for example ``{"instruction:skill:planner": BudgetSlice(4, TokenCount(4, "exact", "tokenizer:character-test", "model-x"))}``.
        max_context_tokens: ``int | None`` configured context cap, here ``80``.
        reserved_output_tokens: ``int`` output reservation, here ``10``.
        safety_margin_tokens: ``int`` withheld capacity, here ``5``.
        actual_prompt_tokens: ``int | None`` latest provider usage, here ``57``.
    """
    prompt_chars: int
    prompt_token_count: TokenCount
    source_breakdown: Mapping[str, BudgetSlice] = field(default_factory=dict)
    max_context_tokens: int | None = None
    reserved_output_tokens: int = 0
    safety_margin_tokens: int = 0
    actual_prompt_tokens: int | None = None

    @property
    def available_prompt_tokens(self) -> int | None:
        """Return context capacity left for input after reservations.

        Returns:
            ``int | None`` capacity after output and safety reservations. With
            the test's 80-token window, 10-token output reservation, and
            5-token safety margin, this returns ``65``; an unknown window
            returns ``None``.

        Example:
            ``available = report.available_prompt_tokens``
        """
        if self.max_context_tokens is None:
            return None
        return max(
            0,
            self.max_context_tokens
            - self.reserved_output_tokens
            - self.safety_margin_tokens,
        )

    @property
    def over_budget(self) -> bool:
        """Report whether the preflight prompt exceeds available input capacity.

        Returns:
            ``bool`` indicating whether a configured input capacity exists
            and the preflight count exceeds it. The budget acceptance scenario
            returns ``True`` for its large tool-bearing prompt.

        Example:
            ``over = report.over_budget``
        """
        available = self.available_prompt_tokens
        return available is not None and self.prompt_token_count.tokens > available


class ContextBudgetManager:
    """One ledger for preflight estimates and provider-reported actual usage.

    Args:
        token_counter: ``TokenCounter | None`` implementation used for
            estimates; ``None`` selects the built-in Chinese-aware heuristic.
        model_id: ``str | None`` label passed to the counter, e.g. ``"model-x"``
            in the model-aware budget acceptance test.
        max_context_tokens: ``int | None`` context-window cap, e.g. ``80`` in
            that test; ``None`` disables capacity comparisons.
        reserved_output_tokens: ``int`` tokens kept for generation, e.g. ``10``.
        safety_margin_tokens: ``int`` tokens withheld as a safety allowance,
            e.g. ``5``.

    Example:
        The budget test injects an exact counter, counts skill instructions
        and tool schemas with the request, and later records provider usage::

            budget = ContextBudgetManager(
                token_counter=TokenizerTokenCounter(CharacterTokenizer()),
                model_id="model-x",
                max_context_tokens=80,
                reserved_output_tokens=10,
                safety_margin_tokens=5,
            )
            report = budget.measure(
                [{"role": "user", "content": "hello"}],
                tools=[{"type": "function", "function": {"name": "notes_write", "description": "write"}}],
                source_texts={"instruction:skill:planner": "plan"},
            )
            assert report.available_prompt_tokens == 65
            budget.record_actual(57)
    """

    def __init__(
        self,
        *,
        token_counter: TokenCounter | None = None,
        model_id: str | None = None,
        max_context_tokens: int | None = None,
        reserved_output_tokens: int = 4096,
        safety_margin_tokens: int = 1024,
    ):
        """Configure the counter, model, and prompt capacity reservations.

        Args:
            token_counter: ``TokenCounter | None`` implementation; ``None``
                uses the heuristic, while the acceptance test injects its exact
                ``CharacterTokenizer`` adapter.
            model_id: ``str | None`` label forwarded to counts, e.g. ``"model-x"``.
            max_context_tokens: ``int | None`` positive model window, e.g.
                ``80`` in the budget-boundary test, or ``None`` when unknown.
            reserved_output_tokens: ``int`` non-negative output reservation,
                e.g. ``10`` in that test.
            safety_margin_tokens: ``int`` non-negative safety allowance, e.g.
                ``5`` in that test.

        Raises:
            ValueError: If a configured limit is not positive or a reservation is negative.

        Returns:
            ``None``; Stores the selected counter, model label, context limit, and output/safety reservations; initializes the last measured count and report to ``None``.

        Example:
            ``budget = ContextBudgetManager(max_context_tokens=80, reserved_output_tokens=10, safety_margin_tokens=5)``
            ``budget.max_context_tokens == 80`` and ``budget.reserved_output_tokens == 10``
        """
        if max_context_tokens is not None and max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive when provided")
        if reserved_output_tokens < 0 or safety_margin_tokens < 0:
            raise ValueError("context budget reservations must be non-negative")
        self.token_counter = token_counter or HeuristicTokenCounter()
        self.model_id = model_id
        self.max_context_tokens = max_context_tokens
        self.reserved_output_tokens = reserved_output_tokens
        self.safety_margin_tokens = safety_margin_tokens
        self.last_actual_prompt_tokens: int | None = None
        self.last_report: ContextBudgetReport | None = None

    def count_text(self, text: str) -> TokenCount:
        """Count text with this manager's configured counter and model.

        Args:
            text: ``str`` prompt fragment whose tokens are needed, such as the
                planner instruction ``"plan"`` when reporting its source slice.

        Returns:
            ``TokenCount`` with count and provenance from the configured
            counter; counting ``"plan"`` uses the injected tokenizer in the
            acceptance case and is labeled ``"exact"``.

        Example:
            ``instruction_count = budget.count_text("plan")``
        """
        return self.token_counter.count_text(text, model_id=self.model_id)

    def measure(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        source_texts: Mapping[str, str] | None = None,
    ) -> ContextBudgetReport:
        """Measure prompt messages and optional tools and save the latest report.

        Args:
            messages: ``Sequence[Mapping[str, Any]]`` provider messages for
                this turn, e.g. ``[{"role": "user", "content": "hello"}]``.
            tools: ``Sequence[Mapping[str, Any]] | None`` function schemas
                sent with the turn, e.g. the test's ``notes_write`` tool.
            source_texts: ``Mapping[str, str] | None`` separately attributable
                prompt content, such as
                ``{"instruction:skill:planner": "plan"}``.

        Returns:
            ``ContextBudgetReport`` with serialized prompt size, preflight
            count and provenance, capacity fields, and one ``BudgetSlice`` per
            supplied source label. It also carries the last recorded actual
            provider usage when one exists.

        Example:
            report = budget.measure(
                [{"role": "user", "content": "hello"}],
                tools=[{"type": "function", "function": {"name": "notes_write"}}],
                source_texts={"instruction:skill:planner": "plan"},
            )
            assert report.source_breakdown["instruction:skill:planner"].chars == 4
        """
        count = self.token_counter.count_messages(
            messages,
            tools=tools,
            model_id=self.model_id,
        )
        payload: dict[str, Any] = {"messages": list(messages)}
        if tools:
            payload["tools"] = list(tools)
        prompt_chars = len(json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        ))
        breakdown = {
            source: BudgetSlice(
                chars=len(text),
                token_count=self.count_text(text),
            )
            for source, text in (source_texts or {}).items()
        }
        report = ContextBudgetReport(
            prompt_chars=prompt_chars,
            prompt_token_count=count,
            source_breakdown=breakdown,
            max_context_tokens=self.max_context_tokens,
            reserved_output_tokens=self.reserved_output_tokens,
            safety_margin_tokens=self.safety_margin_tokens,
            actual_prompt_tokens=self.last_actual_prompt_tokens,
        )
        self.last_report = report
        return report

    def record_actual(self, prompt_tokens: int | None) -> None:
        """Record or clear the latest provider-reported prompt token count.

        Args:
            prompt_tokens: Non-negative provider-reported prompt count, such as
                ``57`` from a completed model turn, or ``None`` to clear it.

        Returns:
            ``None`` after replacing ``last_actual_prompt_tokens``. Passing
            ``None`` clears the value so later budget reports omit actual usage.

        Raises:
            ValueError: If ``prompt_tokens`` is negative.

        Example:
            After the provider reports 57 prompt tokens,
            ``budget.record_actual(57)`` makes the next report expose 57 as the
            latest actual count.
        """
        if prompt_tokens is not None and prompt_tokens < 0:
            raise ValueError("actual prompt tokens must be non-negative")
        self.last_actual_prompt_tokens = prompt_tokens
