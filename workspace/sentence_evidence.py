"""Versioned, lossless sentence references; independent of extraction and graph I/O."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol


SEGMENTER_VERSION = "zh-sentence-v1"
_ENDS = frozenset("。！？!?…")
_QUOTES = {"“": "”", "‘": "’", "「": "」", "『": "』", '"': '"'}


@dataclass(frozen=True, slots=True)
class Sentence:
    """One-based identity and exact half-open Python character offsets in the body."""

    number: int
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class ChapterSentences:
    """Immutable sentence index bound to exact UTF-8 body bytes and rule version."""

    chapter: int
    revision: str
    sentences: tuple[Sentence, ...]
    segmenter_version: str = SEGMENTER_VERSION

    def original(self, number: int) -> str:
        """Return an exact source slice for a one-based sentence number.

        Raises:
            ValueError: Number is outside this index; no fallback is performed.
        """
        if not 1 <= number <= len(self.sentences):
            raise ValueError(f"s{number} does not exist; valid range: s1–s{len(self.sentences)}")
        return self.sentences[number - 1].text


class ChapterBodySource(Protocol):
    """Novel-scoped, read-only body access supplied by the composition layer."""

    def read_body(self, chapter: int, revision: str) -> str:
        """Return the exact chapter body at a caller-selected immutable revision.

        Args:
            chapter: Positive chapter number within this source's novel scope.
            revision: SHA-256 digest of the UTF-8 body to retrieve.

        Returns:
            Original body, with all punctuation and whitespace preserved.

        Raises:
            FileNotFoundError: This exact chapter/revision cannot be supplied.
        """
        ...


class SentenceReader:
    """Resolve evidence through an injected source, without storage or graph writes."""

    def __init__(self, source: ChapterBodySource):
        """Bind a novel-scoped body source without reading or changing storage.

        Args:
            source: Read-only port responsible for locating immutable body versions.
        """
        self._source = source

    def original(self, chapter: int, revision: str, number: int) -> str:
        """Read a revision-bound original sentence, rejecting stale source responses.

        Args:
            chapter: Positive chapter number in the injected novel scope.
            revision: SHA-256 of the exact UTF-8 body, without normalization.
            number: One-based sentence number under SEGMENTER_VERSION.

        Returns:
            Exact sentence text including its punctuation and internal whitespace.

        Raises:
            FileNotFoundError: Source cannot supply this chapter/revision.
            ValueError: Chapter, revision, or sentence number is invalid.
        """
        _validate_chapter(chapter)
        body = self._source.read_body(chapter, revision)
        index = segment_chapter(chapter, body)
        if index.revision != revision:
            raise ValueError("body revision mismatch; supply the exact requested revision")
        return index.original(number)


def segment_chapter(chapter: int, body: str) -> ChapterSentences:
    """Index a body deterministically; never normalize, rewrite, or persist it.

    Outside quotes, terminal runs and line breaks end sentences. Inside nested
    quotes, all punctuation/line breaks remain together until the outer closure.
    Dashes are ordinary text. Unclosed quotes extend to EOF. Boundary whitespace
    is omitted, while offsets and interior whitespace refer to the original body.

    Args:
        chapter: Positive, one-based chapter number.
        body: Exact source body; the revision hashes its UTF-8 encoding.

    Returns:
        Immutable index with contiguous one-based numbers and exact source slices.

    Raises:
        ValueError: Chapter is not positive.
    """
    _validate_chapter(chapter)
    return ChapterSentences(chapter, sha256(body.encode("utf-8")).hexdigest(), _split(body))


def _validate_chapter(chapter: int) -> None:
    if chapter < 1:
        raise ValueError("chapter must be positive")


def _split(body: str) -> tuple[Sentence, ...]:
    sentences: list[Sentence] = []
    closers: list[str] = []
    start = 0
    position = 0
    while position < len(body):
        char = body[position]
        if closers and char == closers[-1]:
            closers.pop()
            if not closers:
                end = _terminal_end(body, position + 1)
                _append(sentences, body, start, end)
                start = end
                position = end
                continue
        elif char in _QUOTES:
            closers.append(_QUOTES[char])
        elif not closers and (char in _ENDS or char in "\r\n"):
            end = _terminal_end(body, position + 1)
            _append(sentences, body, start, end)
            start = end
            position = end
            continue
        position += 1
    _append(sentences, body, start, len(body))
    return tuple(sentences)


def _terminal_end(body: str, position: int) -> int:
    while position < len(body) and body[position] in _ENDS:
        position += 1
    return position


def _append(sentences: list[Sentence], body: str, start: int, end: int) -> None:
    while start < end and body[start].isspace():
        start += 1
    while end > start and body[end - 1].isspace():
        end -= 1
    if start < end:
        sentences.append(Sentence(len(sentences) + 1, start, end, body[start:end]))
