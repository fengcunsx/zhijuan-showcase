"""Read-only composition ports for assertion originals and review receipts."""

from dataclasses import asdict, is_dataclass
import json
from typing import Any, Protocol, Sequence


class SentenceIndex(Protocol):
    """Lossless, version-bound sentence projection supplied by a deterministic splitter."""

    @property
    def chapter(self) -> int: ...
    @property
    def revision(self) -> str: ...
    @property
    def segmenter_version(self) -> str: ...

    @property
    def sentences(self) -> Sequence[object]: ...
    def original(self, number: int) -> str: ...


def quote_originals(index: SentenceIndex, reference: dict, context: int = 0) -> list[dict]:
    """Return exact cited slices, optionally with at most two neighboring sentences.

    Raises:
        ValueError: Chapter/revision/rules differ, context is invalid, or a cited
            number is absent. Never substitutes another source version.
    """
    if (reference["chapter"] != index.chapter or reference["revision"] != index.revision
            or reference["segmenter_version"] != index.segmenter_version or not 0 <= context <= 2):
        raise ValueError("evidence chapter/revision/rules/context mismatch; exact original required")
    selected = set()
    for number in reference["sentences"]:
        index.original(number)
        selected.update(range(max(1, number-context), min(len(index.sentences), number+context)+1))
    return [{"chapter": index.chapter, "revision": index.revision, "segmenter_version": index.segmenter_version,
             "number": n, "text": index.original(n), "cited": n in reference["sentences"]} for n in sorted(selected)]


class OriginalEvidence(Protocol):
    """Resolve exact revision/rules-bound references without graph or text writes."""

    def resolve(self, reference: dict, context: int = 0) -> list[dict]: ...
    def reference(self, chapter: int, sentences: list[int]) -> dict: ...


class ReviewReceiptStore(Protocol):
    """Claim before a model call; incomplete claims must never be called again."""

    def claim(self, identity: str) -> dict | None: ...
    def complete(self, identity: str, result: dict) -> None: ...


class AssertionReader(Protocol):
    """Novel-scoped graph projection; has no dependency on original prose storage."""

    def read_assertions(self, identities: list[str], *, novel_id: str, world_id: str, chapter: str | None = None) -> list[dict]: ...


class EvidenceEnricher:
    """Join graph assertions and exact originals at an application boundary."""

    def __init__(self, reader: AssertionReader, originals: OriginalEvidence | None, novel_id: str):
        self.reader, self.originals, self.novel_id = reader, originals, novel_id

    def enrich(self, value: Any, world_id: str = "W0", *, chapter: str | None = None) -> dict:
        """Return the original result plus separately labelled assertion originals.

        Missing versions fail the read instead of presenting unverified text as
        source. Claimed status and the statement part stay attached to each quote.
        """
        data = _plain(value)
        read = getattr(self.reader, "read_assertions", None)
        scope = {"chapter": chapter} if chapter else {}
        rows = read(_identities(data), novel_id=self.novel_id, world_id=world_id, **scope) if read is not None else []
        if self.originals is None:
            return {"result": data, "assertions": [
                {key: value for key, value in row.items() if key != "references"} for row in rows
            ]}
        assertions = []
        for row in rows:
            refs = row["references"]
            first = [{**refs[0], "sentences": refs[0]["sentences"][:1]}] if refs else []
            assertions.append({**row, "originals": [sentence for ref in first
                                                   for sentence in self.originals.resolve(ref)]})
        return {"result": data, "assertions": assertions}

    def read_originals(self, chapter: int, sentences: list[int], context: int = 0) -> list[dict]:
        """Return requested exact sentences, with zero to two neighboring sentences.

        Raises:
            ValueError: Numbers/context are invalid or the source is unavailable.
        """
        if type(chapter) is not int or chapter < 1 or not isinstance(sentences, list) or not sentences:
            raise ValueError("请给出有效 chapter 和非空 sentences 编号列表")
        if type(context) is not int or not 0 <= context <= 2:
            raise ValueError("context 只能为 0、1、2（前后各几句）")
        if self.originals is None:
            raise ValueError("未绑定原句读取端口")
        return self.originals.resolve(self.originals.reference(chapter, sentences), context)


def _plain(value, decode_serialized=True):
    if is_dataclass(value) and not isinstance(value, type):
        return _plain(asdict(value), False)
    if isinstance(value, dict):
        return {k: _plain(v, False) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, False) for v in value]
    if isinstance(value, str) and decode_serialized:
        try:
            decoded = json.loads(value)
            return _plain(decoded, False) if isinstance(decoded, (dict, list)) else value
        except ValueError:
            return value
    return value


def _identities(value) -> list[str]:
    if isinstance(value, dict):
        own = [v for k, v in value.items() if (k == "uid" or k.endswith("_uid")) and isinstance(v, str)]
        return list(dict.fromkeys(own + [uid for child in value.values() for uid in _identities(child)]))
    if isinstance(value, list):
        return list(dict.fromkeys(uid for child in value for uid in _identities(child)))
    return []
