"""Resolve one Codex-style Update File patch against an author document."""

from dataclasses import dataclass
import re

UPDATE_FILE_HEADER = '*** Update File: '
_EOF = '*** End of File'


class AuthorPatchError(ValueError):
    """A malformed patch or non-unique source location, before any file mutation."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _invalid(message: str) -> AuthorPatchError:
    return AuthorPatchError('author_patch_invalid', message)


@dataclass(frozen=True)
class Hunk:
    """A line-level change with optional ordered anchors and an EOF boundary."""

    anchors: tuple[str, ...]
    lines: tuple[str, ...]
    at_end: bool

    def locate(self, source: list[str], start: int) -> tuple[int, int]:
        """Return the unique non-overlapping match in the original lines.

        Raises:
            AuthorPatchError: An anchor or old segment is missing or ambiguous.
        """
        for anchor in self.anchors:
            start = _unique_position(source, [anchor], start) + 1
        old = [line[1:] for line in self.lines if line[0] != '+']
        if not old and source and not self.at_end:
            raise _invalid('非空文件中的插入需要原文上下文，或使用文件末尾标记。')
        offset = _unique_position(source, old, start, at_end=self.at_end)
        return offset, offset + len(old)

    def replacement(self, original: list[str], newline: str) -> list[str]:
        """Keep original context bytes and use the local line ending for added lines."""
        old = iter(original)
        output = []
        for line in self.lines:
            if line[0] == '+':
                output.append(line[1:] + newline)
            else:
                raw = next(old)
                if line[0] == ' ':
                    output.append(raw)
        return output


@dataclass(frozen=True)
class UpdateFilePatch:
    """An update to one existing, owner-resolved path and its ordered hunks."""

    path: str
    hunks: tuple[Hunk, ...]

    @classmethod
    def parse(cls, patch: str) -> 'UpdateFilePatch':
        """Parse one Update File section. Other file operations are outside this contract.

        Raises:
            AuthorPatchError: Invalid envelope, hunk marker, or change lines.
        """
        if '\x00' in patch:
            raise _invalid('补丁必须是 UTF-8 纯文本。')
        lines = patch.replace('\r\n', '\n').removesuffix('\n').split('\n')
        if (len(lines) < 5 or lines[0] != '*** Begin Patch' or lines[-1] != '*** End Patch'
                or not lines[1].startswith(UPDATE_FILE_HEADER) or not lines[1][len(UPDATE_FILE_HEADER):]):
            raise _invalid('补丁须含 Begin Patch、一个 Update File、@@ 修改块和 End Patch。')

        hunks = []
        anchors: list[str] = []
        changes: list[str] = []
        started = False
        body = lines[2:-1]
        for line in body:
            if line == '@@' or line.startswith('@@ '):
                if changes:
                    hunks.append(_hunk(anchors, changes, at_end=False))
                    anchors, changes = [], []
                if line[3:]:
                    anchors.append(line[3:])
                started = True
            elif started and line[:1] in (' ', '+', '-'):
                changes.append(line)
            elif line == _EOF and changes:
                hunks.append(_hunk(anchors, changes, at_end=True))
                anchors, changes, started = [], [], False
            else:
                raise _invalid('只接受同一文件的 @@ 修改块，每行以空格、+ 或 - 开头。')

        if started:
            hunks.append(_hunk(anchors, changes, at_end=False))
        if not hunks or any(hunk.at_end for hunk in hunks[:-1]):
            raise _invalid('文件末尾标记只能出现在最后一个修改块之后。')
        return cls(lines[1][len(UPDATE_FILE_HEADER):], tuple(hunks))

    def apply(self, text: str) -> str:
        """Build the new text without writing and preserve unmodified line endings.

        Hunks locate against the original snapshot and must be in file order.
        A reused or omitted context line cannot select an overlapping change.
        """
        original = re.findall(r'[^\n]*\n|[^\n]+\Z', text)
        source = [_line_body(line) for line in original]
        result = []
        start = 0
        for hunk in self.hunks:
            left, right = hunk.locate(source, start)
            newline = _local_newline(original, left)
            result.extend(original[start:left])
            result.extend(hunk.replacement(original[left:right], newline))
            start = right
        result.extend(original[start:])
        for index, line in enumerate(result[:-1]):
            if not line.endswith('\n'):
                result[index] = line + _local_newline(result, index)
        return ''.join(result)

    def change_lines(self) -> str:
        """Show the path and exact added/removed lines without unchanged prose."""
        return '\n'.join([self.path, *(
            line for hunk in self.hunks for line in hunk.lines if line[0] in '+-'
        )])


def _hunk(anchors: list[str], lines: list[str], *, at_end: bool) -> Hunk:
    old = [line[1:] for line in lines if line[0] != '+']
    new = [line[1:] for line in lines if line[0] != '-']
    if old == new:
        raise _invalid('每个 @@ 修改块都必须有实际增删。')
    return Hunk(tuple(anchors), tuple(lines), at_end)


def _unique_position(source: list[str], old: list[str], start: int, *, at_end: bool = False) -> int:
    end = len(source) - len(old)
    positions = range(max(start, end) if at_end else start, end + 1)
    match = None
    for index in positions:
        if old and (source[index] != old[0] or source[index:index + len(old)] != old):
            continue
        if match is not None:
            raise AuthorPatchError('author_patch_ambiguous', '补丁上下文匹配多处。请补充可区分位置的前后文。')
        match = index
    if match is None:
        raise AuthorPatchError('author_patch_not_found', '找不到补丁上下文。请重新读取原文并核对 @@ 和上下文行。')
    return match


def _line_body(line: str) -> str:
    if line.endswith('\r\n'):
        return line[:-2]
    return line.removesuffix('\n')


def _local_newline(lines: list[str], index: int) -> str:
    if not lines:
        return '\n'
    index = min(index, len(lines) - 1)
    nearby = lines[index]
    if not nearby.endswith('\n') and index > 0:
        nearby = lines[index - 1]
    return '\r\n' if nearby.endswith('\r\n') else '\n'
