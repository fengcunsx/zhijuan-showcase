"""Display-only Tool argument previews; never part of approval authority."""

from dataclasses import dataclass
import json
from typing import Any, Mapping, Protocol

from main_agent.chat_security import SecretRedactor
from workspace.author_patch import UpdateFilePatch


class ApprovalPreviewPort(Protocol):
    """Format canonical pending arguments without changing their identity."""

    def __call__(self, capability_id: str, arguments_json: str) -> str: ...


@dataclass(frozen=True)
class PreviewLimits:
    """Character bounds applied only after redacting complete secret values."""

    content_chars: int = 240
    total_chars: int = 4096

    def __post_init__(self) -> None:
        if self.content_chars < 1 or self.total_chars < 64:
            raise ValueError("preview limits must be positive, with total_chars >= 64")


@dataclass(frozen=True)
class ToolArgumentPreview:
    """Pure formatter injected at approval publication, outside identity digests."""

    redactor: SecretRedactor
    limits: PreviewLimits = PreviewLimits()

    def __call__(self, capability_id: str, arguments_json: str) -> str:
        """Build a bounded, redacted display from the exact pending arguments.

        Args:
            capability_id: Actual assessed capability, not the tool.invoke gateway.
            arguments_json: PendingApproval's normalized canonical argument JSON.

        Returns:
            Display text with input UTF-8 byte counts and content prefixes, or
            empty text for unsupported capabilities. Normal shell argv is shown
            completely; exceeding the total bound is explicitly marked truncated.

        Raises:
            ValueError: Canonical arguments are malformed; never dump raw input in
                an error. This formatter performs no filesystem or process effects.
        """
        try:
            arguments = json.loads(arguments_json)
        except (ValueError, TypeError):
            raise ValueError("preview requires canonical argument JSON") from None
        if not isinstance(arguments, dict):
            raise ValueError("preview requires object arguments")
        text = self._format(capability_id, arguments)
        return self._bound(self.redactor.redact(text), self.limits.total_chars)

    def _format(self, capability_id: str, arguments: Mapping[str, Any]) -> str:
        if capability_id in {"fs.write", "fs.edit", "fs.apply_patch"}:
            targets = arguments.get("patches", []) if capability_id == "fs.apply_patch" else [arguments]
            return "\n".join(self._file(target, capability_id == "fs.write") for target in targets)
        if capability_id in {'workspace.author.edit', 'workspace.author.file.edit'} and 'patch' in arguments:
            return UpdateFilePatch.parse(arguments['patch']).change_lines()
        if capability_id == 'workspace.author.edit':
            return self._content('修改后正文', str(arguments['new_text']))
        if capability_id in {'workspace.author.file.create', 'workspace.author.file.edit'}:
            return self._file(arguments, capability_id.endswith('.create'))
        if capability_id == 'workspace.author.file.move':
            return f"原路径: {arguments['path']}\n目标路径: {arguments['destination']}"
        if capability_id == 'memory.project.remember':
            return self._content('笔记内容', str(arguments['content']))
        if capability_id == 'memory.edit.patch.apply':
            return self._memory_patch(arguments['patch'])
        if capability_id == "shell.execute":
            return "argv: " + self.redactor.redact(json.dumps(arguments.get("command", []), ensure_ascii=False)) + \
                   "\ncwd: " + str(arguments.get("cwd", "."))
        if capability_id == "python.execute":
            return self._content("代码", str(arguments.get("code", "")))
        return ""

    def _memory_patch(self, patch: Mapping[str, Any]) -> str:
        """Describe the proposed Graph and Wiki changes without copying evidence or digests."""
        operations = patch.get('operations', ())
        wiki = patch.get('wiki_patches', ())
        lines = [f"图谱修订 {len(operations)} 项，Wiki 修订 {len(wiki)} 项"]
        graph_labels = {
            'entity.update': '更新实体', 'entity.merge': '合并实体',
            'entity.create': '新增实体', 'event.update': '更新事件',
            'fact.update': '更新关系', 'fact.invalidate': '撤销关系',
            'property.set_reveal': '修正属性揭示章节',
            'property.set_story': '修正属性故事时间',
        }
        for operation in operations:
            fields = operation.get('arguments', {})
            label = graph_labels.get(operation.get('op'), '修订图谱')
            chapter = operation.get('effective_chapter') or operation.get('origin_chapter')
            target = operation.get('target_uid') or fields.get('uid')
            if operation.get('op') == 'entity.merge':
                target = f"{fields.get('absorbed_uid', '')} → {fields.get('survivor_uid', '')}"
            scope = (operation.get('world_id') or fields.get('world_id'),
                     f'第 {chapter} 章' if chapter else None, target)
            lines.append(' · '.join((label, *(str(value) for value in scope if value))))
            for key, title in (('name', '名称'), ('summary', '简介'), ('description', '描述'),
                               ('key', '属性'), ('values', '值'), ('add_aliases', '新增别名')):
                if key in fields:
                    lines.append(self._content(title, str(fields[key])))
        wiki_labels = {'storyline_update': '修订故事线', 'foreshadow_update': '修订伏笔'}
        for change in wiki:
            label = wiki_labels.get(change.get('kind'), '修订记忆笔记')
            item = change.get('item_id') or change.get('entry_id') or 'memory/memory.md'
            lines.append(f'{label} · {item}')
            if 'new_text' in change:
                lines.append(self._content('新文本', change['new_text']))
            if 'set' in change:
                lines.append(self._content('修改字段', json.dumps(change['set'], ensure_ascii=False)))
        return '\n'.join(lines)

    def _file(self, arguments: Mapping[str, Any], write: bool) -> str:
        lines = ["路径: " + self.redactor.redact(str(arguments.get("path", "")))]
        if write:
            lines.append(self._content("内容", str(arguments.get("content", ""))))
        else:
            lines.extend((self._content("原文本", str(arguments.get("old_text", ""))),
                          self._content("新文本", str(arguments.get("new_text", "")))))
        return "\n".join(lines)

    def _content(self, label: str, text: str) -> str:
        """Count original input bytes, but redact all text before taking a prefix.

        Args:
            label: Display label for write, replacement, or Python code input.
            text: Original text, which may contain complete credential values.

        Returns:
            Byte count plus sanitized prefix; a credential crossing the prefix
            boundary cannot leave a partial secret in the displayed text.
        """
        safe = self.redactor.redact(text)
        return f"{label}: {len(text.encode('utf-8'))} UTF-8 字节\n" + self._bound(safe, self.limits.content_chars)

    @staticmethod
    def _bound(text: str, limit: int) -> str:
        marker = "…[预览已截断]"
        return text if len(text) <= limit else text[:max(0, limit-len(marker))] + marker[:limit]
