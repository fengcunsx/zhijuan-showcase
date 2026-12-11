"""Turn-bound authoring tools with verifiable Workspace write receipts."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NoReturn, Protocol
import json

from agent.execution import ExecutionPolicyError
from agent.run_state import content_digest
from agent.tool_effects import EffectVerification, ToolEffectKind, VerificationState
from agent.tools import ActionAssessment, ToolBinding, ToolCallContext, ToolDefinition, ToolPolicy
from main_agent.builtin_tools.control import ControlContext
from main_agent.memory_bridge import MemoryBridge, promotion_digest
from main_agent.memory_models import MemorySourceRef, PromotionRequest
from main_agent.models import MessageRecord, SessionState
from orchestration.journal_transaction import atomic_bytes
from orchestration.workspace_mutation import WorkspaceMutationBusy, workspace_mutation
from workspace.author_documents import AuthorDocumentConflict, AuthorDocumentError, AuthorDocumentNotFound
from workspace.author_files import (
    AuthorFileConflict,
    AuthorFileError,
    AuthorFileNotFound,
    AuthorFileValidationError,
)
from workspace.author_patch import UPDATE_FILE_HEADER, AuthorPatchError, UpdateFilePatch
from workspace.memory_doc_store import MemoryRevisionConflict


class AuthorSessions(Protocol):
    def load_state(self, session_id: str) -> SessionState: ...


class AuthorDocuments(Protocol):
    def read(self, kind: str, item_id: str) -> Any: ...

    def edit(self, kind: str, item_id: str, expected_revision: str, old_text: str, new_text: str) -> Any: ...


class AuthorFiles(Protocol):
    """Workspace ordinary-document seam used by author-facing Tool bindings."""

    def list(self, path: str = "", *, include_managed: bool = True,
             exclude_roots: tuple[str, ...] = ()) -> list[Any]: ...

    def read(self, path: str, *, include_managed: bool = True,
             exclude_roots: tuple[str, ...] = (), preserve_line_endings: bool = False) -> Any: ...

    def search(self, query: str, path: str = "", *, include_managed: bool = True,
               exclude_roots: tuple[str, ...] = (), limit: int = 300) -> Sequence[Any]: ...

    def validate_write(self, path: str, *, allow_missing: bool = True) -> tuple[str, Any]: ...

    def create(self, path: str, content: str) -> Any: ...

    def edit(self, path: str, expected_revision: str, old_text: str, new_text: str,
             *, preserve_line_endings: bool = False) -> Any: ...

    def move(self, path: str, destination: str, expected_revision: str) -> Any: ...


_DOCUMENT_TARGET = {
    'kind': {'enum': ['settings', 'character', 'world', 'outline']},
    'item_id': {'type': 'string', 'minLength': 1, 'maxLength': 100},
}
_REVISION = {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}
_USER_QUOTE = {'type': 'string', 'minLength': 1, 'maxLength': 4000}
_AUTHOR_ITEM_LABELS = {
    'settings': '设定', 'character': '人物设定', 'world': '世界描述',
    'outline': '大纲正文', 'note': '记忆笔记',
}
AUTHOR_DOCUMENT_WRITE = 'workspace.author.edit'
AUTHOR_NOTE_WRITE = 'memory.project.remember'
AUTHOR_FILE_LIST = 'workspace.author.file.list'
AUTHOR_FILE_READ = 'workspace.author.file.read'
AUTHOR_FILE_SEARCH = 'workspace.author.file.search'
AUTHOR_FILE_CREATE = 'workspace.author.file.create'
AUTHOR_FILE_EDIT = 'workspace.author.file.edit'
AUTHOR_FILE_MOVE = 'workspace.author.file.move'
_AUTHOR_FILE_CONTENT = {'type': 'string', 'maxLength': 512 * 1024}
_PATCH_INPUT = {
    'edit_ref': {'type': 'string', 'pattern': r'^v1\.[0-9a-f]{64}\.[0-9a-f]{64}$',
                 'description': 'Copy the edit_ref returned by the matching read tool.'},
    'patch': {'type': 'string', 'minLength': 1, 'maxLength': 512 * 1024,
              'description': 'One Codex-style line patch using the returned patch_path.'},
}
_PATCH_GUIDE = (
    f'Send edit_ref from that read and one patch envelope: *** Begin Patch, {UPDATE_FILE_HEADER}<patch_path>, '
    'one or more @@ blocks, *** End Patch. Prefix each line with a space for context, - to remove, '
    'or + to add. Give about three context lines on each side when available and enough to uniquely '
    'locate each block. To append, use context at the end with *** End of File. '
    'Return only the changed lines and their context, not the whole document. '
)


def _edit_schema(target: dict, text: dict) -> dict:
    """Keep the runtime-compatible schema for legacy exact-body callers.

    This schema remains the runtime validation and persisted-call contract.
    New model requests are restricted by ``_model_patch_schema`` instead, so a
    legacy caller never needs a new transport while a model cannot send the
    legacy fields.
    """
    return {
        'type': 'object', 'additionalProperties': False,
        'properties': {**target, 'user_quote': _USER_QUOTE, **_PATCH_INPUT,
                       'expected_revision': _REVISION, 'old_text': text, 'new_text': text},
        'required': [*target, 'user_quote'],
    }


def _model_patch_schema(target: dict) -> dict:
    """Build the patch-only argument contract advertised to the model.

    Args:
        target: Target identity properties, such as ``{"kind": {...},
            "item_id": {...}}`` for a typed document or ``{"path": {...}}``
            for an ordinary file.

    Returns:
        Strict object schema whose only properties are the target fields,
        ``user_quote``, ``edit_ref``, and ``patch``; all are required. Legacy
        full-body fields are absent and ``additionalProperties`` is ``False``,
        so the gateway/native model contract check rejects them before any
        assessment.
    """
    return {
        'type': 'object', 'additionalProperties': False,
        'properties': {**target, 'user_quote': _USER_QUOTE, **_PATCH_INPUT},
        'required': [*target, 'user_quote', 'edit_ref', 'patch'],
    }


def _uses_hunks(arguments: Mapping[str, Any]) -> bool:
    """Select one edit contract before authorization, rejecting mixed or partial input."""
    hunk_fields = {'edit_ref', 'patch'}
    body_fields = {'expected_revision', 'old_text', 'new_text'}
    if hunk_fields & arguments.keys():
        if not hunk_fields <= arguments.keys() or body_fields & arguments.keys():
            raise ExecutionPolicyError('author_patch_arguments', '请同时提供 edit_ref 和 patch。')
        return True
    if not body_fields <= arguments.keys():
        raise ExecutionPolicyError('author_patch_arguments', '请用读取工具返回的 edit_ref 提交补丁。')
    return False


def _document_patch_path(document: Mapping[str, Any]) -> str:
    metadata = document['metadata']
    if path := metadata.get('path'):
        return path
    kind, item = document['kind'], document['item_id']
    if kind == 'outline':
        return 'outline/outline.md'
    if kind == 'world':
        return 'settings/worlds.yaml'
    if kind == 'character':
        return f'settings/characters/{item}.md'
    return f'settings/{item}.md'


@dataclass(frozen=True)
class AuthorWorkspace:
    """Novel-scoped ports shared across MainAgent invocations."""

    root: Path
    novel_id: str
    documents: AuthorDocuments
    memory: MemoryBridge
    worlds: Callable[[], Sequence[Mapping[str, Any]]]
    clock: Callable[[], str]
    sanitize: Callable[[str], str]
    files: AuthorFiles | None = None

    def bind(self, sessions: AuthorSessions, context: ControlContext,
             require_idle: Callable[[], None]) -> tuple[ToolBinding, ...]:
        """Bind read/write tools to one invocation and the canonical commit gate."""
        return AuthorWorkspaceTools(self, sessions, context, require_idle).bindings()


@dataclass(frozen=True)
class AuthorWriteReceipt:
    """Stable call identity and argument digest supplied by ToolRuntime."""

    operation_id: str
    request_digest: str

    @classmethod
    def from_call(cls, arguments: Mapping[str, Any], call: ToolCallContext) -> 'AuthorWriteReceipt':
        return cls(content_digest([call.session_id, call.run_id, call.tool_call_id]),
                   content_digest([call.capability_id, dict(arguments)]))


@dataclass(frozen=True)
class AuthorEdit:
    """The exact compare-and-swap input produced by the host for the storage owner."""

    revision: str
    old_text: str
    new_text: str


class AuthorWorkspaceTools:
    """Keep authorization, version checks and effect recovery at the host boundary."""

    def __init__(self, ports: AuthorWorkspace, sessions: AuthorSessions,
                 context: ControlContext, require_idle: Callable[[], None]):
        self.ports = ports
        self.sessions = sessions
        self.context = context
        self.require_idle = require_idle

    def bindings(self) -> tuple[ToolBinding, ...]:
        def schema(properties):
            return {'type': 'object', 'additionalProperties': False,
                    'properties': properties, 'required': list(properties)}

        read = ToolBinding(
            'workspace.author.read',
            ToolDefinition('workspace_author_read',
                "Read one author-owned Wiki item. Return edit_ref and patch_path for a line patch. Use kind='settings' with its category, "
                "kind='character' with a stable per-character ID, kind='world' with a registered Graph world ID, "
                "or kind='outline' with 'book' or 'volume:N'. Character profiles live under "
                "settings/characters/<id>.md; world descriptions may live under settings/worlds/<world_id>.md "
                "with worlds.yaml retaining the Graph-world directory.",
                schema(_DOCUMENT_TARGET)),
            self.read_document, ToolPolicy(frozenset({'read'})), effect_kind=ToolEffectKind.NONE,
        )
        edit = self._write_binding(
            AUTHOR_DOCUMENT_WRITE, 'workspace_author_edit',
            'Patch the editable body of one author-owned Wiki item. Read it first with workspace.author.read. '
            + _PATCH_GUIDE +
            'Use kind=character for one stable per-character Markdown profile and kind=world for one Graph-world '
            'long description; do not edit worlds.yaml structural fields through this tool. '
            'Use the current user\'s exact words as evidence. '
            'This edits authorial intent. An already revealed fact goes through memory_edit_start.',
            _edit_schema(_DOCUMENT_TARGET, {'type': 'string', 'maxLength': 32000}), self.edit_document,
            model_schema=_model_patch_schema(_DOCUMENT_TARGET),
        )
        note = self._write_binding(
            AUTHOR_NOTE_WRITE, 'memory_project_remember',
            'Create or revise a durable note in the current novel. Get the current revision with memory_project_read '
            'and reuse the existing entry_id for a correction. Give an exact quote from the current user message. '
            'Save stable preferences, confirmed decisions, unresolved follow-ups, or where to find a canonical source.',
            schema({'entry_id': {'type': 'string', 'pattern': '^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$'},
                    'kind': {'enum': ['preference', 'decision', 'open_thread', 'reference']},
                    'content': {'type': 'string', 'minLength': 1, 'maxLength': 8000},
                    'expected_revision': _REVISION, 'user_quote': _USER_QUOTE}), self.remember,
        )
        if self.ports.files is None:
            return read, edit, note
        file_list = ToolBinding(
            AUTHOR_FILE_LIST,
            ToolDefinition(
                'workspace_author_file_list',
                'List immediate entries in the author-visible Workspace. Managed Wiki files are readable but not writable; hidden, control, draft, chapter, extract and correction roots are excluded.',
                {'type': 'object', 'additionalProperties': False, 'properties': {
                    'path': {'type': 'string', 'maxLength': 512},
                    'include_managed': {'type': 'boolean'},
                }, 'required': []},
            ),
            self.list_files,
            ToolPolicy(frozenset({'read'})),
            effect_kind=ToolEffectKind.NONE,
        )
        file_read = ToolBinding(
            AUTHOR_FILE_READ,
            ToolDefinition(
                'workspace_author_file_read',
                'Read one bounded UTF-8 author document. Use edit_ref and patch_path to patch ordinary files. Managed Wiki paths require their typed read and write tools.',
                {'type': 'object', 'additionalProperties': False, 'properties': {
                    'path': {'type': 'string', 'minLength': 1, 'maxLength': 512},
                    'include_managed': {'type': 'boolean'},
                }, 'required': ['path']},
            ),
            self.read_file,
            ToolPolicy(frozenset({'read'})),
            effect_kind=ToolEffectKind.NONE,
        )
        file_search = ToolBinding(
            AUTHOR_FILE_SEARCH,
            ToolDefinition(
                'workspace_author_file_search',
                'Search author-visible file names and bounded UTF-8 text literally. Read a matched path for full context; results include revisions and snippets.',
                {'type': 'object', 'additionalProperties': False, 'properties': {
                    'query': {'type': 'string', 'minLength': 1, 'maxLength': 400},
                    'path': {'type': 'string', 'maxLength': 512},
                    'include_managed': {'type': 'boolean'},
                    'limit': {'type': 'integer', 'minimum': 1, 'maximum': 300},
                }, 'required': ['query']},
            ),
            self.search_files,
            ToolPolicy(frozenset({'read'})),
            effect_kind=ToolEffectKind.NONE,
        )
        file_create = self._write_binding(
            AUTHOR_FILE_CREATE,
            'workspace_author_file_create',
            'Create one ordinary author document at a non-managed, non-control path. The path must be text, the exact current user quote is required, and an existing file is never overwritten.',
            {'type': 'object', 'additionalProperties': False, 'properties': {
                'path': {'type': 'string', 'minLength': 1, 'maxLength': 512},
                'content': _AUTHOR_FILE_CONTENT,
                'user_quote': _USER_QUOTE,
            }, 'required': ['path', 'content', 'user_quote']},
            self.create_file,
            analyzer=self.assess_file,
        )
        file_edit = self._write_binding(
            AUTHOR_FILE_EDIT,
            'workspace_author_file_edit',
            'Patch one ordinary author document after reading it with workspace.author.file.read. '
            + _PATCH_GUIDE +
            'Give an exact quote from the current user message. Managed Wiki files use their typed owner.',
            _edit_schema({'path': {'type': 'string', 'minLength': 1, 'maxLength': 512}}, _AUTHOR_FILE_CONTENT),
            self.edit_file,
            analyzer=self.assess_file,
            model_schema=_model_patch_schema(
                {'path': {'type': 'string', 'minLength': 1, 'maxLength': 512}}
            ),
        )
        file_move = self._write_binding(
            AUTHOR_FILE_MOVE,
            'workspace_author_file_move',
            'Move or rename one ordinary author document without overwriting the destination. Send the source revision and an exact quote from the current user message. This does not delete files and cannot move managed Wiki or control paths.',
            {'type': 'object', 'additionalProperties': False, 'properties': {
                'path': {'type': 'string', 'minLength': 1, 'maxLength': 512},
                'destination': {'type': 'string', 'minLength': 1, 'maxLength': 512},
                'expected_revision': _REVISION,
                'user_quote': _USER_QUOTE,
            }, 'required': ['path', 'destination', 'expected_revision', 'user_quote']},
            self.move_file,
            analyzer=self.assess_file,
        )
        return read, edit, note, file_list, file_read, file_search, file_create, file_edit, file_move

    def _write_binding(self, capability, name, description, schema, handler, *,
                       analyzer=None, model_schema=None) -> ToolBinding:
        return ToolBinding(
            capability, ToolDefinition(name, description, schema,
                                       model_input_schema=model_schema), handler,
            ToolPolicy(frozenset({'write'}), resource_domains=frozenset({'local_filesystem'}),
                       reversibility='reversible', idempotency='conditional', analyzer=analyzer or self.assess),
            effect_kind=ToolEffectKind.QUERYABLE, effect_verifier=self,
            handler_arguments=self._handler_arguments,
        )

    def _state(self) -> SessionState:
        state = self.sessions.load_state(self.context.session_id)
        if state.session.novel_id != self.ports.novel_id:
            raise ExecutionPolicyError('author_workspace_scope', '当前会话未绑定到这本小说。')
        return state

    def _source(self, quote: str) -> MessageRecord:
        state = self._state()
        turn = state.turns.get(self.context.turn_id)
        message = state.messages.get(turn.user_message_id) if turn and turn.user_message_id else None
        if not message or message.role != 'user' or not message.committed or not quote.strip() or quote not in message.content:
            raise ExecutionPolicyError('author_quote_unverified', '请引用当前回合中作者真实说过的话。')
        return message

    def _validate_document(self, kind: str, item_id: str) -> None:
        if kind == 'world':
            worlds = self.ports.worlds()
            registered = {row.get('world_id', row.get('id')) for row in worlds}
            if item_id not in (registered or {'W0'}):
                raise ExecutionPolicyError('author_world_unknown', '请先选择图谱中已登记的世界。')

    def read_document(self, kind: str, item_id: str) -> dict:
        self._state()
        self._validate_document(kind, item_id)
        result = asdict(self.ports.documents.read(kind, item_id))
        if not result['metadata'].get('bootstrap'):
            path = _document_patch_path(result)
            scope = self._edit_scope(result['kind'], result['item_id'], path)
            result.update(edit_ref=f"v1.{scope}.{result['revision']}", patch_path=path)
        for field in ('content', 'text'):
            if field in result:
                result[field] = self.ports.sanitize(result[field])
        return result

    def _file_store(self) -> AuthorFiles:
        if self.ports.files is None:
            raise ExecutionPolicyError('author_file_unavailable', '当前运行时没有绑定普通作者文件。')
        return self.ports.files

    def list_files(self, path: str = '', include_managed: bool = True) -> dict:
        """List safe author-file entries for the current novel."""
        self._state()
        entries = self._file_store().list(path, include_managed=include_managed)
        return {
            'path': path,
            'entries': [asdict(entry) if hasattr(entry, '__dataclass_fields__') else entry for entry in entries],
        }

    def read_file(self, path: str, include_managed: bool = True) -> dict:
        """Read one safe author file and return its revision."""
        self._state()
        try:
            result = asdict(self._file_store().read(path, include_managed=include_managed))
        except AuthorFileNotFound as error:
            raise ExecutionPolicyError('author_file_not_found', str(error)) from error
        except AuthorFileError as error:
            raise ExecutionPolicyError('author_file_invalid', str(error)) from error
        result['text'] = self.ports.sanitize(result['text'])
        if result['writable']:
            scope = self._edit_scope('file', result['path'], result['path'])
            result.update(edit_ref=f"v1.{scope}.{result['revision']}", patch_path=result['path'])
        return result

    def search_files(self, query: str, path: str = '', include_managed: bool = True,
                     limit: int = 300) -> dict:
        """Search safe author files and return bounded snippets."""
        self._state()
        try:
            matches = self._file_store().search(
                query, path, include_managed=include_managed, limit=limit,
            )
        except AuthorFileNotFound as error:
            raise ExecutionPolicyError('author_file_not_found', str(error)) from error
        except AuthorFileError as error:
            raise ExecutionPolicyError('author_file_invalid', str(error)) from error
        return {
            'query': query,
            'path': path,
            'matches': [asdict(match) if hasattr(match, '__dataclass_fields__') else match for match in matches],
        }

    def _edit_scope(self, owner: str, item: str, path: str) -> str:
        return content_digest([self.ports.novel_id, self.context.session_id, owner, item, path])

    def _resolve_patch(self, document: Mapping[str, Any], owner: str, item: str, path: str,
                       edit_ref: str, patch: str) -> AuthorEdit:
        """Validate the scoped reference and compile the patch against the live snapshot."""
        version, _, revision = edit_ref.rpartition('.')
        if version != f'v1.{self._edit_scope(owner, item, path)}':
            raise ExecutionPolicyError('author_patch_wrong_owner', '编辑引用与目标不符。请用对应的读取工具重新打开该文档。')
        if revision != document['revision']:
            raise ExecutionPolicyError('author_workspace_revision_conflict', '内容版本已变化。请重新读取当前版本，再提交补丁。')
        if self.ports.sanitize(patch) != patch:
            raise ExecutionPolicyError('author_workspace_secret', '请移除内容中的凭据后再保存。')
        old_text = document['text']
        try:
            update = UpdateFilePatch.parse(patch)
            if update.path != path:
                raise AuthorPatchError('author_patch_wrong_path', '补丁头的路径应与读取返回的 patch_path 完全一致。')
            new_text = update.apply(old_text)
        except AuthorPatchError as error:
            raise ExecutionPolicyError(error.code, str(error), kind='fix_arguments') from error
        if self.ports.sanitize(new_text) != new_text:
            raise ExecutionPolicyError('author_workspace_secret', '请移除内容中的凭据后再保存。')
        return AuthorEdit(revision, old_text, new_text)

    def _prepare_document_patch(self, kind: str, item_id: str, edit_ref: str, patch: str) -> AuthorEdit:
        try:
            document = asdict(self.ports.documents.read(kind, item_id))
        except AuthorDocumentNotFound as error:
            raise ExecutionPolicyError('author_workspace_revision_conflict', '原文档已不存在。请重新读取编辑目标。') from error
        except AuthorDocumentError as error:
            raise ExecutionPolicyError('author_patch_invalid', str(error)) from error
        if document['metadata'].get('bootstrap'):
            raise ExecutionPolicyError('author_workspace_revision_conflict', '原文档已不存在。请重新读取编辑目标。')
        path = _document_patch_path(document)
        return self._resolve_patch(document, document['kind'], document['item_id'], path, edit_ref, patch)

    def _prepare_file_patch(self, path: str, edit_ref: str, patch: str) -> AuthorEdit:
        try:
            document = asdict(self._file_store().read(path, include_managed=False, preserve_line_endings=True))
        except AuthorFileNotFound as error:
            raise ExecutionPolicyError('author_file_not_found', str(error)) from error
        except AuthorFileError as error:
            raise ExecutionPolicyError('author_file_invalid', str(error)) from error
        path = document['path']
        raw_text = document['text']
        document['text'] = raw_text.removeprefix('\ufeff')
        prefix = '\ufeff' if raw_text.startswith('\ufeff') else ''
        edit = self._resolve_patch(document, 'file', path, path, edit_ref, patch)
        new_text = prefix + edit.new_text
        if len(new_text.encode('utf-8')) > _AUTHOR_FILE_CONTENT['maxLength']:
            raise ExecutionPolicyError('author_file_invalid', '修改后的文件超出作者文件大小限制。')
        return AuthorEdit(edit.revision, raw_text, new_text)

    def assess(self, arguments: dict, call: ToolCallContext) -> ActionAssessment:
        """Build an exact write assessment using trusted scope and user evidence."""
        self._source(arguments['user_quote'])
        document = call.capability_id == AUTHOR_DOCUMENT_WRITE
        target = arguments['item_id'] if document else arguments['entry_id']
        kind = arguments['kind'] if document else 'note'
        receipt = AuthorWriteReceipt.from_call(arguments, call)
        if document:
            self._validate_document(kind, target)
        if document and _uses_hunks(arguments):
            if self._receipt(receipt) is None:
                self._prepare_document_patch(kind, target, arguments['edit_ref'], arguments['patch'])
            relevant = ()
        else:
            relevant = ('new_text', 'old_text') if document else ('content',)
        if any(self.ports.sanitize(arguments[key]) != arguments[key] for key in relevant):
            raise ExecutionPolicyError('author_workspace_secret', '请移除内容中的凭据后再保存。')
        return ActionAssessment(
            effects=frozenset({'write'}), resource_domains=frozenset({'local_filesystem'}),
            resolved_resources=(f'workspace:{self.ports.novel_id}/{kind}/{target}#write',),
            reversibility='reversible', risk_level='medium',
            summary=f'保存{_AUTHOR_ITEM_LABELS[kind]}「{target}」',
            assessment_fingerprint=receipt.request_digest,
        )

    def assess_file(self, arguments: dict, call: ToolCallContext) -> ActionAssessment:
        """Build a write assessment for an ordinary author document operation."""
        if self.ports.files is None:
            raise ExecutionPolicyError('author_file_unavailable', '当前运行时没有绑定普通作者文件。')
        self._source(arguments['user_quote'])
        capability = call.capability_id
        path = arguments['path']
        receipt = AuthorWriteReceipt.from_call(arguments, call)
        if capability == AUTHOR_FILE_CREATE:
            self.ports.files.validate_write(path, allow_missing=True)
            relevant = ('content',)
            target = path
        elif capability == AUTHOR_FILE_EDIT:
            self.ports.files.validate_write(path, allow_missing=False)
            if _uses_hunks(arguments):
                if self._receipt(receipt) is None:
                    self._prepare_file_patch(path, arguments['edit_ref'], arguments['patch'])
                relevant = ()
            else:
                relevant = ('old_text', 'new_text')
            target = path
        elif capability == AUTHOR_FILE_MOVE:
            self.ports.files.validate_write(path, allow_missing=False)
            self.ports.files.validate_write(arguments['destination'], allow_missing=True)
            relevant = ()
            target = f"{path}->{arguments['destination']}"
        else:
            raise ExecutionPolicyError('author_file_capability', '未知的普通作者文件写操作。')
        if any(self.ports.sanitize(arguments[key]) != arguments[key] for key in relevant):
            raise ExecutionPolicyError('author_workspace_secret', '请移除内容中的凭据后再保存。')
        return ActionAssessment(
            effects=frozenset({'write'}), resource_domains=frozenset({'local_filesystem'}),
            resolved_resources=(f'workspace:{self.ports.novel_id}/file/{target}#write',),
            reversibility='reversible', risk_level='medium',
            summary=f'保存作者文件「{target}」',
            assessment_fingerprint=receipt.request_digest,
        )

    @staticmethod
    def _handler_arguments(arguments: Mapping[str, Any], call: ToolCallContext) -> dict:
        return {**arguments, '_receipt': AuthorWriteReceipt.from_call(arguments, call)}

    def edit_document(self, kind: str, item_id: str, expected_revision: str = '',
                      old_text: str = '', new_text: str = '', user_quote: str = '', *,
                      _receipt: AuthorWriteReceipt, patch: str | None = None, edit_ref: str = '') -> dict:
        """Apply a revision-checked document patch and publish its durable receipt."""
        self._source(user_quote)
        self._validate_document(kind, item_id)
        def apply():
            edit = (self._prepare_document_patch(kind, item_id, edit_ref, patch) if patch is not None
                    else AuthorEdit(expected_revision, old_text, new_text))
            result = asdict(self.ports.documents.edit(kind, item_id, edit.revision, edit.old_text, edit.new_text))
            return {**result, 'revision': result['revision_after']}

        return self._write(_receipt, apply)

    def create_file(self, path: str, content: str, user_quote: str,
                    *, _receipt: AuthorWriteReceipt) -> dict:
        """Create one ordinary author document with the shared write receipt."""
        self._source(user_quote)

        def apply():
            return asdict(self._file_store().create(path, content))

        return self._write(_receipt, apply)

    def edit_file(self, path: str, expected_revision: str = '', old_text: str = '',
                  new_text: str = '', user_quote: str = '', *, _receipt: AuthorWriteReceipt,
                  patch: str | None = None, edit_ref: str = '') -> dict:
        """Edit one ordinary author document with exact revision and text CAS."""
        self._source(user_quote)

        def apply():
            store = self._file_store()
            if patch is None:
                return asdict(store.edit(path, expected_revision, old_text, new_text))
            edit = self._prepare_file_patch(path, edit_ref, patch)
            return asdict(store.edit(path, edit.revision, edit.old_text, edit.new_text,
                                     preserve_line_endings=True))

        return self._write(_receipt, apply)

    def move_file(self, path: str, destination: str, expected_revision: str,
                  user_quote: str, *, _receipt: AuthorWriteReceipt) -> dict:
        """Move or rename one ordinary author document with the shared receipt."""
        self._source(user_quote)

        def apply():
            return asdict(self._file_store().move(path, destination, expected_revision))

        return self._write(_receipt, apply)

    def remember(self, entry_id: str, kind: str, content: str, expected_revision: str,
                 user_quote: str, *, _receipt: AuthorWriteReceipt) -> dict:
        """Apply one note through the existing memory owner using host-bound evidence."""
        message = self._source(user_quote)
        bridge = self.ports.memory
        payload = {'content': content}
        source = MemorySourceRef('session_message', message.message_id, content_digest(message.content),
                                 'user', message.session_id, message.turn_id)
        promotion = PromotionRequest(_receipt.operation_id, kind, bridge.bound_scope, entry_id,
                                     payload, source, promotion_digest(payload), expected_revision, authorized=True)

        def apply():
            result = bridge.apply_promotion(promotion, occurred_at=self.ports.clock())
            if result.decision != 'applied':
                raise ExecutionPolicyError('author_note_not_applied', '记忆笔记没有写入。')
            return {'kind': 'note', 'item_id': entry_id, 'path': 'memory/memory.md',
                    'revision': result.payload['revision']}

        return self._write(_receipt, apply)

    def _receipt_path(self, operation_id: str) -> Path:
        if len(operation_id) != 64 or any(c not in '0123456789abcdef' for c in operation_id):
            raise ValueError('invalid author write operation ID')
        return self.ports.root / '.novelagi' / 'author_writes' / f'{operation_id}.json'

    def _receipt(self, identity: AuthorWriteReceipt) -> dict | None:
        path = self._receipt_path(identity.operation_id)
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding='utf-8'))
        if (payload['novel_id'] != self.ports.novel_id or payload['operation_id'] != identity.operation_id
                or payload['request_digest'] != identity.request_digest):
            raise ValueError('author write receipt does not match the authorized call')
        return payload

    def _publish(self, receipt: AuthorWriteReceipt, outcome: dict) -> None:
        payload = {'novel_id': self.ports.novel_id, **asdict(receipt), **outcome}
        atomic_bytes(self._receipt_path(receipt.operation_id), json.dumps(payload, ensure_ascii=False).encode('utf-8'))

    def _refuse(self, receipt: AuthorWriteReceipt, error: ExecutionPolicyError) -> NoReturn:
        """Preserve positive evidence that this authorized call made no changes."""
        self._publish(receipt, {'rejection': {'code': error.code, 'message': error.message}})
        raise error

    def _write(self, receipt: AuthorWriteReceipt, apply: Callable[[], dict]) -> dict:
        try:
            with workspace_mutation(self.ports.root):
                previous = self._receipt(receipt)
                if previous is not None:
                    if rejection := previous.get('rejection'):
                        raise ExecutionPolicyError(rejection['code'], rejection['message'])
                    return previous['result']
                try:
                    self.require_idle()
                    result = apply()
                except (AuthorDocumentConflict, MemoryRevisionConflict):
                    self._refuse(receipt, ExecutionPolicyError('author_workspace_revision_conflict',
                        '内容在读取后已变化。请重新读取当前版本，再合并本次修改。'))
                except AuthorFileConflict:
                    self._refuse(receipt, ExecutionPolicyError('author_workspace_revision_conflict',
                        '文件在读取后已变化，或目标路径已存在。请重新读取当前版本，再合并本次修改。'))
                except AuthorFileNotFound as error:
                    self._refuse(receipt, ExecutionPolicyError('author_file_not_found', str(error)))
                except AuthorFileValidationError as error:
                    self._refuse(receipt, ExecutionPolicyError('author_file_invalid', str(error)))
                except AuthorFileError as error:
                    self._refuse(receipt, ExecutionPolicyError('author_file_error', str(error)))
                except ExecutionPolicyError as error:
                    self._refuse(receipt, error)
                self._publish(receipt, {'result': result})
                return result
        except WorkspaceMutationBusy as error:
            self._refuse(receipt, ExecutionPolicyError('workspace_writer_busy', str(error)))

    def prepare(self, arguments: Mapping[str, Any], context: ToolCallContext) -> Mapping[str, Any]:
        """Persist the exact call identity without any author text or parameters."""
        return asdict(AuthorWriteReceipt.from_call(arguments, context))

    def verify(self, snapshot: Mapping[str, Any]) -> EffectVerification:
        """Recover a committed receipt, or leave an interrupted write unresolved."""
        try:
            outcome = self._receipt(AuthorWriteReceipt(**snapshot))
        except (OSError, TypeError, ValueError, KeyError):
            return EffectVerification(VerificationState.UNKNOWN)
        if outcome is not None and isinstance(outcome.get('result'), dict):
            return EffectVerification(VerificationState.DONE, outcome['result'])
        if outcome is not None and isinstance(outcome.get('rejection'), dict):
            return EffectVerification(VerificationState.NOT_DONE)
        return EffectVerification(VerificationState.UNKNOWN)
