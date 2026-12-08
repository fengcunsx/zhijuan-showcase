"""Authenticated local ASGI routes; all writes dispatch through ChatLoop."""
import asyncio
from contextlib import asynccontextmanager
import hmac
import json
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, StringConstraints
from starlette.exceptions import HTTPException

from durable_control.model.human_decision import HumanAnswer
from durable_control.errors import InvariantViolation
from main_agent.chat_security import SecretRedactor
from main_agent.memory_reference import MemoryReference
from web_host.configuration import WebConfiguration
from web_host.contracts import ChapterReader, HostError, NovelMemoryReader
from web_host.files import WorkspaceFiles
from web_host.host import WebHost
from web_host.assets import MISSING_BUILD
from web_host.settings import SettingsError, workspace_directories


class Body(BaseModel):
    model_config = ConfigDict(extra='forbid')


class NewSession(Body):
    session_id: StrictStr | None = None


class SessionUpdate(Body):
    """Mutable presentation fields; the durable session ID is never changed."""

    title: Annotated[StrictStr, StringConstraints(min_length=1, max_length=200, strip_whitespace=True)]


ReferenceId = Annotated[StrictStr, StringConstraints(min_length=1, max_length=240, strip_whitespace=True)]
ReferencePath = Annotated[StrictStr, StringConstraints(min_length=1, max_length=480)]


class ChangeSelection(Body):
    kind: Literal["change"]
    chapter: Annotated[int, Field(strict=True, gt=0)]
    change_id: ReferenceId


class WikiSelection(Body):
    kind: Literal["wiki"]
    path: ReferencePath


class FileSelection(Body):
    kind: Literal["file"]
    path: ReferencePath


class EntitySelection(Body):
    kind: Literal["entity"]
    uid: ReferenceId
    world_id: ReferenceId


MemorySelection = Annotated[ChangeSelection | WikiSelection | FileSelection | EntitySelection,
                            Field(discriminator="kind")]


class Message(Body):
    text: StrictStr
    reference: MemorySelection | None = None


class Resume(Body):
    turn_id: ReferenceId


class EndTurn(Body):
    turn_id: ReferenceId


class QuestionAnswer(Body):
    answer: StrictStr


class SessionVisibility(Body):
    hidden: StrictBool


class Approval(Body):
    approved: StrictBool
    reason: StrictStr = ''


class InlineEffectApproval(Body):
    decision: Literal['confirm_effect', 'confirm_no_effect', 'effect_unknown']
    reason: StrictStr = ''


class Effect(Body):
    answer: dict[str, Any]


def _resolve_memory_reference(
    memory: NovelMemoryReader, selection: ChangeSelection | WikiSelection | EntitySelection,
) -> MemoryReference:
    """Verify the selected item and use host data for its display label.

    Raises:
        HostError: The selected record is missing or no longer available.
    """
    if isinstance(selection, ChangeSelection):
        items = memory.changes(selection.chapter)["changes"]
        item = next((item for item in items if item["change_id"] == selection.change_id), None)
        if item is None:
            raise HostError(409, '这条记忆已更新，请重新选中当前条目')
        return MemoryReference(kind="change", label=item["text"][:180], chapter=selection.chapter,
                               change_id=item["change_id"], world_id=item["world_id"])
    if isinstance(selection, WikiSelection):
        document = memory.wiki_document(selection.path)
        return MemoryReference(kind="wiki", label=document["title"][:180], path=document["path"])
    entity = memory.entity(selection.uid, selection.world_id)
    return MemoryReference(kind="entity", label=entity["name"][:180],
                           uid=entity["uid"], world_id=entity["world_id"])


def _require_published_change(chapters: ChapterReader, chapter: int) -> None:
    """Allow Change Log reads/references only for published chapter slots.

    The journal-backed chapter catalogue is the shared publication boundary;
    checking it before reading the extract prevents an active or failed commit
    from leaking a partially written Change Log through an explicit chapter
    query or a stale browser reference.

    Raises:
        HostError: The chapter is absent or has not reached ``FINALIZED``.
    """
    if chapter not in chapters.change_log_chapters():
        raise HostError(404, '记忆条目不存在')


def create_app(factory: Callable[[], WebHost | None], *, token: str, port: int,
               dist: Path | None = None, heartbeat: float = 15,
               configuration: WebConfiguration | None = None) -> FastAPI:
    """Build local routes without composing until ASGI lifespan startup.

    Args:
        factory: Runtime owner factory, called once inside the serving event loop.
        token: Per-process random bearer credential supplied by the entry point.
        port: Exact allowed Host port; the entry point binds 127.0.0.1 only.
        dist: Optional prebuilt frontend; never created or modified here.
        heartbeat: SSE idle interval; injectable for offline tests.

    Returns:
        An ASGI app owning runtime shutdown, with no CORS middleware.
    """
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        host = factory()
        app.state.host = host
        app.state.switching = False
        if configuration is not None:
            configuration.bind_host(host, lambda replacement: setattr(app.state, 'host', replacement))
        try:
            if host is not None:
                await host.start()
                if configuration is not None and configuration.pending_permission_mode:
                    host.schedule_idle_check()
            yield
        finally:
            if app.state.host is not None:
                await app.state.host.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def current_host() -> WebHost:
        host = app.state.host
        if (host is None or host.closing or getattr(app.state, 'switching', False)
                or (configuration is not None and configuration.reconfiguring)):
            raise HostError(503, '请先应用工作区和模型设置')
        return host

    def response(value: Any, status: int = 200) -> JSONResponse:
        from fastapi.encoders import jsonable_encoder
        host = getattr(app.state, 'host', None)
        redactor = host.redactor if host is not None else configuration.redactor if configuration else SecretRedactor()
        return JSONResponse(json.loads(redactor.redact(json.dumps(jsonable_encoder(value), ensure_ascii=False))), status_code=status)

    def memory_call(call, *arguments):
        try:
            return call(*arguments)
        except FileNotFoundError as error:
            raise HostError(404, '记忆条目不存在') from error

    def failure(status: int, message: str, kind: str = 'HostError', code: str = '') -> JSONResponse:
        return response({'error': {'type': kind, 'message': message, **({'code': code} if code else {})}}, status)

    class LocalAccess:
        """Check local authority without wrapping the SSE receive channel."""

        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope['type'] != 'http':
                return await self.app(scope, receive, send)
            request = Request(scope)
            denied = self.check(request)
            if denied is not None:
                return await denied(scope, receive, send)
            started = False
            async def guarded_send(message):
                nonlocal started
                if message['type'] == 'http.response.start':
                    started = True
                await send(message)
            try:
                await self.app(scope, receive, guarded_send)
            except Exception as error:
                if not started:
                    await failure(500, str(error), type(error).__name__)(scope, receive, send)
                else:
                    await send({'type': 'http.response.body', 'body': b'', 'more_body': False})

        def check(self, request: Request) -> JSONResponse | None:
            if request.headers.get('host') not in {f'127.0.0.1:{port}', f'localhost:{port}'}:
                return failure(400, 'Host 头不允许')
            if request.url.path == '/api' or request.url.path.startswith('/api/'):
                supplied = request.headers.get('authorization', '')
                supplied = supplied[7:] if supplied.startswith('Bearer ') else ''
                if request.url.path.endswith('/stream'):
                    supplied = request.query_params.get('token', supplied)
                if not hmac.compare_digest(supplied.encode(), token.encode()):
                    return failure(401, '需要有效的访问令牌')
            return None

    app.add_middleware(LocalAccess)

    @app.exception_handler(HostError)
    async def host_error(_request: Request, error: HostError):
        return failure(error.status, str(error), type(error).__name__, error.code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, _error: RequestValidationError):
        return failure(400, '请求格式或参数无效', 'ValidationError')

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, error: HTTPException):
        return failure(error.status_code, str(error.detail), 'HTTPError')

    @app.exception_handler(Exception)
    async def internal_error(_request: Request, error: Exception):
        return failure(500, str(error), type(error).__name__)

    @app.get('/api/info')
    async def info():
        if app.state.host is None and configuration is not None:
            data = configuration.current
            return response(dict(novel_id=data.novel or "", workspace=str(data.workspace or ""),
                                 model=data.model, permission_mode=data.permission_mode,
                                 permission_mode_effective=data.permission_mode,
                                 pending_permission_mode=configuration.pending_permission_mode,
                                 version="0.1.0",
                                 configured=False, provider=data.provider))
        host = app.state.host
        if host is None:
            raise HostError(503, '请先应用工作区和模型设置')
        settings = host.settings
        data = dict(novel_id=settings.novel, workspace=settings.workspace.name, model=settings.model,
                    permission_mode=settings.permission_mode,
                    permission_mode_effective=settings.permission_mode,
                    pending_permission_mode=(configuration.pending_permission_mode
                                             if configuration is not None else None),
                    version=settings.version)
        if configuration is not None:
            data.update(configured=True, provider=configuration.current.provider)
        return response(data)

    @app.get('/api/settings')
    async def settings_view():
        if configuration is None:
            raise HostError(503, '此宿主没有启用运行设置')
        return response(configuration.public(connected=app.state.host is not None))

    @app.put('/api/settings')
    async def apply_settings(body: dict[str, Any]):
        if configuration is None:
            raise HostError(503, '此宿主没有启用运行设置')
        if getattr(app.state, 'switching', False):
            raise HostError(409, '正在应用另一项设置')
        app.state.switching = True
        try:
            result = await configuration.apply(app.state.host, body,
                                               lambda host: setattr(app.state, 'host', host))
            if app.state.host is not None:
                app.state.host.schedule_idle_check()
            return response(result)
        finally:
            app.state.switching = False

    @app.get('/api/settings/directories')
    def settings_directories(path: Annotated[str, Query(max_length=4096)] = ""):
        if configuration is None:
            raise HostError(503, '此宿主没有启用运行设置')
        try:
            return response(workspace_directories(path, configuration.current.workspace))
        except SettingsError as error:
            raise HostError(400, str(error)) from error

    @app.get('/api/sessions')
    async def sessions(hidden: bool = False):
        return response([] if app.state.host is None else current_host().sessions(hidden=hidden))

    @app.put('/api/sessions/{sid}/visibility')
    async def session_visibility(sid: str, body: SessionVisibility):
        return response(current_host().set_session_hidden(sid, body.hidden))

    @app.post('/api/sessions', status_code=201)
    async def new_session(body: NewSession):
        return response(current_host().create_session(body.session_id), 201)

    @app.patch('/api/sessions/{sid}')
    async def rename_session(sid: str, body: SessionUpdate):
        return response(current_host().rename_session(sid, body.title))

    @app.delete('/api/sessions/{sid}')
    async def delete_session(sid: str):
        # This is an archive operation, not physical deletion: durable events,
        # transcripts, and recovery evidence remain available to the control
        # plane even though the normal host list hides the session.
        return response(current_host().archive_session(sid))

    @app.get('/api/sessions/{sid}')
    async def snapshot(sid: str):
        return response(current_host().snapshot(sid))

    @app.get('/api/sessions/{sid}/history')
    async def history(sid: str, after: int = 0):
        host: WebHost = current_host()
        host.session(sid)
        if after < 0:
            raise HostError(400, 'after 必须为非负整数')
        return response(host.events[sid].history(after))

    @app.get('/api/sessions/{sid}/stream')
    async def stream(sid: str):
        host: WebHost = current_host()
        host.session(sid)
        events = host.events[sid]
        queue = events.subscribe()
        memory_event = host.memory_event()
        if memory_event is not None:
            queue.put_nowait(memory_event)

        async def iterate():
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=heartbeat)
                    except asyncio.TimeoutError:
                        event = {'type': 'ping'}
                    if host.closing:
                        return
                    yield 'data: ' + host.redactor.redact(json.dumps(event, ensure_ascii=False)) + '\n\n'
            finally:
                events.subscribers.discard(queue)
        return StreamingResponse(iterate(), media_type='text/event-stream',
                                 headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

    @app.post('/api/sessions/{sid}/messages')
    async def message(sid: str, body: Message):
        if not body.text.strip() or body.text.lstrip().startswith('/'):
            raise HostError(400, '请输入普通消息；续跑、审批和对账请使用相应接口')
        host: WebHost = current_host()
        if configuration is not None and configuration.pending_permission_mode:
            await configuration.apply_pending(host, lambda replacement: setattr(app.state, 'host', replacement))
            host = current_host()
        reference = None
        if body.reference is not None:
            host.state(sid)
            if isinstance(body.reference, FileSelection):
                files = WorkspaceFiles(host.settings.workspace)
                selected = await asyncio.to_thread(memory_call, files.read, body.reference.path)
                reference = MemoryReference("file", selected["name"], path=selected["path"])
            else:
                if isinstance(body.reference, ChangeSelection):
                    _require_published_change(host.chapters, body.reference.chapter)
                reference = await asyncio.to_thread(
                    memory_call, _resolve_memory_reference, host.memory_reader(), body.reference,
                )
        return response(host.admit(sid, 'message', body.text, memory_reference=reference), 202)

    @app.get('/api/memory/changes')
    def memory_changes(chapter: Annotated[int | None, Query(gt=0)] = None):
        host = current_host()
        chapters = host.chapters.change_log_chapters()
        memory = host.memory_reader()
        selected = chapter
        if selected is None and chapters:
            selected = chapters[0]
        if selected is not None:
            _require_published_change(host.chapters, selected)
        try:
            items = memory.changes(selected)["changes"] if selected is not None else []
        except FileNotFoundError:
            if selected not in chapters:
                raise HostError(404, '记忆条目不存在') from None
            items = []
        return response({"chapter": selected, "chapters": chapters, "changes": items})

    @app.get('/api/memory/wiki')
    def memory_wiki():
        return response(memory_call(current_host().memory_reader().wiki_entries))

    @app.get('/api/memory/wiki/document')
    def memory_document(path: Annotated[str, Query(min_length=1, max_length=480)]):
        return response(memory_call(current_host().memory_reader().wiki_document, path))

    @app.get('/api/memory/entity')
    def memory_entity(uid: Annotated[str, Query(min_length=1, max_length=240)],
                      world_id: Annotated[str, Query(min_length=1, max_length=240)]):
        return response(memory_call(current_host().memory_reader().entity, uid, world_id))

    @app.get('/api/workspace/files')
    def workspace_files(path: Annotated[str, Query(max_length=480)] = "",
                        q: Annotated[str, Query(max_length=120)] = ""):
        files = WorkspaceFiles(current_host().settings.workspace)
        return response(memory_call(files.entries, path, q))

    @app.get('/api/workspace/file')
    def workspace_file(path: Annotated[str, Query(min_length=1, max_length=480)]):
        files = WorkspaceFiles(current_host().settings.workspace)
        return response(memory_call(files.read, path))

    @app.post('/api/sessions/{sid}/resume')
    async def resume(sid: str, body: Resume):
        return response(current_host().admit_resume(sid, body.turn_id), 202)

    @app.post('/api/sessions/{sid}/end-turn')
    async def end_turn(sid: str, body: EndTurn):
        # Unlike resume, ending a terminal MainAgent failure is a small
        # synchronous durable event.  The host rechecks the failure and
        # serializes it with all other session operations before returning 200.
        return response(current_host().end_failed_turn(sid, body.turn_id))

    @app.post('/api/sessions/{sid}/questions/{qid}/answer')
    async def answer_question(sid: str, qid: str, body: QuestionAnswer):
        return response(current_host().admit_question(sid, qid, answer=body.answer), 202)

    @app.post('/api/sessions/{sid}/questions/{qid}/cancel')
    async def cancel_question(sid: str, qid: str):
        return response(current_host().admit_question(sid, qid), 202)

    @app.post('/api/sessions/{sid}/commits/{draft_task_id}/retry')
    async def retry_commit(sid: str, draft_task_id: str):
        return response(current_host().admit_commit_retry(sid, draft_task_id), 202)

    def pending_approval(host: WebHost, sid: str, aid: str):
        state = host.state(sid)
        item = state.approvals.get(aid)
        if item is None:
            raise HostError(404, '审批不存在')
        if str(item.status) != 'pending':
            raise HostError(409, '审批不再待决')
        if any(c.isspace() for c in aid):
            raise HostError(400, '审批 ID 无效')
        return item

    @app.post('/api/sessions/{sid}/approvals/{aid}')
    async def approval(sid: str, aid: str, body: Approval):
        host: WebHost = current_host()
        item = pending_approval(host, sid, aid)
        return response(host.admit_approval(sid, item, body.approved, body.reason), 202)

    @app.post('/api/sessions/{sid}/approvals/{aid}/effect')
    async def inline_effect(sid: str, aid: str, body: InlineEffectApproval):
        host: WebHost = current_host()
        item = pending_approval(host, sid, aid)
        if body.decision not in item.inline_effect_choices:
            raise HostError(400, '此工具对账请求不接受该选项')
        command = f'/tool-effect {aid} {body.decision} {body.reason}'
        return response(host.admit(sid, 'approval', command), 202)

    @app.post('/api/sessions/{sid}/effects/{rid}')
    async def effect(sid: str, rid: str, body: Effect):
        host: WebHost = current_host()
        host.state(sid)
        try:
            decision = HumanAnswer.from_payload(body.answer)
        except (ValueError, TypeError, KeyError, InvariantViolation) as error:
            raise HostError(400, str(error)) from error
        if decision.kind.value == 'RESOLVE' and not decision.statement.strip():
            raise HostError(400, '请填写已核对的依据。')
        if not any(item.binding.reconciliation_id == rid for item in host.runtime.decidable_effects(sid)):
            raise HostError(404, '可决策副作用不存在')
        if any(c.isspace() for c in rid):
            raise HostError(400, '对账 ID 无效')
        return response(host.admit(sid, 'effect', f'/effect {rid} {json.dumps(body.answer, ensure_ascii=False)}'), 202)

    @app.get('/api/chapters')
    async def chapters():
        return response(current_host().chapters.list())

    @app.get('/api/chapters/{number}')
    async def chapter(number: int):
        if number < 1:
            raise HostError(400, '章号必须为正整数')
        try:
            value = current_host().chapters.read(number)
        except FileNotFoundError as error:
            raise HostError(404, '章节不存在') from error
        return response(value)

    @app.get('/api/commits')
    async def commits():
        return response(current_host().commits())

    if dist and dist.is_dir():
        app.mount('/', StaticFiles(directory=dist, html=True), name='frontend')
    else:
        @app.get('/')
        async def root():
            return PlainTextResponse(MISSING_BUILD)
    return app
