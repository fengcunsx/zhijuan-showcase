"""Deterministic offline ModelGateway for tests, demos, and host fixtures."""

import multiprocessing
from collections.abc import Iterable

import dill

from agent.model import ModelRequest, ModelResponse


_SHARED_GATEWAY_MANAGERS: list = []


def process_shared_list(values=()):
    """Create a multiprocessing.Manager list proxy for spawn-based integration fixtures.

    The Manager is retained globally so its server stays alive while child Worker processes use the proxy; this helper is for tests/demos, not durable production state.

    Args:
        values: Initial sequence of values copied into the shared list; defaults to empty.

    Returns:
        Manager-backed list proxy supporting cross-process append/read operations.

    Example:
        ``responses = process_shared_list([serialized_chapter_response])`` lets a spawned Worker consume the same scripted responses while the parent inspects the shared request log."""

    manager = multiprocessing.Manager()
    _SHARED_GATEWAY_MANAGERS.append(manager)
    return manager.list(values)


class ScriptedModelGateway:
    """Serve a finite ModelResponse sequence in-process and retain every ModelRequest for assertions.

    Args:
        responses: Ordered ModelResponse values consumed one per ``complete`` call.
        model: Provider/model label exposed by this fixture; defaults to ``"fake"``.

    Example:
        A chapter extraction fixture builds ``ScriptedModelGateway([outline_response, tool_call_response], model="fixture")`` so its first request selects a chapter search and the next supplies the drafted prose response."""

    def __init__(self, responses: Iterable[ModelResponse], *, model: str = "fake"):
        """Store a finite response iterator and initialize the in-process request log.

        Args:
            responses: Ordered normalized ModelResponse sequence, consumed one per completion.
            model: Fake model label, defaulting to ``"fake"``.

        Returns:
            None; the request log begins empty and records every request before its response is returned.

        Example:
            ``gateway = ScriptedModelGateway([chapter_answer], model="fixture")`` records the chapter-12 search request and returns ``chapter_answer`` on its first completion."""

        self.model = model
        self._responses = iter(responses)
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Record the normalized request and return the next in-process scripted response.

        Args:
            request: ModelRequest sent by the AgentRunner, including its chapter prompt and available tools.

        Returns:
            Next ModelResponse in the input order, unchanged.

        Raises:
            StopIteration: The finite response iterator is exhausted.

        Example:
            With ``chapter_answer`` queued, ``await gateway.complete(search_request)`` appends ``search_request`` to ``gateway.requests`` and returns that response; a further call raises when no response remains."""

        self.requests.append(request)
        return next(self._responses)


class ProcessScriptedModelGateway:
    """Serve scripted responses and record requests through Manager-backed queues shared with spawned workers.

    Responses are dill-serialized at construction and consumed FIFO; the Manager server is kept alive in the module registry while the proxy is in use.

    Args:
        responses: Ordered normalized responses serialized for cross-process transfer.
        model: Model label exposed by the fixture.

    Example:
        Integration tests pass this gateway to a spawned Worker running the chapter-12 extraction and inspect ``requests`` from the parent after the Worker completes."""

    def __init__(self, responses: Iterable[ModelResponse], *, model: str = "fake"):
        """Create Manager-backed response and request queues for spawned processes.

        Args:
            responses: Ordered ModelResponse values serialized before entering the shared queue.
            model: Fake model label retained by this gateway.

        Returns:
            None; retains the Manager server globally and stores shared FIFO response/request proxies.

        Example:
            A spawned Worker can consume the queued chapter-answer response while the parent later reads its request log."""

        manager = multiprocessing.Manager()
        _SHARED_GATEWAY_MANAGERS.append(manager)
        self.model = model
        self._responses = manager.list([dill.dumps(item) for item in responses])
        self._requests = manager.list()

    @property
    def requests(self) -> list[ModelRequest]:
        """Return a local snapshot of requests recorded by this gateway and its child-process users.

        Returns:
            List of ModelRequest values deserialized from the shared request queue in append order; mutating this returned list does not mutate the proxy.

        Example:
            After one spawned chapter extraction request, ``gateway.requests`` contains that ModelRequest with the chapter prompt and selected tool definitions."""

        return [dill.loads(value) for value in self._requests]

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Record a serialized request in the shared log and consume the oldest shared response.

        Args:
            request: Provider-neutral ModelRequest issued in the parent or a spawned Worker.

        Returns:
            First ModelResponse in the shared FIFO queue, deserialized in the caller process.

        Raises:
            StopIteration: No scripted response remains in the shared queue.

        Example:
            A spawned chapter-12 Worker records its search request and receives the queued chapter-answer response; the parent inspects that request through ``gateway.requests`` after the Worker exits."""

        self._requests.append(dill.dumps(request))
        if not self._responses:
            raise StopIteration("scripted model response queue is empty")
        return dill.loads(self._responses.pop(0))
