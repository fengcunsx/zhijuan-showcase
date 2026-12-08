"""Explicit offline review gateway; no network client or extraction-response reuse."""

import json
from agent.model import Message, ModelRequest, ModelResponse


class ScriptedReviewGateway:
    model = "scripted-review"

    def __init__(self, decisions=()):
        self.decisions = list(decisions)
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        decisions = self.decisions.pop(0) if self.decisions else {}
        items = json.loads(request.messages[-1].content)["items"]
        verdicts = []
        for item in items:
            payload = item["item"]
            selector = f"{payload.get('kind')}:{payload.get('uid')}:{payload.get('field')}"
            verdict, reason = decisions.get(item["id"], decisions.get(selector, ("supported", "原句支持")))
            verdicts.append({"id": item["id"], "verdict": verdict, "reason": reason})
        return ModelResponse(Message("assistant", json.dumps({"verdicts": verdicts}, ensure_ascii=False)))
