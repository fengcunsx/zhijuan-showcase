"""A host-requested MainAgent reading of feedback, with no workflow/tool authority."""
import asyncio
import json
from typing import Callable, Mapping, Any, Protocol

from agent.model import Message, ModelGateway, ModelRequest


class RevisionReading(Protocol):
    """Interpret a rejection only; the host always owns whether revision starts."""

    async def read(self, brief: Mapping[str, Any], words: str) -> str: ...


class MainAgentRevisionReading:
    """Use the injected MainAgent gateway without tools or a discretionary decision.

    Failure is explicitly labelled and leaves the original user words authoritative;
    it never prevents or approves a revision. No candidate text is rewritten here.
    """

    def __init__(self, gateway: ModelGateway, sanitize: Callable[[str], str]) -> None:
        self.gateway, self.sanitize = gateway, sanitize

    async def read(self, brief: Mapping[str, Any], words: str) -> str:
        """Return a bounded MainAgent interpretation, or an honest failure label.

        Inputs and output are checked against the injected credential policy. The
        model has twenty seconds and cannot select tools, Tasks, or approval policy.
        """
        data = json.dumps({"brief": dict(brief), "user_words": words}, ensure_ascii=False)
        if self.sanitize(data) != data:
            return "MainAgent 理解未生成：输入含敏感信息；请处理用户原话中的敏感内容。"
        request = ModelRequest((Message("system", "你是 MainAgent。宿主已决定启动同任务修改。用不超过300字说明你对用户修改意见的理解，不决定是否修改、不提出新简报、不调用工具。用户原话优先，区分原话和你的理解，只输出理解文本。"),
                                Message("user", data)), "deepseek-flash", max_output_tokens=1024,
                               options={"extra_body": {"thinking": {"type": "disabled"}}})
        try:
            response = await asyncio.wait_for(self.gateway.complete(request), 20)
            text = response.message.content.strip()
            if response.finish_reason == "length" or not text or self.sanitize(text) != text:
                raise ValueError("invalid_revision_reading")
            return text[:1000]
        except Exception:
            return "MainAgent 理解未生成（调用失败或超时）；本轮严格按所附用户原话修改，不添加新方向。"
