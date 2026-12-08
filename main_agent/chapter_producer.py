"""Host-declared chapter output recovery; no external producer restart policy."""
from agent.subagents.output_policy import OutputRetryPolicy


CHAPTER_OUTPUT_RETRY = OutputRetryPolicy(
    truncation_retries=2, empty_retries=2, malformed_retries=2,
    base_tokens=32768, ceiling_tokens=131072, budget_factor=2,
    recovery_prompt=("已读事实够用了；结合已确认简报和附件直接写完整正文并用 subagent.submit_result 提交。"
                     "不要重复探索或重新确认简报；候选仍须用户审批。"))
