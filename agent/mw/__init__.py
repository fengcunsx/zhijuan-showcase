"""AgentMiddleware 容器中注册的具名 middleware 集合。

每个文件提供一个具体的 hook 函数（不包装类，单函数 = 单文件，扁平）。

约定：
- 每文件一个或多个 `async def <name>(ctx): ...` 函数。
- 通过 `from agent.middleware import AgentMiddleware` 拿容器，外部 caller 注册。
- 文件不导入 LLM 之外的 deps，保持纯净。

迁移来源（见 plan §3 "现有 hook 迁移表"）：
- compress.py         — 迁 AgentRunner loop 的 maybe_compress 调度
- state_inject.py     — 迁 AgentRunner loop 的 _state(i) 注入
- usage_log.py        — 迁 AgentRunner loop 的 usage logging
- coverage_gate.py    — 迁 MemoryAgent._coverage_gate 调度
- memory_window.py    — 迁 MemoryAgent._state.clear + cm.reset + _load_window / _push_chapter
- cure.py             — 迁 MemoryAgent._repair_collisions 调度
- chapter_wrap.py     — 迁 ingest per-chapter try/except 包装
- batch_report.py     — 迁 ingest detect_collisions + snapshot_graph + JSON 落盘
"""
