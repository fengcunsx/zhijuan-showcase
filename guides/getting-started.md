# 从源码运行织卷

织卷在本机运行网页和 Agent，在本地 Neo4j 保存图记忆，并通过你配置的模型服务生成文本。

## 安装依赖

准备 Python 3.11 或更新版本、Git、Node.js 和 npm。Windows 安装验证使用 Python 3.14 和 Node.js 24。

```powershell
git clone https://github.com/fengcunsx/zhijuan-showcase.git zhijuan
cd zhijuan
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
npm --prefix web ci
npm --prefix web run build
```

如果本机的 pip 无法访问 PyPI，也可按 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/) 安装 uv，再用下面两条命令替代创建虚拟环境和安装 Python 依赖的步骤。前端安装与构建命令照常执行。

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e ".[web]"
```

在 Linux 上使用 `.venv/bin/python` 替代 `.\.venv\Scripts\python.exe`。

## 配置真实写作

1. 在本机启动 Neo4j，准备能读写目标数据库的账号，默认 Bolt 端口为 `7687`。 [Neo4j 安装文档](https://neo4j.com/docs/operations-manual/current/installation/)
2. 安装本地向量依赖并准备默认模型 `BAAI/bge-m3`。向量服务从本地缓存加载权重。

   ```powershell
   .\.venv\Scripts\python.exe -m pip install "sentence-transformers>=2.7,<6" "numpy>=1.24,<3"
   .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
   ```

   使用 uv 时，可将第一条安装命令替换为 `uv pip install --python .venv\Scripts\python.exe "sentence-transformers>=2.7,<6" "numpy>=1.24,<3"`。

3. 启动写作台，打开终端输出的完整地址。在设置页选择一个新的小说工作区，填写模型 API、模型名和 Neo4j 凭据。部分内置流程使用 `deepseek-flash`，所用服务需要支持该模型。 [DeepSeek 模型文档](https://api-docs.deepseek.com/quick_start/pricing/)

   ```powershell
   .\.venv\Scripts\python.exe -m web_host.cli
   ```

也可以复制 [.env.example](../.env.example) 为本地 `.env` 后填写。织卷只监听本机，默认使用 `8765` 提供网页、`8766` 提供向量服务。执行类工具需要可用的沙箱，Windows 使用 WSL2 中的 bubblewrap，Linux 使用本机 bubblewrap。Linux 上的 Worker 需要配置可委派的 cgroup v2 子树，由 `DURABLE_CONTROL_CGROUP_ROOT` 指定。

## 无需凭据试用

可以先查看[在线演示](https://fengcunsx.github.io/zhijuan-showcase/)。想实际操作产品界面，可以在仓库根目录启动带脚本模型的本地测试宿主：

```powershell
.\.venv\Scripts\python.exe -m web_host.testing_server --port 8765
```

打开它输出的完整地址，在默认会话发送 [web-test:normal] 即可体验一次脚本对话。此模式使用测试数据。真实章节生成和图谱入库使用上面的模型、向量和 Neo4j 配置。

## 开发验证

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[web,dev]"
.\.venv\Scripts\python.exe -m pytest -q web_host
npm --prefix web run typecheck
npm --prefix web run build
```
