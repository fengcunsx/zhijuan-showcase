<div align="center">

# 织卷 Zhijuan

**让故事持续生长，让记忆跟上每一章。**

织卷是一个面向长篇小说的创作工作台。你可以和 Agent 对话查设定、起草章节、审阅修改，并把确认后的正文与更新的故事记忆保存下来。

[安装与试用](#安装与试用) · [在线演示](https://fengcunsx.github.io/zhijuan-showcase/) · [产品展示](#产品展示) · [织卷如何工作](#织卷如何工作) · [English](README.en.md)

**[▶ 观看 89 秒实录 ·《雾港来信》从共创、审稿到入库](https://fengcunsx.github.io/zhijuan-showcase/zhijuan-demo.mp4)**

录制于 alpha.4，含中文旁白和字幕。

[下载 Windows 版](https://github.com/fengcunsx/zhijuan-showcase/releases/download/v0.3.0-alpha.5/Zhijuan-Windows.zip) · [v0.3.0-alpha.5](https://github.com/fengcunsx/zhijuan-showcase/releases/tag/v0.3.0-alpha.5)

</div>

## 产品展示

下面两张图来自原创故事《雾港来信》第一章《十年前的邮戳》的同一次实际运行。

**审阅章节草稿。** 写作 Agent 提交草稿后，作者可以查看正文，批准入库或要求修改。

[![织卷写作工作台显示待审阅的章节草稿和审批操作](assets/readme/chapter-review.png)](https://fengcunsx.github.io/zhijuan-showcase/zhijuan-demo.mp4)

**查看章节入库和记忆更新。** 作者批准后，织卷保存确认的正文。左侧的变更记录列出本章提取的人物、地点、事件和关系，底部显示章节已入库。

![织卷显示章节已入库，左侧列出本章新增的图谱记忆](assets/readme/memory-changelog.png)

## 织卷如何工作

### 持久化执行引擎

引擎保存任务状态，每轮先处理旧执行的清理和回收，再按本轮预算派发就绪任务。进程失联后，符合恢复条件的任务可以换一个进程继续执行。工具的实际执行结果不确定时，系统保留记录供核查与对账。 [查看执行引擎](https://fengcunsx.github.io/zhijuan-showcase/#host)

### Agent 运行时

从作者发出请求，到主 Agent 管理上下文、按需加载工具说明、委派子 Agent，再到收取后台结果并交付回复，织卷用同一条运行流程把这些步骤串起来。执行中会检查进度，遇到需要授权的动作可暂停，作者批准后继续原来的工具调用。 [查看 Agent 运行时](https://fengcunsx.github.io/zhijuan-showcase/#runtime)

### 长期记忆

章节获批后，织卷提取人物、事件、关系等事实并随章节保存。Dreaming 在后台分批从会话中提取信息，结合 Wiki 变更整理项目笔记。

- **Wiki** 用 Markdown 保存可阅读、可编辑的人物档案、设定和项目笔记。
- **Graph** 用 Neo4j 保存实体、别名、属性历史和关系。一个人物换了名字或身份，图里可以保留他的别名和旧属性。查询时还能分别指定事情在故事里何时发生，以及读者读到哪一章才知道。

[查看长期记忆](https://fengcunsx.github.io/zhijuan-showcase/#memory)

## 安装与试用

织卷以本地单用户应用运行。源码包含写作台、Agent 运行时、持久化执行引擎和 Graph / Wiki 记忆。

- **下载 Windows 试用包**，预构建网页已随包提供。解压后运行 `Start-Zhijuan.cmd`。 [Windows 下载](https://github.com/fengcunsx/zhijuan-showcase/releases/download/v0.3.0-alpha.5/Zhijuan-Windows.zip)
- **从源码启动写作台**，按上手指南安装 Python 与网页依赖，配置模型和本地 Neo4j。 [安装与配置](guides/getting-started.md)
- **先试用界面**，在线演示可直接打开，本地测试宿主提供无需模型凭据的交互体验。 [无需凭据试用](guides/getting-started.md#无需凭据试用)

## 许可证

织卷源码采用 [MIT 许可证](LICENSE)。第三方依赖和运行时另行下载的模型按各自的许可证使用。
