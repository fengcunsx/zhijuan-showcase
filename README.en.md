# Zhijuan

[Live showcase](https://fengcunsx.github.io/zhijuan-showcase/) · [Product walkthrough](#product-walkthrough) · [简体中文](README.md)

**Zhijuan is a local writing workspace for long-form fiction.** Work with agents to look up story details, draft chapters, review changes, and save approved text and story memory.

**[▶ Watch the 89-second demo · From co-writing to chapter approval and memory updates](https://fengcunsx.github.io/zhijuan-showcase/zhijuan-demo.mp4)**

Recorded on alpha.4 with Chinese narration and subtitles.

[Download for Windows](https://github.com/fengcunsx/zhijuan-showcase/releases/download/v0.3.0-alpha.5/Zhijuan-Windows.zip) · [v0.3.0-alpha.5](https://github.com/fengcunsx/zhijuan-showcase/releases/tag/v0.3.0-alpha.5)

## Product walkthrough

These screenshots come from the same run of the first chapter of the original story *Letters from Fog Harbor*, on December 8, 2026. The local application used a live model and an isolated Neo4j instance.

**Review the draft.** The author inspects the proposed chapter and can approve it or request revisions. The final draft exceeded the requested length and was approved after review. The saved text was checked against the approved version.

[![Zhijuan showing the chapter draft and the approval controls](assets/readme/chapter-review.png)](https://fengcunsx.github.io/zhijuan-showcase/zhijuan-demo.mp4)

**See what was committed.** The bottom status card confirms that chapter 1 was committed. The Change Log lists characters, places, events, and relationships extracted from the chapter.

![Zhijuan showing a committed chapter and its graph memory Change Log](assets/readme/memory-changelog.png)

## Explore the harness

| Component | What to explore |
| --- | --- |
| **Durable Execution Host** | Select an operation to see how it affects Run, Attempt, and Execution Group. [Explore the Host](https://fengcunsx.github.io/zhijuan-showcase/#host) |
| **Agent runtime** | Follow a writing request, its background tasks, and an approval that resumes the original tool call. [Explore the agent runtime](https://fengcunsx.github.io/zhijuan-showcase/#runtime) |
| **Persistent memory** | Inspect entity and relationship properties, compare story time with reveal chapter, and read the corresponding workspace files. [Explore Graph and Wiki](https://fengcunsx.github.io/zhijuan-showcase/#memory) |

The Chinese-language interactive page uses a separate, original fixture. Records were written through the project’s MemoryWriter and Workspace Store with deterministic test embeddings, then read back from an isolated development instance. The Dreaming panel explains the background workflow and shows how a seeded note is stored. [Demo data and queries](docs/graph-readback.json)

## Install and run

Zhijuan runs locally as a single-user writing application. This repository contains the web interface, agent runtime, durable execution engine, and Graph and Wiki memory.

- [Install from source and configure the writing application](guides/getting-started.md)
- [Try the offline scripted interface](guides/getting-started.md#无需凭据试用)
- [Open the interactive architecture showcase](https://fengcunsx.github.io/zhijuan-showcase/)

## License

Zhijuan source code is available under the [MIT License](LICENSE). Dependencies and model weights follow their respective license terms.
