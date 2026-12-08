# Zhijuan

[Live showcase](https://fengcunsx.github.io/zhijuan-showcase/) · [Product walkthrough](#product-walkthrough) · [简体中文](README.md)

**Zhijuan is a durable agent harness for long-running tasks.** Long-form fiction is its end-to-end use case for human approval, cross-process continuation, and knowledge with separate story and reveal timelines.

## Product walkthrough

These screenshots come from the same run of the first chapter of the original story *Letters from Fog Harbor*, on December 8, 2026. The local application used a live model and an isolated Neo4j instance.

**Review the draft.** The author inspects the proposed chapter and can approve it or request revisions. The final draft exceeded the requested length and was approved after review. The saved text was checked against the approved version.

![Zhijuan showing the chapter draft and the approval controls](assets/readme/chapter-review.png)

**See what was committed.** The bottom status card confirms that chapter 1 was committed. The Change Log lists characters, places, events, and relationships extracted from the chapter.

![Zhijuan showing a committed chapter and its graph memory Change Log](assets/readme/memory-changelog.png)

## Explore the harness

| Component | What to explore |
| --- | --- |
| **Durable Execution Host** | Select an operation to see how it affects Run, Attempt, and Execution Group. [Explore the Host](https://fengcunsx.github.io/zhijuan-showcase/#host) |
| **Agent runtime** | Follow a memory correction from the model’s tool call through human approval and continuation. [Follow one ToolCall](https://fengcunsx.github.io/zhijuan-showcase/#runtime) |
| **Persistent memory** | Inspect entity and relationship properties, compare story time with reveal chapter, and read the corresponding workspace files. [Explore Graph and Wiki](https://fengcunsx.github.io/zhijuan-showcase/#memory) |

The Chinese-language interactive page uses a separate, original fixture. Records were written through the project’s MemoryWriter and Workspace Store with deterministic test embeddings, then read back from an isolated development instance. The Dreaming panel explains the background workflow and shows how a seeded note is stored. [Demo data and queries](docs/graph-readback.json)

## View locally

This repository contains the public showcase assets. Open [docs/index.html](docs/index.html) in a browser. The page runs without an API key, Neo4j connection, or additional dependencies.
