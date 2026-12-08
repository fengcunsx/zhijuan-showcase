"""Durable, provider-neutral contracts for interruptible Agent runs.

Session history and an Agent run checkpoint are deliberately different things.
The Session owns user-visible messages and business state.  A checkpoint owns
only the model-visible continuation state required to resume the *same* run; it
never contains provider hidden reasoning.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping
from uuid import uuid4


# AgentRunner 没有“卡死”在内存里，而是把需要外部决定的地方变成一次
# 可持久化的 suspension。kind 说明“为什么暂停”；真正允许的处理方式由
# SuspensionDecisionKind 决定，并且必须绑定到这次 suspension/checkpoint。
SuspensionKind = Literal[
    "children_active",
    "agent_decision",
    "user_question",
    # Tool 想产生需要审批的副作用；审批前不执行 handler。
    "tool_permission",
    # The call is authorized but its handler runs in a durable child Tool Run.
    "tool_execution",
    # Agent 已经产出候选结果，但必须先通过 Harness/用户验收，才能接受或提交。
    "candidate_acceptance",
    # Agent 需要用户补充信息、选择方案或确认下一步。
    "user_input",
    # Agent 在等待外部条件，例如子任务、定时器或外部系统信号。
    "external_wait",
    # 非幂等或未知副作用可能已经开始，但没有可靠结果回执；禁止盲目重放。
    "uncertain_effect",
]

# 宿主/用户对 suspension 的处理，不是模型自行产生的普通 Tool 调用。
SuspensionDecisionKind = Literal[
    "revise",
    "close",
    # 允许原来的 Tool/候选继续；具体含义取决于 suspension kind。
    "approve",
    # 拒绝本次 Tool 或候选，不产生对应的副作用。
    "reject",
    # 用户修改输入/候选后，再按新的、重新校验过的内容继续。
    "edit",
    # 回答 Agent 请求的用户输入，然后恢复原 Run。
    "respond",
    # 主动取消等待或执行，不再继续该 Run。
    "cancel",
    # 仅对明确允许重试的失败/等待有效；不能用来绕过 uncertain_effect 安全检查。
    "retry",
    # 宿主已核实不确定副作用的真实结果，允许结束/继续，而不是再次执行。
    "confirm_effect",
    "confirm_no_effect",
    "effect_unknown",
]

INLINE_EFFECT_DECISIONS = ("confirm_effect", "confirm_no_effect", "effect_unknown")


def _frozen(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """深拷贝 checkpoint/decision mapping 并返回只读顶层代理；调用方后续修改原对象不会改变持久化身份字段。

    Args:
        value: ``Mapping[str, Any] | None``；例如候选审核 payload ``{"candidate": "林弦", "chapter_id": "ch.00012"}``。

    Returns:
        只读 ``Mapping[str, Any]``；None 或空映射得到空代理。

    Example:
        ``payload = _frozen({"candidate": "林弦", "chapter_id": "ch.00012"})`` 后，payload 仍保留这两个字段，尝试给 ``payload["candidate"]`` 赋新值会抛 ``TypeError``。
    """
    return MappingProxyType(deepcopy(dict(value or {})))


def canonical_json(value: Any) -> str:
    """生成用于 checkpoint/decision identity 的规范 JSON：保留中文、按 key 排序并移除无意义空白。

    Args:
        value: JSON 可序列化值；例如第 12 章恢复标识 ``{"run_id": "run-tcjbf-ch12", "checkpoint_version": 3}``。

    Returns:
        ``str``；对象 key 排序后的紧凑 JSON 文本。

    Example:
        ``canonical_json({"run_id": "run-tcjbf-ch12", "checkpoint_version": 3})`` 返回 ``'{"checkpoint_version":3,"run_id":"run-tcjbf-ch12"}'``，用于稳定计算 checkpoint digest。
    """

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def content_digest(value: Any) -> str:
    """对值的规范 JSON UTF-8 编码计算 SHA-256；用于绑定 suspension subject 或 checkpoint 内容。

    Args:
        value: JSON 可序列化对象；例如 ``{"candidate": "林弦", "chapter_id": "ch.00012"}`` 表示待审核的别名候选。

    Returns:
        64 位小写十六进制 ``str``；相同规范数据会得到相同 digest。

    Example:
        ``digest = content_digest({"candidate": "林弦", "chapter_id": "ch.00012"})`` 返回可放进 ``RuntimeSuspension.subject_digest`` 的稳定值；候选或章节变更会产生不同 digest。
    """
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RuntimeSuspension:
    """描述一个当前不能继续的 Agent run，并声明宿主可以采取的决定。该 record 会随 checkpoint 序列化；它不执行审批或外部动作。

    Attributes:
        suspension_id: 本次暂停的 ID；例如 ``"candidate-approval-ch12"``。
        kind: 暂停原因；例如需要宿主审查新别名时为 ``"candidate_acceptance"``。
        owner_run_id: 暂停所属逻辑 run；例如 ``"run-tcjbf-ch12"``。
        root_run_id: 顶层 run ID；单层章节抽取也为 ``"run-tcjbf-ch12"``。
        subject_digest: 暂停对象 digest；例如 ``content_digest({"candidate": "林弦", "chapter_id": "ch.00012"})``。
        reason: 面向宿主的暂停说明；例如 ``"approve the 林弦 alias candidate"``。
        allowed_decisions: 可接受的宿主决定 tuple；例如 ``("approve", "reject")``。
        payload: 与候选审核相关的只读 mapping；例如 ``{"candidate": "林弦", "chapter_id": "ch.00012", "world_id": "W0"}``。
        schema_version: 序列化格式版本；当前为 ``1``。

    Args:
        suspension_id: 当前挂起 ID；例如 ``"candidate-approval-ch12"``。
        kind: SuspensionKind 标签；候选审核传 ``"candidate_acceptance"``。
        owner_run_id: 所属 run ID；例如 ``"run-tcjbf-ch12"``。
        root_run_id: 根 run ID；根章节 run 也为 ``"run-tcjbf-ch12"``。
        subject_digest: 由候选与章节字段计算的 64 位摘要。
        reason: 宿主看到的审核原因；例如 ``"approve the 林弦 alias candidate"``。
        allowed_decisions: 决定 tuple；本例为 ``("approve", "reject")``。
        payload: 候选上下文 mapping；本例记录候选名、章节和 ``W0``。
        schema_version: 格式版本整数；例如 ``1``。

    Example:
        ``RuntimeSuspension("candidate-approval-ch12", "candidate_acceptance", "run-tcjbf-ch12", "run-tcjbf-ch12", content_digest({"candidate": "林弦", "chapter_id": "ch.00012"}), "approve the 林弦 alias candidate", ("approve", "reject"), {"candidate": "林弦", "chapter_id": "ch.00012", "world_id": "W0"})`` 表示暂停第 12 章 run 等待宿主批准/拒绝该候选。
    """

    suspension_id: str
    kind: SuspensionKind
    owner_run_id: str
    root_run_id: str
    subject_digest: str
    reason: str
    allowed_decisions: tuple[SuspensionDecisionKind, ...]
    payload: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self) -> None:
        """验证暂停身份、原因和可用决定非空，并冻结 decisions/payload。

        Returns:
            ``None``；allowed_decisions 被规范为 tuple，payload 被深拷贝为只读 mapping。

        Raises:
            ValueError: 必需 ID、subject digest、reason 或 allowed decisions 缺失。

        Example:
            用 ``suspension_id="candidate-approval-ch12"``、``kind="candidate_acceptance"``、章节 run IDs、候选 digest、reason 和 ``("approve", "reject")`` 构造时接受；把 allowed decisions 传空 tuple 会抛 ``ValueError``。
        """
        if not self.suspension_id or not self.owner_run_id or not self.root_run_id:
            raise ValueError("suspension and run identifiers must not be empty")
        if not self.subject_digest or not self.reason:
            raise ValueError("suspension subject_digest and reason must not be empty")
        if not self.allowed_decisions:
            raise ValueError("suspension must allow at least one decision")
        object.__setattr__(self, "allowed_decisions", tuple(self.allowed_decisions))
        object.__setattr__(self, "payload", _frozen(self.payload))

    def to_dict(self) -> dict[str, Any]:
        """把 suspension 写成 JSON-ready mapping；决策 tuple 转为 list，冻结 payload 转为普通副本。

        Returns:
            ``dict[str, Any]``，含 schema、两种 run ID、kind、subject/reason、allowed_decisions list 和 payload。

        Example:
            第 12 章候选暂停调用 ``suspension.to_dict()`` 后，mapping 含 ``{"suspension_id": "candidate-approval-ch12", "kind": "candidate_acceptance", "owner_run_id": "run-tcjbf-ch12", "allowed_decisions": ["approve", "reject"], "payload": {"candidate": "林弦", "chapter_id": "ch.00012", "world_id": "W0"}}`` 及其余必要字段。
        """
        return {
            "schema_version": self.schema_version,
            "suspension_id": self.suspension_id,
            "kind": self.kind,
            "owner_run_id": self.owner_run_id,
            "root_run_id": self.root_run_id,
            "subject_digest": self.subject_digest,
            "reason": self.reason,
            "allowed_decisions": list(self.allowed_decisions),
            "payload": deepcopy(dict(self.payload)),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RuntimeSuspension":
        """从序列化 mapping 重建并验证 suspension record。

        Args:
            value: 包含 suspension ID/kind/owner/root/digest/reason/allowed decisions 的 mapping；例如宿主存储的 ``candidate-approval-ch12`` JSON 对象。

        Returns:
            已验证的 ``RuntimeSuspension``；allowed decisions 恢复为 tuple，payload 变为只读副本。

        Raises:
            KeyError: 必需序列化字段缺失。
            ValueError: 重建后的 suspension 违反 ID/reason/决策不变量。

        Example:
            从存储映射中读取章节候选暂停时，``RuntimeSuspension.from_dict(stored_suspension)`` 恢复 ``owner_run_id="run-tcjbf-ch12"``，且 ``allowed_decisions == ("approve", "reject")``。
        """
        return cls(
            schema_version=int(value.get("schema_version", 1)),
            suspension_id=str(value["suspension_id"]),
            kind=value["kind"],
            owner_run_id=str(value["owner_run_id"]),
            root_run_id=str(value["root_run_id"]),
            subject_digest=str(value["subject_digest"]),
            reason=str(value["reason"]),
            allowed_decisions=tuple(value["allowed_decisions"]),
            payload=value.get("payload") or {},
        )


@dataclass(frozen=True)
class SuspensionDecision:
    """宿主对一个具体 suspension/checkpoint 作出的版本绑定决定；它来自宿主/API，不能由模型 Tool arguments 伪造。

    Attributes:
        suspension_id: 要解决的暂停 ID；例如 ``"candidate-approval-ch12"``。
        kind: 宿主决定；例如 ``"approve"``。
        expected_checkpoint_id: 决定所依据的确切 checkpoint ID；例如存储快照 ``"checkpoint-ch12-v3"``。
        expected_checkpoint_version: 该快照版本整数；例如 ``3``。
        payload: 决定附带数据；例如 ``{"candidate": "林弦", "world_id": "W0"}``。

    Args:
        suspension_id: 目标暂停 ID；例如 ``"candidate-approval-ch12"``。
        kind: SuspensionDecisionKind；候选通过时为 ``"approve"``。
        expected_checkpoint_id: 用户审查时看到的 checkpoint ID。
        expected_checkpoint_version: 审查时的快照版本；例如 ``3``。
        payload: 与决定关联的宿主数据；例如候选名和章节/世界范围。

    Example:
        ``SuspensionDecision("candidate-approval-ch12", "approve", "checkpoint-ch12-v3", 3, {"candidate": "林弦", "chapter_id": "ch.00012", "world_id": "W0"})`` 只批准宿主呈现的该版本候选；旧 version 的决定会在恢复时被拒绝。
    """

    suspension_id: str
    kind: SuspensionDecisionKind
    expected_checkpoint_id: str
    expected_checkpoint_version: int
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """验证 decision/checkpoint IDs 和正版本号，并将 payload 隔离为只读 mapping。

        Returns:
            ``None``；decision payload 是输入的深拷贝只读代理。

        Raises:
            ValueError: 任一 ID 为空或 expected checkpoint version 非正数。

        Example:
            对 ``candidate-approval-ch12`` 的 checkpoint ``checkpoint-ch12-v3`` 提交 version ``3`` 的 approve decision 构造成功；version ``0`` 抛 ``ValueError``。
        """
        if not self.suspension_id or not self.expected_checkpoint_id:
            raise ValueError("decision identifiers must not be empty")
        if self.expected_checkpoint_version <= 0:
            raise ValueError("expected checkpoint version must be positive")
        object.__setattr__(self, "payload", _frozen(self.payload))

    def to_dict(self) -> dict[str, Any]:
        """序列化宿主决定，并保留其 suspension/checkpoint/version 绑定和 payload。

        Returns:
            JSON-ready ``dict[str, Any]``；字段为 suspension_id、kind、expected checkpoint ID/version 和 payload。

        Example:
            ``decision.to_dict()`` 为章节 alias 审批产生包含 ``{"suspension_id": "candidate-approval-ch12", "kind": "approve", "expected_checkpoint_id": "checkpoint-ch12-v3", "expected_checkpoint_version": 3, "payload": {"candidate": "林弦", "chapter_id": "ch.00012", "world_id": "W0"}}`` 的 mapping。
        """
        return {
            "suspension_id": self.suspension_id,
            "kind": self.kind,
            "expected_checkpoint_id": self.expected_checkpoint_id,
            "expected_checkpoint_version": self.expected_checkpoint_version,
            "payload": deepcopy(dict(self.payload)),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SuspensionDecision":
        """从宿主持久化的 mapping 重建 version-bound decision。

        Args:
            value: 决策 mapping，含 suspension ID/kind、checkpoint ID/version 和可选 payload；例如宿主为第 12 章候选审核存下的 approve 决定。

        Returns:
            已验证且 payload 只读的 ``SuspensionDecision``。

        Raises:
            KeyError: 必填 ID、kind 或版本缺失。
            ValueError: 重建后的 ID/版本不合法。

        Example:
            ``SuspensionDecision.from_dict(stored_decision)`` 从持久记录恢复 ``kind="approve"`` 与 ``expected_checkpoint_version=3``，供 Runner 对照同版 checkpoint。
        """
        return cls(
            suspension_id=str(value["suspension_id"]),
            kind=value["kind"],
            expected_checkpoint_id=str(value["expected_checkpoint_id"]),
            expected_checkpoint_version=int(value["expected_checkpoint_version"]),
            payload=value.get("payload") or {},
        )


@dataclass(frozen=True)
class RunCheckpoint:
    """一个 suspended Agent run 的可序列化 continuation state。``run_id`` 跨整个逻辑工作稳定；``checkpoint_id`` 标识一次快照；``version`` 单调递增，宿主决定必须引用审查过的精确快照。

    Attributes:
        run_id/root_run_id/agent_id: 逻辑 run、根 run 和恢复时应重建的 Agent 身份；例如前两者均为 ``"run-tcjbf-ch12"``，Agent 为 ``"memory-extract"``。
        invocation: 发起本 run 的 provider-neutral 请求 mapping；例如含 invocation ID、extract mode、chapter ID ``ch.00012`` 和 world ``W0``。
        iteration/phase: 暂停时模型轮次和生命周期阶段；例如第 2 轮 ``"after_tool"``。
        tool_view_id: 产生该 checkpoint 的工具视图 ID；resume 时重新校验。
        current_tool_call: 正在处理的 Tool mapping；例如 ``call-17 fs.write`` 与草稿 path/content。
        remaining_tool_calls: 已生成但未执行的 Tool mappings tuple；例如尚待执行的 ``call-18 search_chapter``。
        conversation: 恢复同一 ReAct exchange 所需的可见消息 tuple；例如 assistant call 和前序 tool results。
        context/domain_state: context manager 与 Agent 各自拥有的序列化状态；例如第 12 章摘要和 ``{"chapter_id": "ch.00012", "world_id": "W0"}``。
        usage/model_calls/model_turns/tool_calls: 暂停前累计 token、请求数和可观察的模型/工具记录。
        suspension: 说明暂停原因及允许决定的 ``RuntimeSuspension``；例如候选审批或 Tool permission。
        parent_run_id: 子 Agent 父 run ID；根 run 为 ``None``。
        truncation_retries: 已用的有界截断恢复次数；例如 ``1``。
        checkpoint_id/version/schema_version: 快照身份、单调版本和格式版本；例如 version ``3``。
        progress_guard: 可恢复的 progress guard state mapping；例如包含当前无进展计数的快照。

    Example:
        在 ``run-tcjbf-ch12`` 第 2 轮 after-tool 为别名候选建立 checkpoint 时，它保存 invocation、W0/ch.00012 domain state、当前 call、后续 calls、conversation、usage、ToolView ID 与候选 suspension；宿主把该 snapshot 作为 version ``3`` 展示，用户决定再绑定到这个版本。

    Args:
        run_id/root_run_id: 逻辑 run 与根 run 标识；章节根任务示例均为 ``"run-tcjbf-ch12"``。
        agent_id: 恢复所需 Agent ID；例如 ``"memory-extract"``。
        invocation: 本次章节抽取请求 mapping；含 ``invoke-tcjbf-ch12``、mode ``extract``、chapter ``ch.00012`` 和 world ``W0``。
        iteration/phase: checkpoint 轮次和阶段；例如 ``2`` 与 ``"after_tool"``。
        tool_view_id: 原请求视图 ID；例如 ``"view-tcjbf-ch12-v2"``。
        current_tool_call: 当前 Tool mapping；例如 call ``call-17`` 的 ``fs.write`` 请求。
        remaining_tool_calls: 后续调用 mappings tuple；例如只含 call ``call-18 search_chapter`` 的 tuple。
        conversation: 序列化消息 tuple；例如 assistant function-call 和前一条 tool-role 回复。
        context/domain_state: 分别为 context manager projection 与 Agent state mappings；章节例子含 ch.00012/W0。
        usage/model_calls/model_turns/tool_calls: 暂停前的计数及记录；例如 ``model_calls=2``。
        suspension: 与本 run/root run 匹配的 suspension record；例如 owner/root 都是 ``run-tcjbf-ch12``。
        parent_run_id: 父 run 或根任务的 ``None``。
        truncation_retries: 截断恢复次数；例如 ``0``。
        checkpoint_id/version/schema_version: 快照 ID、正版本和 schema 版本；例如 ``"checkpoint-ch12-v3"``、``3``、``1``。
        progress_guard: 可序列化 progress-guard 状态 mapping；没有状态时传 ``{}``。
    """

    # Stable identity of this logical Agent execution.  Retries create a new
    # Attempt around the same Run; they do not create a new logical Run here.
    run_id: str
    # Stable identity of the top-level execution tree.  MainAgent and child
    # SubAgent Runs can therefore be correlated without sharing a transcript.
    root_run_id: str
    # Which concrete Agent implementation must be reconstructed on resume.
    agent_id: str
    # The provider-neutral request that started this Run, including metadata.
    invocation: Mapping[str, Any]
    # Agent loop position: current ReAct iteration and semantic phase.
    iteration: int
    phase: str
    # Exact ToolView used when the checkpoint was produced; it is revalidated
    # before a suspended Tool call is allowed to continue.
    tool_view_id: str
    # The Tool call that was in progress when the Agent suspended.
    current_tool_call: Mapping[str, Any]
    # Tool calls already planned but not yet dispatched.
    remaining_tool_calls: tuple[Mapping[str, Any], ...]
    # Model-visible conversation needed to continue the same ReAct exchange.
    conversation: tuple[Mapping[str, Any], ...]
    # Context-manager state, kept separate from the provider's hidden reasoning.
    context: Mapping[str, Any]
    # Domain state owned by the Agent, serialized for deterministic recovery.
    domain_state: Mapping[str, Any]
    # Usage counters and budget state accumulated before suspension.
    usage: Mapping[str, Any]
    # Number of model requests already made in this Run.
    model_calls: int
    # Structured model-turn records used to reconstruct the continuation.
    model_turns: tuple[Mapping[str, Any], ...]
    # Durable/observable Tool-call records; not a replacement for hidden CoT.
    tool_calls: tuple[Mapping[str, Any], ...]
    # Why this checkpoint cannot continue and which host decision may release it.
    suspension: RuntimeSuspension
    # Parent Run for a child SubAgent; None for the root MainAgent Run.
    parent_run_id: str | None = None
    # Number of bounded output-truncation recovery attempts already used.
    truncation_retries: int = 0
    # Unique identity of this exact snapshot.  Different from run_id and version.
    checkpoint_id: str = field(default_factory=lambda: uuid4().hex)
    # Monotonic snapshot number for this Run; used for stale-decision rejection.
    version: int = 1
    # Serialization schema version, for future format migrations.
    schema_version: int = 1
    progress_guard: Mapping[str, Any] = field(default_factory=dict)
    # Optional component snapshots. Omitted from legacy identity when empty.
    runtime_state: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """验证 checkpoint/run/suspension 所有权与正计数，并将嵌套 mappings/序列冻结成隔离副本。

        Returns:
            ``None``；mapping 字段变为只读深拷贝，记录序列变为 mapping proxy tuple。

        Raises:
            ValueError: 必需 ID/phase 为空、iteration/version 非法，或 suspension owner/root 与 checkpoint 不一致。

        Example:
            owner/root 均为 ``run-tcjbf-ch12``、iteration/version 为 ``2/3``、phase 为 ``after_tool`` 的候选审核 checkpoint 被接受；若 suspension.owner_run_id 是另一 run，构造失败。
        """
        if not all((self.run_id, self.root_run_id, self.agent_id, self.phase)):
            raise ValueError("checkpoint run, agent, and phase fields must not be empty")
        if self.iteration <= 0 or self.model_calls < 0:
            raise ValueError("checkpoint counters are invalid")
        if self.version <= 0:
            raise ValueError("checkpoint version must be positive")
        if self.suspension.owner_run_id != self.run_id:
            raise ValueError("checkpoint suspension belongs to another run")
        if self.suspension.root_run_id != self.root_run_id:
            raise ValueError("checkpoint suspension belongs to another root run")
        for name in ("invocation", "current_tool_call", "context", "domain_state", "usage", "progress_guard", "runtime_state"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        for name in ("remaining_tool_calls", "conversation", "model_turns", "tool_calls"):
            object.__setattr__(
                self,
                name,
                tuple(_frozen(item) for item in getattr(self, name)),
            )

    def _identity_payload(self) -> dict[str, Any]:
        """构造参与 checkpoint digest 的 canonical mapping，不含 digest 字段自身。

        Returns:
            ``dict[str, Any]``；包含 checkpoint 所有 identity-bearing fields 和嵌套 suspension mapping。

        Example:
            对第 12 章 version 3 checkpoint 调用 ``checkpoint._identity_payload()`` 返回其 run ID、current call、W0 domain state 和 suspension 数据；不会包含 ``"digest"``，因此结果可直接参与摘要计算。
        """
        value = self.to_dict(include_digest=False)
        return value

    @property
    def digest(self) -> str:
        """返回绑定该快照全部身份字段的 SHA-256 摘要。

        Returns:
            64 位小写十六进制 ``str``；字段变更会改变 digest。

        Example:
            将 ``checkpoint.digest`` 存入宿主记录后，若恢复 payload 把 ``current_tool_call.arguments.path`` 从 ``drafts/ch.00012.md`` 改掉，重新计算的 digest 不匹配并被拒绝。
        """
        return content_digest(self._identity_payload())

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        """编码 checkpoint 为 JSON-ready mapping；可选附上覆盖序列化内容的 digest。空 progress_guard 会省略，以兼容旧快照身份。

        Args:
            include_digest: 是否添加 digest，形状为 ``bool``；宿主持久化 checkpoint 使用默认 ``True``，诊断 identity payload 时可传 ``False``。

        Returns:
            ``dict[str, Any]``；tuple fields 转为 lists，冻结映射转为普通副本，suspension 单独序列化。

        Example:
            ``stored = checkpoint.to_dict()`` 生成可放入存储层的第 12 章 checkpoint mapping，含 version ``3``、候选 suspension 和 ``digest``；恢复时 ``RunCheckpoint.from_dict(stored)`` 会校验该摘要。
        """
        value = {
            "schema_version": self.schema_version,
            "checkpoint_id": self.checkpoint_id,
            "version": self.version,
            "run_id": self.run_id,
            "root_run_id": self.root_run_id,
            "parent_run_id": self.parent_run_id,
            "agent_id": self.agent_id,
            "invocation": deepcopy(dict(self.invocation)),
            "iteration": self.iteration,
            "phase": self.phase,
            "tool_view_id": self.tool_view_id,
            "current_tool_call": deepcopy(dict(self.current_tool_call)),
            "remaining_tool_calls": [deepcopy(dict(item)) for item in self.remaining_tool_calls],
            "conversation": [deepcopy(dict(item)) for item in self.conversation],
            "context": deepcopy(dict(self.context)),
            "domain_state": deepcopy(dict(self.domain_state)),
            "usage": deepcopy(dict(self.usage)),
            "model_calls": self.model_calls,
            "model_turns": [deepcopy(dict(item)) for item in self.model_turns],
            "tool_calls": [deepcopy(dict(item)) for item in self.tool_calls],
            "truncation_retries": self.truncation_retries,
            "suspension": self.suspension.to_dict(),
        }
        if self.progress_guard:
            value["progress_guard"] = deepcopy(dict(self.progress_guard))
        if self.runtime_state:
            value["runtime_state"] = deepcopy(dict(self.runtime_state))
        if include_digest:
            value["digest"] = content_digest(value)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RunCheckpoint":
        """重建 checkpoint，并在构造前验证 serialized mapping 中存在的 digest。

        Args:
            value: 宿主持久化的 ``Mapping[str, Any]``；例如 ``checkpoint.to_dict()`` 保存的 version 3 ``run-tcjbf-ch12`` snapshot。

        Returns:
            经所有权/计数校验的 ``RunCheckpoint``；list 型消息和调用记录恢复为 tuple，mapping 被隔离冻结。

        Raises:
            ValueError: digest 不匹配或 checkpoint invariant 失败。
            KeyError: 必需字段缺失。

        Example:
            ``RunCheckpoint.from_dict(stored_checkpoint)`` 恢复候选审批 snapshot；若存储内容的 ``remaining_tool_calls`` 被篡改但 digest 未更新，则抛 ``ValueError("run checkpoint digest mismatch")``。
        """
        raw = deepcopy(dict(value))
        supplied_digest = raw.pop("digest", None)
        if supplied_digest is not None and supplied_digest != content_digest(raw):
            raise ValueError("run checkpoint digest mismatch")
        return cls(
            schema_version=int(raw.get("schema_version", 1)),
            checkpoint_id=str(raw["checkpoint_id"]),
            version=int(raw["version"]),
            run_id=str(raw["run_id"]),
            root_run_id=str(raw["root_run_id"]),
            parent_run_id=raw.get("parent_run_id"),
            agent_id=str(raw["agent_id"]),
            invocation=raw["invocation"],
            iteration=int(raw["iteration"]),
            phase=str(raw["phase"]),
            tool_view_id=str(raw["tool_view_id"]),
            current_tool_call=raw["current_tool_call"],
            remaining_tool_calls=tuple(raw.get("remaining_tool_calls") or ()),
            conversation=tuple(raw.get("conversation") or ()),
            context=raw.get("context") or {},
            domain_state=raw.get("domain_state") or {},
            usage=raw.get("usage") or {},
            model_calls=int(raw.get("model_calls", 0)),
            model_turns=tuple(raw.get("model_turns") or ()),
            tool_calls=tuple(raw.get("tool_calls") or ()),
            truncation_retries=int(raw.get("truncation_retries", 0)),
            suspension=RuntimeSuspension.from_dict(raw["suspension"]),
            progress_guard=raw.get("progress_guard") or {},
            runtime_state=raw.get("runtime_state") or {},
        )
