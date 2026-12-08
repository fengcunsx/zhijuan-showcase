"""Session-isolated memory investigation and scoped repair."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass, replace
from typing import Protocol

from agent.agent_types import AgentError, AgentInvocation, AgentResult
from agent.graph_tools import GraphToolLayer
from agent.hooks import Directive
from agent.llm import PRO
from agent.memory_operations import MEMORY_OPERATION_NAMES, MemoryOperationScope, memory_operation_spec
from agent.react_agent import ReactAgent
from agent.tool_effects import ToolEffectKind
from agent.tools import AgentProfile, PermissionEngine, ToolBinding, ToolDefinition, ToolPolicy, ToolRuntime
from agent.world_context import worlds_with_descriptions
from graphMemory import config
from graphMemory.extraction import bind_cognition
from graphMemory.models.correction_records import (
    EvidenceBundle,
    EvidenceRef,
    MemoryEditRequest,
    MemoryPatch,
    StoredChange,
)
from graphMemory.utils.helpers import normalize_chapter
from workspace.extract_store import deserialize_change_record


EDIT_SYSTEM = """你是 Zhijuan 的 MemoryAgent edit 规划模式。
你只调查和提出修订，绝不直接写 Graph 或 Workspace。正文与用户确认的修订高于
Graph；Graph、Wiki、summary、旧 extract 和历史日志都是可纠错投影。先读取相关
正文、当前 Graph 和变更历史，区分 narrative_change、later_reveal、
extraction_error、prose_revision、reveal_sync。证据不足时明确说明，不得猜测。

宿主会提供一个可读取世界目录（world_id 和 label）。Graph 的只读工具可以访问
目录中的全部世界；任务的 active_world_ids 只是当前修订的重点世界，write_world_ids
才是允许写入的世界。需要具体世界设定时，调用 read_memory_wiki_item(kind="world",
item_id=world_id) 按需读取，不要假定世界描述已经全部放在提示词里。

完成调查后必须调用 submit_memory_patch。每个 operation 分别声明 origin_chapter、
effective_chapter、可选 reveal_chapter、目标 change/uid、写入参数和
replacement_records。不要通过在后续章节追加反向陈述来掩盖早期错误。
先调用 build_evidence_bundle。预览和提交时在 patch 外传返回的 bundle_id，即 evidence_bundle_id。
所有写入资源必须位于 Request.allowed_uids / allowed_chapters；需要扩展时停止并返回
scope_expansion_required，不得自行扩大授权范围。即使预计会触发扩权，也要把受限的候选
Patch 提交给 submit_memory_patch，让确定性 validator 返回 scope_expansion_required；
submit_memory_patch 只提交规划结果，不会直接写 Graph。allow_creates=false 只禁止
entity.add/event.create，不禁止在已授权实体之间用 fact.add 修复关系。
"""

EDIT_CORRECTION_RULES = """
实体新增别名用 entity.update(add_aliases)，alias.set 只用于把一个已经存在的 old_name
重命名为 new_name。实体/事件去重时 entity.invalidate 必须传非空的 story_until
（十进制 story rank 字符串，如 "23000001"，不是 "ch.23"）。关系在某章失效必须用
fact.invalidate(valid_until="ch.N", story_until="rank")；edge.set_story 不能代替叙事失效。
fact.add 的 valid_from/revealed_at 以及 fact.invalidate 的 valid_until 都是单个章节字符串，
不是数组。跨章失效（effective_chapter != origin_chapter）的 fact.invalidate 可让
replacement_records 为空，执行器会自动把 Writer 返回的 EdgeInvalidated 投影到生效章。
fact.add 的 relation 使用 Graph 的规范英文枚举（例如 PARENT_OF、FRIEND_OF），不能写
“父亲”“朋友”等中文展示词；当用户明确要求修订在某章生效时，origin_chapter 和
effective_chapter 必须采用该章，即使这正是需要请求章节扩权的原因。
fact.invalidate 的 origin_chapter 是原始 EdgeCreated 所在章，effective_chapter 才是关系
失效生效章；例如 ch.15 建立、ch.17 结束应写 origin_chapter=15/effective_chapter=17。
这种跨章 fact.invalidate 必须让 target_change_ids 为空；否则 correction 会把 ch.15 的历史
EdgeCreated 投影也删掉。执行器仍会依据 fact_uid 写入，并自动在 ch.17 投影 EdgeInvalidated。
属性修订必须先读取属性槽并使用 property_uid；规范名改名、别名新增、别名停用分别用
property.rename_canonical / property.alias_add / property.alias_deprecate。名称元数据变更不应
伪造属性值版本，也不应改变 story rank。property.rename_canonical 的
keep_old_as_alias 默认是 true；修正错别字等明确错误时必须显式传 false，不能把错误名称
保留成 active alias。Graph 名称或类型元数据修正若会使 effective extract 仍展示旧值，还必须用
projection.replace 在 correction ledger 中替换对应投影；raw extract 始终不可改。
later_reveal 的 property.set_reveal 用 origin_chapter 指向当前有效记录所在章，使用
effective_chapter=reveal_chapter 指定正确揭示章。修正属性的故事区间用
property.set_story，提供实体 uid、property_uid 和 property_history 读出的 version_uid。
同时提供 expected_story_from 可检查版本起点。若上一版本的终点与原起点相接，且应该随新起点
一起移动，传 previous_version_uid。story_until 是不包含在区间内的结束 rank。
只调整事件故事时间用 entity.set_story。需要同时修正揭示章节时用 event.update，按证据传
valid_from、valid_until 和明确的 story_from、story_until。随事件起点创建的 PARTICIPATED_IN
边会联动。独立定位的参与边需要各自修正时，在同一个 patch 中用 edge.set_story 或 edge.set_time。
valid_from、valid_until、revealed_at 使用单个章节字符串（如 "ch.28"）。before/after 是审计声明，
实际写入来自 arguments。时间纠错请用 target_change_ids 指向当前 effective 记录，连续纠错时使用
上一次修订生成的 change ID。replacement_records 可留空，由执行器更新对应投影。
除创建、确实没有对应 extract 投影的 graph-only 写入，以及跨章 fact.invalidate 外，
不要省略 target_change_ids；同一个 change ID 不要在一个 patch 的多个 operation 中重复使用。
replacement_records 会被追加到 operation.effective_chapter；要替换已有 effective 记录，
必须同时用 target_change_ids 指向原记录。若从旧章节移动投影，可用一个
origin_chapter=旧章/effective_chapter=新章且携带 replacement_records 的操作；或者先用
projection.remove 在旧章移除，再由新章操作携带 replacement_records。projection.remove
只用于删除，不能携带 replacement_records。entity.update(add_aliases) 的 EntityUpdated
replacement 必须使用 ChangeRecord 字段 added_aliases（不是 add_aliases），并包含同样的别名。
更简单的做法是让 entity.update 的 replacement_records 为空：执行器会把 Writer 返回的
EntityUpdated 自动投影到 effective_chapter，避免手写 ChangeRecord。
图里同一条关系的 role/description 纠错用 fact.update。用 get_edge 核对 UID 和世界。
改写叙事内容前，用 read_chapter_evidence 读取相关正文，再在 operation.cognition 提交 status、source_chapter；claimed 须给 speaker。
作者明确改变设定时提交 cognition={"author_correction":true}。只改措辞、时间或做归并时沿用原状态。
纠正过去一章的原有记录时提供该章目标 change ID，replacement_records 可以省略。
用 wiki_find_text 找原文，再用 wiki_read_section 按 entry_id 或字符位置读完整片段和 revision。
wiki_patches 每项提供 {before_digest, old_text, new_text}，编辑结构化条目时附上 entry_id；
省略 entry_id 编辑 Wiki 首页的人工笔记。before_digest 原样复用对应来源的 revision。old_text
必须在原始来源中唯一，可带上下文消除歧义；new_text 为空可删除该片段。只改 Wiki 时 operations 传 []。
"""

EDIT_SYSTEM += EDIT_CORRECTION_RULES
EXECUTE_SYSTEM = """你负责修复这本小说已提交的 Graph 和 Wiki 记忆。
先调查章节原文、当前 Graph、Change Log 和 Wiki。正文与用户明确的纠正是主要证据。
在宿主绑定的 MemoryEditRequest 范围内自行修复，使用 apply_memory_patch 提交一组相关改动，
然后重新读取生效记录核对。多次独立修复可以按组执行。先用 preview_memory_patch 核对待写入的范围，
无需把修改交给 MainAgent 审核。已有记忆正确时可以报告无需修改。
宿主提供的 readable_world_directory 是本小说的可读取世界目录；Graph 查询和合并检查可以查目录中的
任意世界。active_world_ids 是本任务的重点世界，write_world_ids 才决定本次 patch 能写入哪里。
不要把“可读”当成“可写”；需要具体世界描述时用 read_memory_wiki_item(kind="world",
item_id=world_id) 按需读取。
需要确认用户意图、目标身份或者范围时，用 agent.ask 说明已知证据和一个具体问题；
无需等待的消息可用 agent.send。答复用于澄清，扩大写入范围需要宿主重新派发授权。
实体简介、正名和别名属于整本小说的实体身份。若预检显示需要 novel-wide identity write scope，
用 agent.ask 请求上层以 allow_novel_writes=true 重新派发本次明确授权的修改，保留原有 UID 和章节约束。
无法获得决定或证据时结束任务，如实报告已完成、无法解决的事项及原因。
写入使用由 build_evidence_bundle 返回的 evidence_bundle_id，勿复制完整证据。
合并前用 inspect_entity_merge 核对整本小说的影响范围。world_id 是发现问题的世界。
entity.merge 迁移各世界记录并删除吸收方，原章节和故事时间保留。所有受影响世界均需写权限。
结束前调用 report_memory_edit，记录核对结果及未解决事项。
""" + EDIT_CORRECTION_RULES

INVESTIGATE_SYSTEM = """你负责调查这本小说已提交的 Graph 和 Wiki 记忆。
读取相关章节、有效 Change Log、Graph 和 Wiki，在给定范围内核对用户的问题。
Graph 的只读范围是宿主提供的 readable_world_directory；active_world_ids 只是任务重点，不能据此
假定其他世界不存在。需要具体设定时按 world_id 调用 read_memory_wiki_item(kind="world")。
需要补充决定时通过 agent.ask 询问；仍然无法解决时使用 report_memory_edit 如实报告并结束。
"""

MEMORY_EDIT_APPLY_CAPABILITY = "memory.edit.patch.apply"


class MemoryEditExecutor(Protocol):
    """Apply an evidence-bound correction through the host repair service."""

    def execute(self, request: MemoryEditRequest, patch: MemoryPatch, *, approved: bool) -> object:
        """Commit a scoped repair and return its durable report."""


class MemoryEditPermissionEngine(PermissionEngine):
    """Apply normal permission-mode decisions to a scoped memory repair.

    ``task_authorized`` remains a separate write-scope guard in the repair
    executor.  It is not an approval bypass: in ``ask`` mode the actual
    ``memory.edit.patch.apply`` Tool must still create the normal durable HITL
    checkpoint, just like any other write Tool.
    """

    def __init__(self, mode: str, *, task_authorized: bool):
        """Retain the inherited mode and the host's authority for this task."""
        super().__init__(mode)
        self.task_authorized = task_authorized

    def decide(self, binding, assessment, context):
        """Defer the permission decision to the configured mode.

        The task authorization flag only proves that the patch is within the
        delegated repair scope; it must not turn ``ask`` into ``auto``.  The
        inherited engine therefore returns ``pause`` for the write binding in
        ask mode and lets the host resume the exact checkpoint after approval.
        """
        return super().decide(binding, assessment, context)


def request_digest(request: MemoryEditRequest) -> str:
    """计算绑定 edit request 与后续 patch 的稳定 SHA-256 digest；序列化先按 key 排序并保留中文。

    Args:
        request: 不可变 ``MemoryEditRequest``；例如限制在 ``novel-a`` 第 1 章、目标 UID ``wrong-uid``，把抽取错误姓名“林玄”修正为“林弦”的请求。

    Returns:
        64 位小写十六进制 ``str``；相同 request 内容得到同一 digest。

    Example:
        对 ``MemoryEditRequest(novel_id="novel-a", instruction="把错误的林玄修正为林弦", correction_type="extraction_error", target_uids=("wrong-uid",), target_chapters=(1,), allowed_chapters=(1,))`` 调用 ``request_digest(request)`` 得到可写入 ``MemoryPatch.request_digest`` 并供 validator 比对的请求身份。
    """
    payload = json.dumps(
        request.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class MemoryPatchValidator:
    """确定性验证并预览一个受限范围内的 Memory correction patch；只读取 Workspace 证据，不应用 Graph/Workspace 写入。

    Attributes:
        workspace: 保存 raw extract、effective correction 和章节正文的 Workspace；例如 ``novel-a`` 的测试 Workspace。
        request: 不可变授权范围；例如只允许 ``wrong-uid`` 与章节 ``1`` 的 extraction-error 请求。

    Example:
        ``validator = MemoryPatchValidator(workspace, request)`` 后，可验证“把第 1 章误抽取的林玄修正为林弦”的候选 patch；``preview`` 只返回决策和影响资源，不执行修订。

    Args:
        workspace: 本次 edit session 的 Workspace；例如测试中的 ``novel-a`` 临时 Workspace，含第 1 章正文和 extract。
        request: 本次 correction 的 ``MemoryEditRequest``；例如 ``target_uids=("wrong-uid",)``、``allowed_chapters=(1,)``。
    """

    def __init__(self, workspace, request: MemoryEditRequest):
        """将确定性校验器绑定到一个 Workspace 和不可变 edit scope。

        Args:
            workspace: raw/effective evidence 所在 Workspace；例如 ``novel-a`` Workspace，第 1 章正文写作“林弦进入青丘山”，旧 extract 却创建了 ``wrong-uid``/“林玄”。
            request: 限制读写提案范围的 ``MemoryEditRequest``；例如只允许纠正 chapter ``1`` 中 UID ``wrong-uid``。

        Returns:
            ``None``；保存 Workspace 与 request，后续 validate/preview 始终使用该 scope。

        Example:
            ``validator = MemoryPatchValidator(workspace, request)`` 固定对 ``novel-a`` 第 1 章“林玄”误抽取的校验范围；后续传入指向其他 novel 的 patch 不会改变该授权边界。
        """

        self.workspace = workspace
        self.request = request

    @classmethod
    def _writer_signature_errors(cls, operation, spec) -> list[str]:
        """把 correction operation 的 arguments 与该 writer operation 的 registered contract 比较，按顺序报告未知键和缺失必填键。

        Args:
            operation: 候选 ``CorrectionOperation``；例如 ``operation_id="rename"``、``op="entity.set_name"``、arguments 为 ``{"uid": "wrong-uid", "nickname": "林弦"}``。
            spec: 与 operation 对应的 ``MemoryOperationSpec``；例如 ``memory_operation_spec("entity.set_name")``。

        Returns:
            ``list[str]``；若 arguments 含不支持的 ``nickname``，错误说明未知键及该 operation 允许的 writer 参数；缺少必填 name 时另有一条缺参错误。

        Example:
            对上面的 ``novel-a`` name correction operation 调用 ``MemoryPatchValidator._writer_signature_errors(operation, memory_operation_spec("entity.set_name"))``，会报告 ``nickname`` 不是 writer 参数，并指出缺少 ``name``；不会把审计文本当作实际写入。
        """
        allowed, required = spec.writer_argument_contract()
        supplied = set(operation.arguments)
        errors: list[str] = []
        unknown = sorted(supplied - allowed)
        missing = sorted(required - supplied)
        if unknown:
            errors.append(
                f"operation {operation.operation_id} has unsupported arguments for "
                f"{operation.op}: {unknown}; allowed={sorted(allowed)}"
            )
        if missing:
            errors.append(
                f"operation {operation.operation_id} is missing required arguments for "
                f"{operation.op}: {missing}"
            )
        return errors

    @staticmethod
    def _set_properties_errors(operation) -> list[str]:
        """检查 entity.update/event.update 中嵌套 ``set_properties`` 列表的 record/key/values 和时间字段形状。

        Args:
            operation: 候选 entity/event ``CorrectionOperation``；例如第 1 章 ``entity.update``，其 set_properties 含姓名属性和值及 ``valid_from``。

        Returns:
            有序 ``list[str]``；完全有效时为空列表；嵌套字段错误时返回带 operation ID 和数组索引的说明。

        Example:
            对 ``set_properties=[{"key": "姓名", "values": ["林弦"], "valid_from": ["ch.1"]}]`` 的 operation，返回 ``["operation rename set_properties[0].valid_from must be a chapter string such as 'ch.8'; story_from is the integer rank"]``；valid_from 应为 ``"ch.1"``，story rank 单独放 ``story_from``。
        """
        if operation.op not in {"entity.update", "event.update"}:
            return []
        errors: list[str] = []
        set_properties = operation.arguments.get("set_properties")
        if set_properties is not None and not isinstance(set_properties, (list, tuple)):
            errors.append(
                f"operation {operation.operation_id} set_properties must be an array"
            )
        for index, item in enumerate(set_properties or ()):
            if not isinstance(item, dict):
                errors.append(
                    f"operation {operation.operation_id} set_properties[{index}] "
                    "must be an object"
                )
                continue
            if not isinstance(item.get("key"), str) or not item.get("key"):
                errors.append(
                    f"operation {operation.operation_id} set_properties[{index}].key "
                    "must be a non-empty string"
                )
            if not isinstance(item.get("values"), (list, tuple)):
                errors.append(
                    f"operation {operation.operation_id} set_properties[{index}].values "
                    "must be an array"
                )
            valid_from = item.get("valid_from")
            if valid_from is not None and not isinstance(valid_from, str):
                errors.append(
                    f"operation {operation.operation_id} set_properties[{index}].valid_from "
                    "must be a chapter string such as 'ch.8'; story_from is the integer rank"
                )
            story_from = item.get("story_from")
            if story_from is not None and (
                not isinstance(story_from, int) or isinstance(story_from, bool)
            ):
                errors.append(
                    f"operation {operation.operation_id} set_properties[{index}].story_from "
                    "must be an integer"
                )
        return errors

    @staticmethod
    def _temporal_argument_errors(operation) -> list[str]:
        """校验 writer 的叙事章节字段使用单个非空 chapter string，story rank 字段使用规定的整数/十进制 rank 表示。

        Args:
            operation: 候选 ``CorrectionOperation``；例如 chapter 2 关系失效的 ``fact.invalidate``，arguments 含 ``fact_uid``、``valid_until`` 和 ``story_until``。

        Returns:
            有序 ``list[str]``；符合 operation temporal contract 时为空，错用数组或 chapter label 当 story rank 时返回对应错误。

        Example:
            对 ``fact.invalidate`` 参数 ``{"fact_uid": "edge-1", "valid_until": ["ch.2"], "story_until": "ch.2"}``，返回两条错误：``valid_until`` 必须是单个章节字符串，``story_until`` 必须是十进制 rank 字符串（如 ``"23000001"``）。
        """
        errors: list[str] = []
        chapter_string_fields = {
            "event.update": ("valid_from",),
            "edge.set_time": ("valid_from", "revealed_at"),
            "fact.add": ("valid_from", "valid_until", "revealed_at"),
            "fact.invalidate": ("valid_until",),
        }
        for name in chapter_string_fields.get(operation.op, ()):
            value = operation.arguments.get(name)
            if value is not None and (not isinstance(value, str) or not value):
                errors.append(
                    f"operation {operation.operation_id} {name} must be a non-empty "
                    "chapter string such as 'ch.28', not an array"
                )
        if operation.op == "event.update":
            valid_until = operation.arguments.get("valid_until")
            if valid_until is not None and not isinstance(valid_until, str):
                errors.append(
                    f"operation {operation.operation_id} valid_until must be a chapter string"
                )
        if operation.op == "edge.set_time":
            story_from = operation.arguments.get("story_from")
            if story_from is not None and (
                not isinstance(story_from, int) or isinstance(story_from, bool)
            ):
                errors.append(
                    f"operation {operation.operation_id} story_from must be an integer"
                )
        if operation.op == "entity.invalidate":
            story_until = operation.arguments.get("story_until")
            if not isinstance(story_until, str) or not story_until.isdecimal():
                errors.append(
                    f"operation {operation.operation_id} story_until must be a non-empty "
                    "decimal story-rank string such as '23000001', not a chapter"
                )
        if operation.op == "property.set_story":
            errors.extend(MemoryPatchValidator._property_story_errors(operation))
        return errors

    @staticmethod
    def _property_story_errors(operation) -> list[str]:
        """Validate exact property selectors and replacement ranks before approval."""
        args = operation.arguments
        prefix = f"operation {operation.operation_id}"
        errors = []
        if not args.get("version_uid") and args.get("version") is None and args.get("expected_story_from") is None:
            errors.append(f"{prefix} requires version_uid, version or expected_story_from")
        for name in ("version_uid", "previous_version_uid"):
            if name in args and (not isinstance(args[name], str) or not args[name].strip()):
                errors.append(f"{prefix} {name} must be a non-empty string")
        if args.get("story_from") is None and args.get("story_until") is None:
            errors.append(f"{prefix} requires story_from or story_until")
        for name, minimum in (("version", 1), ("previous_version", 1),
                              ("expected_story_from", 0), ("story_from", 0)):
            value = args.get(name)
            if value is not None and (type(value) is not int or value < minimum):
                errors.append(f"{prefix} {name} must be an integer >= {minimum}")
        end = args.get("story_until")
        if end is not None and not (
            (type(end) is int and end >= 0)
            or (isinstance(end, str) and (not end or end.isdecimal()))
        ):
            errors.append(f"{prefix} story_until must be a non-negative story rank or an empty string")
        return errors

    @staticmethod
    def _alias_argument_errors(operation) -> list[str]:
        """验证 ``alias.set`` 指向一个已存在 alias 并提供非空新名称；新增 alias 应走 entity.update。

        Args:
            operation: 候选 ``CorrectionOperation``；例如 ``op="alias.set"``，arguments 含 ``old_name`` 与 ``new_name``。

        Returns:
            有序 ``list[str]``；非 alias.set operation 或两个名称均有效时为空；缺项/空值会为相应字段生成错误。

        Example:
            把“新发现别名 林弦”错误表示为 ``alias.set`` 且 ``old_name=""`` 时，返回 old_name 错误并提示使用 ``entity.update(add_aliases)``；因为林弦是新增别名而非旧名称重命名。
        """
        if operation.op != "alias.set":
            return []
        errors: list[str] = []
        for name in ("old_name", "new_name"):
            value = operation.arguments.get(name)
            if not isinstance(value, str) or not value:
                errors.append(
                    f"operation {operation.operation_id} {name} must name an existing "
                    "alias and its non-empty replacement; use entity.update(add_aliases) "
                    "to add a new alias"
                )
        return errors

    @classmethod
    def _argument_errors(cls, operation) -> list[str]:
        """统一组合 writer 参数签名、嵌套属性、时间和 alias 验证；``projection.remove`` 还禁止携带替换记录。

        Args:
            operation: 待验证 ``CorrectionOperation``；例如在第 1 章删除旧 extract 投影的 ``projection.remove``。

        Returns:
            有序 ``list[str]``；operation 所有参数满足 writer contract 时为空。

        Example:
            ``CorrectionOperation(operation_id="remove-old", op="projection.remove", origin_chapter=1, effective_chapter=1, replacement_records=({"_type": "EntityCreated", "uid": "wrong-uid"},))`` 返回 ``["operation remove-old projection.remove cannot carry replacement_records; use projection.replace or attach replacements to the graph operation"]``；替换记录必须改用 projection.replace 或随 graph mutation 写入。
        """
        if operation.op == "projection.remove" and operation.replacement_records:
            return [
                f"operation {operation.operation_id} projection.remove cannot carry "
                "replacement_records; use projection.replace or attach replacements to "
                "the graph operation"
            ]
        spec = memory_operation_spec(operation.op)
        if spec is None or spec.writer_method is None:
            return []
        errors = cls._writer_signature_errors(operation, spec)
        errors.extend(cls._set_properties_errors(operation))
        errors.extend(cls._temporal_argument_errors(operation))
        errors.extend(cls._alias_argument_errors(operation))
        return errors

    @classmethod
    def _declared_effect_errors(cls, operation) -> list[str]:
        """校验 before/after 审计声明与实际 writer arguments 一致；operation 不能声称改变 writer 不支持或 arguments 未提供的字段。

        Args:
            operation: 带 ``before``/``after``/arguments 的 ``CorrectionOperation``；例如第 1 章 entity.set_name 声称 name 从“林玄”变成“林弦”。

        Returns:
            ``list[str]``；声明字段都可由 operation 实现时为空，冲突会指明不支持或缺失的字段。

        Example:
            若 operation.after 声明 ``{"name": "林弦"}``，但 arguments 只有 ``{"uid": "wrong-uid"}``，返回错误指出 ``name`` 虽声明改变却不在实际 arguments 中；修订前需把 ``name="林弦"`` 传给 writer。
        """

        spec = memory_operation_spec(operation.op)
        supported = spec.declared_effect_fields if spec is not None else frozenset()
        if not supported or not operation.after:
            return []
        before = dict(operation.before)
        after = dict(operation.after)
        changed = {
            field for field, value in after.items()
            if field in before and before[field] != value
        }
        errors = []
        impossible = sorted(changed - supported)
        if impossible:
            errors.append(
                f"operation {operation.operation_id} declares changed fields that "
                f"{operation.op} cannot mutate: {impossible}"
            )
        missing = sorted(
            field for field in changed & supported
            if field not in operation.arguments
        )
        if missing:
            errors.append(
                f"operation {operation.operation_id} declares changed fields missing "
                f"from arguments for {operation.op}: {missing}"
            )
        return errors

    @staticmethod
    def _replacement_effect_errors(operation) -> list[str]:
        """确保 entity.update 新增的 alias 同时出现在显式 ``EntityUpdated`` replacement projection 中，避免 Graph 已改而 effective extract 未更新。

        Args:
            operation: entity.update correction operation；例如向 ``wrong-uid`` 新增 alias ``"林弦"`` 并附带 replacement records。

        Returns:
            ``list[str]``；replacement record 覆盖所有请求 alias 时为空，否则列出未投影的 alias。

        Example:
            arguments 的 ``add_aliases`` 为 ``["林弦"]``，但 replacement ``EntityUpdated.added_aliases`` 为空时返回一条包含 ``["林弦"]`` 的错误；可以补全 replacement record，或省略 replacement 让 executor 投影 Writer 返回记录。
        """

        if operation.op != "entity.update" or not operation.replacement_records:
            return []
        requested_aliases = {
            str(item.get("name") if isinstance(item, dict) else item)
            for item in (operation.arguments.get("add_aliases") or ())
            if str(item.get("name") if isinstance(item, dict) else item)
        }
        if not requested_aliases:
            return []
        projected_aliases = set()
        for replacement in operation.replacement_records:
            if replacement.get("_type") != "EntityUpdated":
                continue
            for item in replacement.get("added_aliases") or ():
                name = item.get("name") if isinstance(item, dict) else item
                if name:
                    projected_aliases.add(str(name))
        missing = sorted(requested_aliases - projected_aliases)
        if not missing:
            return []
        return [
            f"operation {operation.operation_id} entity.update(add_aliases) has "
            f"replacement_records missing EntityUpdated.added_aliases: {missing}; "
            "omit replacement_records to auto-project the Writer's exact EntityUpdated record"
        ]

    def _known_changes(self) -> dict[str, StoredChange]:
        """读取请求章节中当前生效的 extract envelopes。

        Fresh mutations must address the folded effective view.  In particular,
        a raw change that was replaced by an earlier committed correction is no
        longer a legal target for a new patch.  The immutable/raw view is kept
        separate in :meth:`_raw_changes` for history and cross-chapter fact
        invalidation only.

        Returns:
            ``dict[str, StoredChange]`` keyed by raw IDs that are still effective
            or synthetic IDs emitted by committed corrections.

        Example:
            对允许 chapters ``(1, 2)`` 的 ``novel-a`` 请求，返回映射包含第 1 章 raw ``EntityCreated(uid="wrong-uid", name="林玄")``；若 ledger 有 ``move-reveal`` 在第 2 章的替换项，其键为 ``correction_id:move-reveal:0``、chapter 为 ``2``。未授权章节不会进入结果。
        """
        available = set(self.workspace.extracts.list_extracts())
        return {
            item.change_id: item
            for chapter in self.request.allowed_chapters
            if chapter in available
            for item in self.workspace.corrections.effective_stored(
                chapter,
                self.workspace.extracts,
                novel_id=self.request.novel_id,
            )
        }

    def _raw_changes(self) -> dict[str, StoredChange]:
        """Return immutable raw envelopes for history-only validation.

        This method must not be used for ordinary target resolution.  A raw ID
        can be present here while being absent from ``_known_changes`` because
        a committed correction has already superseded it.
        """
        return {
            item.change_id: item
            for chapter in self.workspace.extracts.list_extracts()
            if chapter in self.request.allowed_chapters
            for item in self.workspace.extracts.read_stored(chapter)
        }

    @staticmethod
    def _uids_in(value, *, key="") -> set[str]:
        """收集语义目标 UID，排除整图核验快照和物理版本身份。

        递归读取 ``uid`` 和以 ``_uid`` 结尾的字段，不解析普通文本。
        ``graph_projection`` 是整图回执，不代表修订范围，始终跳过。

        Args:
            value: 嵌套 mapping/list/tuple/string；例如第 1 章事件 payload ``{"uid": "wrong-uid", "participants": [{"entity_uid": "林弦-uid"}], "note": "chapter 1"}``。
            key: 当 value 本身为字符串时，它所对应的父 key；递归内部通常由方法传入。

        Returns:
            ``set[str]``；上例得到 ``{"wrong-uid", "林弦-uid"}``。

        Example:
            ``MemoryPatchValidator._uids_in({"uid": "wrong-uid", "participants": [{"entity_uid": "林弦-uid"}], "note": "chapter 1"})`` 返回两个 UID，不包含 ``"chapter 1"``。
        """
        # Extraction receipts carry a full verification snapshot. Its unrelated
        # cells and physical version sidecars are evidence, not correction targets.
        if key == "graph_projection":
            return set()
        result = set()
        if isinstance(value, dict):
            for child_key, child in value.items():
                result.update(MemoryPatchValidator._uids_in(child, key=str(child_key)))
        elif isinstance(value, (list, tuple)):
            for child in value:
                result.update(MemoryPatchValidator._uids_in(child, key=key))
        elif (
            isinstance(value, str)
            and value
            and (key == "uid" or key.endswith("_uid"))
            and key != "version_uid"
            and not key.endswith(("_version_uid", "end_reveal_source_uid"))
            and key != "source_fact_uid"
        ):
            result.add(value)
        return result

    def _operation_scope(self, operation, known) -> tuple[set[str], set[int]]:
        """计算 correction operation 触及的实体/属性 UID 和章节集合，供 request scope expansion 判断。

        Args:
            operation: 有 target、arguments、replacement records 和 chapter 字段的 ``CorrectionOperation``；例如第 1 章 property reveal 移到第 2 章的 operation。
            known: change ID 到 ``StoredChange`` 的 mapping；例如含 ``change-1`` 对应的 raw ``EntityCreated(uid="wrong-uid")``。

        Returns:
            ``tuple[set[str], set[int]]``，依次为全部受影响 UID 与 origin/effective/reveal chapters。

        Example:
            对目标 ``property-1``、arguments 内 ``uid="wrong-uid"``、origin/effective/reveal 为 ``1/2/2`` 的 reveal operation，返回 ``({"wrong-uid", "property-1"}, {1, 2})``，因此 request 必须授权两个 UID 与两个章节。
        """
        uids = set()
        if operation.target_uid:
            uids.add(operation.target_uid)
        uids.update(self._uids_in(dict(operation.arguments)))
        uids.update(self._uids_in([dict(item) for item in operation.replacement_records]))
        for change_id in operation.target_change_ids:
            if change_id in known:
                uids.update(self._uids_in(dict(known[change_id].payload)))
        chapters = {operation.origin_chapter, operation.effective_chapter}
        if operation.reveal_chapter is not None:
            chapters.add(operation.reveal_chapter)
        return uids, chapters

    @staticmethod
    def _introduced_property_uids(stored_change) -> set[str]:
        """从一条 stored extract change 中收集它创建/新增的 property slot UID。

        Args:
            stored_change: ``StoredChange``；例如第 1 章 raw ``EntityUpdated(uid="wrong-uid")``，payload 的 ``added_properties`` 含 ``property-1``。

        Returns:
            ``set[str]``；只包含 payload ``added_properties``/``properties`` 中明确的 property_uid。

        Example:
            对 payload ``{"uid": "wrong-uid", "added_properties": [{"key": "姓名", "property_uid": "property-1"}]}`` 的 stored change，返回 ``{"property-1"}``；移除 projection 时 validator 可据此发现 Graph 中该 slot 是否仍未处理。
        """
        payload = dict(stored_change.payload)
        introduced = set()
        for item in (
            *(payload.get("added_properties") or ()),
            *(payload.get("properties") or ()),
        ):
            if isinstance(item, dict) and item.get("property_uid"):
                introduced.add(str(item["property_uid"]))
        return introduced

    @staticmethod
    def _property_owner_uids(known) -> dict[str, set[str]]:
        """根据 raw/effective changes 建立 property slot UID 到其 entity UID owner 的反向索引。

        Args:
            known: change ID 到 ``StoredChange`` 的映射；例如第 1 章记录的 payload 含 ``uid="wrong-uid"`` 与 property ``property-1``。

        Returns:
            ``dict[str, set[str]]``；key 为 property UID，value 为拥有该 slot 的 entity UID 集合。

        Example:
            ``known`` 中 ``EntityUpdated`` payload 把 ``property-1`` 列在 ``wrong-uid`` 的 ``added_properties`` 后，返回 ``{"property-1": {"wrong-uid"}}``，供属性 operation 检查 owner scope。
        """
        owners: dict[str, set[str]] = {}
        for stored_change in known.values():
            payload = dict(stored_change.payload)
            owner_uid = payload.get("uid")
            if not owner_uid:
                continue
            for item in (
                *(payload.get("added_properties") or ()),
                *(payload.get("properties") or ()),
            ):
                if not isinstance(item, dict) or not item.get("property_uid"):
                    continue
                owners.setdefault(str(item["property_uid"]), set()).add(
                    str(owner_uid)
                )
        return owners

    def _patch_contract_errors(self, patch: MemoryPatch) -> list[str]:
        """检查 patch 与 request 的 novel/correction kind/digest 绑定、affected layers、Wiki replacement 和 evidence bundle 合同。

        Args:
            patch: 候选 ``MemoryPatch``；例如 novel-a 的 later_reveal patch，包含 Graph operation、EvidenceBundle 和 request digest。

        Returns:
            按检查顺序排列的 ``list[str]``；所有 patch-level 条件满足时为空。

        Example:
            request 只声明 ``affected_layers=("workspace",)``，而 patch 带 Graph ``property.set_reveal`` operation 时，返回 ``["patch includes graph changes outside request affected_layers"]``；validator 不会把越权内容变成 ready preview。
        """
        errors: list[str] = []
        if patch.novel_id != self.request.novel_id:
            errors.append("patch novel_id does not match request")
        if patch.reason_kind != self.request.correction_type:
            errors.append("patch reason_kind does not match request")
        if patch.request_digest != request_digest(self.request):
            errors.append("patch request_digest does not match request")
        if patch.wiki_patches and "wiki" not in self.request.affected_layers:
            errors.append("patch includes wiki changes outside request affected_layers")
        graph_ops = {
            operation.op
            for operation in patch.operations
            if not operation.op.startswith("projection.")
        }
        if graph_ops and "graph" not in self.request.affected_layers:
            errors.append("patch includes graph changes outside request affected_layers")
        text_patches = [item for item in patch.wiki_patches if "kind" not in item]
        wiki_errors = self._wiki_patch_errors(text_patches)
        wiki_errors.extend(self._structured_wiki_errors(patch))
        errors.extend(wiki_errors)
        if text_patches and not wiki_errors and "wiki" in self.request.affected_layers:
            try:
                self.workspace.memory.plan_text_patches(text_patches)
            except (ValueError, KeyError) as error:
                errors.append(f"Wiki patch cannot apply: {error}")
        errors.extend(self._evidence_errors(patch))
        return errors

    def _structured_wiki_errors(self, patch: MemoryPatch) -> list[str]:
        """Check authorized chapter attribution, item shape and current revision."""
        errors = []
        for item in patch.wiki_patches:
            if "kind" not in item:
                continue
            try:
                change = self.workspace.wiki_repair.normalize_change(item)
                chapter = item.get("chapter")
                if type(chapter) is not int or chapter not in self.request.allowed_chapters:
                    raise ValueError("structured Wiki correction requires an authorized chapter")
                world = item.get("world_id") or self.request.primary_world_id
                if world not in self.request.writable_worlds:
                    raise ValueError(f"structured Wiki correction is outside writable world {world!r}")
                kind = change.kind.removesuffix("_update")
                existing = self.workspace.wiki_repair.read(kind, change.item_id)
                if change.expected_revision != existing["revision"]:
                    raise ValueError(f"stale Wiki revision for {kind}:{change.item_id}")
                touched = self._wiki_changed_chapters(change, existing)
                outside = touched - set(self.request.allowed_chapters)
                if outside:
                    raise ValueError(f"structured Wiki correction touches chapters outside scope: {sorted(outside)}")
            except (ValueError, TypeError, KeyError, FileNotFoundError) as error:
                errors.append(f"Wiki patch cannot apply: {error}")
        return errors

    @staticmethod
    def _wiki_changed_chapters(change, existing) -> set[int]:
        """Return historical chapters whose attribution would change."""
        if change.replace_beats is not None:
            old = Counter(json.dumps(beat, sort_keys=True) for beat in existing["beats"])
            new = Counter(json.dumps(asdict(beat), sort_keys=True) for beat in change.replace_beats)
            return {
                chapter
                for encoded in (old - new) + (new - old)
                for chapter in (json.loads(encoded)["chapter"], json.loads(encoded)["added_at"])
                if type(chapter) is int and chapter > 0
            }
        if change.kind == "foreshadow_update":
            return {
                chapter
                for field in ("planted_chapter", "paid_chapter", "abandoned_chapter")
                if field in change.fields and change.fields[field] != existing.get(field)
                for chapter in (existing.get(field), change.fields[field])
                if type(chapter) is int and chapter > 0
            }
        return set()

    @staticmethod
    def _wiki_patch_errors(patches) -> list[str]:
        """校验 Wiki patch 仅使用受支持字段，且 digest 为 64 位小写 SHA-256、old/new text 长度不超过限制。

        Args:
            patch: 含 Wiki replacements 的 ``MemoryPatch``；例如将 ``novel-a`` memory Wiki 中错误片段替换为确认后的姓名。

        Returns:
            ``list[str]``；每个非法 patch 按 index 生成明确错误；valid replacements 返回空列表。

        Example:
            若第 0 项 ``before_digest="ABC"``、``old_text=""``、``new_text`` 长于 8000 字符，返回三条错误，分别要求 lowercase SHA-256、1..8000 字符 old_text、最多 8000 字符 new_text。
        """
        errors: list[str] = []
        for index, item in enumerate(patches):
            if set(item) - {"entry_id", "before_digest", "old_text", "new_text"}:
                errors.append(f"wiki patch {index} contains unsupported fields")
            if "entry_id" in item and (not isinstance(item["entry_id"], str) or not item["entry_id"]):
                errors.append(f"wiki patch {index} requires a registered entry_id")
            before_digest = str(item.get("before_digest", "")).removeprefix("sha256:")
            old_text = item.get("old_text")
            new_text = item.get("new_text")
            if len(before_digest) != 64 or any(
                char not in "0123456789abcdef" for char in before_digest
            ):
                errors.append(f"wiki patch {index} requires a lowercase sha256 digest")
            if not isinstance(old_text, str) or not old_text or len(old_text) > 8000:
                errors.append(f"wiki patch {index} old_text must contain 1..8000 chars")
            if not isinstance(new_text, str) or len(new_text) > 8000:
                errors.append(f"wiki patch {index} new_text must contain at most 8000 chars")
        return errors

    def _evidence_errors(self, patch: MemoryPatch) -> list[str]:
        """确认 patch 携带 request-bound、未截断且至少包含一条 active prose/user evidence 的 bounded EvidenceBundle。

        Args:
            patch: 携带 evidence bundle 的 ``MemoryPatch``；例如请求把第 1 章 raw entity 名称“林玄”修正为“林弦”。

        Returns:
            ``list[str]``；bundle 满足 novel/digest/active evidence/完整性条件时为空。

        Example:
            ``patch.evidence_bundle is None`` 时返回 ``["patch requires a bounded EvidenceBundle"]``；若 bundle novel 是 ``novel-b`` 而 request 为 ``novel-a``，返回 novel mismatch 错误，即使文本内容看似相关也不会接受。
        """
        bundle = patch.evidence_bundle
        if bundle is None:
            return ["patch requires a bounded EvidenceBundle"]
        errors: list[str] = []
        if bundle.novel_id != self.request.novel_id:
            errors.append("evidence bundle novel_id does not match request")
        if bundle.request_digest != patch.request_digest:
            errors.append("evidence bundle is not bound to this request")
        authoritative = {"prose", "user_instruction"}
        if not any(
            ref.status == "active" and ref.source_kind in authoritative
            for ref in bundle.prose_refs
        ):
            errors.append("evidence bundle requires active prose or user evidence")
        if bundle.truncated:
            errors.append(
                "evidence bundle is truncated; narrow scope or gather targeted evidence"
            )
        return errors

    def _raw_change_ids(self) -> set[str]:
        """读取请求允许章节中的 immutable raw extract change IDs，供 replacement 与 invalidation 校验区别 raw 记录和 correction projection。

        Returns:
            ``set[str]``；每项是 authorized chapter raw extract 中的稳定 change ID；不包含 correction ledger 合成的 effective IDs。

        Example:
            request 只允许 chapter ``1`` 时，返回集合来自 ``workspace.extracts.read_stored(1)`` 的全部 ``change_id``；chapter 2 的 reveal projection 不会被当作 raw ID 混入集合。
        """
        return set(self._raw_changes())

    def _replacement_errors(
        self,
        operation,
        known,
        raw_change_ids: set[str],
        targeted_change_ids: set[str],
    ) -> list[str]:
        """Validate explicit projections against the current effective target.

        Args:
            operation: 带 replacement records 的 ``CorrectionOperation``；例如第 1 章 ``entity.set_name`` 的 effective replacement。
            known: request scope 内可定位的 stored changes。
            raw_change_ids: Raw IDs retained for the history-only diagnostic
                below.  It is deliberately not used to resolve fresh targets.
            targeted_change_ids: All patch target IDs, retained for the error
                message contract; the operation's own targets decide ownership.

        Returns:
            有序 ``list[str]``；records 合法且已有记录被显式 target 时为空。

        Example:
            ``EntityCreated(uid="wrong-uid", name="林弦")`` 的 replacement 若与 origin chapter 已有 raw EntityCreated 重复，而 patch 未 target 该记录，返回错误并列出应 target 的 change ID；这阻止追加第二份同 UID effective record。
        """
        errors: list[str] = []
        if operation.target_change_ids and operation.replacement_records and (
            len(operation.target_change_ids) != len(operation.replacement_records)
        ):
            errors.append(
                f"operation {operation.operation_id} must provide exactly one "
                "replacement record per target_change_id"
            )
        for replacement_index, replacement in enumerate(
            operation.replacement_records
        ):
            try:
                deserialize_change_record(dict(replacement))
            except (TypeError, ValueError) as exc:
                errors.append(
                    f"operation {operation.operation_id} replacement_records"
                    f"[{replacement_index}] is not a valid ChangeRecord: {exc}"
                )
            replacement_type = str(replacement.get("_type") or "")
            replacement_uid = str(
                replacement.get("uid")
                or replacement.get("entity_uid")
                or replacement.get("fact_uid")
                or ""
            )
            matching_changes = {
                change_id
                for change_id, stored in known.items()
                if stored.chapter == operation.origin_chapter
                and str(stored.payload.get("_type") or "") == replacement_type
                and self._payload_uid(stored.payload) == replacement_uid
            }
            if matching_changes and not (
                matching_changes & set(operation.target_change_ids)
            ):
                errors.append(
                    f"operation {operation.operation_id} replacement_records"
                    f"[{replacement_index}] duplicates an existing effective record; "
                    f"target one of its change IDs: {sorted(matching_changes)}"
                )
            errors.extend(
                self._replacement_identity_errors(
                    operation,
                    replacement,
                    replacement_index,
                    known,
                )
            )
            errors.extend(
                self._replacement_temporal_errors(
                    operation,
                    replacement,
                    replacement_index,
                )
            )
        return errors

    @staticmethod
    def _payload_uid(payload: dict) -> str:
        """Return the stable top-level identity carried by a change payload."""
        return str(
            payload.get("uid")
            or payload.get("entity_uid")
            or payload.get("fact_uid")
            or ""
        )

    @staticmethod
    def _local_world_id(value: object, novel_id: str) -> str:
        """Normalize a stored ``novel::world`` identity to its local world."""
        text = str(value or "")
        prefix = f"{novel_id}::"
        return text[len(prefix):] if text.startswith(prefix) else text

    @staticmethod
    def _temporal_equal(field: str, left: object, right: object) -> bool:
        """Compare rank/chapter values without treating formatting as a change."""
        if field in {"story_from", "story_until", "story_rank"}:
            if left in (None, "") or right in (None, ""):
                return left in (None, "") and right in (None, "")
            try:
                return int(left) == int(right)
            except (TypeError, ValueError):
                return str(left) == str(right)
        if field == "revealed_at":
            left_values = left if isinstance(left, (list, tuple)) else [left]
            right_values = right if isinstance(right, (list, tuple)) else [right]
            try:
                left_values = [normalize_chapter(str(value)) for value in left_values]
                right_values = [normalize_chapter(str(value)) for value in right_values]
            except (TypeError, ValueError):
                return list(left_values) == list(right_values)
            return left_values == right_values
        if field in {"valid_from", "valid_until"}:
            if left in (None, "") and right in (None, ""):
                return True
            try:
                return normalize_chapter(str(left or "")) == normalize_chapter(
                    str(right or "")
                )
            except (TypeError, ValueError):
                return str(left or "") == str(right or "")
        return left == right

    def _replacement_identity_errors(
        self, operation, replacement: dict, replacement_index: int, known
    ) -> list[str]:
        """Check novel/world and target identity for one explicit projection."""
        prefix = (
            f"operation {operation.operation_id} replacement_records"
            f"[{replacement_index}]"
        )
        errors: list[str] = []
        replacement_novel = replacement.get("novel_id")
        if replacement_novel and str(replacement_novel) != self.request.novel_id:
            errors.append(f"{prefix} novel_id does not match request")
        replacement_world = self._local_world_id(
            replacement.get("world_id"), self.request.novel_id
        )
        if replacement_world and replacement_world not in self.request.active_world_ids:
            errors.append(f"{prefix} uses inactive world {replacement_world}")
        selected_world = operation.world_id or self.request.primary_world_id
        if replacement_world and replacement_world != selected_world:
            errors.append(
                f"{prefix} world_id {replacement_world!r} does not match operation "
                f"world {selected_world!r}"
            )

        target_ids = tuple(operation.target_change_ids)
        if not target_ids:
            return errors
        replacement_uid = self._payload_uid(replacement)
        target_payloads = [
            known[change_id].payload
            for change_id in target_ids
            if change_id in known
        ]
        if target_payloads:
            compatible = any(
                str(target.get("_type") or "")
                == str(replacement.get("_type") or "")
                and (
                    not replacement_uid
                    or self._payload_uid(target) == replacement_uid
                )
                for target in target_payloads
            )
            if not compatible:
                errors.append(
                    f"{prefix} identity does not match its effective target "
                    f"{list(target_ids)}"
                )
            target_worlds = {
                self._local_world_id(target.get("world_id"), self.request.novel_id)
                for target in target_payloads
                if target.get("world_id")
            }
            if target_worlds and selected_world not in target_worlds:
                errors.append(
                    f"operation {operation.operation_id} world {selected_world!r} "
                    f"does not match effective target worlds {sorted(target_worlds)}"
                )
        return errors

    def _replacement_temporal_errors(
        self, operation, replacement: dict, replacement_index: int
    ) -> list[str]:
        """Ensure explicit records contain every requested temporal result."""
        prefix = (
            f"operation {operation.operation_id} replacement_records"
            f"[{replacement_index}]"
        )
        expected: dict[str, object] = {}
        if operation.op in {"entity.set_story", "event.update", "edge.set_story"}:
            expected.update({
                key: operation.arguments[key]
                for key in ("story_from", "story_until")
                if key in operation.arguments and operation.arguments[key] is not None
            })
        if operation.op in {"event.update", "edge.set_time"}:
            expected.update({
                key: operation.arguments[key]
                for key in ("valid_from", "valid_until")
                if key in operation.arguments and operation.arguments[key] is not None
            })
        if operation.op in {"entity.invalidate", "fact.invalidate"}:
            expected.update({
                key: operation.arguments[key]
                for key in ("story_until", "valid_until")
                if key in operation.arguments and operation.arguments[key] is not None
            })
        if operation.op == "edge.set_time" and operation.arguments.get("revealed_at"):
            expected["revealed_at"] = [operation.arguments["revealed_at"]]
        if not expected and operation.op not in {"property.set_reveal", "property.set_story"}:
            return []

        errors: list[str] = []
        if operation.op in {"property.set_reveal", "property.set_story"}:
            property_uid = str(
                operation.arguments.get("property_uid") or operation.target_uid
            )
            items = [
                item for item in self._property_items_in_payload(replacement)
                if str(item.get("property_uid") or "") == property_uid
            ]
            version_uid = operation.arguments.get("version_uid")
            if version_uid:
                items = [item for item in items if item.get("version_uid") == version_uid]
            if not items:
                return [f"{prefix} is missing the selected version of property {property_uid!r}"]
            if operation.op == "property.set_reveal":
                reveal_at = operation.arguments.get("reveal_at")
                if reveal_at is not None and not any(
                    self._temporal_equal(
                        "valid_from", item.get("valid_from"), reveal_at
                    )
                    for item in items
                ):
                    errors.append(
                        f"{prefix} property reveal does not match reveal_at"
                    )
                story_from = operation.arguments.get("story_from")
                if story_from is not None and not any(
                    self._temporal_equal("story_from", item.get("story_from"), story_from)
                    for item in items
                ):
                    errors.append(
                        f"{prefix} property story_from does not match selector"
                    )
                return errors
            version = operation.arguments.get("version")
            expected_start = operation.arguments.get("story_from")
            if expected_start is None:
                expected_start = operation.arguments.get("expected_story_from")
            matching = [
                item for item in items
                if (version is None or item.get("version") == version)
                and (
                    expected_start is None
                    or self._temporal_equal(
                        "story_from", item.get("story_from"), expected_start
                    )
                )
            ]
            if not matching:
                return [f"{prefix} property version does not match selector"]
            for field in ("story_from", "story_until"):
                if field in operation.arguments and operation.arguments[field] is not None:
                    if not any(
                        self._temporal_equal(
                            field, item.get(field), operation.arguments[field]
                        )
                        for item in matching
                    ):
                        errors.append(
                            f"{prefix} property {field} does not match arguments"
                        )
            return errors

        for field, expected_value in expected.items():
            if field not in replacement or not self._temporal_equal(
                field, replacement.get(field), expected_value
            ):
                errors.append(
                    f"{prefix} {field} does not match operation arguments"
                )
        return errors

    @staticmethod
    def _property_items_in_payload(payload: dict):
        """Yield nested property projection items from a serialized change."""
        for field_name in ("properties", "added_properties", "invalidated_properties"):
            for item in payload.get(field_name) or ():
                if isinstance(item, dict):
                    yield item

    @staticmethod
    def _target_change_errors(operation, known, raw_known=None) -> list[str]:
        """验证 operation 声明的 target change IDs 在授权 evidence 中存在，并且均位于 operation.origin_chapter。

        Args:
            operation: 带 ``target_change_ids`` 的 correction operation；例如 chapter 1 name correction 指向旧 extract change。
            known: 可寻址的 change ID 到 StoredChange 映射；例如 ``{"raw-change-1": stored_change}``，其中 chapter 为 ``1``。

        Returns:
            ``list[str]``；targets 存在且 origin 匹配时为空。

        Example:
            operation ``target_change_ids=("missing-change",)`` 且 origin chapter 为 ``1`` 时，返回 ``operation rename targets unknown changes: ['missing-change']``；它不会猜测应替换哪条 raw extract。
        """
        errors: list[str] = []
        missing_ids = set(operation.target_change_ids) - set(known)
        if (
            operation.op == "fact.invalidate"
            and operation.effective_chapter != operation.origin_chapter
            and raw_known is not None
        ):
            # The dedicated fact-invalidation validator reports the historical
            # raw-target violation.  Do not obscure it with a generic
            # "unknown effective target" diagnostic.
            missing_ids -= set(raw_known)
        missing = sorted(missing_ids)
        if missing:
            errors.append(
                f"operation {operation.operation_id} targets unknown changes: {missing}"
            )
        target_chapters = {
            known[change_id].chapter
            for change_id in operation.target_change_ids
            if change_id in known
        }
        if (
            operation.op == "fact.invalidate"
            and operation.effective_chapter != operation.origin_chapter
            and raw_known is not None
        ):
            target_chapters.update(
                raw_known[change_id].chapter
                for change_id in operation.target_change_ids
                if change_id in raw_known
            )
        if target_chapters and target_chapters != {operation.origin_chapter}:
            errors.append(
                f"operation {operation.operation_id} origin_chapter must match "
                f"target changes in chapters {sorted(target_chapters)}"
            )
        return errors

    @staticmethod
    def _fact_invalidation_errors(operation, known, raw_change_ids: set[str]) -> list[str]:
        """验证跨章节 fact invalidation 保留 raw EdgeCreated 历史：origin 指向原边章节，关闭章节由 effective_chapter/valid_until 表示，不能 target raw change 进行删除。

        Args:
            operation: 候选 ``fact.invalidate``；例如 chapter 1 创建、chapter 2 失效的 ``edge-1``。
            known: raw/effective change 映射；例如 raw ``EdgeCreated(uid="edge-1")`` 存于 chapter 1。
            raw_change_ids: immutable raw extract change ID 集合；标明该 EdgeCreated 是原始证据。

        Returns:
            ``list[str]``；origin、target 及跨章历史规则均满足时为空。

        Example:
            当 ``origin_chapter=1``、``effective_chapter=2``、``target_change_ids=()`` 且 arguments 为 ``{"fact_uid": "edge-1", "valid_until": "ch.2", "story_until": "2000000"}`` 时通过；若把 raw EdgeCreated ID 填进 target_change_ids，则返回跨章 invalidation 不得 target raw edge 的错误，避免 chapter 1 历史被删除。
        """
        if operation.op != "fact.invalidate":
            return []
        errors: list[str] = []
        fact_uid = str(
            operation.arguments.get("fact_uid") or operation.target_uid or ""
        )
        raw_edge_chapters = {
            stored.chapter
            for change_id, stored in known.items()
            if change_id in raw_change_ids
            and stored.payload.get("_type") == "EdgeCreated"
            and str(stored.payload.get("uid") or "") == fact_uid
        }
        if raw_edge_chapters and operation.origin_chapter not in raw_edge_chapters:
            errors.append(
                f"operation {operation.operation_id} fact.invalidate origin_chapter "
                f"must match the raw EdgeCreated chapter {sorted(raw_edge_chapters)}; "
                "put the closing chapter in effective_chapter/valid_until"
            )
        if (
            operation.effective_chapter != operation.origin_chapter
            and operation.target_change_ids
        ):
            errors.append(
                f"operation {operation.operation_id} cross-chapter fact.invalidate "
                "must not target the raw EdgeCreated change: keep target_change_ids "
                "empty so the historical edge remains effective before the closing "
                "chapter; origin_chapter still names the raw edge chapter"
            )
        return errors

    @staticmethod
    def _target_uid_errors(operation) -> list[str]:
        """检查 operation.target_uid 是否与实际 writer arguments 中出现的 UID 一致。

        Args:
            operation: 带 target 与 arguments 的 ``CorrectionOperation``；例如 entity.set_name 的 target_uid 为 ``wrong-uid``。

        Returns:
            ``list[str]``；标识一致或无可比对的 UID 时为空；冲突时返回单条明确错误。

        Example:
            若 target_uid 是 ``wrong-uid``，但 arguments 为 ``{"uid": "property-1", "name": "林弦"}``，返回 ``["operation rename target_uid conflicts with arguments"]``，避免把 property slot 当作实体目标。
        """
        uid_arguments = {
            str(operation.arguments[key])
            for key in ("uid", "entity_uid", "fact_uid", "property_uid")
            if operation.arguments.get(key)
        }
        if (
            operation.target_uid
            and uid_arguments
            and operation.target_uid not in uid_arguments
        ):
            return [f"operation {operation.operation_id} target_uid conflicts with arguments"]
        return []

    def _effective_target_candidates(self, operation, known) -> tuple[str, ...]:
        """Find current effective records that an omitted target would mutate."""
        candidate_uid = str(
            operation.arguments.get("uid")
            or operation.arguments.get("entity_uid")
            or operation.arguments.get("fact_uid")
            or operation.arguments.get("property_uid")
            or operation.target_uid
            or ""
        )
        candidates = []
        slot_uid = str(operation.arguments.get("property_uid") or "")
        for change_id, stored in known.items():
            payload = dict(stored.payload)
            if operation.op.startswith("property.") and slot_uid:
                if any(self._property_items(payload, slot_uid)):
                    candidates.append(change_id)
            elif candidate_uid and self._payload_uid(payload) == candidate_uid:
                candidates.append(change_id)
        return tuple(sorted(candidates))

    def _effective_target_errors(self, operation, known) -> list[str]:
        """Require current effective targets except for creates/graph-only writes."""
        if operation.target_change_ids:
            return []
        spec = memory_operation_spec(operation.op)
        if spec is None:
            return []
        if spec.creates:
            return []
        if operation.op == "fact.invalidate" and (
            operation.effective_chapter != operation.origin_chapter
        ):
            # This operation intentionally keeps the original EdgeCreated in
            # its origin chapter and projects the closing EdgeInvalidated in a
            # later chapter.
            return []
        if (
            operation.op == "entity.update"
            and operation.arguments.get("uid")
            and not set(operation.arguments).intersection({"name", "type"})
            and not operation.replacement_records
        ):
            # Alias/property additions are append-only graph observations.  The
            # Writer emits a new EntityUpdated projection; they do not replace
            # the existing EntityCreated envelope, so no prior change ID is
            # required for this operation family.
            return []
        if operation.op.startswith("projection."):
            return [
                f"operation {operation.operation_id} {operation.op} requires "
                "target_change_ids from the current effective extract"
            ]
        candidates = self._effective_target_candidates(operation, known)
        if candidates:
            return [
                f"operation {operation.operation_id} must target current effective "
                f"change IDs for this mutation: {list(candidates)}"
            ]
        if operation.replacement_records:
            return [
                f"operation {operation.operation_id} explicit replacement_records "
                "require target_change_ids unless the operation creates a record"
            ]
        # No matching projection exists: this is a deliberate graph-only
        # mutation.  The writer still performs the authoritative UID/world
        # lookup inside the same transaction.
        return []

    def _world_errors(self, operation, known) -> list[str]:
        """Check operation and effective target world identity before apply."""
        selected_world = operation.world_id or self.request.primary_world_id
        errors = []
        if self.request.write_world_ids is None and selected_world not in self.request.active_world_ids:
            errors.append(
                f"operation {operation.operation_id} uses inactive world {selected_world}"
            )
        target_worlds = {
            self._local_world_id(known[change_id].payload.get("world_id"), self.request.novel_id)
            for change_id in operation.target_change_ids
            if change_id in known and known[change_id].payload.get("world_id")
        }
        if target_worlds and target_worlds != {selected_world}:
            errors.append(
                f"operation {operation.operation_id} world {selected_world!r} does not "
                f"match effective target worlds {sorted(target_worlds)}"
            )
        if self.request.write_world_ids is not None:
            nested_worlds = self._argument_worlds(operation.arguments)
            if nested_worlds - {selected_world}:
                errors.append(f"operation {operation.operation_id} contains writes to a different world")
        return errors

    @staticmethod
    def _argument_worlds(value) -> set[str]:
        """Collect world selectors embedded in Writer argument objects and arrays."""
        if isinstance(value, Mapping):
            worlds = {str(value["world_id"])} if value.get("world_id") else set()
            for item in value.values():
                worlds.update(MemoryPatchValidator._argument_worlds(item))
            return worlds
        if isinstance(value, (list, tuple)):
            return set().union(*(MemoryPatchValidator._argument_worlds(item) for item in value))
        return set()

    def _property_operation_errors(
        self,
        operation,
        property_owner_uids: dict[str, set[str]],
        known: dict[str, StoredChange],
    ) -> list[str]:
        """校验属性槽 UID、所属实体 UID 和 later_reveal 的当前投影目标。

        Args:
            operation: property correction ``CorrectionOperation``；例如把 ``property-1`` 的姓名 reveal 移到 ``ch.2``。
            property_owner_uids: property UID 到 owning entity UID set 的映射；例如 ``{"property-1": {"wrong-uid"}}``。

        Returns:
            有序 ``list[str]``；slot/owner/reveal target 全部一致时为空，错误时指出错误字段或应 target 的原始 change ID。

        Example:
            对 later_reveal operation，若 ``arguments.property_uid="property-1"``、``arguments.uid="林弦"`` 而 owner map 期望 ``wrong-uid``，返回 owner UID 错误；若 target_change_ids 也没包含 ``name-change-1``，还会要求指向原始 property projection。
        """
        if not operation.op.startswith("property."):
            return []
        errors: list[str] = []
        property_uid = str(operation.arguments.get("property_uid") or "")
        owner_uid = str(operation.arguments.get("uid") or "")
        if operation.target_uid and operation.target_uid != property_uid:
            errors.append(
                f"operation {operation.operation_id} target_uid must be the "
                f"property-slot UID {property_uid!r}, got {operation.target_uid!r}"
            )
        known_owners = property_owner_uids.get(property_uid, set())
        if known_owners and owner_uid not in known_owners:
            errors.append(
                f"operation {operation.operation_id} arguments.uid must be the "
                f"owning entity UID for property {property_uid}; expected one of "
                f"{sorted(known_owners)}, got {owner_uid!r}"
            )
        if operation.op == "property.set_story":
            version_uid = operation.arguments.get("version_uid")
            version = operation.arguments.get("version")
            expected = operation.arguments.get("expected_story_from")
            if operation.target_change_ids and not any(
                (not version_uid or item.get("version_uid") == version_uid)
                and (version is None or item.get("version") == version)
                and (expected is None or item.get("story_from") == expected)
                for change_id in operation.target_change_ids if change_id in known
                for item in self._property_items(known[change_id].payload, property_uid)
            ):
                errors.append(
                    f"operation {operation.operation_id} property.set_story target does not contain "
                    "the requested property version"
                )
            return errors
        if operation.op != "property.set_reveal":
            return errors
        reveal_at = operation.arguments.get("reveal_at")
        if not isinstance(reveal_at, str) or not reveal_at:
            errors.append(
                f"operation {operation.operation_id} reveal_at must be "
                "a non-empty chapter string such as 'ch.23'"
            )
        if (self.request.correction_type == "later_reveal"
                and operation.origin_chapter in self.request.allowed_chapters):
            if any(
                change_id in known
                and property_uid in self._uids_in(known[change_id].payload)
                for change_id in operation.target_change_ids
            ):
                # Approved repairs can replay with a superseded target ID.
                # Fresh writes check the effective target inside the unit of work.
                return errors
            matching_property_changes = {
                stored.change_id
                for stored in self.workspace.corrections.effective_stored(
                    operation.origin_chapter, self.workspace.extracts,
                    novel_id=self.request.novel_id,
                )
                if property_uid in self._uids_in(dict(stored.payload))
            }
            if matching_property_changes and not (
                matching_property_changes & set(operation.target_change_ids)
            ):
                errors.append(
                    f"operation {operation.operation_id} later_reveal must target "
                    "the current effective property projection change ID; choose one of "
                    f"{sorted(matching_property_changes)}"
                )
        return errors

    @staticmethod
    def _property_items(payload: dict, property_uid: str):
        """Yield nested property version mappings for one stable slot UID."""
        for field_name in ("properties", "added_properties", "invalidated_properties"):
            for item in payload.get(field_name) or ():
                if (
                    isinstance(item, dict)
                    and str(item.get("property_uid") or "") == property_uid
                ):
                    yield item

    def _operation_errors(
        self,
        operation,
        known,
        raw_known,
        raw_change_ids: set[str],
        targeted_change_ids: set[str],
        property_owner_uids: dict[str, set[str]],
    ) -> list[str]:
        """对单个 correction operation 执行 writer、审计声明、projection、更改目标、时间历史、UID/world 和 later-reveal 语义校验；不处理 request 的 scope expansion 决策。

        Args:
            operation: 候选 correction operation；例如 ``novel-a`` 第 1 章 property reveal 修订。
            known: scope 内 raw/effective StoredChange 索引。
            raw_change_ids: immutable raw extract IDs；例如姓名属性的原始 change ID。
            targeted_change_ids: 此 patch 全部 operations 已声明 target 的 ID 集合。
            property_owner_uids: 已知 property-slot owner 索引；例如 property-1 属于 wrong-uid。

        Returns:
            按 validator 检查次序排列的 ``list[str]``；合约满足时为空。

        Example:
            later_reveal request 下，若操作把 ``effective_chapter=1`` 但 ``reveal_chapter=2``，若该 operation 的 ID 为 ``move-reveal``，返回 ``later_reveal operation move-reveal must project at reveal_chapter``；本函数只报告，不修正 operation。
        """
        errors: list[str] = []
        if memory_operation_spec(operation.op) is None:
            errors.append(f"unsupported operation: {operation.op}")
        else:
            errors.extend(self._argument_errors(operation))
            errors.extend(self._declared_effect_errors(operation))
            errors.extend(self._replacement_effect_errors(operation))
        errors.extend(
            self._replacement_errors(
                operation, known, raw_change_ids, targeted_change_ids
            )
        )
        errors.extend(self._target_change_errors(operation, known, raw_known))
        try:
            validate_repair_cognition(operation, self.request)
        except ValueError as exc:
            errors.append(str(exc))
        errors.extend(
            self._fact_invalidation_errors(operation, raw_known, raw_change_ids)
        )
        errors.extend(self._effective_target_errors(operation, known))
        errors.extend(self._target_uid_errors(operation))
        errors.extend(
            self._property_operation_errors(operation, property_owner_uids, known)
        )
        errors.extend(self._world_errors(operation, known))
        spec = memory_operation_spec(operation.op)
        shared_update = operation.op == "entity.update" and (
            bool(operation.arguments.get("add_aliases")) or operation.arguments.get("summary") is not None
        )
        if self.request.allow_novel_writes is False and (
            shared_update or spec is not None and spec.scope == MemoryOperationScope.NOVEL
        ):
            errors.append(f"{operation.op} requires novel-wide identity write scope")
        if self.request.correction_type == "later_reveal":
            if operation.reveal_chapter is None:
                errors.append(
                    f"later_reveal operation {operation.operation_id} requires reveal_chapter"
                )
            elif operation.effective_chapter != operation.reveal_chapter:
                errors.append(
                    f"later_reveal operation {operation.operation_id} must project at reveal_chapter"
                )
        if (
            not operation.target_change_ids
            and not operation.target_uid
            and not operation.arguments
        ):
            errors.append(
                f"operation {operation.operation_id} has no target or arguments"
            )
        return errors

    def _projection_errors(self, patch: MemoryPatch, known) -> list[str]:
        """确认 Graph 元数据修订会更新 effective extract projection，且移除 projection 时不会遗留活跃 Graph property slots。

        Args:
            patch: 候选 ``MemoryPatch``；例如 ``entity.set_name`` 将 raw entity ``林玄`` 更正为 ``林弦``。
            known: patch 可定位的 effective/raw StoredChange 映射；例如包含目标 ``wrong-uid`` 的 EntityCreated change。

        Returns:
            有序 ``list[str]``；Graph/projected state 一致时为空。

        Example:
            仅提交 ``entity.set_name``、没有 ``projection.replace`` 或 replacement record 时返回错误，要求更新 effective-extract EntityCreated；若 ``projection.remove`` 隐藏了含新 ``property-1`` 的 EntityUpdated 且没有 Graph operation 处理该 slot，也会报告未处理 UID。
        """
        errors: list[str] = []
        if "graph" in self.request.affected_layers:
            graph_touched_uids = set()
            for operation in patch.operations:
                if operation.op.startswith("projection."):
                    continue
                if operation.target_uid:
                    graph_touched_uids.add(operation.target_uid)
                graph_touched_uids.update(self._uids_in(dict(operation.arguments)))
            for operation in patch.operations:
                if operation.op != "projection.remove":
                    continue
                introduced_property_uids = set()
                for change_id in operation.target_change_ids:
                    if change_id in known:
                        introduced_property_uids.update(
                            self._introduced_property_uids(known[change_id])
                        )
                unhandled = sorted(introduced_property_uids - graph_touched_uids)
                if unhandled:
                    errors.append(
                        f"operation {operation.operation_id} removes only the effective "
                        "projection; graph operations must also handle introduced property "
                        f"UIDs: {unhandled}"
                    )
        projection_required_ops = sorted({
            operation.op
            for operation in patch.operations
            if operation.op in {"entity.set_name", "entity.set_type"}
        })
        if projection_required_ops:
            has_entity_projection = any(
                operation.op == "projection.replace"
                or bool(operation.replacement_records)
                for operation in patch.operations
            )
            if not has_entity_projection:
                required_ops_label = ", ".join(projection_required_ops)
                errors.append(
                    f"operations {required_ops_label} require an effective-extract replacement: add a "
                    "projection.replace targeting the raw EntityCreated change (or attach "
                    "the corrected EntityCreated replacement_record to the metadata operation)"
                )
        return errors

    def validate(self, patch: MemoryPatch) -> dict:
        """在不产生副作用的前提下验证 patch 的合同、证据、操作和授权范围，并区分可请求的 scope expansion。

        Args:
            patch: 与 request digest/novel 匹配的 ``MemoryPatch``；例如将 ``property.set_reveal`` 从第 1 章移动到第 2 章、但 request 只允许 chapter 1 的候选。

        Returns:
            ``dict``，形状为 ``{"ok": bool, "errors": list[str], "scope_expansion_required": bool, "scope_expansion": {"uids": list[str], "chapters": list[int], "create_operations": list[str]}}``。

        Example:
            对 reveal operation 的 effective_chapter 为 ``2``、而允许章节只有 ``(1,)`` 的 patch 调用 ``validator.validate(patch)``，返回 ``ok=False``、``scope_expansion_required=True`` 且 ``scope_expansion["chapters"] == [2]``；不会自行扩大请求范围。
        """
        errors = self._patch_contract_errors(patch)
        known = self._known_changes()
        raw_known = self._raw_changes()
        raw_change_ids = set(raw_known)
        targeted_change_ids = {
            change_id
            for operation in patch.operations
            for change_id in operation.target_change_ids
        }
        target_counts: dict[str, int] = {}
        for operation in patch.operations:
            for change_id in operation.target_change_ids:
                target_counts[change_id] = target_counts.get(change_id, 0) + 1
        for change_id, count in sorted(target_counts.items()):
            if count > 1:
                errors.append(
                    f"change ID {change_id!r} is targeted by {count} operations; "
                    "combine disjoint fields into one operation or target one "
                    "current effective record only"
                )
        property_owner_uids = self._property_owner_uids(known)
        operation_ids = set()
        outside_uids = set()
        outside_chapters = set()
        outside_worlds = set()
        create_ops = set()
        for operation in patch.operations:
            if operation.operation_id in operation_ids:
                errors.append(f"duplicate operation_id: {operation.operation_id}")
            operation_ids.add(operation.operation_id)
            errors.extend(
                self._operation_errors(
                    operation,
                    known,
                    raw_known,
                    raw_change_ids,
                    targeted_change_ids,
                    property_owner_uids,
                )
            )
            operation_uids, operation_chapters = self._operation_scope(operation, known)
            outside_uids.update(operation_uids - set(self.request.allowed_uids))
            outside_chapters.update(
                operation_chapters - set(self.request.allowed_chapters)
            )
            spec = memory_operation_spec(operation.op)
            world = operation.world_id or self.request.primary_world_id
            if self.request.write_world_ids is not None and world not in self.request.writable_worlds:
                outside_worlds.add(world)
            if spec is not None and spec.creates and not self.request.allow_creates:
                create_ops.add(operation.op)
        errors.extend(self._projection_errors(patch, known))
        non_scope_error_count = len(errors)
        if outside_uids:
            errors.append(
                f"scope expansion required for UIDs: {sorted(outside_uids)}"
            )
        if outside_chapters:
            errors.append(
                f"scope expansion required for chapters: {sorted(outside_chapters)}"
            )
        if create_ops:
            errors.append(
                f"scope expansion required for create operations: {sorted(create_ops)}"
            )
        if outside_worlds:
            errors.append(f"scope expansion required for worlds: {sorted(outside_worlds)}")
        scope_expansion = {
            "uids": sorted(outside_uids),
            "chapters": sorted(outside_chapters),
            "create_operations": sorted(create_ops),
        }
        if self.request.write_world_ids is not None:
            scope_expansion["worlds"] = sorted(outside_worlds)
        if self.request.allowed_wiki_items is not None:
            wiki_items = {
                (f"memory:{item.get('entry_id', 'home')}" if "kind" not in item else
                 f"{str(item.get('kind')).removesuffix('_update')}:{item.get('item_id') or item.get('storyline_id') or item.get('foreshadow_id') or ''}")
                for item in patch.wiki_patches
            }
            missing_wiki = sorted(wiki_items - set(self.request.allowed_wiki_items))
            scope_expansion["wiki_items"] = missing_wiki
            if missing_wiki:
                errors.append(f"scope expansion required for Wiki items: {missing_wiki}")
        return {
            "ok": not errors,
            "errors": errors,
            "scope_expansion_required": (
                any(scope_expansion.values()) and non_scope_error_count == 0
            ),
            "scope_expansion": scope_expansion,
        }

    def preview(self, patch: MemoryPatch) -> dict:
        """验证 patch 并给出规划决策和受影响资源摘要；preview 不提交 correction operation。

        Args:
            patch: 绑定当前 validator request/evidence 的 ``MemoryPatch``；例如 ``novel-a`` 的 ``property.set_reveal``，把 ``property-1`` 从第 1 章移动到第 2 章。

        Returns:
            JSON-compatible mapping，含 validate 字段及 ``decision``、``patch_id``、操作数、affected chapters、target UIDs 和 wiki patch 数。

        Example:
            scoped request 允许 chapters ``(1, 2)`` 与 UIDs ``("wrong-uid", "property-1")`` 时，preview 该单操作 patch 返回 ``{"ok": True, "errors": [], "scope_expansion_required": False, "scope_expansion": {"uids": [], "chapters": [], "create_operations": []}, "decision": "ready", "patch_id": "patch-move-reveal", "operations": 1, "affected_chapters": [1, 2], "target_uids": ["property-1"], "wiki_patches": 0}``。
        """
        validation = self.validate(patch)
        chapters = sorted({
            chapter
            for operation in patch.operations
            for chapter in (operation.origin_chapter, operation.effective_chapter)
        } | {item["chapter"] for item in patch.wiki_patches if type(item.get("chapter")) is int})
        return {
            **validation,
            "decision": (
                "ready"
                if validation["ok"]
                else "scope_expansion_required"
                if validation["scope_expansion_required"]
                else "invalid"
            ),
            "patch_id": patch.patch_id,
            "operations": len(patch.operations),
            "affected_chapters": chapters,
            "target_uids": sorted({
                operation.target_uid
                for operation in patch.operations
                if operation.target_uid
            }),
            "wiki_patches": len(patch.wiki_patches),
        }



def validate_repair_cognition(operation, request):
    """Validate the optional cognition of one authorized textual correction."""
    cognition = operation.cognition
    if not cognition:
        return None
    if operation.op not in {"fact.add", "fact.update", "entity.add", "entity.set_summary", "entity.update",
                            "event.create", "event.update"}:
        raise ValueError("认知状态仅适用于新增或改写叙事内容")
    args = operation.arguments
    if operation.op in {"fact.update", "entity.update", "event.update"} and not any(
        key in args for key in ("role", "description", "summary", "name", "set_properties", "add_aliases")
    ):
        raise ValueError("只改时间或结构时应保留原认知状态")
    if cognition.get("author_correction") is True:
        if set(cognition) != {"author_correction"}:
            raise ValueError("作者修订与正文认知状态应分别提交")
        return None
    chapter = cognition.get("source_chapter")
    if type(chapter) is not int or chapter not in request.allowed_chapters:
        raise ValueError("认知状态需要已授权的正文 source_chapter")
    return bind_cognition(cognition.get("status"), cognition.get("speaker", ""), cognition.get("addressee", ""))


class MemoryEditAgent(ReactAgent):
    """Investigate a single repair and apply it when the host provides an executor.

    Args:
        reader: novel-scoped Graph read facade；例如只读取 ``novel-a``、world ``W0`` 的实体/property evidence。
        workspace: 本次 correction 使用的 Workspace；例如含第 1 章“林弦进入青丘山”正文和误抽取“林玄”的 fixture。
        request: 不可变 ``MemoryEditRequest``；例如 instruction ``"把错误的林玄修正为林弦"``，限定 UID ``wrong-uid`` 和 chapter ``1``。
        model: Provider model ID；例如配置好的 ``PRO`` 默认模型。
        llm: 可选注入的 gateway；测试时可传确定性 ``gateway``，省略时使用配置 gateway。
        max_iterations: ReAct 轮次上限整数；例如 ``20``。

    Example:
        ``agent = MemoryEditAgent(reader, workspace, request, llm=gateway, max_iterations=20)`` 创建只可读取证据并提交 correction proposal 的 ``memory-edit`` session；即便 patch preview 为 ready，agent 也不写 Graph/Wiki。
    """

    @staticmethod
    def _normalize_world_directory(world_directory: tuple[Mapping, ...] | list[Mapping] | None) -> tuple[dict, ...]:
        """Normalize the host's world directory to bounded ID/label records.

        The directory is metadata for routing read queries, not a second source of
        world descriptions.  In particular, descriptions are intentionally
        discarded here so an all-world directory cannot inflate the initial model
        context; ``read_memory_wiki_item(kind="world")`` loads one description on
        demand.

        Args:
            world_directory: Host-provided mappings containing ``world_id`` (or
                the legacy ``id``) and optionally ``label``/``name``.

        Returns:
            A stable tuple of unique ``{"world_id", "label"}`` mappings.

        Raises:
            ValueError: If an entry is not a mapping or has no world identifier.
        """
        if world_directory is None:
            return ()
        normalized: list[dict] = []
        seen: set[str] = set()
        for item in world_directory:
            if not isinstance(item, Mapping):
                raise ValueError("world_directory entries must be mappings")
            world_id = item.get("world_id", item.get("id"))
            if not isinstance(world_id, str) or not world_id.strip():
                raise ValueError("world_directory entries require a non-empty world_id")
            world_id = world_id.strip()
            if world_id in seen:
                continue
            label = item.get("label", item.get("name", world_id))
            normalized.append({
                "world_id": world_id,
                "label": str(label or world_id),
            })
            seen.add(world_id)
        return tuple(normalized)

    def __init__(self, reader, workspace, request: MemoryEditRequest, *,
                 model=PRO, llm=None, max_iterations=20,
                 repair_executor: MemoryEditExecutor | None = None,
                 task_authorized: bool = False, permission_mode: str = "auto",
                 model_gateway=None, session_id: str | None = None,
                 world_directory: tuple[Mapping, ...] = (),
                 delegated: bool = False):
        """Configure an isolated memory investigation or authorized repair session.

        Args:
            reader: ``GraphToolLayer`` 使用的 novel-scoped reader；例如指向 ``novel-a``、``W0`` 的 graph facade。
            workspace: 提供 chapter/extract/correction/Wiki reads 的 Workspace；例如第 1 章误抽取 fixture。
            request: immutable ``MemoryEditRequest``；例如允许章节 ``(1,)``、目标 ``("wrong-uid",)`` 的林玄→林弦 correction。
            model: provider model ID；例如 ``PRO`` 默认值或明确模型名称。
            llm: 注入的 model gateway 或 ``None``；例如测试 fake gateway。
            max_iterations: ReAct 迭代 ceiling；例如 ``20``。
            world_directory: 宿主提供的整本小说可读取世界目录；每项至少包含 ``world_id``，
                可选 ``label``，不包含需要放进初始 prompt 的完整描述。

        Returns:
            ``None``；创建 validator、read-only AgentProfile、工具绑定和以 request digest 派生的 session ID；工具只读取证据并记录 patch proposal。

        Example:
            ``agent = MemoryEditAgent(reader, workspace, request, llm=gateway, max_iterations=20)`` 后，session ID 绑定这份 ``novel-a`` 修订请求；同一 request 重建会得到相同 session ID 前缀，agent 无 Graph/Workspace write capability。
        """
        self.request = request
        self.workspace = workspace
        self.validator = MemoryPatchValidator(workspace, request)
        self.repair_executor = repair_executor
        self.task_authorized = task_authorized
        self.delegated = delegated
        self.readable_world_ids = request.readable_worlds
        labels = {
            item["world_id"]: item["label"]
            for item in self._normalize_world_directory(world_directory)
        }
        self.world_directory = tuple(
            {"world_id": world_id, "label": labels.get(world_id, world_id)}
            for world_id in self.readable_world_ids
        )
        self.world_descriptions = self._describe_worlds(request.active_world_ids)
        self.layer = GraphToolLayer(
            reader, None, novel_id=request.novel_id,
            primary_world_id=request.primary_world_id,
            # The edit layer is read-only, so its Graph scope is the host-bound
            # readable scope rather than the task's narrower active/write scope.
            active_world_ids=self.readable_world_ids,
            default_to_primary=request.read_world_ids is not None,
        )
        from agent.evidence_ports import EvidenceEnricher
        self.layer.evidence_enricher = EvidenceEnricher(reader, None, request.novel_id)
        self._register_edit_tools()
        read_caps = {
            "memory.graph.worlds.list", "memory.graph.search", "memory.graph.recall", "memory.graph.window",
            "memory.graph.edge.get",
            "memory.graph.trace", "memory.graph.explore",
            "memory.graph.property.list", "memory.graph.property.history",
            "memory.edit.chapter.read", "memory.edit.extract.inspect",
            "memory.edit.history.read", "memory.edit.wiki.read", "memory.edit.wiki.find",
            "memory.edit.wiki.item.read",
            "memory.edit.evidence.build",
            "memory.edit.patch.preview", "memory.edit.patch.submit",
        }
        if delegated or repair_executor is not None:
            read_caps.remove("memory.edit.patch.submit")
            read_caps.update({
                "memory.edit.chapter.summary",
                "memory.edit.entity.merge.inspect",
                "memory.edit.wiki.item.list",
                "memory.edit.report",
            })
        if repair_executor is not None:
            read_caps.add(MEMORY_EDIT_APPLY_CAPABILITY)
        profile = AgentProfile(
            agent_id="memory-edit",
            default_capabilities=frozenset(read_caps),
            hard_denied_capabilities=frozenset(
                capability_id
                for capability_id in self.layer.capabilities.capability_ids()
                if capability_id.startswith("memory.graph.")
                and capability_id not in read_caps
            ),
            default_permission_profile=permission_mode,
        )
        output_tokens = max(
            8192,
            config.LLM_MAX_TOKENS_FLASH
            if model == config.DEEPSEEK_MODEL
            else config.LLM_MAX_TOKENS_OPUS,
        )
        self.max_output_tokens_ceiling = max(
            output_tokens, config.LLM_MAX_TOKENS_TRUNCATION_CEILING
        )
        self.max_truncation_retries = 1
        super().__init__(
            system_prompt=(
                EXECUTE_SYSTEM if repair_executor is not None
                else INVESTIGATE_SYSTEM if delegated else EDIT_SYSTEM
            ),
            capabilities=self.layer.capabilities,
            profile=profile,
            llm=llm,
            model_gateway=model_gateway,
            model=model,
            max_output_tokens=output_tokens,
            reserved_output_tokens=self.max_output_tokens_ceiling,
            max_iterations=max_iterations,
            name="memory-edit",
            session_id=session_id or f"memory-edit-{request_digest(request)[:16]}",
            world_id=request.primary_world_id,
            tool_runtime=ToolRuntime(
                self.layer.capabilities, profile,
                MemoryEditPermissionEngine(permission_mode, task_authorized=task_authorized),
            ),
        )
        if delegated:
            self.hooks.on("after_tool", self._finish_edit_report)

    def truncation_recovery_prompt(self, attempt):
        """为输出被截断的 edit session 返回一次有界重试提示；引导模型复用已读证据并提交最小 patch，而不是重做长调查。

        Args:
            attempt: Runner 提供的 1-based 重试号，形状为 ``int``；例如第 1 次截断恢复传 ``1``。

        Returns:
            ``str``；指示模型复用 session 内 EvidenceBundle、最多补一次定向读取，然后 preview 并 submit 最小 JSON patch。

        Example:
            ``agent.truncation_recovery_prompt(1)`` 返回以 ``"【输出被截断】"`` 开头、要求复用当前 EvidenceBundle 并直接调用 ``preview_memory_patch``/``submit_memory_patch`` 的提示文本。
        """
        del attempt
        if self.delegated or self.repair_executor is not None:
            return ("输出被截断。请复用已查证的信息，仅提交一组完整的相关修订，"
                    "或者用 report_memory_edit 报告未解决的事项。")
        return (
            "【输出被截断】上一次回复用尽输出预算且没有产生 ToolCall。"
            "不要重新展开长篇调查，也不要重复已经成功的读取；使用当前会话中的"
            "EvidenceBundle 和 Tool 结果，最多补一次必要的定向读取，然后用最小 JSON "
            "直接调用 preview_memory_patch。preview 通过后立即 submit_memory_patch。"
        )

    def _uid_role_hints(self) -> list[dict[str, object]]:
        """从授权 UIDs 中找出已知 property UID 及其所属 entity UID，生成供 edit agent 避免混用 UID 角色的提示记录。

        Returns:
            ``list[dict[str, object]]``；每项包含 ``kind="property"``、property_uid、排序后的 owning_entity_uids 和调用规则；未发现 property UID 时为空列表。

        Example:
            若第 1 章 raw extract 证明 ``property-1`` 属于 ``wrong-uid``，且 request 允许两者，返回 ``[{"kind": "property", "property_uid": "property-1", "owning_entity_uids": ["wrong-uid"], "rule": "entity tools use owning_entity_uid; property tools also pass property_uid"}]``，提示属性修订同时传实体 UID 和 property UID。
        """
        owners = self.validator._property_owner_uids(
            self.validator._known_changes()
        )
        return [
            {
                "kind": "property",
                "property_uid": uid,
                "owning_entity_uids": sorted(owners[uid]),
                "rule": "entity tools use owning_entity_uid; property tools also pass property_uid",
            }
            for uid in self.request.allowed_uids
            if uid in owners
        ]

    def _bind(self, capability_id, name, description, schema, handler, *, policy=None):
        """向本 session 的 CapabilityRegistry 注册一个 edit capability，并附加只读 effect policy。

        Args:
            capability_id: host 稳定 capability ID；例如 ``"memory.edit.chapter.read"``。
            name: provider-visible Tool 名；例如 ``"read_chapter_evidence"``。
            description: 解释模型何时/如何使用该 Tool 的说明文本；例如按章节和字符范围读取当前正文版本。
            schema: 输入 object 的 JSON Schema mapping；例如 required integer ``chapter`` 与可选 ``start``/``end`` 字段。
            handler: 实现该 Tool 的 callable；例如 ``self._chapter_text``。

        Returns:
            ``None``；将带只读副作用策略的 ToolBinding 注册到本地 capability registry。

        Example:
            注册 ``read_chapter_evidence`` 后，edit Agent 可读取授权的 chapter 1 正文并取得 revision digest；该 capability 不带 Graph/Workspace 写入权限。
        """
        self.layer.capabilities.register(ToolBinding(
            capability_id=capability_id,
            definition=ToolDefinition(name=name, description=description,
                                      input_schema=schema),
            handler=handler,
            policy=policy or ToolPolicy(
                possible_effects=frozenset({"read"}),
                resource_domains=frozenset({"memory_edit"}),
                default_risk="low",
                reversibility="not_applicable",
            ),
            effect_kind=ToolEffectKind.NONE if policy is None else ToolEffectKind.UNCONFIRMABLE,
            provider="memory_edit",
        ))

    def _chapter_text(self, chapter, start=0, end=12000):
        """读取一个已获授权章节的有界字符切片及其 revision digest，供 correction evidence 引用。

        Args:
            chapter: request.allowed_chapters 中的正整数；例如 ``1``。
            start: 起始字符 offset，包含该位置；例如 ``0``。
            end: 结束 offset，不包含该位置，且切片不超过 12,000 字符；例如 ``4000``。

        Returns:
            Mapping，含整数 ``chapter/start/end``、64 位 revision digest 和正文 ``text``；end 会受正文长度限制。

        Raises:
            ValueError: 章节不在授权范围、章节号/range 非法或超出长度上限。
            FileNotFoundError: 授权章节正文不存在。

        Example:
            ``agent._chapter_text(1, 0, 4000)`` 读取 ``novel-a`` 第 1 章“林弦进入青丘山”段落，返回 ``{"chapter": 1, "start": 0, "end": 8, "revision": revision_digest, "text": "林弦进入青丘山。"}`` 一类记录；该 revision 可绑定后续 evidence。
        """
        self._require_allowed_chapter(chapter)
        if chapter <= 0 or start < 0 or end <= start or end - start > 12000:
            raise ValueError("invalid bounded chapter range")
        volume = next((
            volume for volume in self.workspace.chapters.list_volumes()
            if chapter in self.workspace.chapters.list_chapters(volume)
        ), None)
        if volume is None:
            raise FileNotFoundError(f"chapter {chapter} not found")
        text = self.workspace.chapters.read(chapter, volume)
        return {
            "chapter": chapter, "start": start, "end": min(end, len(text)),
            "revision": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text": text[start:end],
        }

    def _require_allowed_chapter(self, chapter):
        """在读取正文/extract 前强制校验章节属于不可变 edit request scope。

        Args:
            chapter: 待读取章节号，形状为正整数；例如 ``1``。

        Returns:
            ``None``；chapter 在 request.allowed_chapters 中时正常返回。

        Raises:
            ValueError: chapter 不在请求授权范围。

        Example:
            request.allowed_chapters 为 ``(1,)`` 时 ``agent._require_allowed_chapter(1)`` 返回 ``None``；传 ``2`` 会抛出说明 chapter 2 超出 edit request scope 的 ValueError。
        """
        if chapter not in self.request.readable_chapters:
            raise ValueError(f"chapter {chapter} is outside the edit request scope")

    def _inspect_chapter(self, chapter, view="diff", max_changes=200):
        """在授权章节内读取 raw/effective extract，或按 change ID 计算两者差异；每个记录列表有上限。

        Args:
            chapter: 已授权正整数章节；例如 ``1``。
            view: ``"raw"``、``"effective"`` 或 ``"diff"``；修正误抽取时通常读取 ``"diff"``。
            max_changes: 每个记录列表最大项数，范围 1..200；例如 ``50``。

        Returns:
            mapping 含 chapter/view/truncated；raw/effective 另含 changes，diff 另含 raw/effective/removed_change_ids/added_change_ids。

        Raises:
            ValueError: chapter 未授权、view 非法或 max_changes 越界。

        Example:
            ``agent._inspect_chapter(1, "diff", 50)`` 为 ``novel-a`` ch.1 返回 raw/effective 记录差异；raw entity ``wrong-uid`` 名为“林玄”且 correction 后 effective 名为“林弦”时，removed/added change ID 展示这次投影变化。
        """
        self._require_allowed_chapter(chapter)
        if view not in {"raw", "effective", "diff"}:
            raise ValueError("view must be raw, effective, or diff")
        if not isinstance(max_changes, int) or not 1 <= max_changes <= 200:
            raise ValueError("max_changes must be between 1 and 200")
        raw = self.workspace.extracts.read_stored(chapter)
        effective = self.workspace.corrections.fold(
            chapter, raw, novel_id=self.request.novel_id,
        )
        raw_payload, raw_cut = self._bounded_items(
            [item.to_dict() for item in raw],
            max_items=max_changes,
            max_chars=40000,
        )
        effective_payload, effective_cut = self._bounded_items(
            [item.to_dict() for item in effective],
            max_items=max_changes,
            max_chars=40000,
        )
        truncated = raw_cut or effective_cut
        if view == "raw":
            return {
                "chapter": chapter, "view": view,
                "changes": raw_payload, "truncated": truncated,
            }
        if view == "effective":
            return {
                "chapter": chapter, "view": view,
                "changes": effective_payload, "truncated": truncated,
            }
        raw_ids = {item.change_id for item in raw}
        effective_ids = {item.change_id for item in effective}
        return {
            "chapter": chapter,
            "view": view,
            "raw": raw_payload,
            "effective": effective_payload,
            "removed_change_ids": sorted(raw_ids - effective_ids)[:max_changes],
            "added_change_ids": sorted(effective_ids - raw_ids)[:max_changes],
            "truncated": truncated,
        }

    def _history(self, target):
        """读取授权 UID 或 stored change ID 对应的 raw extract 与 correction history。

        Args:
            target: request.allowed_uids 中的 UID，或解析后位于允许章节内的 change ID；例如 ``"wrong-uid"``。

        Returns:
            mapping ``{"target": "wrong-uid", "raw_changes": [raw EntityCreated record], "corrections": [matching correction record]}``；两个列表只包括请求 scope 内匹配记录。

        Raises:
            ValueError: target 未知或其 change 不在授权章节内。

        Example:
            ``agent._history("wrong-uid")`` 返回 ``novel-a`` 中 UID ``wrong-uid`` 的原始 ``林玄`` EntityCreated 和相关 correction entries；它不会因同 UID 出现在未授权章节而扩展读取。
        """
        if target in self.request.allowed_uids:
            pass
        else:
            known = self.validator._known_changes()
            item = known.get(target)
            if item is None or item.chapter not in self.request.readable_chapters:
                raise ValueError("history target is outside the edit request scope")
        raw = []
        for chapter in self.workspace.extracts.list_extracts():
            if chapter not in self.request.readable_chapters:
                continue
            for item in self.workspace.extracts.read_stored(chapter):
                payload = dict(item.payload)
                if target == item.change_id or target in {
                    str(payload.get("uid", "")), str(payload.get("entity_uid", "")),
                    str(payload.get("source_uid", "")),
                    str(payload.get("target_uid", "")),
                }:
                    raw.append(item.to_dict())
        corrections = []
        for correction in self.workspace.corrections.list_records(
            novel_id=self.request.novel_id
        ):
            matching = [
                operation
                for operation in correction.operations
                if (
                target == operation.target_uid
                or target in operation.target_change_ids
                )
                and operation.origin_chapter in self.request.allowed_chapters
            ]
            if matching:
                payload = correction.to_dict()
                payload["operations"] = [
                    operation.__dict__ for operation in matching
                ]
                payload["evidence_refs"] = [
                    evidence.__dict__
                    for evidence in correction.evidence_refs
                    if evidence.chapter is None
                    or evidence.chapter in self.request.allowed_chapters
                ]
                corrections.append(payload)
        return {"target": target, "raw_changes": raw, "corrections": corrections}

    @staticmethod
    def _bounded_items(items, *, max_items=100, max_chars=20000):
        """按原顺序保留 JSON evidence 项，直到达到最大项数或序列化字符预算；不拆分单项。

        Args:
            items: JSON-compatible evidence iterable；例如 raw/effective extract 中两条 ``wrong-uid`` 记录。
            max_items: 保留记录数量上限；例如 ``100``。
            max_chars: 序列化字符总预算；例如 EvidenceBundle prose section 的 ``12000``。

        Returns:
            ``tuple[list[Any], bool]``；第一项为保留前缀，第二项表示是否因预算/数量截断。

        Example:
            给定两条姓名修订记录并设 ``max_items=1``，返回第一条以及 ``True``，让 bundle 标记其余 evidence 被省略。
        """

        selected = []
        used = 0
        for item in items:
            encoded = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
            if len(selected) >= max_items or used + len(encoded) > max_chars:
                return selected, True
            selected.append(item)
            used += len(encoded)
        return selected, False

    def _collect_chapter_evidence(self, digest):
        """读取每个授权章节的正文 excerpt、revision 引用和 raw/effective extract change payload，并加入 request instruction 引用。

        Args:
            digest: 本次 immutable request digest；作为 user_instruction EvidenceRef 的 source_ref/revision。

        Returns:
            ``(prose_refs, excerpts, raw_changes, effective_changes)`` tuple；各集合沿 request allowed_chapters 和 store 顺序。

        Example:
            对只允许 chapter 1 的“林玄→林弦”请求，返回的 prose_refs 含 ``request:<digest>`` 与 ``chapter:1`` revision；raw_changes 里保留原 ``wrong-uid``/林玄记录，effective_changes 反映 correction 后投影。
        """

        prose_refs = [EvidenceRef(
            source_kind="user_instruction",
            source_ref=f"request:{digest}",
            revision=digest,
            authority="user",
        )]
        excerpts = []
        raw_changes = []
        effective_changes = []

        for chapter in self.request.allowed_chapters:
            try:
                chapter_data = self._chapter_text(chapter, 0, 4000)
            except FileNotFoundError:
                continue
            prose_refs.append(EvidenceRef(
                source_kind="prose",
                source_ref=f"chapter:{chapter}",
                chapter=chapter,
                revision=chapter_data["revision"],
                span=f"chars:{chapter_data['start']}-{chapter_data['end']}",
                authority="source",
            ))
            excerpts.append(chapter_data)
            if chapter in self.workspace.extracts.list_extracts():
                inspected = self._inspect_chapter(chapter, "diff")
                raw_changes.extend(inspected["raw"])
                effective_changes.extend(inspected["effective"])
        return prose_refs, excerpts, raw_changes, effective_changes

    def _collect_correction_history(self):
        """保留至少一个 operation 的 origin/effective chapter 或 target UID 与 request scope 相交的 correction records。

        Returns:
            按 Workspace ledger 顺序排列的 serialized correction dictionaries；无交集时为空 list。

        Example:
            chapter 1/UID ``wrong-uid`` 的请求会包含纠正该 raw EntityCreated 的 correction record；只作用于 chapter 8 且其他 UID 的记录不会进入 chapter 1 evidence bundle。
        """

        correction_history = []
        for correction in self.workspace.corrections.list_records(
            novel_id=self.request.novel_id
        ):
            if any(
                operation.origin_chapter in self.request.allowed_chapters
                or operation.effective_chapter in self.request.allowed_chapters
                or operation.target_uid in self.request.allowed_uids
                for operation in correction.operations
            ):
                correction_history.append(correction.to_dict())
        return correction_history

    def _evidence_change_uids(self, raw_changes, effective_changes):
        """从收集到的 raw 与 effective extract payload 中递归取出 UID，作为后续 Graph evidence 的候选 scope。

        Args:
            raw_changes: request allowed chapters 的 raw change mappings；例如含 ``{"uid": "wrong-uid"}`` 的 EntityCreated。
            effective_changes: 同 scope 的 effective change mappings；例如修订后的实体和其 property slot ``property-1``。

        Returns:
            ``set[str]``；合并两组 payload 中 UID-shaped 字段。

        Example:
            raw ``wrong-uid`` 和 effective ``wrong-uid/property-1`` 一起输入时，返回 ``{"wrong-uid", "property-1"}``，供 Graph snapshot 获取只读取证。
        """

        covered_uids = set()
        for item in (*raw_changes, *effective_changes):
            covered_uids.update(self.validator._uids_in(item))
        return covered_uids

    def _evidence_world_ids(self, world_ids=None) -> tuple[str, ...]:
        """Resolve the world scope for an evidence read without changing write scope.

        By default evidence stays focused on ``active_world_ids``.  A model may
        explicitly add readable worlds when identity or a cross-world relationship
        needs checking; those IDs are added to (not substituted for) the active
        worlds.  The requested set must be contained in the host-bound
        ``readable_worlds`` set.  This method deliberately never consults
        ``writable_worlds``: collecting evidence is read-only.

        Args:
            world_ids: Optional iterable of additional world IDs to include.
                ``None`` means the request's active worlds only.

        Returns:
            A de-duplicated tuple preserving the requested order.

        Raises:
            ValueError: If the argument is not a sequence of non-empty strings or
                includes a world outside the host-readable scope.
        """
        active = tuple(self.request.active_world_ids)
        if world_ids is None:
            requested = active
        elif isinstance(world_ids, (str, bytes)):
            raise ValueError("evidence world_ids must be an array of world IDs")
        else:
            requested = active + tuple(world_ids)
        if any(not isinstance(world_id, str) or not world_id.strip() for world_id in requested):
            raise ValueError("evidence world_ids must contain non-empty strings")
        requested = tuple(dict.fromkeys(world_id.strip() for world_id in requested))
        readable = set(self.readable_world_ids)
        outside = sorted(set(requested) - readable)
        if outside:
            raise ValueError(
                "evidence world_ids outside readable scope: " + ", ".join(outside)
            )
        return requested

    def _collect_graph_evidence(self, covered_uids, *, world_ids: tuple[str, ...]):
        """为已从章节证据覆盖到的授权实体/属性 UID 拉取 novel/world-scoped Graph snapshots；成功 recall 的 UID 加入 covered set。

        Args:
            covered_uids: 由 extract 证据初始化的可变 ``set[str]``；例如 ``{"wrong-uid", "property-1"}``。
            world_ids: 已校验的本次证据读取范围，包含任务涉及的世界。

        Returns:
            Graph snapshot mapping 列表；按请求允许 UID、world 和 property history 的顺序组织。单 UID recall ValueError 时不伪造 snapshot，留待外层 scope 检查。

        Example:
            ``agent._collect_graph_evidence(covered_uids, world_ids=("W0",))``
            返回 W0 中的实体快照和属性槽历史，并更新已取得证据的 UID 集合。
        """

        graph_snapshots = []
        for uid in self.request.allowed_uids:
            for world_id in world_ids:
                try:
                    snapshot = self.layer.reader.recall(
                        uid,
                        novel_id=self.request.novel_id,
                        world_id=world_id,
                    )
                except ValueError:
                    continue
                covered_uids.add(uid)
                graph_snapshots.append({
                    "kind": "entity",
                    "uid": uid,
                    "world_id": world_id,
                    "snapshot": snapshot,
                })
                history = self.layer.reader.get_property_history(
                    uid,
                    novel_id=self.request.novel_id,
                    world_id=world_id,
                )
                for slot in history.get("properties", ()):
                    property_uid = str(slot.get("property_uid", ""))
                    if property_uid not in self.request.allowed_uids:
                        continue
                    covered_uids.add(property_uid)
                    graph_snapshots.append({
                        "kind": "property",
                        "uid": property_uid,
                        "entity_uid": uid,
                        "world_id": world_id,
                        "snapshot": slot,
                    })
        return graph_snapshots

    def _require_evidence_scope(self, covered_uids):
        """若 request 明确授权 UID 但所有 bounded extract/Graph evidence 都无法证明它，立即 fail closed。

        Args:
            covered_uids: 已由 extract 或 graph snapshot 实际覆盖的 UID set；例如 ``{"wrong-uid", "property-1"}``。

        Returns:
            ``None``；每个 request.allowed_uids 都已被覆盖时正常返回。

        Raises:
            ValueError: 列出尚未取证的授权 UID。

        Example:
            request 允许 ``("wrong-uid", "property-1")`` 而覆盖集合只有 ``{"wrong-uid"}`` 时，本方法抛 ``ValueError("allowed UIDs could not be evidenced: ['property-1']")``，不生成缺少属性证据的 bundle。
        """

        unresolved = sorted(set(self.request.allowed_uids) - covered_uids)
        if unresolved:
            raise ValueError(f"allowed UIDs could not be evidenced: {unresolved}")

    def _bound_evidence_sections(
        self,
        excerpts,
        raw_changes,
        effective_changes,
        graph_snapshots,
        correction_history,
    ):
        """按固定的各 section 字符预算截断 evidence，并汇总是否有任一部分被截断。

        Args:
            excerpts: 正文片段列表；例如 ``chapter:1`` 的林弦段落。
            raw_changes: 原始 extract payload 列表；例如 ``EntityCreated(wrong-uid, 林玄)``。
            effective_changes: correction 后投影列表；例如 name 已改为林弦的 effective record。
            graph_snapshots: scope 内当前 Graph entity/property snapshots。
            correction_history: 相关 correction ledger mappings。

        Returns:
            ``(bounded_sections, truncated)``；sections 顺序为 prose/raw/effective/graph/history，各自保序，bool 汇总任一 section 截断。

        Example:
            章节 excerpt 在 12,000 字符预算内而 raw changes 超限时，返回完整 prose section、raw 前缀和 ``truncated=True``；EvidenceBundle 因此不能被 validator 当作完整证据接受。
        """

        bounded = []
        truncated = False
        for items, max_chars in (
            (excerpts, 12000),
            (raw_changes, 20000),
            (effective_changes, 20000),
            (graph_snapshots, 24000),
            (correction_history, 16000),
        ):
            selected, cut = self._bounded_items(items, max_chars=max_chars)
            bounded.append(selected)
            truncated = truncated or cut
        return bounded, truncated

    def build_evidence_bundle(self, world_ids=None):
        """收集并限制 request 授权范围内的正文摘录、raw/effective changes、Graph snapshots 和 correction history，创建 request-bound EvidenceBundle。

        ``world_ids`` 只扩大本次 Graph 证据读取，不扩大 patch 的 writable
        scope。省略时使用 request.active_world_ids；显式指定时必须是宿主授权的
        readable worlds。

        Returns:
            ``EvidenceBundle``，包含 novel ID/request digest、分段证据引用和内容以及截断标记；bundle ID 唯一标识本 session 本次证据快照。

        Raises:
            ValueError: 世界超出 readable scope，或授权 UID 无法在 request 的
                chapter/UID scope 内取到证据。

        Example:
            对“林玄是林弦误抽取”请求调用 ``agent.build_evidence_bundle()``，bundle 会并列包含第 1 章正文、raw ``EntityCreated(wrong-uid, 林玄)``、effective correction 视图以及允许范围内 Graph snapshot；Agent 必须把该 bundle 绑定到提交 patch，而不能自行补造证据。
        """

        evidence_world_ids = self._evidence_world_ids(world_ids)
        digest = request_digest(self.request)
        (
            prose_refs,
            excerpts,
            raw_changes,
            effective_changes,
        ) = self._collect_chapter_evidence(digest)
        correction_history = self._collect_correction_history()

        # Hard scope may contain entity, fact/event, and stable property UIDs.  A
        # property UID is not a valid ``recall`` target; treating every allowed UID
        # as an entity made property-repair evidence construction fail before the
        # planner could run.  Resolve entity snapshots first, then project any
        # allowed property slots through their owning entity's history.  Edge/event
        # UIDs can be authorized by the bounded raw/effective change evidence.
        covered_uids = self._evidence_change_uids(raw_changes, effective_changes)
        graph_snapshots = self._collect_graph_evidence(
            covered_uids, world_ids=evidence_world_ids,
        )
        self._require_evidence_scope(covered_uids)
        bounded, truncated = self._bound_evidence_sections(
            excerpts,
            raw_changes,
            effective_changes,
            graph_snapshots,
            correction_history,
        )
        return EvidenceBundle.create(
            novel_id=self.request.novel_id,
            request_digest=digest,
            prose_refs=tuple(prose_refs),
            prose_excerpts=tuple(bounded[0]),
            raw_changes=tuple(bounded[1]),
            effective_changes=tuple(bounded[2]),
            graph_snapshots=tuple(bounded[3]),
            correction_history=tuple(bounded[4]),
            truncated=truncated,
        )

    def _evidence_bundle(self, world_ids=None):
        """建立 EvidenceBundle、以 bundle ID 保存在当前 session state，再返回 JSON-ready mapping 给模型工具调用。

        ``world_ids`` 可让模型在不改变写入授权的前提下，将指定的 readable
        worlds 加入 Graph evidence；默认仍只查询 active worlds。

        Returns:
            ``EvidenceBundle.to_dict()`` mapping；含 bundle ID、novel ID、request digest、各证据 section 和 truncated 标志。

        Raises:
            ValueError: 授权 UID 无法在请求范围内获得证据。

        Example:
            ``bundle = agent._evidence_bundle()`` 后 ``agent.state["evidence_bundles"][bundle["bundle_id"]]`` 保存同一 bundle mapping；模型只能在 submit_memory_patch 时引用该 session ID，不能替换证据内容。
        """
        evidence_world_ids = self._evidence_world_ids(world_ids)
        bundle = self.build_evidence_bundle(world_ids=world_ids)
        result = bundle.to_dict()
        self.state.setdefault("evidence_bundles", {})[bundle.bundle_id] = dict(result)
        # EvidenceBundle remains the stable persisted contract.  This metadata is
        # model-facing audit context and is intentionally not copied into a patch.
        result["evidence_world_ids"] = list(evidence_world_ids)
        return result

    def _wiki(self, query="", max_chars=8000, entry_id=None, start=None):
        """Return an exact bounded excerpt plus the complete source revision."""
        if type(max_chars) is not int or not 1 <= max_chars <= 8000:
            raise ValueError("max_chars must be between 1 and 8000")
        if start is not None and (type(start) is not int or start < 0 or query):
            raise ValueError("start must be a non-negative offset and cannot accompany query")
        text = self.workspace.memory.editable_text(entry_id)
        position = text.find(query) if query else (start or 0)
        if position < 0:
            return {"query": query, "entry_id": entry_id, "found": False, "text": ""}
        if position > len(text):
            raise ValueError("start is beyond the end of the source")
        offset = max(0, position - max_chars // 4) if query else position
        end = min(len(text), offset + max_chars)
        return {
            "query": query, "entry_id": entry_id, "found": True, "start": offset,
            "end": end, "has_more": end < len(text),
            "revision": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text": text[offset:end],
        }

    def _wiki_find(self, query: str, limit: int = 10) -> dict:
        """Locate exact matches in the home document and registered entries.

        Results contain source IDs and character offsets. Read the matching
        source to obtain original text and its patch revision.
        """
        if not query or len(query) > 240 or type(limit) is not int or not 1 <= limit <= 30:
            raise ValueError("query must be 1..240 chars and limit must be 1..30")
        store = self.workspace.memory
        sources = [(None, store.editable_text())]
        sources.extend((item.entry_id, item.content) for item in store.list_entries())
        matches = []
        for entry_id, text in sources:
            position = text.find(query)
            while position >= 0:
                if len(matches) == limit:
                    return {"matches": matches, "truncated": True}
                matches.append({
                    "entry_id": entry_id, "start": position, "end": position + len(query),
                    "excerpt": text[max(0, position - 60):position + len(query) + 60],
                })
                position = text.find(query, position + 1)
        return {"matches": matches, "truncated": False}

    def _patch_candidate(self, patch, evidence_bundle_id):
        """将模型提交的 patch mapping 绑定到本 session 已创建的 EvidenceBundle；不接受模型自行嵌入证据对象。

        Args:
            patch: ``MemoryPatch`` 序列化字段 mapping；例如 ``{"patch_id": "patch-reveal", "novel_id": "novel-a", "reason_kind": "later_reveal", "request_digest": request_digest(request), "operations": [{"operation_id": "move-reveal", "op": "property.set_reveal", "origin_chapter": 1, "effective_chapter": 2, "reveal_chapter": 2, "target_change_ids": [change_id], "target_uid": "property-1", "arguments": {"uid": "wrong-uid", "key": "姓名", "property_uid": "property-1", "story_from": 1000000, "reveal_at": "ch.2"}}]}``；request 允许 chapters 1/2 和这两个 UID。
            evidence_bundle_id: 本 session ``build_evidence_bundle`` 返回的 ID；例如变量 ``bundle_id`` 所指的 name-correction evidence snapshot。

        Returns:
            ``MemoryPatch``；其 evidence_bundle 来自 session 持有的真实 bundle，而不是模型传入数据。

        Raises:
            ValueError: bundle ID 未知，或 patch mapping 含自带 ``evidence_bundle`` 字段。

        Example:
            ``agent._patch_candidate(payload, bundle_id)`` 把“林玄→林弦”patch 绑定到本 session 已收集的 raw正文/Graph/history evidence；未知 bundle ID 会在校验前拒绝。
        """
        bundle = self.state.get("evidence_bundles", {}).get(evidence_bundle_id)
        if bundle is None:
            raise ValueError(
                "evidence_bundle_id must reference build_evidence_bundle output "
                "from this edit session"
            )
        payload = dict(patch)
        if "evidence_bundle" in payload:
            raise ValueError(
                "do not copy evidence_bundle into patch; pass evidence_bundle_id"
            )
        if self.repair_executor is not None:
            payload.setdefault("novel_id", self.request.novel_id)
            payload.setdefault("reason_kind", self.request.correction_type)
            payload.setdefault("request_digest", request_digest(self.request))
        payload["evidence_bundle"] = bundle
        return MemoryPatch.from_dict(payload)

    def execution_prompt(self) -> str:
        """Render the scoped request and bounded world directory for the SubAgent.

        Include descriptions for the task's focus worlds. The other descriptions
        are available through ``read_memory_wiki_item``.
        """
        context = {
            "request": self.request.to_dict(),
            "request_digest": request_digest(self.request),
            "readable_world_directory": self.world_directory,
            "active_world_descriptions": self.world_descriptions,
            "active_world_ids": self.request.active_world_ids,
            "write_world_ids": self.request.writable_worlds,
            "uid_roles": self._uid_role_hints(),
        }
        return "【MemoryEditRequest】\n" + json.dumps(context, ensure_ascii=False)

    def _read_summary(self, chapter: int) -> dict:
        """Return a bounded chapter summary within the task's read scope."""
        self._require_allowed_chapter(chapter)
        body = self.workspace.summaries.read_chapter_summary_text(chapter)
        return {"chapter": chapter, "summary": body[:8000], "truncated": len(body) > 8000}

    def _describe_worlds(self, world_ids: tuple[str, ...]) -> tuple[dict[str, str], ...]:
        """Return Wiki descriptions paired with labels from the task's Graph directory."""
        settings = getattr(self.workspace, "settings", None)
        if settings is None:
            return ()
        return worlds_with_descriptions(
            (world for world in self.world_directory if world["world_id"] in world_ids),
            settings.read_world_descriptions(),
        )

    def _read_wiki_item(self, kind: str, item_id: str = "", world_id: str | None = None) -> dict:
        """Read a typed Wiki item or one world description as evidence.

        World descriptions are loaded lazily from the workspace settings.  The
        directory is visible up front, but the full description of a world is
        returned only when its readable ``world_id`` is requested.
        """
        if kind in {"storyline", "foreshadow"}:
            if world_id is not None:
                raise ValueError("world_id is only valid for kind='world'")
            return self.workspace.wiki_repair.read(kind, item_id)
        if kind == "world":
            if item_id and world_id and item_id != world_id:
                raise ValueError("item_id and world_id must identify the same world")
            target = (world_id or item_id or "").strip()
            if not target:
                return {"worlds": self.world_directory, "descriptions_loaded_on_demand": True}
            if target not in self.readable_world_ids:
                raise ValueError("world is outside the readable scope")
            records = [item for item in self.world_descriptions if item["world_id"] == target]
            if not records:
                records = self._describe_worlds((target,))
            if not records:
                return {"world_id": target, "found": False}
            return {"world_id": target, "found": True, "world": records[0]}
        if kind == "outline":
            if world_id is not None:
                raise ValueError("world_id is only valid for kind='world'")
            return {"text": self.workspace.vfs.read_text(self.workspace.vfs.outline_path())[:8000]}
        if kind == "setting":
            if world_id is not None:
                raise ValueError("world_id is only valid for kind='world'")
            if item_id not in self.workspace.settings.list_categories():
                raise ValueError("unknown settings category")
            return {"text": self.workspace.settings.read_category(item_id)[:8000]}
        raise ValueError("unsupported Wiki item type")

    def _list_wiki_items(self, kind: str, start: int = 0, limit: int = 25) -> dict:
        """List bounded Wiki IDs and names so the model can read the matching item."""
        if kind == "storyline":
            records = self.workspace.storylines.list_lines()
        elif kind == "foreshadow":
            records = self.workspace.foreshadowing.load_all()
        else:
            raise ValueError("unsupported Wiki item type")
        return {
            "items": [asdict(item) for item in records[start:start + limit]],
            "truncated": len(records) > start + limit,
        }

    def _inspect_merge(self, survivor_uid: str, absorbed_uid: str, world_id: str) -> dict:
        """Capture the graph inventory and bind its identity to this edit session."""
        if world_id not in self.readable_world_ids:
            raise ValueError("merge inspection world is outside the readable scope")
        if survivor_uid == absorbed_uid:
            raise ValueError("merge inspection needs two distinct UIDs")
        snapshot = self.layer.reader.inspect_novel_entity_merge(
            survivor_uid, absorbed_uid, novel_id=self.request.novel_id, world_id=world_id,
        )
        affected = tuple(snapshot["affected_world_ids"])
        if set(affected) - set(self.readable_world_ids):
            raise ValueError("merge inventory contains worlds outside the readable scope")
        revision = hashlib.sha256(
            json.dumps(snapshot, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        self.state.setdefault("merge_inspections", {})[revision] = {
            "world_id": world_id, "survivor_uid": survivor_uid, "absorbed_uid": absorbed_uid,
            "affected_world_ids": list(affected),
        }
        return {**snapshot, "inspection_revision": revision}

    def _apply_patch(self, patch, evidence_bundle_id) -> dict:
        """Validate and commit one related correction group within this task's authority."""
        if self.repair_executor is None or not self.task_authorized:
            raise ValueError("this memory edit task has no write authority")
        candidate = self._patch_candidate(patch, evidence_bundle_id)
        digest = hashlib.sha256(
            json.dumps(candidate.to_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        patch_digests = self.state.setdefault("repair_patch_digests", {})
        if patch_digests.setdefault(candidate.patch_id, digest) != digest:
            raise ValueError("patch_id was reused for a different repair; use a new patch_id")
        outside_worlds = set()
        for operation in candidate.operations:
            if operation.op == "entity.merge":
                outside_worlds.update(self._require_merge_inspection(operation) - set(self.request.writable_worlds))
        if outside_worlds:
            report = {
                "patch_id": candidate.patch_id, "status": "paused", "phase": "SCOPE_EXPANSION_REQUIRED",
                "error": f"entity merge requires write authority for worlds: {sorted(outside_worlds)}",
                "scope_expansion": {"worlds": sorted(outside_worlds)},
            }
            self.state.setdefault("repair_reports", {})[candidate.patch_id] = report
            return report
        raw_report = self.repair_executor.execute(self.request, candidate, approved=True)
        if isinstance(raw_report, Mapping):
            report = dict(raw_report)
        elif is_dataclass(raw_report) and not isinstance(raw_report, type):
            report = asdict(raw_report)
        else:
            raise TypeError("memory repair executor returned an invalid report")
        if report.get("phase") == "SCOPE_EXPANSION_REQUIRED":
            report["scope_expansion"] = self.validator.validate(candidate)["scope_expansion"]
        self.state.setdefault("repair_reports", {})[candidate.patch_id] = report
        return report

    def _require_merge_inspection(self, operation) -> set[str]:
        """Require a previous inventory in this session for these exact world and UIDs."""
        args = operation.arguments
        expected = {
            "world_id": operation.world_id or self.request.primary_world_id,
            "survivor_uid": args.get("survivor_uid"),
            "absorbed_uid": args.get("absorbed_uid"),
        }
        recorded = self.state.get("merge_inspections", {}).get(args.get("inspection_revision"))
        if not recorded or any(recorded.get(key) != value for key, value in expected.items()):
            raise ValueError("inspect_entity_merge is required for this exact pair and world")
        if "affected_world_ids" not in recorded:
            raise ValueError("inspect_entity_merge again to capture the novel-wide inventory")
        return set(recorded["affected_world_ids"])

    def _report_edit(self, summary: str, unresolved: list[str], checks: list[str]) -> dict:
        """Record the model's evidence summary and unresolved issues for the result collector."""
        self.state["reported_edit"] = {"summary": summary, "unresolved": unresolved, "checks": checks}
        return {"recorded": True}

    async def _finish_edit_report(self, context):
        """End the delegated Run as soon as its report has been recorded."""
        if (context.tool_call.name == "report_memory_edit"
                and context.tool_result.status == "success" and self.state.get("reported_edit")):
            return Directive.finish(self.state["reported_edit"]["summary"])
        return None

    def edit_report(self) -> dict:
        """Build the final report from actual tool receipts and the model's findings."""
        report = self.state.get("reported_edit", {})
        repairs = list(self.state.get("repair_reports", {}).values())
        committed = [item for item in repairs if item.get("status") == "completed"]
        committed_patch_ids = {item.get("patch_id") for item in committed}
        incomplete = [
            item for item in repairs
            if item.get("status") != "completed" and item.get("patch_id") not in committed_patch_ids
        ]
        unresolved = list(report.get("unresolved", ()))
        if incomplete:
            unresolved.extend(str(item.get("error") or item.get("phase")) for item in incomplete)
        status = ("partially_repaired" if committed else "unresolved") if unresolved else (
            "repaired" if committed else "no_change" if report else "unresolved"
        )
        if not repairs and not report:
            unresolved.append("子 Agent 结束时没有提交修复回执或调查报告")
        return {
            "status": status, "summary": report.get("summary") or "记忆修复结果",
            "repairs": repairs, "unresolved": unresolved, "checks": list(report.get("checks", ())),
        }

    def _preview(self, patch, evidence_bundle_id):
        """将序列化 patch 解析并绑定当前 session evidence，再执行确定性 validator preview。

        Args:
            patch: 序列化 ``MemoryPatch`` mapping；例如针对 ``novel-a`` 第 1 章 ``wrong-uid`` 的 ``entity.update``/projection correction。
            evidence_bundle_id: 本 session 生成的 EvidenceBundle ID；例如 build step 返回的 ``bundle_id``。

        Returns:
            preview mapping，含 ``ok``、``decision``、错误列表、patch ID、操作数及影响章节/UID。

        Raises:
            ValueError: evidence bundle ID 未知或 patch mapping 不合法。

        Example:
            对绑定本 session bundle 的单操作林玄→林弦 patch 调用 ``agent._preview(payload, bundle_id)``，若 target UID/chapter/evidence 都在请求范围内，返回 ``decision="ready"`` 和对应 affected resources；此调用只预览，不写数据。
        """
        return self.validator.preview(
            self._patch_candidate(patch, evidence_bundle_id)
        )

    def _submit(self, patch, evidence_bundle_id):
        """验证并保留 MemoryPatch proposal；提交的是规划结果，不会执行 correction operation。

        Args:
            patch: 序列化 ``MemoryPatch`` mapping；例如含 ``patch-name-fix``、``novel-a``、请求 digest 和第 1 章修订 operation 的 payload。
            evidence_bundle_id: 当前 session 已建立的证据 bundle ID。

        Returns:
            ``dict``，含 ``ok``、``decision``、``patch_id``；若只因超出授权范围则显式带 scope_expansion_required/details/errors。

        Raises:
            ValueError: evidence ID 未知，或 patch 有非 scope-expansion 的合同错误。

        Example:
            ``agent._submit(payload, bundle_id)`` 在“林玄→林弦”修订通过 scope/证据校验时返回 ``{"ok": True, "decision": "ready", "patch_id": "patch-name-fix"}``；Workspace 和 Graph 仍保持原样，后续由 checkpointed single-writer repair 应用。
        """
        candidate = self._patch_candidate(patch, evidence_bundle_id)
        validation = self.validator.validate(candidate)
        if not validation["ok"] and not validation["scope_expansion_required"]:
            raise ValueError("invalid MemoryPatch: " + "; ".join(validation["errors"]))
        self.state["submitted_patch"] = candidate.to_dict()
        if validation["scope_expansion_required"]:
            return {
                "ok": False,
                "decision": "scope_expansion_required",
                "patch_id": candidate.patch_id,
                "scope_expansion_required": True,
                "scope_expansion": validation["scope_expansion"],
                "errors": validation["errors"],
            }
        return {"ok": True, "decision": "ready", "patch_id": candidate.patch_id}

    def _register_edit_tools(self):
        """注册本 session 可用的章节正文、extract/history/Wiki 读取、EvidenceBundle 创建、patch preview 和 proposal submit capabilities。

        Returns:
            ``None``；所有工具进入只读规划 profile；submit 只保留 proposal，不调用外部 writer。

        Example:
            初始化后 registry 暴露 ``read_chapter_evidence``、``inspect_chapter_changes``、``build_evidence_bundle``、``preview_memory_patch``、``submit_memory_patch`` 等名称；不会暴露 Graph/Workspace mutation handler。
        """
        self._bind("memory.edit.chapter.read", "read_chapter_evidence",
                   "按字符范围读取当前版本正文并返回 revision digest。",
                   {"type": "object", "properties": {
                       "chapter": {"type": "integer"}, "start": {"type": "integer"},
                       "end": {"type": "integer"}}, "required": ["chapter"]},
                   self._chapter_text)
        self._bind("memory.edit.extract.inspect", "inspect_chapter_changes",
                   "按 raw/effective/diff 查看整章 changelog；无需预先知道 UID。",
                   {"type": "object", "properties": {
                       "chapter": {"type": "integer"},
                       "view": {"type": "string", "enum": ["raw", "effective", "diff"]},
                       "max_changes": {"type": "integer", "minimum": 1, "maximum": 200}},
                    "required": ["chapter"]}, self._inspect_chapter)
        self._bind("memory.edit.history.read", "get_raw_change_history",
                   "按 change_id 或 graph uid 读取原始变更与历史修订。",
                   {"type": "object", "properties": {
                       "target": {"type": "string"}}, "required": ["target"]},
                   self._history)
        self._bind("memory.edit.wiki.find", "wiki_find_text",
                   "在 Wiki 首页和注册条目中精确查找文本，返回 entry_id 与字符位置。"
                   "同一原文可能多处命中，选择目标后用 wiki_read_section 读取。",
                   {"type": "object", "properties": {
                       "query": {"type": "string", "minLength": 1, "maxLength": 240},
                       "limit": {"type": "integer", "minimum": 1, "maximum": 30}},
                    "required": ["query"], "additionalProperties": False}, self._wiki_find)
        self._bind("memory.edit.wiki.read", "wiki_read_section",
                   "有界读取 Wiki 首页或指定 entry_id 的条目原文。可按 start 分段，"
                   "或用 query 定位，二者择一。返回 revision，原样用于该来源的 before_digest。",
                   {"type": "object", "properties": {
                       "entry_id": {"type": "string", "minLength": 1},
                       "query": {"type": "string"},
                       "start": {"type": "integer", "minimum": 0},
                       "max_chars": {"type": "integer", "minimum": 1, "maximum": 8000}},
                    "additionalProperties": False}, self._wiki)
        self._bind("memory.edit.evidence.build", "build_evidence_bundle",
                   "为请求的硬授权 scope 构建有界、带版本摘要的完整证据包。默认只读 active_world_ids；"
                   "如需核对跨世界身份，可传 world_ids 扩大本次证据读取，但只能传宿主目录中的 readable worlds，"
                   "绝不会扩大写入范围。",
                   {"type": "object", "properties": {
                       "world_ids": {
                           "type": "array", "uniqueItems": True, "maxItems": 32,
                           "items": {"type": "string", "minLength": 1},
                           "description": "Optional readable worlds to include in Graph evidence; defaults to active worlds.",
                       },
                   }, "additionalProperties": False}, self._evidence_bundle)
        operation_schema = {
            "type": "object",
            "properties": {
                "operation_id": {"type": "string", "minLength": 1},
                "op": {
                    "type": "string",
                    "enum": sorted(MEMORY_OPERATION_NAMES),
                },
                "origin_chapter": {"type": "integer", "minimum": 1},
                "effective_chapter": {"type": "integer", "minimum": 1},
                "target_change_ids": {
                    "type": "array", "items": {"type": "string"},
                    "description": (
                        "IDs from the current effective extract, never a superseded raw ID. "
                        "Fresh mutations that update an existing projection must name one; "
                        "omit only for a true graph-only/create operation or cross-chapter "
                        "fact.invalidate."
                    ),
                },
                "target_uid": {"type": "string"},
                "reveal_chapter": {"type": "integer", "minimum": 1},
                "world_id": {"type": "string"},
                "arguments": {
                    "type": "object",
                    "description": (
                        "Exact MemoryWriter kwargs. property.delete={uid,key,property_uid,"
                        "version_uid}; property.set={uid,key,values,property_uid,story_from} "
                        "and property.set_reveal={uid,key,property_uid,version_uid,reveal_at}; "
                        "property.set_story={uid,property_uid,version_uid,expected_story_from?,"
                        "story_from?,story_until?,previous_version_uid?}. Use at least one replacement "
                        "endpoint and select the exact version by version_uid from property_history. "
                        "Provide previous_version_uid to move the matching adjacent end in the same write. "
                        "uid is the owning entity UID and property_uid is the property-slot UID. "
                        "Append a new version with entity.update={uid,set_properties:[{key,values,"
                        "property_uid,valid_from,story_from}]}, where valid_from is a chapter "
                        "string like 'ch.8' and story_from is an integer rank like 8000000. "
                        "Never use entity_uid for these operations."
                    ),
                },
                "cognition": {
                    "type": "object",
                    "description": "新增或改写叙事内容时填写。先读授权正文再给 status 和 source_chapter；作者直接修订给 author_correction。归并、调整时间和措辞不变时省略。",
                    "properties": {
                        "status": {"type": "string", "enum": ["narrated", "claimed", "inferred"]},
                        "speaker": {"type": "string"},
                        "addressee": {"type": "string"},
                        "source_chapter": {"type": "integer", "minimum": 1},
                        "author_correction": {"type": "boolean", "enum": [True]},
                    },
                    "additionalProperties": False,
                },
                "before": {"type": "object"},
                "after": {"type": "object"},
                "replacement_records": {
                    "type": "array",
                    "description": (
                        "Effective-extract projections. Every item must be a complete "
                        "serialized ChangeRecord with a valid _type such as EntityUpdated "
                        "or PropertySet, with matching novel/world, identity, and temporal "
                        "fields. For time corrections, target current effective change IDs "
                        "and leave this array empty to update their projections from writer results; "
                        "one final projection is folded per (effective chapter, change ID)."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {"_type": {"type": "string"}},
                        "required": ["_type"],
                    },
                },
            },
            "required": [
                "operation_id", "op", "origin_chapter", "effective_chapter",
                "arguments",
            ],
            "additionalProperties": False,
        }
        patch_schema = {
            "type": "object",
            "properties": {
                "patch": {
                    "type": "object",
                    "properties": {
                        "patch_id": {"type": "string", "minLength": 1},
                        "novel_id": {"type": "string", "minLength": 1},
                        "reason_kind": {
                            "type": "string",
                            "enum": [
                                "extraction_error", "later_reveal",
                                "narrative_change", "prose_revision", "reveal_sync",
                            ],
                        },
                        "request_digest": {"type": "string", "minLength": 1},
                        "operations": {
                            "type": "array", "description": "Use [] for a Wiki-only patch.",
                            "items": operation_schema,
                        },
                        "evidence_refs": {
                            "type": "array", "items": {"type": "object"},
                        },
                        "wiki_patches": {
                            "type": "array",
                            "description": (
                                "Optional exact Wiki replacements. before_digest is the "
                                "64-char lowercase revision returned by wiki_read_section; "
                                "old_text must occur exactly once in the original source. "
                                "Specify entry_id for a registered entry; omit it to edit home notes."
                            ),
                            "items": {
                                "type": "object",
                                "properties": {
                                    "before_digest": {
                                        "type": "string",
                                        "pattern": "^[0-9a-f]{64}$",
                                    },
                                    "entry_id": {"type": "string", "minLength": 1},
                                    "old_text": {"type": "string", "minLength": 1, "maxLength": 8000},
                                    "new_text": {"type": "string", "maxLength": 8000},
                                },
                                "required": [
                                    "before_digest", "old_text", "new_text",
                                ],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": [
                        "patch_id", "novel_id", "reason_kind",
                        "request_digest", "operations",
                    ],
                    "additionalProperties": False,
                },
                "evidence_bundle_id": {"type": "string", "minLength": 1},
            },
            "required": ["patch", "evidence_bundle_id"],
            "additionalProperties": False,
        }
        if self.delegated or self.repair_executor is not None:
            patch_properties = patch_schema["properties"]["patch"]["properties"]
            patch_schema["properties"]["patch"]["required"] = ["patch_id", "operations"]
            text_patch = patch_properties["wiki_patches"]["items"]
            patch_properties["wiki_patches"] = {
                "type": "array", "maxItems": 24,
                "description": "记忆笔记用旧文本精确替换。故事线/伏笔用 kind、item_id、expected_revision、chapter 和 set。",
                "items": {"oneOf": [text_patch, {
                    "type": "object", "properties": {
                        "kind": {"enum": ["storyline_update", "foreshadow_update"]},
                        "item_id": {"type": "string", "minLength": 1},
                        "expected_revision": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "chapter": {"type": "integer", "minimum": 1},
                        "world_id": {"type": "string", "minLength": 1},
                        "set": {"type": "object"},
                        "replace_beats": {"type": "array", "maxItems": 150, "items": {"type": "object"}},
                    }, "required": ["kind", "item_id", "expected_revision", "chapter"],
                    "additionalProperties": False,
                }]},
            }
        self._bind("memory.edit.patch.preview", "preview_memory_patch",
                   "确定性校验修订草案并预览影响范围。operation 顶层只使用 schema "
                   "列出的通用字段；entity_uid/property_uid/key/values 等 Writer "
                   "参数必须放在 arguments。传 build_evidence_bundle 返回的 "
                   "bundle_id，不要复制整个 EvidenceBundle。projection.remove 只修改 "
                   "effective extract，不修改 Graph；若原始变更创建了错误图对象，必须 "
                   "同时添加对应的 property.delete/entity.invalidate 等 Graph 操作。",
                   patch_schema, self._preview)
        self._bind(
            "memory.edit.wiki.item.read", "read_memory_wiki_item",
            "读取故事线、伏笔详情和 revision，或按需读取指定可读世界的描述。"
            "初始上下文提供世界目录和任务涉及的世界描述。也可读取大纲或指定设定项。",
            {"type": "object", "properties": {
                "kind": {"enum": ["storyline", "foreshadow", "world", "outline", "setting"]},
                "item_id": {"type": "string", "maxLength": 128},
                "world_id": {
                    "type": "string", "minLength": 1,
                    "description": "kind=world 时指定一个可读世界，也可将该世界 ID 填入 item_id。",
                },
            }, "required": ["kind"], "additionalProperties": False},
            self._read_wiki_item,
        )
        if self.delegated or self.repair_executor is not None:
            self._register_execution_tools(patch_schema)
            return
        self._bind("memory.edit.patch.submit", "submit_memory_patch",
                   "提交 preview 后的最终 MemoryPatch；纯 scope expansion 候选也必须提交，"
                   "由工具返回 scope_expansion_required。传同一个 evidence_bundle_id。"
                   "只记录在本次 session，不执行外部写入。",
                   patch_schema, self._submit)

    def _register_execution_tools(self, patch_schema) -> None:
        """Attach only the writable repair surface and its evidence tools."""
        if self.repair_executor is not None:
            self._bind(
                MEMORY_EDIT_APPLY_CAPABILITY, "apply_memory_patch",
                "提交一组相关且已查证的 Graph/Wiki 修订并直接执行，返回实际修订回执。"
                "patch_id 在本次任务内唯一。最后用读工具核对生效结果。"
                "entity.merge 的 arguments 必须提供刚读到的 inspection_revision、双方 UID 和合并规则。"
                "超出授权时向 MainAgent 说明缺少哪些范围。",
                patch_schema, self._apply_patch,
                policy=ToolPolicy(
                    possible_effects=frozenset({"write"}), resource_domains=frozenset({"memory_edit"}),
                    default_risk="medium", reversibility="reversible", idempotency="conditional",
                ),
            )
        self._bind(
            "memory.edit.wiki.item.list", "list_memory_wiki_items",
            "分页查找故事线或伏笔的 ID，然后用 read_memory_wiki_item 读详情。",
            {"type": "object", "properties": {
                "kind": {"enum": ["storyline", "foreshadow"]},
                "start": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            }, "required": ["kind"], "additionalProperties": False},
            self._list_wiki_items,
        )
        self._bind(
            "memory.edit.chapter.summary", "read_chapter_summary", "读取授权章节的摘要。",
            {"type": "object", "properties": {"chapter": {"type": "integer", "minimum": 1}},
             "required": ["chapter"], "additionalProperties": False},
            self._read_summary,
        )
        self._bind(
            "memory.edit.entity.merge.inspect", "inspect_entity_merge",
            "读取双方全小说的归并影响范围、各世界的属性 key 和边清单，返回 inspection_revision。"
            "按 world_id 标记发现问题的世界。归并时所有受影响世界都需要写权限。",
            {"type": "object", "properties": {
                key: {"type": "string", "minLength": 1}
                for key in ("survivor_uid", "absorbed_uid", "world_id")
            }, "required": ["survivor_uid", "absorbed_uid", "world_id"], "additionalProperties": False},
            self._inspect_merge,
        )
        self._bind(
            "memory.edit.report", "report_memory_edit",
            "结束前记录修复结果、读回核对和未解决事项。无充分证据时说明原因并结束。",
            {"type": "object", "properties": {
                "summary": {"type": "string", "minLength": 1, "maxLength": 4000},
                "unresolved": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 600}},
                "checks": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 600}},
            }, "required": ["summary", "unresolved", "checks"], "additionalProperties": False},
            self._report_edit,
        )

    async def invoke(self, invocation: AgentInvocation, verbose=True) -> AgentResult:
        """运行一次与 edit session 匹配的 invocation，随后把提交的 patch 与最终确定性 preview 附加到 AgentResult。

        Args:
            invocation: 属于本 session 且 ``mode="edit"`` 的 ``AgentInvocation``；例如 ``AgentInvocation("invoke-edit-novel-a-ch1", agent.session_id, Message("user", "把错误的林玄修正为林弦"), mode="edit", metadata={"novel_id": "novel-a", "chapter_id": 1})``。
            verbose: 是否输出 ReAct 进度，形状为 ``bool``；自动化 correction planning 传 ``False``。

        Returns:
            ``AgentResult``；提交成功时 ``output`` 含解析后的 ``MemoryPatch`` 和 preview mapping；未提交 patch 时返回 failed，error code 为 ``memory_patch_missing``。

        Raises:
            TypeError: invocation 不是 ``AgentInvocation``。
            ValueError: session ID 不匹配或 mode 不是 ``"edit"``。

        Example:
            ``result = await agent.invoke(invocation, verbose=False)`` 在第 1 章姓名误抽取修订成功时，其 output 中 ``patch.novel_id == "novel-a"`` 且 ``preview["decision"] == "ready"``；Graph/Workspace 写入仍交给 repair executor。
        """
        if not isinstance(invocation, AgentInvocation):
            raise TypeError("MemoryEditAgent.invoke() requires AgentInvocation")
        if invocation.session_id != self.session_id:
            raise ValueError("edit invocation session_id does not match agent session")
        if self.delegated:
            if invocation.mode != "execute":
                raise ValueError("delegated memory edit requires an execute-mode invocation")
            return await self.runner.run(invocation, verbose=verbose)
        if invocation.mode != "edit":
            raise ValueError("MemoryEditAgent supports only mode='edit'")
        self.state.clear()
        self.cm.reset(clear_summary=True)
        prompt = (
            "【MemoryEditRequest】\n"
            + json.dumps(self.request.to_dict(), ensure_ascii=False, indent=2)
            + "\n\n【可读取世界目录（仅 ID/label）】\n"
            + json.dumps(self.world_directory, ensure_ascii=False, indent=2)
            + "\n\n【任务涉及的世界描述】\n"
            + json.dumps(self.world_descriptions, ensure_ascii=False, indent=2)
            + "\nactive_world_ids 是本任务重点。write_world_ids 指定允许写入的世界。"
            "需要完整世界描述时调用 read_memory_wiki_item(kind=\"world\", item_id=world_id)。"
            + "\n\n【UID角色提示（由授权范围内的 extract 确定）】\n"
            + json.dumps(self._uid_role_hints(), ensure_ascii=False, indent=2)
            + "\n\n请调查证据并提交一个经过 preview/validate 的 MemoryPatch。"
            "先调用 build_evidence_bundle；preview/submit 时只传其 bundle_id 作为 "
            "evidence_bundle_id，不要复制整个证据包。所有具体写入参数必须放在每个 "
            "operation.arguments 中，operation 顶层严格遵守 Tool schema。property_uid "
            "绝不是实体 UID：禁止把它传给 recall/trace/explore/list_properties；这些工具"
            "必须使用上面提示的 owning_entity_uid。"
        )
        runtime_invocation = replace(
            invocation, message=replace(invocation.message, content=prompt)
        )
        result = await self.runner.run(runtime_invocation, verbose=verbose)
        patch_payload = self.state.get("submitted_patch")
        if result.status == "completed" and patch_payload is None:
            return AgentResult(
                status="failed", answer=result.answer, usage=result.usage,
                iterations=result.iterations,
                error=AgentError(
                    code="memory_patch_missing",
                    message="edit agent completed without submit_memory_patch",
                    phase="after_agent",
                ), output=dict(result.output),
            )
        output = dict(result.output)
        if patch_payload is not None:
            patch = MemoryPatch.from_dict(patch_payload)
            output["patch"] = patch
            output["preview"] = self.validator.preview(patch)
        return replace(result, output=output)
