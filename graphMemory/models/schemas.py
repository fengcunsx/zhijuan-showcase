"""Pydantic schemas for LLM structured output via with_structured_output().

All models use ConfigDict(extra="ignore") so extra fields from the LLM
do not cause validation failures. Field defaults are generous to handle
missing optional data gracefully.

Section index:
    Section 1: Entity & Relation Extraction (Steps 1a, 1b)
    Section 2: Temporal Alignment (Step 1c)
    Section 3: Timeline Detection (Step 0)
    Section 4: World Progress Update (Step 6)
    Section 5: Entity Merge (Steps 2, 4)
    Section 6: Lightweight Evaluations (Haiku-tier)
    Section 7: Edge Group Merge (Step 5)
    Section 8: Post-Merge Re-Dedup (v1.95)
"""
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


# ═══════════════════════════════════════════════════════════════
# Section 1: Entity & Relation Extraction (Steps 1a, 1b)
# ═══════════════════════════════════════════════════════════════

class AliasItem(BaseModel):
    """Structured LLM output model for the ``AliasItem`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        alias: ``str`` field in the validated output shape.
        confidence: ``str`` field in the validated output shape.

    Example:
        ``AliasItem()``

    Args:
        alias: ``str``
        confidence: ``str``"""
    model_config = ConfigDict(extra="ignore")
    alias: str = Field(validation_alias=AliasChoices("alias", "name"))
    confidence: str = Field("medium", validation_alias=AliasChoices("confidence", "type"))


class PropertyItem(BaseModel):
    """Structured LLM output model for the ``PropertyItem`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        key: ``str`` field in the validated output shape.
        values: ``list[str]`` field in the validated output shape.
        property_uid: ``str`` field in the validated output shape.
        create_new: ``bool`` field in the validated output shape.
        resolution_action: ``str`` field in the validated output shape.
        keep_old_as_alias: ``bool`` field in the validated output shape.
        valid_from: ``str`` field in the validated output shape.
        temporal: ``dict | None`` field in the validated output shape.

    Example:
        ``PropertyItem()``

    Args:
        key: ``str``
        values: ``list[str]``
        property_uid: ``str``
        create_new: ``bool``
        resolution_action: ``str``
        keep_old_as_alias: ``bool``
        valid_from: ``str``
        temporal: ``dict | None``"""
    model_config = ConfigDict(extra="ignore")
    key: str
    values: list[str] = Field(default_factory=list)
    property_uid: str = ""
    create_new: bool = False
    resolution_action: str = ""
    keep_old_as_alias: bool = True
    valid_from: str = ""
    temporal: dict | None = None


class EntityItem(BaseModel):
    """Structured LLM output model for the ``EntityItem`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        name: ``str`` field in the validated output shape.
        type: ``str`` field in the validated output shape.
        aliases: ``list[AliasItem]`` field in the validated output shape.
        properties: ``list[PropertyItem]`` field in the validated output shape.
        summary: ``str`` field in the validated output shape.

    Example:
        ``EntityItem()``

    Args:
        name: ``str``
        type: ``str``
        aliases: ``list[AliasItem]``
        properties: ``list[PropertyItem]``
        summary: ``str``"""
    model_config = ConfigDict(extra="ignore")
    name: str
    type: str = "人物"
    aliases: list[AliasItem] = Field(default_factory=list)
    properties: list[PropertyItem] = Field(default_factory=list)
    summary: str = ""


class EntityExtractionOutput(BaseModel):
    """ENTITY_EXTRACTION_PROMPT output (Step 1a, Opus).

    Attributes:
        entities: ``list[EntityItem]``

    Example:
        ``EntityExtractionOutput()``

    Args:
        entities: ``list[EntityItem]``"""
    model_config = ConfigDict(extra="ignore")
    entities: list[EntityItem] = Field(default_factory=list)


class RelationItem(BaseModel):
    """Structured LLM output model for the ``RelationItem`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        source: ``str`` field in the validated output shape.
        target: ``str`` field in the validated output shape.
        relation: ``str`` field in the validated output shape.
        role: ``str`` field in the validated output shape.
        description: ``str`` field in the validated output shape.
        valid_from: ``str`` field in the validated output shape.
        valid_until: ``str`` field in the validated output shape.
        status: ``str`` field in the validated output shape.
        temporal: ``dict | None`` field in the validated output shape.

    Example:
        ``RelationItem()``

    Args:
        source: ``str``
        target: ``str``
        relation: ``str``
        role: ``str``
        description: ``str``
        valid_from: ``str``
        valid_until: ``str``
        status: ``str``
        temporal: ``dict | None``"""
    model_config = ConfigDict(extra="ignore")
    source: str
    target: str
    relation: str = Field("RELATED_TO", validation_alias=AliasChoices("relation", "type"))
    role: str = ""
    description: str = ""
    valid_from: str = ""
    valid_until: str = ""
    status: str = "new"
    temporal: dict | None = None


class RelationExtractionOutput(BaseModel):
    """RELATION_EXTRACTION_PROMPT output (Step 1b, Opus).

    Attributes:
        relations: ``list[RelationItem]``

    Example:
        ``RelationExtractionOutput()``

    Args:
        relations: ``list[RelationItem]``"""
    model_config = ConfigDict(extra="ignore")
    relations: list[RelationItem] = Field(default_factory=list)


class ExtractionOutput(BaseModel):
    """Combined entities + relations (for potential future single-call use).

    Attributes:
        entities: ``list[EntityItem]``
        relations: ``list[RelationItem]``

    Example:
        ``ExtractionOutput()``

    Args:
        entities: ``list[EntityItem]``
        relations: ``list[RelationItem]``"""
    entities: list[EntityItem] = Field(default_factory=list)
    relations: list[RelationItem] = Field(default_factory=list)


# ═══════════════════════════════════════════════════════════════
# Section 2: Temporal Alignment (Step 1c)
# ═══════════════════════════════════════════════════════════════

class TemporalSpec(BaseModel):
    """Temporal annotation for one fact (property or relation).

    Attributes:
        world: ``str``
        mode: ``str``
        anchor: ``str``
        rel: ``str``

    Example:
        ``TemporalSpec()``

    Args:
        world: ``str``
        mode: ``str``
        anchor: ``str``
        rel: ``str``"""
    model_config = ConfigDict(extra="ignore")
    world: str = ""
    mode: str = "current"   # "current" | "past"
    anchor: str = ""
    rel: str = "around"      # "before" | "after" | "around" | "at"


class EntityTemporalItem(BaseModel):
    """Temporal annotation for one entity property.

    Attributes:
        name: ``str``
        key: ``str``
        temporal: ``TemporalSpec``

    Example:
        ``EntityTemporalItem()``

    Args:
        name: ``str``
        key: ``str``
        temporal: ``TemporalSpec``"""
    model_config = ConfigDict(extra="ignore")
    name: str
    key: str = ""
    temporal: TemporalSpec = Field(default_factory=TemporalSpec)


class RelationTemporalItem(BaseModel):
    """Temporal annotation for one relation (by index into relations list).

    Attributes:
        index: ``int``
        temporal: ``TemporalSpec``

    Example:
        ``RelationTemporalItem()``

    Args:
        index: ``int``
        temporal: ``TemporalSpec``"""
    model_config = ConfigDict(extra="ignore")
    index: int = 0
    temporal: TemporalSpec = Field(default_factory=TemporalSpec)


class TemporalAlignmentOutput(BaseModel):
    """TEMPORAL_ALIGNMENT_PROMPT output (Step 1c).

    Attributes:
        entity_temporals: ``list[EntityTemporalItem]``
        relation_temporals: ``list[RelationTemporalItem]``

    Example:
        ``TemporalAlignmentOutput()``

    Args:
        entity_temporals: ``list[EntityTemporalItem]``
        relation_temporals: ``list[RelationTemporalItem]``"""
    model_config = ConfigDict(extra="ignore")
    entity_temporals: list[EntityTemporalItem] = Field(default_factory=list)
    relation_temporals: list[RelationTemporalItem] = Field(default_factory=list)


# ═══════════════════════════════════════════════════════════════
# Section 3: Timeline Detection (Step 0)
# ═══════════════════════════════════════════════════════════════

class TimelineWorldItem(BaseModel):
    """Single world entry in timeline detection output array.

    Attributes:
        world_id: ``str``
        action: ``str``
        active: ``bool``
        primary: ``bool``
        label: ``str``
        description: ``str``
        progress: ``str``
        forked_from: ``str``

    Example:
        ``TimelineWorldItem()``

    Args:
        world_id: ``str``
        action: ``str``
        active: ``bool``
        primary: ``bool``
        label: ``str``
        description: ``str``
        progress: ``str``
        forked_from: ``str``"""
    model_config = ConfigDict(extra="ignore")
    world_id: str = "W0"
    action: str = "use_existing"    # "use_existing" | "create_new"
    active: bool = False
    primary: bool = False
    label: str = ""
    description: str = ""
    progress: str = ""
    forked_from: str = ""


class TimelineDetectionOutput(BaseModel):
    """Container for TIMELINE_DETECTION_PROMPT output (array of worlds).

    Attributes:
        worlds: ``list[TimelineWorldItem]``

    Example:
        ``TimelineDetectionOutput()``

    Args:
        worlds: ``list[TimelineWorldItem]``"""
    model_config = ConfigDict(extra="ignore")
    worlds: list[TimelineWorldItem] = Field(default_factory=list)


# ═══════════════════════════════════════════════════════════════
# Section 4: World Progress Update (Step 6)
# ═══════════════════════════════════════════════════════════════

class WorldProgressUpdateOutput(BaseModel):
    """WORLD_PROGRESS_UPDATE_PROMPT output (Step 6, Flash).

    Attributes:
        progress: ``str``
        description: ``str``

    Example:
        ``WorldProgressUpdateOutput()``

    Args:
        progress: ``str``
        description: ``str``"""
    model_config = ConfigDict(extra="ignore")
    progress: str = ""
    description: str = ""


# ═══════════════════════════════════════════════════════════════
# Section 5: Entity Merge (Steps 2, 4)
# ═══════════════════════════════════════════════════════════════

class MergeJudgmentOutput(BaseModel):
    """ENTITY_MERGE_JUDGMENT_TEMPLATE output — per-entity duplicate check (Step 2).

    Attributes:
        answer: ``Literal['YES', 'NO', 'UNCERTAIN']``

    Example:
        ``MergeJudgmentOutput()``

    Args:
        answer: ``Literal['YES', 'NO', 'UNCERTAIN']``"""
    model_config = ConfigDict(extra="ignore")
    answer: Literal["YES", "NO", "UNCERTAIN"] = "NO"


class BatchJudgmentOutput(BaseModel):
    """build_batch_judgment_prompt output.

    Attributes:
        answers: ``list[str]``

    Example:
        ``BatchJudgmentOutput()``

    Args:
        answers: ``list[str]``"""
    model_config = ConfigDict(extra="ignore")
    answers: list[str] = Field(default_factory=list)


# ── Property merge (entity merge step 4) ──

class PropertyAction(BaseModel):
    """Structured LLM output model for the ``PropertyAction`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        from_key: ``str`` field in the validated output shape.
        to_key: ``str | None`` field in the validated output shape.
        action: ``str`` field in the validated output shape.
        values: ``list[str]`` field in the validated output shape.
        replace_from: ``str | None`` field in the validated output shape.
        replace_to: ``str | None`` field in the validated output shape.

    Example:
        ``PropertyAction()``

    Args:
        from_key: ``str``
        to_key: ``str | None``
        action: ``str``
        values: ``list[str]``
        replace_from: ``str | None``
        replace_to: ``str | None``"""
    model_config = ConfigDict(extra="ignore")
    from_key: str = ""
    to_key: str | None = None
    action: str = "skip"
    values: list[str] = Field(default_factory=list)
    replace_from: str | None = None
    replace_to: str | None = None


class MergePlanOutput(BaseModel):
    """Structured LLM output model for the ``MergePlanOutput`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        alias_add: ``list[str]`` field in the validated output shape.
        property_actions: ``list[PropertyAction]`` field in the validated output shape.
        summary_action: ``str`` field in the validated output shape.
        summary_text: ``str`` field in the validated output shape.

    Example:
        ``MergePlanOutput()``

    Args:
        alias_add: ``list[str]``
        property_actions: ``list[PropertyAction]``
        summary_action: ``str``
        summary_text: ``str``"""
    model_config = ConfigDict(extra="ignore")
    alias_add: list[str] = Field(default_factory=list)
    property_actions: list[PropertyAction] = Field(default_factory=list)
    summary_action: str = "keep"
    summary_text: str = ""


# ── Key alignment ──

class KeyMappingOutput(BaseModel):
    """ENTITY_KEY_ALIGNMENT_TEMPLATE output (Step 4, Haiku).

    Attributes:
        key_mapping: ``dict[str, str | None]``

    Example:
        ``KeyMappingOutput()``

    Args:
        key_mapping: ``dict[str, str | None]``"""
    model_config = ConfigDict(extra="ignore")
    key_mapping: dict[str, str | None] = Field(default_factory=dict)


# ── Value merge (per-world) ──

class WorldPropertyAction(BaseModel):
    """A single property action within one world in value merge output.

    Attributes:
        to_key: ``str``
        action: ``str``
        values: ``list[str]``
        replace_from: ``str | None``
        replace_to: ``str | None``

    Example:
        ``WorldPropertyAction()``

    Args:
        to_key: ``str``
        action: ``str``
        values: ``list[str]``
        replace_from: ``str | None``
        replace_to: ``str | None``"""
    model_config = ConfigDict(extra="ignore")
    to_key: str = ""
    action: str = "skip"            # "skip" | "merge_values" | "replace" | "add"
    values: list[str] = Field(default_factory=list)
    replace_from: str | None = None
    replace_to: str | None = None


class WorldActions(BaseModel):
    """Per-world property actions. Key is world_id (e.g. "W0").

    Attributes:
        property_actions: ``list[WorldPropertyAction]``

    Example:
        ``WorldActions()``

    Args:
        property_actions: ``list[WorldPropertyAction]``"""
    model_config = ConfigDict(extra="ignore")
    property_actions: list[WorldPropertyAction] = Field(default_factory=list)


class WorldValueMergeOutput(BaseModel):
    """ENTITY_WORLD_VALUE_MERGE_TEMPLATE output (Step 4, Flash).

    world_actions keys are dynamic world IDs (e.g. "W0", "W1").
    Pydantic validates each value against the WorldActions model.

    Attributes:
        name_action: ``str``
        new_name: ``str``
        world_actions: ``dict[str, WorldActions]``
        alias_add: ``list[str]``
        summary_action: ``str``
        summary_text: ``str``

    Example:
        ``WorldValueMergeOutput()``

    Args:
        name_action: ``str``
        new_name: ``str``
        world_actions: ``dict[str, WorldActions]``
        alias_add: ``list[str]``
        summary_action: ``str``
        summary_text: ``str``"""
    model_config = ConfigDict(extra="ignore")
    name_action: str = "keep"       # "keep" | "replace"
    new_name: str = ""
    world_actions: dict[str, WorldActions] = Field(default_factory=dict)
    alias_add: list[str] = Field(default_factory=list)
    summary_action: str = "keep"    # "keep" | "replace" | "rewrite"
    summary_text: str = ""


# ── Value merge (v1.95 simplified, non-world-keyed) ──

class ValuePropertyAction(BaseModel):
    """Structured LLM output model for the ``ValuePropertyAction`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        to_key: ``str`` field in the validated output shape.
        action: ``str`` field in the validated output shape.
        values: ``list[str]`` field in the validated output shape.
        replace_from: ``str | None`` field in the validated output shape.
        replace_to: ``str | None`` field in the validated output shape.

    Example:
        ``ValuePropertyAction()``

    Args:
        to_key: ``str``
        action: ``str``
        values: ``list[str]``
        replace_from: ``str | None``
        replace_to: ``str | None``"""
    model_config = ConfigDict(extra="ignore")
    to_key: str = ""
    action: str = "skip"
    values: list[str] = Field(default_factory=list)
    replace_from: str | None = None
    replace_to: str | None = None


class ValueMergeOutput(BaseModel):
    """Structured LLM output model for the ``ValueMergeOutput`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        property_actions: ``list[ValuePropertyAction]`` field in the validated output shape.
        summary_action: ``str`` field in the validated output shape.
        summary_text: ``str`` field in the validated output shape.

    Example:
        ``ValueMergeOutput()``

    Args:
        property_actions: ``list[ValuePropertyAction]``
        summary_action: ``str``
        summary_text: ``str``"""
    model_config = ConfigDict(extra="ignore")
    property_actions: list[ValuePropertyAction] = Field(default_factory=list)
    summary_action: str = "keep"
    summary_text: str = ""


# ═══════════════════════════════════════════════════════════════
# Section 6: Lightweight Evaluations (Haiku-tier)
# ═══════════════════════════════════════════════════════════════

class NameEvaluationOutput(BaseModel):
    """NAME_EVALUATION_TEMPLATE output (Haiku).

    Attributes:
        name_action: ``Literal['keep', 'replace']``
        new_name: ``str``

    Example:
        ``NameEvaluationOutput()``

    Args:
        name_action: ``Literal['keep', 'replace']``
        new_name: ``str``"""
    model_config = ConfigDict(extra="ignore")
    name_action: Literal["keep", "replace"] = "keep"
    new_name: str = ""


class SummaryUpdateOutput(BaseModel):
    """SUMMARY_UPDATE_TEMPLATE output (Haiku).

    Attributes:
        summary_action: ``Literal['keep', 'rewrite']``
        summary_text: ``str``

    Example:
        ``SummaryUpdateOutput()``

    Args:
        summary_action: ``Literal['keep', 'rewrite']``
        summary_text: ``str``"""
    model_config = ConfigDict(extra="ignore")
    summary_action: Literal["keep", "rewrite"] = "keep"
    summary_text: str = ""


# ═══════════════════════════════════════════════════════════════
# Section 7: Edge Group Merge (Step 5)
# ═══════════════════════════════════════════════════════════════

class KeepNewEdge(BaseModel):
    """Structured LLM output model for the ``KeepNewEdge`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        source: ``str`` field in the validated output shape.
        relation: ``str`` field in the validated output shape.
        role: ``str`` field in the validated output shape.
        description: ``str`` field in the validated output shape.

    Example:
        ``KeepNewEdge()``

    Args:
        source: ``str``
        relation: ``str``
        role: ``str``
        description: ``str``"""
    model_config = ConfigDict(extra="ignore")
    source: str = "A"               # "A" | "B"
    relation: str = Field(validation_alias=AliasChoices("relation", "type"))
    role: str = ""
    description: str = ""


class EnrichExisting(BaseModel):
    """Structured LLM output model for the ``EnrichExisting`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        uid: ``str`` field in the validated output shape.
        new_role: ``str`` field in the validated output shape.
        new_description: ``str`` field in the validated output shape.

    Example:
        ``EnrichExisting()``

    Args:
        uid: ``str``
        new_role: ``str``
        new_description: ``str``"""
    model_config = ConfigDict(extra="ignore")
    uid: str
    new_role: str = ""
    new_description: str = ""


class EdgeMergePlan(BaseModel):
    """Structured LLM output model for the ``EdgeMergePlan`` schema contract.

    Extra input fields are ignored by this model; declared fields keep their Pydantic
    validation aliases and defaults.

    Attributes:
        keep_new: ``list[KeepNewEdge]`` field in the validated output shape.
        invalidate_existing: ``list[str]`` field in the validated output shape.
        drop_new: ``list[int]`` field in the validated output shape.
        enrich_existing: ``list[EnrichExisting]`` field in the validated output shape.

    Example:
        ``EdgeMergePlan()``

    Args:
        keep_new: ``list[KeepNewEdge]``
        invalidate_existing: ``list[str]``
        drop_new: ``list[int]``
        enrich_existing: ``list[EnrichExisting]``"""
    model_config = ConfigDict(extra="ignore")
    keep_new: list[KeepNewEdge] = Field(default_factory=list)
    invalidate_existing: list[str] = Field(default_factory=list)
    drop_new: list[int] = Field(default_factory=list)
    enrich_existing: list[EnrichExisting] = Field(default_factory=list)


class EdgeMergePlanOutput(BaseModel):
    """EDGE_GROUP_MERGE_TEMPLATE output (Step 5, Flash).

    Attributes:
        merge_plan: ``EdgeMergePlan``

    Example:
        ``EdgeMergePlanOutput()``

    Args:
        merge_plan: ``EdgeMergePlan``"""
    model_config = ConfigDict(extra="ignore")
    merge_plan: EdgeMergePlan = Field(default_factory=EdgeMergePlan)


# ═══════════════════════════════════════════════════════════════
# Section 8: Post-Merge Re-Dedup (v1.95)
# ═══════════════════════════════════════════════════════════════


class MergeSetJudgmentOutput(BaseModel):
    """LLM judgment for one collision: which candidates should be merged.

    Attributes:
        merge_uids: ``list[str]``
        confidence: ``str``
        reasoning: ``str``

    Example:
        ``MergeSetJudgmentOutput()``

    Args:
        merge_uids: ``list[str]``
        confidence: ``str``
        reasoning: ``str``"""
    model_config = ConfigDict(extra="ignore")
    merge_uids: list[str] = Field(default_factory=list)
    confidence: str = "medium"   # "high" | "medium" | "low"
    reasoning: str = ""


class EdgeMergeResult(BaseModel):
    """Result of merging one group of edges.

    Attributes:
        action: ``str``
        edge_indices: ``list[int]``
        role: ``str``
        description: ``str``
        story_from: ``int``
        story_until: ``str``
        reasoning: ``str``

    Example:
        ``EdgeMergeResult()``

    Args:
        action: ``str``
        edge_indices: ``list[int]``
        role: ``str``
        description: ``str``
        story_from: ``int``
        story_until: ``str``
        reasoning: ``str``"""
    model_config = ConfigDict(extra="ignore")
    action: str = "keep"         # "merge" | "keep"
    edge_indices: list[int] = Field(default_factory=list)
    role: str = ""
    description: str = ""
    story_from: int = 0
    story_until: str = ""
    reasoning: str = ""


class EdgeMergeGroupOutput(BaseModel):
    """LLM output for one (world_id, relation_type) edge group merge.

    Attributes:
        groups: ``list[EdgeMergeResult]``

    Example:
        ``EdgeMergeGroupOutput()``

    Args:
        groups: ``list[EdgeMergeResult]``"""
    model_config = ConfigDict(extra="ignore")
    groups: list[EdgeMergeResult] = Field(default_factory=list)


class PostMergeSummaryOutput(BaseModel):
    """LLM-generated merged summary for two existing entities.

    Attributes:
        summary: ``str``

    Example:
        ``PostMergeSummaryOutput()``

    Args:
        summary: ``str``"""
    model_config = ConfigDict(extra="ignore")
    summary: str = ""
