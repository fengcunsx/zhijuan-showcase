from graphMemory.models.dataclasses import RelationMeta

RELATION_REGISTRY: dict[str, RelationMeta] = {
    "BELONGS_TO": RelationMeta(
        source_types=["人物"],
        target_types=["势力"],
        triggers_label=True,
        reversible=False,
        typical_roles=["长老", "弟子", "外门弟子", "内门弟子", "客卿", "暗探"],
    ),
    "LEADS": RelationMeta(
        source_types=["人物"],
        target_types=["势力"],
        triggers_label=True,
        reversible=False,
        typical_roles=["宗主", "阁主", "族长", "盟主"],
    ),
    "ALLY_OF": RelationMeta(
        source_types=["势力"],
        target_types=["势力"],
        triggers_label=False,
        reversible=True,
    ),
    "HOSTILE_TO": RelationMeta(
        source_types=["势力"],
        target_types=["势力"],
        triggers_label=False,
        reversible=True,
    ),
    "APPRENTICE_OF": RelationMeta(
        source_types=["人物"],
        target_types=["人物"],
        triggers_label=False,
        reversible=False,
    ),
    "PARENT_OF": RelationMeta(
        source_types=["人物"],
        target_types=["人物"],
        triggers_label=False,
        reversible=False,
    ),
    "SIBLING_OF": RelationMeta(
        source_types=["人物"],
        target_types=["人物"],
        triggers_label=False,
        reversible=True,
    ),
    "FRIEND_OF": RelationMeta(
        source_types=["人物"],
        target_types=["人物"],
        triggers_label=False,
        reversible=True,
    ),
    "ENEMY_OF": RelationMeta(
        source_types=["人物"],
        target_types=["人物"],
        triggers_label=False,
        reversible=False,
    ),
    "LOVES": RelationMeta(
        source_types=["人物"],
        target_types=["人物"],
        triggers_label=False,
        reversible=False,
    ),
    "SERVES": RelationMeta(
        source_types=["人物"],
        target_types=["人物"],
        triggers_label=False,
        reversible=False,
    ),
    "KNOWS": RelationMeta(
        source_types=["人物", "势力"],
        target_types=["人物", "势力", "物品", "地点", "概念"],
        triggers_label=False,
        reversible=False,
    ),
    "OWNS": RelationMeta(
        source_types=["人物"],
        target_types=["物品"],
        triggers_label=False,
        reversible=False,
    ),
    "CREATED_BY": RelationMeta(
        source_types=["物品", "概念"],
        target_types=["人物"],
        triggers_label=False,
        reversible=False,
    ),
    "LEARNS": RelationMeta(
        source_types=["人物"],
        target_types=["概念"],
        triggers_label=False,
        reversible=False,
    ),
    "LOCATED_IN": RelationMeta(
        source_types=["地点", "势力", "物品"],
        target_types=["地点"],
        triggers_label=False,
        reversible=False,
    ),
    "RELATED_TO": RelationMeta(
        source_types=["人物", "势力", "物品", "地点", "概念"],
        target_types=["人物", "势力", "物品", "地点", "概念"],
        triggers_label=False,
        reversible=False,
    ),
    "PARTICIPATED_IN": RelationMeta(
        source_types=["人物", "势力", "物品", "地点", "概念"],
        target_types=["事件"],
        triggers_label=True,
        reversible=False,
    ),
}

LABEL_TRIGGER_RELATIONS: set[str] = {"BELONGS_TO", "LEADS", "PARTICIPATED_IN"}

RELATION_BLACKLIST: dict[str, list[tuple[str, str]]] = {
    "PARENT_OF": [
        ("物品", "*"), ("概念", "*"), ("势力", "*"),
        ("*", "物品"), ("*", "概念"),
    ],
    "SIBLING_OF": [
        ("物品", "*"), ("概念", "*"), ("势力", "*"),
        ("*", "物品"), ("*", "概念"),
    ],
    "APPRENTICE_OF": [
        ("物品", "*"), ("概念", "*"),
        ("*", "物品"), ("*", "概念"),
    ],
    "LOVES": [
        ("物品", "*"), ("概念", "*"), ("势力", "*"), ("地点", "*"),
    ],
    "BELONGS_TO": [
        ("物品", "*"), ("概念", "*"), ("地点", "*"),
    ],
}

ENTITY_TYPES = {"人物", "势力", "物品", "地点", "概念", "事件"}


def get_relation_meta(relation: str) -> RelationMeta | None:
    """Look up the registered endpoint/type constraints for one graph relation.

Args:
    relation: Canonical relation name such as ``"BELONGS_TO"``.

Returns:
    RelationMeta | None: Metadata for a registered relation, or ``None`` when the name is not in ``RELATION_REGISTRY``.

Example:
    Write validation asks for ``get_relation_meta("BELONGS_TO")`` to check whether the source and target entity types are allowed; an unknown relation is reported as missing metadata."""
    return RELATION_REGISTRY.get(relation)
