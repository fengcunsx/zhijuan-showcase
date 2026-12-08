from graphMemory.models.registry import RELATION_BLACKLIST, RELATION_REGISTRY


def validate_relation(source_type: str, target_type: str, relation: str) -> dict:
    """Blacklist-based relation validation. Returns {valid, reason?, warning?}.

    Args:
        source_type: ``str``
        target_type: ``str``
        relation: ``str``

    Returns:

        ``dict`` value

    Example:
        ``result = validate_relation(source_type="tcjbf", target_type="tcjbf", relation="tcjbf")``"""
    if relation not in RELATION_REGISTRY:
        return {"valid": True, "warning": f"未注册的关系类型: {relation}"}

    blacklist = RELATION_BLACKLIST.get(relation, [])
    for blocked_source, blocked_target in blacklist:
        source_match = blocked_source == "*" or blocked_source == source_type
        target_match = blocked_target == "*" or blocked_target == target_type
        if source_match and target_match:
            return {
                "valid": False,
                "reason": f"荒谬的类型组合: {source_type}-[{relation}]->{target_type}",
            }

    meta = RELATION_REGISTRY[relation]
    expected_source = source_type in meta.source_types
    expected_target = target_type in meta.target_types
    if not (expected_source and expected_target):
        return {
            "valid": True,
            "warning": f"非典型类型对: {source_type}-[{relation}]->{target_type}",
        }

    return {"valid": True, "warning": None}
