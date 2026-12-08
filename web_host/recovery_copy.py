"""Author-facing Web projection of persisted effect decisions."""

from collections.abc import Mapping
from typing import Any


def project_run_description(raw: Mapping[str, Any]) -> dict[str, str]:
    """Render bounded effect facts without forwarding control-plane identifiers."""
    facts = {key: value for key in ('title', 'goal', 'check')
             if isinstance(value := raw.get(key), str) and value}
    for key in ('known', 'unknown'):
        values = raw.get(key)
        if isinstance(values, str) and values:
            facts[key] = values
        elif isinstance(values, (list, tuple)):
            facts[key] = ' '.join(value for value in values if isinstance(value, str) and value)
    target = raw.get('target')
    if isinstance(target, Mapping):
        labels = [str(target[key]) for key in ('resource', 'path', 'file', 'chapter', 'world_id') if target.get(key)]
        if labels:
            facts['target'] = ' · '.join(dict.fromkeys(labels))
    elif isinstance(target, str) and target:
        facts['target'] = target
    return facts


def project_effects(
    effects: Mapping[str, Any], descriptions: Mapping[str, Mapping[str, Any]] | None = None,
    *, optional_ids: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Keep decisions and matching notices without projecting raw target identities.

    Args:
        effects: Persisted obligation bindings and registered notice versions.
        descriptions: Optional authorized, display-safe facts indexed by obligation ID.
        optional_ids: Open obligations the current recovery view has explicitly
            classified as non-blocking. They remain actionable but may be
            collapsed by the browser; omitted IDs stay visible by default.

    Returns:
        Browser copy of currently decidable obligations and their matching notices.
        The decision endpoint still rechecks the canonical binding when submitted.
    """
    descriptions = descriptions or {}
    optional_ids = optional_ids or set()
    available_notices = effects.get('waiver_notices', ())
    obligations = []
    notice_ids = set()
    for item in effects.get('obligations', ()):
        binding = item['binding']
        identity = binding['reconciliation_id']
        remote = str(binding.get('reason')) == 'REMOTE_UNCONFIRMED'
        can_waive = bool(binding.get('waivable'))
        prefix = 'remote-stop-waiver/' if remote else 'effect-waiver/'
        notice = next((notice['id'] for notice in available_notices if notice['id'].startswith(prefix)), None)
        if can_waive and notice:
            notice_ids.add(notice)
        obligation = {
            'binding': {'reconciliation_id': identity, 'resolvable': bool(binding.get('resolvable')),
                        'waivable': can_waive and notice is not None},
            'waived': bool(item.get('waived')),
            'description': project_run_description(descriptions[identity]) if identity in descriptions
                           else _default_description(remote),
            'waiver_notice_id': notice if can_waive else None,
        }
        if identity in optional_ids:
            obligation['optional'] = True
        obligations.append(obligation)
    return {'event': 'effects', 'obligations': obligations,
            'waiver_notices': [dict(notice) for notice in available_notices if notice['id'] in notice_ids]}


def _default_description(remote: bool) -> dict[str, str]:
    if remote:
        return {'title': '核对远端执行', 'unknown': '宿主尚未确认远端任务已经停止。'}
    return {'title': '核对工具或后台工作', 'unknown': '宿主尚未确认这次操作是否生效。'}
