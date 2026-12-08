"""The registered texts a person is shown before waiving an obligation (Q23 design §2.5, R18).

A waiver records *which* notice the person was shown, by id and digest, so the
audit can say what warning accompanied the decision. The registry is
append-only: a published version's text is never edited or removed, and a
change of even one character is a new version. An architecture test compares
this registry with the published digests committed beside it.

This proves only that the entry accepted an answer naming a registered notice
version; it does not prove that a person read it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True, slots=True)
class RiskNotice:
    """One published version of a risk notice.

    Attributes:
        notice_id: Versioned identifier shown beside the waiver choice, such as
            ``"effect-waiver/v1"``.
        text: Immutable warning displayed to the person before submitting a
            waiver, including its statements about unknown effects.

    Example:
        The ``"effect-waiver/v1"`` notice text explains that a chapter write
        whose external effect cannot be confirmed stays permanently unknown.
    """

    notice_id: str
    text: str

    @property
    def digest(self) -> str:
        """Return the sha256 of the text's UTF-8 bytes.

        Returns:
            Lowercase SHA-256 hex digest of the exact UTF-8 notice text. This is
            the digest a submitted waiver must carry.

        Example:
            ``RISK_NOTICES["effect-waiver/v1"].digest`` is the fingerprint
            persisted with a waiver for that exact notice version.
        """
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


_EFFECT_WAIVER_V1 = RiskNotice(
    notice_id="effect-waiver/v1",
    text=(
        "你正在放弃对一项外部效果的核对。系统无法确认这项操作是否真的在外部生效了"
        "（例如邮件是否已发出、费用是否已扣除）。放弃之后：\n"
        "1. 这项效果将被永久记录为“效果仍未知”，不会被当作已发生或未发生；\n"
        "2. 系统不会因此自动重试这项操作；\n"
        "3. 会话可以归档，但这条记录会一直保留；\n"
        "4. 如果之后查明了事实，仍然可以补充说明。\n"
        "只有在你接受“这项效果可能已经发生、也可能没有发生”的风险时，才应放弃。"
    ),
)

_REMOTE_STOP_WAIVER_V1 = RiskNotice(
    notice_id="remote-stop-waiver/v1",
    text=(
        "你正在放弃对远端停止状态的确认。远端可能仍在运行。"
        "放弃之后，系统不会自动重发这项请求；会话可以归档，"
        "但远端停止状态仍会被永久记录为未知。"
    ),
)

#: Every published notice, by id. Append only.
RISK_NOTICES: Mapping[str, RiskNotice] = MappingProxyType(
    {notice.notice_id: notice for notice in (_EFFECT_WAIVER_V1, _REMOTE_STOP_WAIVER_V1)}
)

#: The version an entry shows today.
CURRENT_WAIVER_NOTICE = _EFFECT_WAIVER_V1.notice_id


class UnregisteredRiskNotice(ValueError):
    """An answer named a notice version that is not registered, or the wrong digest.

    Example:
        ``require_registered`` raises this if a waiver names an unknown notice
        version or supplies a digest that does not match its published text.
    """


def require_registered(notice_id: str, digest: str) -> RiskNotice:
    """Return the registered notice an answer names, or refuse.

    Args:
        notice_id: Published warning version named by the answer, e.g.
            ``"effect-waiver/v1"``.
        digest: SHA-256 digest the answer captured when that text was shown.

    Returns:
        The immutable ``RiskNotice`` for the given ID and matching digest.

    Raises:
        UnregisteredRiskNotice: If the version is unknown or the digest differs.

    Example:
        Supplying ``RISK_NOTICES["effect-waiver/v1"].digest`` with that ID
        returns the registered effect-waiver notice; changing one digest
        character raises ``UnregisteredRiskNotice``.
    """
    notice = RISK_NOTICES.get(notice_id)
    if notice is None:
        raise UnregisteredRiskNotice(f"risk notice {notice_id!r} is not registered")
    if notice.digest != digest:
        raise UnregisteredRiskNotice(f"risk notice {notice_id!r} does not have digest {digest!r}")
    return notice


__all__ = [
    "CURRENT_WAIVER_NOTICE",
    "RISK_NOTICES",
    "RiskNotice",
    "UnregisteredRiskNotice",
    "require_registered",
]
