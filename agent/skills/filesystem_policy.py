"""Shared host-filesystem safety policies for Skill packages."""

import os
import stat


def is_reparse_point(stat_result: os.stat_result) -> bool:
    """Return whether a non-following stat result identifies a Windows reparse point.

    Package scanners use this check alongside ``lstat`` and regular-file/directory
    checks so junctions and other link-like entries cannot bypass package containment.

    Args:
        stat_result: Result from ``Path.lstat`` or ``DirEntry.stat(follow_symlinks=False)``.
            Shape: ``os.stat_result``; example:
            ``stat_result=Path("source/references/guide.md").lstat()``.

    Returns:
        ``True`` when the platform exposes the reparse-point bit and it is set;
        otherwise ``False``. A normal fixture guide file returns ``False``.

    Example:
        ``is_reparse_point(Path("source/references/guide.md").lstat())``
    """

    attributes = getattr(stat_result, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)
