"""Frontend asset location and the shared missing-build instructions."""
from pathlib import Path

MISSING_BUILD = '网页尚未构建。请运行 npm --prefix web ci，然后运行 npm --prefix web run build。'


def frontend_dist() -> Path:
    """Locate installed repository assets without creating or changing web files."""
    return Path(__file__).resolve().parents[1] / 'web/dist'
