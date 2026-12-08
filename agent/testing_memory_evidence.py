"""Small, explicitly injected graph-state port for offline extraction fixtures."""

from copy import deepcopy
from graphMemory.extraction import GraphCell


class FixtureExtractionStore:
    """Keep semantic fixture cells in memory; never initializes a database or client."""

    def __init__(self):
        self.cells = {}

    def snapshot(self):
        return deepcopy(self.cells)

    def patch(self, before, after):
        assert self.cells == before
        self.cells = deepcopy(after)

    def delete_created(self, cells):
        for cell in cells:
            self.cells.pop(cell.key, None)

    def delete_versions(self, before, after):
        pass


def empty_extraction_store(self, novel_id):
    """Supply a fresh empty transaction for fixtures whose runner performs no graph effects."""
    return FixtureExtractionStore()
