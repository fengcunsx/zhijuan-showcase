"""Execution Adapter contract and trusted registry (core model section 17).

Nothing here depends on SQLite, the persistence layer, the Engine or the physical
layer: this package is what Adapters import, and an architecture test holds its
import closure to that (AD08).
"""
