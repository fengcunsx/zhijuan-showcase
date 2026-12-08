"""Aggregate-oriented SQLite persistence for MainAgent control state.

Concrete repositories are imported from their modules so loading Session schema
does not eagerly construct the separate continuation/effect dependency graph.
"""
