"""The seven phases of one cycle, each a module, each entered at most once.

The order is the contract: refresh facts, fix intents, act physically, settle
durably, admit new work, report. An obligation a later phase creates for an
earlier one is never chased inside the same cycle — it is left in SQLite and
reported as ``NOW``, so that the normal path and the crash-recovery path are the
same path.
"""
