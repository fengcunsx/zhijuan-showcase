"""The only place in this package that contains SQL.

``durable_control.model`` is pure domain and ``durable_control.schema`` owns the
DDL; every read and every write of a control row happens here, through the narrow
unit-of-work commands in :mod:`durable_control.persistence.commands` and the
read-only projections in :mod:`durable_control.persistence.queries`.
"""
