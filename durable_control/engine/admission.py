"""P5's host-local admission filters, applied before ``claim_run`` is called.

Two things can make a READY Run unclaimable *on this host* without anything
being wrong with the Run:

* the host's containment backend cannot prove a containment EMPTY — a Group it
  created could then never be reaped, and the Run's execution position would
  never be released (goal section 4.2);
* the host has no Adapter matching the Run's exact binding and capability digest
  (core model 17.2, AD03).

Both are decided before T1, write nothing, spend no budget and fall back to
nothing. They are reported as typed blockers so a cycle that has only such Runs
is BLOCKED rather than IDLE, and — because the same predicate gates the scan,
the direct lane and the next-generation probe — never as immediate backlog, so
the Driver does not spin on them (CY17).

These are volatile facts about the host, not persisted facts about the Run. They
may only make the host do *less*; they never authorise anything.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from durable_control.engine.backends import BackendCapabilities
from durable_control.engine.report import Blocker, BlockerKind
from durable_control.model.run import Run


@runtime_checkable
class AdapterAvailability(Protocol):
    """Whether this host can execute a Run's exact Adapter binding.

    Example:
        The trusted registry implements this port by resolving the exact
        ``(kind, adapter_id, version, capability_digest)`` fixed on a READY Run.
    """

    def is_available(self, run: Run) -> bool:
        """Report whether the exact binding resolves on this host.

        Args:
            run: READY Run whose exact immutable binding the host would execute.

        Returns:
            ``True`` when an Adapter with the Run's ``(kind, adapter_id,
            adapter_version)`` is registered here with the same capability
            digest, and this host has not seen it rejected by a Worker.

        Example:
            The registry admits ``run-novel7-ch12-export`` only when it has the
            same ``MEMORY_EXTRACT / chapter-extractor / 2`` binding and saved
            capability digest; a different version or digest returns ``False``
            before T1.
        """
        ...


class AnyAdapterAvailable:
    """Availability for hosts with no registry wired: every binding is accepted.

        This is what the phase 3-4 Engine did, and what its in-memory acceptance
        tests still use: they exercise lifecycle, not adapters. A host that executes
        real work wires the trusted registry instead.

    Example:
        The in-memory lifecycle harness injects ``AnyAdapterAvailable`` when it
        tests durable state transitions without exercising a real registry.
    """

    def is_available(self, run: Run) -> bool:
        """Accept every binding.

        Args:
            run: READY Run; this test adapter deliberately ignores its binding.

        Returns:
            Always ``True``.

        Example:
            In a lifecycle-only harness, READY ``run-novel7-ch12-export`` returns
            ``True`` even when the harness has no concrete Adapter registry wired.
        """
        del run
        return True


def admission_blocker(
    run: Run,
    *,
    host_instance_id: str,
    capabilities: BackendCapabilities,
    adapters: AdapterAvailability,
) -> Blocker | None:
    """Return why this host must not claim a READY Run, or ``None``.

    Args:
        run: READY Run this host is deciding whether to claim.
        host_instance_id: This host's stable identity, used as the subject of a
            host-wide containment blocker.
        capabilities: Backend declaration of whether it can prove a whole
            containment EMPTY before reaping.
        adapters: Exact binding lookup for this host's trusted registry.

    Returns:
        A host-level ``CONTAINMENT_CANNOT_PROVE_EMPTY`` blocker when the backend
        cannot prove EMPTY — checked first, because no Run may be claimed here
        at all — otherwise a Run-level ``ADAPTER_UNAVAILABLE`` blocker when the
        binding does not resolve, otherwise ``None``.

    Example:
        If the selected backend cannot prove EMPTY, ``admission_blocker`` returns
        ``CONTAINMENT_CANNOT_PROVE_EMPTY`` for the host before consulting the
        chapter Run's Adapter. With a capable backend but no matching binding it
        returns ``ADAPTER_UNAVAILABLE`` for ``run.run_id``; with both checks
        satisfied it returns ``None`` and does not write or consume retry budget.
    """
    if not capabilities.proves_empty:
        return Blocker(
            kind=BlockerKind.CONTAINMENT_CANNOT_PROVE_EMPTY,
            subject=host_instance_id,
            detail=(
                f"{capabilities.backend_kind} cannot prove a containment empty; "
                "this host admits no work"
            ),
        )
    if not adapters.is_available(run):
        return Blocker(
            kind=BlockerKind.ADAPTER_UNAVAILABLE,
            subject=run.run_id,
            detail=(
                f"no adapter {run.kind}/{run.adapter_id}@{run.adapter_version} "
                f"with digest {run.capability_digest} on this host"
            ),
        )
    return None
