"""Why an execution was refused before the Handler gate, and how far that reaches.

A refusal before the gate (core model AD04, revised 2026-09-23; ADR-0029 §20)
has one of two scopes, and the scope is **derived** from a closed reason by the
single table below — an Adapter names what it found, never how far it reaches:

* ``BINDING`` — this host cannot run the Run's exact binding (it is not
  registered here, or registered with another capability digest). The Attempt
  is sealed ``ADAPTER_REJECTED``, the Run returns to admission, and the host
  stops admitting that binding: every Run bound to it is BLOCKED here alike.
* ``RUN`` — this Run can never run as it stands (its input, authorization or
  checkpoint does not match, or a precondition no longer holds). The Attempt is
  sealed ``PREPARE_REFUSED`` and the Run ends FAILURE ``PREPARE_REFUSED`` after
  its Group is reaped, with no retry and no budget. Other Runs of the binding
  are unaffected; re-authorizing means creating a new Run.
"""

from __future__ import annotations

import enum
from types import MappingProxyType


class RejectionReason(enum.StrEnum):
    """Closed reasons a Worker may refuse a Run before its Handler gate.

        Example:
            A digest change between the parent and Worker is ``CAPABILITY_DIGEST_MISMATCH``; a malformed chapter input is ``INPUT_MALFORMED``.
    """

    BINDING_UNRESOLVED = "BINDING_UNRESOLVED"
    CAPABILITY_DIGEST_MISMATCH = "CAPABILITY_DIGEST_MISMATCH"
    INPUT_DIGEST_MISMATCH = "INPUT_DIGEST_MISMATCH"
    INPUT_MALFORMED = "INPUT_MALFORMED"
    AUTHORIZATION_MISMATCH = "AUTHORIZATION_MISMATCH"
    CHECKPOINT_MISMATCH = "CHECKPOINT_MISMATCH"
    PRECONDITION_NOT_MET = "PRECONDITION_NOT_MET"


class RejectionScope(enum.StrEnum):
    """How broadly a typed pre-Handler refusal affects admission.

        Example:
            Binding mismatch blocks the exact Adapter binding on this host; malformed input affects only the one Run.
    """

    BINDING = "BINDING"
    RUN = "RUN"


#: The one place a reason's scope is decided.
_SCOPE_OF = MappingProxyType(
    {
        RejectionReason.BINDING_UNRESOLVED: RejectionScope.BINDING,
        RejectionReason.CAPABILITY_DIGEST_MISMATCH: RejectionScope.BINDING,
        RejectionReason.INPUT_DIGEST_MISMATCH: RejectionScope.RUN,
        RejectionReason.INPUT_MALFORMED: RejectionScope.RUN,
        RejectionReason.AUTHORIZATION_MISMATCH: RejectionScope.RUN,
        RejectionReason.CHECKPOINT_MISMATCH: RejectionScope.RUN,
        RejectionReason.PRECONDITION_NOT_MET: RejectionScope.RUN,
    }
)


def scope_of(reason: RejectionReason) -> RejectionScope:
    """Return the scope assigned to a closed Worker refusal reason.

        Args:
            reason: Typed pre-Handler refusal from binding, input, authorization, checkpoint or precondition verification.

        Returns:
            BINDING for unresolved/digest-mismatched Adapter references; RUN for input, authorization, checkpoint and precondition refusals.

        Example:
            ``scope_of(CAPABILITY_DIGEST_MISMATCH)`` returns BINDING; ``scope_of(INPUT_MALFORMED)`` returns RUN.
    """
    return _SCOPE_OF[reason]
