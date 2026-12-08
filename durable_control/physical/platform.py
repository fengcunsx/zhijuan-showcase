"""The thin operating-system layer under a real containment backend.

Everything platform-specific lives behind :class:`ContainmentPlatform`, and only
there: Windows ``ctypes`` calls, cgroup file operations and process-group
signals. The control flow that decides what a sighting means — which counts may
become ``EMPTY`` and which must stay ``UNKNOWN`` — lives once, in
``physical/backend.py``, and never branches on the platform (AGENTS.md rule 3).

A platform answers four questions about a containment identified by a stable
reference, and none of them writes to the control database:

* create it (idempotently);
* put a process into it;
* how many live processes it holds — or that it no longer exists at all;
* end every process in it.

It also gives the Worker two things it needs about *itself*: whether it really
runs inside the containment it was told about, and a hold that keeps the
containment's identity reachable for as long as the Worker lives (precheck C.2:
on Windows a Job's name vanishes with its last handle).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from durable_control.engine.backends import BackendCapabilities


class PlatformError(Exception):
    """Raised when an operating-system call failed.

        The backend turns this into ``BackendUnavailable``: failing to look proves
        nothing, and in particular never proves a containment empty.

    Example:
        If ``cgroup.procs`` cannot be read during an observation, the platform
        raises ``PlatformError``; ``ProcessContainmentBackend.observe`` turns
        that failed lookup into ``BackendUnavailable``, never EMPTY evidence.
    """


@runtime_checkable
class ContainmentHold(Protocol):
    """Something that keeps a containment's identity reachable while it is open.

    Example:
        A Worker holds its Windows Job handle until shutdown; ``release`` drops
        that process's reference without issuing an execution-state transition.
    """

    def release(self) -> None:
        """Let go. Idempotent.

        Returns:
            ``None`` after releasing the local handle; repeated calls are safe.

        Example:
            After a Worker exits, its hold is released so the Windows Job name
            disappears only when the last member/handle is gone.
        """
        ...


@runtime_checkable
class ContainmentPlatform(Protocol):
    """Operating-system containment primitives for one technology.

    Attributes:
        capabilities: Technology-level claims, including whether a positive
            empty member count proves the whole family empty and excludes late
            joins. A POSIX process group sets ``proves_empty=False``.
        absent_means_empty: Whether disappearance of the containment identity
            itself proves no process can survive; a kill-on-close Windows Job
            can provide this stronger absence contract.

    Example:
        ``ProcessContainmentBackend`` uses these two declarations to interpret
        the same ``member_count`` result without platform-specific branches: a
        POSIX group reporting zero remains UNKNOWN, while a proven empty Job
        may be EMPTY.
    """

    capabilities: BackendCapabilities
    absent_means_empty: bool

    def create(self, containment_ref: str) -> None:
        """Create the containment, or confirm it exists.

        Args:
            containment_ref: Stable identity persisted at T1, such as
                ``contain-novel7-ch12``.

        Raises:
            PlatformError: If it could not be created.

        Returns:
            ``None`` after creating the idempotent OS resource or confirming it
            already exists.

        Example:
            P5 creates ``contain-novel7-ch12`` before spawning the chapter
            exporter; a later retry may call create with the same persisted id.
        """
        ...

    def assign(self, containment_ref: str, pid: int) -> None:
        """Put a just-spawned process into the containment.

        Args:
            containment_ref: Existing OS resource named by the T1 reference.
            pid: Newly spawned process id, assigned before its launch spec is
                sent so it cannot execute outside its recorded fence.

        Raises:
            PlatformError: If the process could not be placed.

        Returns:
            ``None`` after membership is established; a failed assignment raises
            ``PlatformError`` and the spawner must keep the Worker unlaunched.

        Example:
            When the Worker process starts with pid 4821, the backend assigns
            pid 4821 to ``contain-novel7-ch12`` before sending its launch JSON.
        """
        ...

    def member_count(self, containment_ref: str) -> int | None:
        """Count the live processes in the containment.

        Args:
            containment_ref: Stable reference identifying the containment to
                count.

        Returns:
            Number of currently live members; zero is not by itself a proof of
            emptiness. ``None`` means the resource is absent, which only proves
            EMPTY when the platform's separate ``absent_means_empty`` contract
            allows it.

        Raises:
            PlatformError: If the count could not be established.

        Example:
            A cgroup reporting zero members can support EMPTY when
            ``proves_empty`` is true; a POSIX process-group probe returning zero
            means the group no longer answers but does not rule out descendants.
        """
        ...

    def terminate(self, containment_ref: str) -> None:
        """End every process in the containment. Idempotent.

        Args:
            containment_ref: Stable OS identity of the process family to end.

        Raises:
            PlatformError: If termination could not be requested.

        Returns:
            ``None`` when termination was requested or the resource was already
            absent. This is a request, not evidence that all members exited.

        Example:
            A FORCE stop asks the platform to terminate every member of
            ``contain-novel7-ch12``; the Engine still performs a later observe
            before sealing the containment EMPTY.
        """
        ...

    def release(self, containment_ref: str) -> None:
        """Drop this process's own reference to the containment. Idempotent.

        Args:
            containment_ref: Stable OS identity to release from this process's
            local handle map.

        Returns:
            ``None`` after dropping this platform instance's reference; it does
            not assert that the containment is empty.

        Example:
            After a verified EMPTY sighting, the backend releases its reference
            to ``contain-novel7-ch12`` so the OS can retire the resource.
        """
        ...

    def contains_current_process(self, containment_ref: str) -> bool:
        """Report whether the calling process runs inside the containment.

        Args:
            containment_ref: Reference from the Worker launch spec, which the
            Worker checks against its actual OS membership.

        Returns:
            ``True`` only when the platform positively identifies this process
            as a member; inability to verify should not authorize execution.

        Example:
            The Worker checks the launch's ``contain-novel7-ch12`` before
            accepting its fence; an uncontained process must refuse preparation.
        """
        ...

    def hold(self, containment_ref: str) -> ContainmentHold:
        """Keep the containment reachable for as long as the hold is open.

        Args:
            containment_ref: Current Worker containment whose identity must stay
                reachable for the process lifetime.

        Returns:
            A local hold that retains the OS resource identity until the Worker
            closes it; this is especially important for Windows Job handles.

        Raises:
            PlatformError: If the containment cannot be held.

        Example:
            A Worker that holds ``contain-novel7-ch12`` open prevents a
            kill-on-close Job from disappearing while that Worker is still a
            member.
        """
        ...
