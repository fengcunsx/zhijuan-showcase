"""Windows Job Object containment.

Evidence contract (precheck C.2, corrected by measurement on 2026-09-23):

* The Job is created with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` and without
  either breakaway flag, so every descendant of a member is itself a member and
  cannot leave.
* Only the supervisor that launched the Worker ever uses
  ``JOB_OBJECT_ASSIGN_PROCESS``, once, before T2. After that nobody adds members,
  so ``ActiveProcesses == 0`` covers the whole containment and excludes a late
  join.
* A named Job loses its name when its **last handle** closes, even if members
  are alive. With kill-on-close that moment is also the moment the kernel ends
  every member, so "the name does not resolve" means no member can run. To keep
  the Job reachable after the supervisor dies (E16), the Worker holds its own
  handle for its whole life (:meth:`hold`); a replacement Reaper then reopens the
  same Job by name.

All ``ctypes`` detail stays in this module.
"""

from __future__ import annotations

import os
import threading

from durable_control.engine.backends import BackendCapabilities
from durable_control.model.enums import BackendKind
from durable_control.physical.platform import ContainmentHold, PlatformError
from durable_control.physical.resources import WorkerLimits, ResourceUsage

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _KILL_ON_JOB_CLOSE = 0x00002000
    _EXTENDED_LIMIT_INFORMATION = 9
    _BASIC_ACCOUNTING_INFORMATION = 1
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _JOB_QUERY = 0x0004
    _JOB_TERMINATE = 0x0008
    _JOB_ASSIGN = 0x0001
    _ERROR_FILE_NOT_FOUND = 2
    _TERMINATION_EXIT_CODE = 73

    class _BasicLimits(ctypes.Structure):
        """Represent the Windows JOBOBJECT_BASIC_LIMIT_INFORMATION structure passed to SetInformationJobObject.

        Example:
            ``WindowsJobPlatform.create("contain-novel7-ch12")`` sets
            ``LimitFlags`` to ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` before
            retaining the new Job handle.
        """
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        """Represent the I/O operation and transfer counters returned for a Windows Job Object.

        Example:
            ``_ExtendedLimits`` embeds these counters because Windows requires
            the full extended-limits structure when setting the Job's
            kill-on-close flag.
        """
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _ExtendedLimits(ctypes.Structure):
        """Represent the extended Windows Job Object limits, including basic limits and I/O counters.

        Example:
            ``WindowsJobPlatform.create`` passes this structure to
            ``SetInformationJobObject`` after enabling the kill-on-close bit.
        """
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _Accounting(ctypes.Structure):
        """Represent process counts and CPU-time accounting queried from a Windows Job Object.

        Example:
            ``WindowsJobPlatform.member_count("contain-novel7-ch12")`` fills
            ``ActiveProcesses`` through ``QueryInformationJobObject`` and returns
            that count as the containment observation.
        """
        _fields_ = [
            ("TotalUserTime", ctypes.c_longlong),
            ("TotalKernelTime", ctypes.c_longlong),
            ("ThisPeriodTotalUserTime", ctypes.c_longlong),
            ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
            ("TotalPageFaultCount", wintypes.DWORD),
            ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD),
            ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    _kernel32.OpenJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID,
    ]
    _kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.IsProcessInJob.argtypes = [
        wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL),
    ]
    _kernel32.IsProcessInJob.restype = wintypes.BOOL
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL


def job_name(containment_ref: str) -> str:
    """Return the session-local kernel name of a containment's Job.

    Args:
        containment_ref: Stable Group/T1 identity used to derive a
            session-local kernel Job name.

    Returns:
        Name ``Local\\NovelAGI-dc-`` followed by the exact containment
        reference.

    Example:
        ``job_name("contain-novel7-ch12")`` returns
        ``"Local\\NovelAGI-dc-contain-novel7-ch12"``.
    """
    return "Local\\NovelAGI-dc-" + containment_ref


def _fail(what: str) -> PlatformError:
    """Build a platform error from the thread's last Windows error.

    Args:
        what: Failed Win32 API name, such as ``"CreateJobObjectW"`` or
            ``"TerminateJobObject"``.

    Returns:
        ``PlatformError`` with the API name, Windows error message, and numeric
        last-error code.

    Example:
        If ``CreateJobObjectW`` fails with last error 2,
        ``_fail("CreateJobObjectW")`` includes both the formatted error and
        ``(2)`` for diagnosis.
    """
    code = ctypes.get_last_error()
    return PlatformError(f"{what} failed: {ctypes.FormatError(code)} ({code})")


class _WorkerHold:
    """A Worker's own handle to its Job, kept for the Worker's lifetime.

    Args:
        handle: Open Job Object handle returned by ``OpenJobObjectW``; the hold
            owns this reference until ``release``.

    Example:
        ``WindowsJobPlatform.hold`` opens the named Job and returns this object
        so the Worker keeps the kill-on-close Job reachable for its lifetime.
    """

    __slots__ = ("_handle",)

    def __init__(self, handle: int) -> None:
        """Keep a handle.

        Args:
            handle: Open Job handle owned exclusively by this hold.

        Returns:
            ``None`` after retaining the open Job handle for this hold. The
            handle remains owned until ``release`` closes it.

        Example:
            ``WindowsJobPlatform.hold("contain-novel7-ch12")`` constructs a
            hold around the opened Job handle; the Worker releases it on shutdown.
        """
        self._handle: int | None = handle

    def release(self) -> None:
        """Close the handle. Idempotent.

        Returns:
            ``None`` after closing this hold's Job handle and clearing its
            reference. Repeated calls are safe because the handle is cleared.

        Example:
            When the Worker exits, ``worker_hold.release()`` closes that
            process's Job reference; kill-on-close applies only if it was the
            final handle.
        """
        if self._handle:
            _kernel32.CloseHandle(self._handle)
            self._handle = None


class WindowsJobPlatform:
    """:class:`~durable_control.physical.platform.ContainmentPlatform` on Job Objects.

        One instance per process. It caches the handles it opened, because a handle
        is also what keeps a Job reachable; :meth:`release` drops one once the
        containment has been proven empty.

    Attributes:
        capabilities: Job Objects can prove EMPTY.
        absent_means_empty: ``True`` — see the module docstring.

    Example:
        On a Windows host, ``platform = platform_for(BackendKind.JOB_OBJECT)``
        selects this implementation and initializes its verified JOB_OBJECT
        capability. The constructor raises ``PlatformError`` on non-Windows hosts;
        this example is intentionally Windows-only.
    """

    absent_means_empty = True

    def __init__(self, *, limits: WorkerLimits = WorkerLimits()) -> None:
        """Prepare an empty handle cache and retain the host's Worker budget.

        Args:
            limits: Memory/process caps applied when creating a Job. Explicit
                None disables an individual cap for profiling.

        Raises:
            PlatformError: If this is not Windows.

        Returns:
            ``None`` after initializing the local Job-handle cache and lock.

        Example:
            On Windows, ``platform_for(BackendKind.JOB_OBJECT)`` constructs the
            platform with ``capabilities.proves_empty is True``; on other hosts
            that selection raises ``PlatformError``.
        """
        if os.name != "nt":
            raise PlatformError("Windows Job Objects are only available on Windows")
        self.capabilities = BackendCapabilities(
            backend_kind=BackendKind.JOB_OBJECT, proves_empty=True, platform_verified=True
        )
        self._limits = limits
        self._handles: dict[str, int] = {}
        self._lock = threading.Lock()

    def create(self, containment_ref: str) -> None:
        """Create the kill-on-close Job, or open the existing one.

        Args:
            containment_ref: Stable persisted identity used as the kernel Job
                name suffix.

        Raises:
            PlatformError: If the Job could not be created or configured.

        Returns:
            ``None`` after opening/configuring a new kill-on-close Job or
            returning early for a handle already cached by this instance.

        Example:
            Creating ``contain-novel7-ch12`` sets kill-on-close without either
            breakaway flag, then stores its handle; repeating create on this
            instance reuses that cached handle.
        """
        with self._lock:
            if containment_ref in self._handles:
                return
            handle = _kernel32.CreateJobObjectW(None, job_name(containment_ref))
            if not handle:
                raise _fail("CreateJobObjectW")
            limits = _ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
            if self._limits.memory_bytes is not None:
                limits.BasicLimitInformation.LimitFlags |= 0x00000200  # JOB_MEMORY
                limits.JobMemoryLimit = self._limits.memory_bytes
            if self._limits.processes is not None:
                limits.BasicLimitInformation.LimitFlags |= 0x00000008  # ACTIVE_PROCESS
                limits.BasicLimitInformation.ActiveProcessLimit = self._limits.processes
            if not _kernel32.SetInformationJobObject(
                handle, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
            ):
                error = _fail("SetInformationJobObject")
                _kernel32.CloseHandle(handle)
                raise error
            self._handles[containment_ref] = handle

    def assign(self, containment_ref: str, pid: int) -> None:
        """Put a process into the Job.

        Args:
            containment_ref: Job identity previously created or opened by this
                platform instance.
            pid: Newly spawned Worker process id, assigned before launch
                credentials are sent.

        Raises:
            PlatformError: If the Job is unknown here or the assignment failed.

        Returns:
            ``None`` after assigning the process. The temporary process handle
            is closed in all cases; failures raise ``PlatformError``.

        Example:
            The spawner assigns the newly started Worker pid to
            ``contain-novel7-ch12`` before sending its launch envelope; assigning
            an unknown local Job raises ``PlatformError``.
        """
        with self._lock:
            handle = self._handles.get(containment_ref)
            if handle is None:
                raise PlatformError(f"job {containment_ref!r} was not created by this host")
            process = _kernel32.OpenProcess(
                _PROCESS_TERMINATE | _PROCESS_SET_QUOTA | _PROCESS_QUERY_LIMITED_INFORMATION,
                False,
                pid,
            )
            if not process:
                raise _fail("OpenProcess")
            try:
                if not _kernel32.AssignProcessToJobObject(handle, process):
                    raise _fail("AssignProcessToJobObject")
            finally:
                _kernel32.CloseHandle(process)

    def member_count(self, containment_ref: str) -> int | None:
        """Count the Job's live processes.

        Args:
            containment_ref: Job identity, opened by name if it is not in the
                local handle cache.

        Returns:
            ``ActiveProcesses`` from Job accounting; ``None`` only when Windows
            reports that the named Job no longer exists. Since a Job cannot
            break away and no later assignment is allowed, zero supports EMPTY.

        Raises:
            PlatformError: If the Job could not be opened or queried.

        Example:
            A query returning ``ActiveProcesses == 0`` proves the whole Job is
            empty; a missing name returns ``None`` and is also conclusive under
            the kill-on-close last-handle contract.
        """
        with self._lock:
            handle = self._open(containment_ref)
            if handle is None:
                return None
            accounting = _Accounting()
            if not _kernel32.QueryInformationJobObject(
                handle,
                _BASIC_ACCOUNTING_INFORMATION,
                ctypes.byref(accounting),
                ctypes.sizeof(accounting),
                None,
            ):
                raise _fail("QueryInformationJobObject")
            return int(accounting.ActiveProcesses)

    def resource_usage(self, containment_ref: str) -> ResourceUsage:
        """Read the Job's committed-memory peak and current active members.

        Returns:
            Kernel peak bytes and active process count; zeroes if the named Job
            no longer exists. WSL VM processes are outside this Windows Job.

        Raises:
            PlatformError: Opening or querying an existing Job fails.
        """
        with self._lock:
            handle = self._open(containment_ref)
            if handle is None:
                return ResourceUsage(0, 0)
            limits = _ExtendedLimits()
            accounting = _Accounting()
            for kind, value in ((_EXTENDED_LIMIT_INFORMATION, limits), (_BASIC_ACCOUNTING_INFORMATION, accounting)):
                if not _kernel32.QueryInformationJobObject(handle, kind, ctypes.byref(value), ctypes.sizeof(value), None):
                    raise _fail('QueryInformationJobObject')
            return ResourceUsage(int(limits.PeakJobMemoryUsed), int(accounting.ActiveProcesses))

    def terminate(self, containment_ref: str) -> None:
        """End every process in the Job.

        Args:
            containment_ref: Job identity whose full member family should be
                terminated.

        Raises:
            PlatformError: If termination could not be requested.

        Returns:
            ``None`` if the Job is absent or after ``TerminateJobObject`` accepts
            the request; a later accounting observation confirms no members.

        Example:
            A FORCE stop invokes ``TerminateJobObject`` with exit code 73 for
            ``contain-novel7-ch12``; the backend later observes the Job before
            it commits an EMPTY terminal fact.
        """
        with self._lock:
            handle = self._open(containment_ref)
            if handle is None:
                return
            if not _kernel32.TerminateJobObject(handle, _TERMINATION_EXIT_CODE):
                raise _fail("TerminateJobObject")

    def release(self, containment_ref: str) -> None:
        """Close this process's handle to the Job.

        Args:
            containment_ref: Job identity whose cached handle is to be closed.

        Returns:
            ``None`` after closing and removing this instance's handle, if one
            was cached. The Worker may still hold the Job open.

        Example:
            After verified EMPTY for ``contain-novel7-ch12``, the Reaper drops
            its cached handle; the Worker hold is a separate handle lifetime.
        """
        with self._lock:
            handle = self._handles.pop(containment_ref, None)
            if handle:
                _kernel32.CloseHandle(handle)

    def contains_current_process(self, containment_ref: str) -> bool:
        """Report whether this process is a member of the named Job.

        Args:
            containment_ref: Job name derived from the Worker launch's persisted
                containment reference.

        Returns:
            ``True`` only when the named Job opens and Windows reports the
            current process is a member; missing Job or failed membership query
            returns ``False``.

        Example:
            Before preparing a chapter Worker, the runtime checks its named Job;
            a process that did not enter ``contain-novel7-ch12`` fails this
            membership check and does not execute the Handler.
        """
        handle = _kernel32.OpenJobObjectW(_JOB_QUERY, False, job_name(containment_ref))
        if not handle:
            return False
        try:
            inside = wintypes.BOOL(False)
            if not _kernel32.IsProcessInJob(
                _kernel32.GetCurrentProcess(), handle, ctypes.byref(inside)
            ):
                return False
            return bool(inside.value)
        finally:
            _kernel32.CloseHandle(handle)

    def hold(self, containment_ref: str) -> ContainmentHold:
        """Open and keep a handle to the named Job for the caller's lifetime.

        Args:
            containment_ref: Name of the Job the Worker must keep reachable for
                the duration of its process.

        Returns:
            ``_WorkerHold`` owning an open query handle to the Job.

        Raises:
            PlatformError: If the Job does not resolve.

        Example:
            The Worker opens the Job by name and holds that handle while running;
            after the supervisor dies, this handle keeps the kill-on-close Job
            name available for a replacement Reaper to reopen.
        """
        handle = _kernel32.OpenJobObjectW(_JOB_QUERY, False, job_name(containment_ref))
        if not handle:
            raise _fail("OpenJobObjectW")
        return _WorkerHold(handle)

    def _open(self, containment_ref: str) -> int | None:
        """Return a cached handle, opening the Job by name when needed.

            Must be called with the lock held.

        Args:
            containment_ref: Stable reference used to derive the Job name.

        Returns:
            Cached/open Job handle, or ``None`` when Windows reports the name
            does not exist.

        Raises:
            PlatformError: For any failure other than "not found".

        Example:
            With a cached handle, ``_open("contain-novel7-ch12")`` returns it;
            after all process and host handles close, FILE_NOT_FOUND returns
            ``None`` and supports the absence-means-empty contract.
        """
        handle = self._handles.get(containment_ref)
        if handle:
            return handle
        handle = _kernel32.OpenJobObjectW(
            _JOB_QUERY | _JOB_TERMINATE, False, job_name(containment_ref)
        )
        if not handle:
            if ctypes.get_last_error() == _ERROR_FILE_NOT_FOUND:
                return None
            raise _fail("OpenJobObjectW")
        self._handles[containment_ref] = handle
        return handle
