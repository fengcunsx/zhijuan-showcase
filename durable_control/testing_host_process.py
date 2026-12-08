"""A real host in its own process, so a test can kill it the way a crash would.

``python -m durable_control.testing_host_process <database> <directory>
<run_id> <script> [<marker>]`` creates one scripted Run, drives the Engine until
that Run's Worker has been given the Handler gate, prints ``GATED
<containment_ref>`` and keeps ticking until it is killed. The test then kills
this process hard — no cleanup, no graceful shutdown — and plays the replacement
host itself (E16, and the Windows replacement-Reaper gate).
"""

from __future__ import annotations

import sys
from pathlib import Path

from durable_control.model.enums import AttemptStage
from durable_control.testing_processes import attach_process_host


def main(argv: list[str]) -> int:
    """Start a real-process test host and hold it after the Worker gate opens.

    Args:
        argv: Four or five positional strings: database path, containment directory,
            Run id, Handler script, and optional marker passed to the script.

    Returns:
        Exit code ``2`` when arguments are invalid. For valid arguments this
        process keeps ticking after it prints ``GATED <containment_ref>`` so the
        parent test can kill it as a crash-recovery scenario.

    Example:
        E16 starts this module with its isolated database, host directory,
        ``run-1``, ``await_file`` and a release-file path. It reads the flushed
        ``GATED <containment_ref>`` line, kills this process without cleanup, then
        lets a replacement host recover the same Worker."""
    if len(argv) not in (4, 5):
        print("usage: database directory run_id script [marker]", file=sys.stderr)
        return 2
    database, directory, run_id, script = argv[:4]
    extra = {"marker": argv[4]} if len(argv) == 5 else {}
    host = attach_process_host(Path(database), Path(directory), lease_us=3_000_000)
    host.create(run_id, script, **extra)

    def gated() -> bool:
        """Check whether this Run's current Worker has entered RUNNING and received GATE.

        The poll becomes true only when the Run has a current Attempt in RUNNING
        and the supervisor confirms gate delivery for that Attempt's containment.
        This prevents the test from killing the host before the Handler may have run.

        Returns:
            ``True`` after gate delivery; ``False`` while the Run has no current
            Attempt, the Attempt is not RUNNING, or the supervisor has not delivered GATE.

        Example:
            In E16, the ``run-1`` ``await_file`` Worker leaves this poll false
            until its Attempt is RUNNING and the supervisor reports GATE delivery;
            then ``main`` prints its containment reference for the parent to kill
            the host process."""
        run = host.scenario.run(run_id)
        if run.current_attempt_id is None:
            return False
        attempt = host.scenario.attempt(run.current_attempt_id)
        if attempt.stage is not AttemptStage.RUNNING:
            return False
        containment = host.scenario.group_of(attempt.attempt_id).containment_ref
        return host.supervisor.gate_delivered(containment)

    host.tick_until(gated, timeout_s=60)
    run = host.scenario.run(run_id)
    assert run.current_attempt_id is not None
    containment = host.scenario.group_of(run.current_attempt_id).containment_ref
    print(f"GATED {containment}", flush=True)
    while True:
        host.tick_until(lambda: False, timeout_s=3600)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
