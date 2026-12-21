"""Run fatal-error cases in isolated processes, with a bounded MPI lifetime."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


def mpi_launcher(ranks: int) -> list[str]:
    if ranks == 1:
        return []
    sibling = Path(sys.executable).with_name("mpiexec")
    return [str(sibling) if sibling.exists() else "mpiexec", "-n", str(ranks)]


ABORT_MARKER = "amrex::Abort"
RAISE_MARKER = "pyquokka.errors.FatalRuntimeError"


def assert_aborts(command: list[str], expected: str, *, cwd: Path,
                  launcher: list[str] | None = None) -> None:
    """The case must end in amrex::Abort, as native and multi-rank runs do."""
    _assert_fatal(command, expected, ABORT_MARKER, RAISE_MARKER, cwd, launcher)


def assert_raises_fatal(command: list[str], expected: str, *, cwd: Path) -> None:
    """A single-rank Python case must die of an uncaught FatalRuntimeError."""
    _assert_fatal(command, expected, RAISE_MARKER, ABORT_MARKER, cwd, None)


def _assert_fatal(command: list[str], expected: str, marker: str, forbidden: str,
                  cwd: Path, launcher: list[str] | None) -> None:
    with tempfile.TemporaryDirectory(dir=cwd.resolve()) as logs:
        if launcher:
            # MPI_Abort can stop mpiexec before it forwards a rank's last writes.
            # The shell gets the log directory as $0 and the unmodified command
            # as "$@". Each local rank writes both streams to its own PID's file.
            command = [
                *launcher, "sh", "-c", 'exec "$@" >"$0/$$.log" 2>&1', logs, *command,
            ]
        with subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=True,
        ) as process:
            timed_out = False
            try:
                output, _ = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGKILL)
                output, _ = process.communicate()
        for log in Path(logs).glob("*.log"):
            output += "\n" + log.read_text(errors="replace")
    if timed_out:
        raise AssertionError(f"fatal-error case hung:\n{output}")
    assert process.returncode != 0, output
    assert marker in output, output
    assert forbidden not in output, output
    assert expected in output, output
    assert "FATAL_CASE_RETURNED" not in output, output


if __name__ == "__main__":
    expected, *command = sys.argv[1:]
    launcher = []
    if "--" in command:
        split = command.index("--")
        launcher, command = command[:split], command[split + 1:]
    with tempfile.TemporaryDirectory(prefix="pyquokka-abort-") as directory:
        assert_aborts(command, expected, cwd=Path(directory), launcher=launcher)
