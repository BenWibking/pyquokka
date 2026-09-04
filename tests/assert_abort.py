"""Run fatal-error cases in isolated processes, with a bounded MPI lifetime."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path


def assert_aborts(command: list[str], expected: str, *, cwd: Path) -> None:
    with subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, start_new_session=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
            raise AssertionError(f"fatal-error case hung:\n{output}") from None
    assert process.returncode != 0, output
    assert "amrex::Abort" in output, output
    assert expected in output, output
    assert "FATAL_CASE_RETURNED" not in output, output


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="pyquokka-abort-") as directory:
        assert_aborts(sys.argv[2:], sys.argv[1], cwd=Path(directory))
