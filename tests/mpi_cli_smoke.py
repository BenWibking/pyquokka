# ABOUTME: Verifies that an MPI CLI run succeeds and reports once from the I/O rank.
# ABOUTME: The child case leaves MPI ownership with AMReX rather than mpi4py.
from __future__ import annotations

import json
from pathlib import Path
import subprocess


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            "mpiexec",
            "-n",
            "4",
            "pyquokka",
            "run",
            str(repository / "tests" / "mpi_cli_case.py"),
        ],
        cwd=repository,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stdout + completed.stderr)
    records = [json.loads(line) for line in completed.stdout.splitlines() if line]
    if len(records) != 1:
        raise RuntimeError(
            f"four-rank CLI run produced {len(records)} summaries instead of one"
        )
    print(
        f"four-rank CLI smoke passed: plan={records[0]['plan_sha256']} "
        f"steps={records[0]['coarse_steps']}"
    )


if __name__ == "__main__":
    main()
