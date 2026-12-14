# ABOUTME: Verifies that an MPI CLI run succeeds and reports once from the I/O rank.
# ABOUTME: The child case leaves MPI ownership with AMReX rather than mpi4py.
from __future__ import annotations

import json
from pathlib import Path
import subprocess


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    case = str(repository / "tests" / "mpi_cli_case.py")

    completed = subprocess.run(
        [
            "mpiexec",
            "-n",
            "4",
            "pyquokka",
            "run",
            "--json",
            case,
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
            f"four-rank CLI --json run produced {len(records)} summaries instead of one"
        )

    human = subprocess.run(
        [
            "mpiexec",
            "-n",
            "4",
            "pyquokka",
            "run",
            case,
        ],
        cwd=repository,
        capture_output=True,
        text=True,
    )
    if human.returncode != 0:
        raise RuntimeError(human.stdout + human.stderr)
    if human.stdout.count("PyQuokka 1D") != 1 or "4 MPI ranks" not in human.stdout:
        raise RuntimeError(
            f"four-rank CLI human run did not emit one I/O-rank banner:\n{human.stdout}"
        )
    if human.stdout.count("Run complete") != 1:
        raise RuntimeError(
            f"four-rank CLI human run did not emit one completion summary:\n{human.stdout}"
        )

    print(
        f"four-rank CLI smoke passed: plan={records[0]['plan_sha256']} "
        f"steps={records[0]['coarse_steps']}"
    )


if __name__ == "__main__":
    main()
