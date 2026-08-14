from __future__ import annotations

import hashlib
from pathlib import Path

from mpi4py import MPI

from helpers import make_simulation


def main() -> None:
    comm = MPI.COMM_WORLD
    simulation = make_simulation(Path("mpi-smoke-output"), steering=False)
    result = simulation.run(stop_time=0.1)
    state_hash = hashlib.sha256()
    state_hash.update(result.state.coarse.tobytes())
    state_hash.update(result.state.fine.tobytes())
    records = comm.allgather(
        (
            simulation.compile().plan_hash,
            state_hash.hexdigest(),
            result.diagnostics[-1]["mass"],
        )
    )
    if len(set(records)) != 1:
        raise RuntimeError(f"MPI ranks diverged: {records}")
    if comm.rank == 0:
        print(
            f"two-rank smoke passed: plan={records[0][0]} "
            f"state={records[0][1]} mass={records[0][2]:.17g}"
        )


if __name__ == "__main__":
    main()
