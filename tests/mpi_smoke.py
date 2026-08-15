from __future__ import annotations

from pathlib import Path

from mpi4py import MPI

from helpers import make_simulation


def main() -> None:
    comm = MPI.COMM_WORLD
    simulation = make_simulation(Path("mpi-smoke-output"), steering=False)
    result = simulation.run(stop_time=0.1)
    records = comm.allgather(
        (
            simulation.compile().plan_hash,
            result.state.coarse.fingerprint,
            result.state.fine.fingerprint,
            result.diagnostics[-1]["mass"],
        )
    )
    if len(set(records)) != 1:
        raise RuntimeError(f"MPI ranks diverged: {records}")
    local_cells = comm.allgather(
        (result.state.coarse.local_cells, result.state.fine.local_cells)
    )
    if sum(item[0] for item in local_cells) != result.state.coarse.cells:
        raise RuntimeError(f"coarse MultiFab ownership is inconsistent: {local_cells}")
    if sum(item[1] for item in local_cells) != result.state.fine.cells:
        raise RuntimeError(f"fine MultiFab ownership is inconsistent: {local_cells}")
    if any(item[0] == result.state.coarse.cells for item in local_cells):
        raise RuntimeError(f"coarse state is replicated on an MPI rank: {local_cells}")
    if comm.rank == 0:
        print(
            f"two-rank smoke passed: plan={records[0][0]} "
            f"state={records[0][1]}/{records[0][2]} "
            f"mass={records[0][3]:.17g}"
        )


if __name__ == "__main__":
    main()
