from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from mpi4py import MPI

from helpers import make_simulation


def main() -> None:
    comm = MPI.COMM_WORLD
    root = comm.bcast(
        tempfile.mkdtemp(prefix="pyquokka-mpi-smoke-") if comm.rank == 0 else None,
        root=0,
    )
    simulation = make_simulation(Path(root) / "source", steering=True)
    result = simulation.run(stop_time=0.1)
    if len(result.checkpoints) != 1:
        raise RuntimeError(
            f"two-rank run produced unexpected checkpoints: {result.checkpoints}"
        )
    restarted = make_simulation(Path(root) / "restarted", steering=True)
    restart_result = restarted.run(stop_time=0.1, restart=result.checkpoints[0])
    if restart_result.state != result.state:
        raise RuntimeError("two-rank checkpoint restart changed the AMR state")
    records = comm.allgather(
        (
            simulation.compile().plan_hash,
            result.state.coarse.fingerprint,
            result.state.fine.fingerprint,
            result.diagnostics[-1]["values"]["mass"],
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
    comm.barrier()
    if comm.rank == 0:
        shutil.rmtree(root)


if __name__ == "__main__":
    main()
