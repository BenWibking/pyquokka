"""Standalone runtime failures; a successful return is always a test failure."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from mpi4py import MPI
import pyquokka as qk
from pyquokka.components import build_identity

try:
    from .helpers import make_simulation
except ImportError:  # run as a script
    from helpers import make_simulation


def nonperiodic(tmp_path: Path, dimension: int):
    simulation = qk.Simulation(
        dimension=dimension,
        domain=qk.Domain(
            cells=(16,) * dimension,
            lower=(0.0,) * dimension,
            upper=(1.0,) * dimension,
            periodic=(False,) + (True,) * (dimension - 1),
        ),
        amr=qk.AMR(
            max_level=0,
            refinement_ratio=2,
            subcycling=True,
            max_grid_size=16,
        ),
        output_directory=tmp_path,
    )
    hydro = simulation.add("org.pyquokka.hydro:euler_hllc")
    simulation.set_integrator(
        "org.pyquokka.integrator:ssprk2"
    )

    @simulation.initial_condition(hydro.density)
    def initialize_density(ctx):
        for block in ctx.blocks():
            block.array[...] = 1.0

    @simulation.initial_condition(hydro.momentum)
    def initialize_momentum(ctx):
        for block in ctx.blocks():
            block.array[...] = 0.0

    @simulation.initial_condition(hydro.total_energy)
    def initialize_energy(ctx):
        for block in ctx.blocks():
            block.array[...] = 1.5

    simulation.run(stop_time=0.01)


def main():
    case = sys.argv[1]
    if case == "nonperiodic":
        dimension = (
            int(sys.argv[2])
            if len(sys.argv) > 2
            else int(build_identity()["dimension"])
        )
        nonperiodic(Path.cwd(), dimension)
        return
    run_case(case, Path.cwd())


def run_case(case: str, root: Path):
    comm = MPI.COMM_WORLD
    failing_rank = 1 if comm.size > 1 else 0
    if case == "borrowed":
        from pyquokka import _testing_1d

        _testing_1d.initialize_amrex_with_exceptions()
        case = "steering"

    simulation = make_simulation(root, steering=case in {
        "checkpoint_collision", "restart_metadata", "restart_hierarchy"
    })
    if case == "initialization":
        def initialize(ctx):
            if comm.rank == failing_rank:
                raise RuntimeError("injected initialization failure")
            for block in ctx.blocks():
                block.array[...] = 1.0
        field, _ = simulation._initial_conditions[0]
        simulation._initial_conditions[0] = (field, initialize)
    elif case == "tagging":
        def tag(ctx):
            if comm.rank == failing_rank:
                raise RuntimeError("injected tagging failure")
        simulation._refinement_policy = tag
    elif case == "bad_tag_shape":
        import numpy as np

        def bad_tag_shape(ctx):
            for block in ctx.blocks():
                block._tags = np.zeros((1,), dtype=np.bool_)
        simulation._refinement_policy = bad_tag_shape
    elif case == "coordinate_tag_reads_array":
        def read_array(ctx):
            for block in ctx.blocks():
                _ = block.array
        simulation._refinement_policy = read_array
    elif case == "steering":
        @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def steer(status):
            raise RuntimeError("injected steering failure")
    elif case == "diagnostic_io":
        if comm.rank == 0:
            (root / "diagnostics.jsonl").mkdir()
        comm.barrier()
    elif case == "checkpoint_io":
        @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def checkpoint(status):
            # A regular file cannot be used as a checkpoint directory.
            (root / f"chk{status.coarse_step:05d}").write_text("collision")
            return [qk.RequestCheckpoint()]

    result = simulation.run(stop_time=0.06)
    if case in {"checkpoint_collision", "restart_metadata", "restart_hierarchy"}:
        checkpoint = result.checkpoints[0]
        if case == "checkpoint_collision":
            make_simulation(root, steering=True).run(stop_time=0.06)
        else:
            if comm.rank == 0:
                if case == "restart_metadata":
                    (checkpoint / "DiagnosticState.json").write_text('{"unknown":"00"}')
                else:
                    path = checkpoint / "Level_1" / "metadata.json"
                    metadata = json.loads(path.read_text())
                    metadata["coarse_bounds"][0] += 1
                    path.write_text(json.dumps(metadata))
            comm.barrier()
            make_simulation(root / "restart", steering=True).run(
                stop_time=0.1, restart=checkpoint
            )


if __name__ == "__main__":
    main()
    print("FATAL_CASE_RETURNED", flush=True)
