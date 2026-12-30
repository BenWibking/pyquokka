from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from mpi4py import MPI

import pyquokka as qk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import make_simulation
from test_mixture_hydro import FIVE, build, interacting


def check_boundary_ledger(root: Path, comm) -> None:
    """Each rank owns one open side with nonzero outflow; totals sum both ranks."""
    # Imported late, after the backend dimension is chosen.
    from tests.test_boundaries import EULER, OUTFLOW, build, random_flow

    def case(name: str):
        simulation = build(
            root / name,
            EULER,
            random_flow(4, (64,)),
            cells=(64,),
            boundaries=[(OUTFLOW, OUTFLOW)],
            spacing=1.0 / 64,
            tag=lambda x, *_: x > 0.6,
        )
        simulation.add_diagnostic(
            "org.pyquokka.diagnostic:conserved_mass", field=simulation.energy, every=1
        )

        @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def save(status):
            return [qk.RequestCheckpoint()] if status.coarse_step == 3 else []

        return simulation

    simulation = case("open")
    result = simulation.run(stop_time=0.1)
    last = result.diagnostics[-1]["values"]
    energy_out = result.boundary_outflow[simulation.energy]
    totals = tuple(energy_out.array.ravel())
    if len(set(comm.allgather(totals))) != 1:
        raise RuntimeError("MPI ranks disagree on the boundary outflow")
    if not (energy_out.side("x", "lower") > 0.0 and energy_out.side("x", "upper") > 0.0):
        raise RuntimeError(f"both open sides must record nonzero outflow: {totals}")
    if not last["outflow"] > 0.0 or last["relative_mass_error"] > 1.0e-13:
        raise RuntimeError(f"open-boundary energy budget does not close: {last}")
    restarted = case("open-restarted")
    again = restarted.run(stop_time=0.1, restart=result.checkpoints[0])
    if tuple(again.boundary_outflow[restarted.energy].array.ravel()) != totals:
        raise RuntimeError("two-rank restart changed the boundary outflow")


def check_gravity(root: Path, comm) -> None:
    """Two-rank AMR gravity runs with walls and regridding conserve mass and restart cleanly."""
    from tests.test_boundaries import EULER, THREE_MATERIALS, WALL, build, random_flow

    def run_and_check(
        label: str, operator, *, check_mass_diag: bool, subcycling: bool = True
    ) -> None:
        def case(name: str):
            region = [0.15]
            simulation = build(
                root / f"{label}-{name}",
                operator,
                random_flow(6, (64,)),
                cells=(64,),
                boundaries=[(WALL, WALL)],
                spacing=1.0 / 64,
                tag=lambda x, *_: (x > region[0]) & (x < region[0] + 0.3),
                max_level=1,
                regrid_interval=2,
                acceleration=[-1.5],
                subcycling=subcycling,
            )
            if check_mass_diag:
                simulation.add_diagnostic(
                    "org.pyquokka.diagnostic:conserved_mass",
                    field=simulation.mass,
                    every=1,
                )

            @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
            def move_and_save(status):
                region[0] = 0.15 + (0.04 if subcycling else 0.02) * status.coarse_step
                return [qk.RequestCheckpoint()] if status.coarse_step == 3 else []

            return simulation

        result = case("whole").run(stop_time=0.08)
        if result.coarse_steps <= 3 or not result.checkpoints:
            raise RuntimeError(f"gravity smoke {label} did not checkpoint: {result.coarse_steps}")
        fingerprints = tuple(level.fingerprint for level in result.state.levels)
        if len(set(comm.allgather(fingerprints))) != 1:
            raise RuntimeError(f"MPI ranks diverged in gravity smoke {label}")
        local_coarse = comm.allgather(result.state.coarse.local_cells)
        if sum(local_coarse) != result.state.coarse.cells or any(
            n == result.state.coarse.cells for n in local_coarse
        ):
            raise RuntimeError(f"gravity smoke {label} coarse grid not distributed: {local_coarse}")
        if check_mass_diag:
            last = result.diagnostics[-1]["values"]
            if last["relative_mass_error"] > 1.0e-13:
                raise RuntimeError(f"gravity smoke {label} mass drifted: {last}")
        restarted = case("restarted").run(stop_time=0.08, restart=result.checkpoints[0])
        if restarted.state != result.state:
            raise RuntimeError(f"two-rank restart changed gravity smoke {label} state")

    run_and_check("euler-gravity", EULER, check_mass_diag=True)
    run_and_check("mixture-gravity", THREE_MATERIALS, check_mass_diag=False)
    run_and_check("lockstep-gravity", EULER, check_mass_diag=True, subcycling=False)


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
    # Three materials: the family Field crosses ranks, levels and the audit.
    materials = FIVE.take([0, 1, 2])
    mixture, hydro = build(
        Path(root) / "mixture", materials, interacting(materials), cells=64, max_level=1
    )
    ledger = mixture.add_diagnostic(
        "org.pyquokka.diagnostic:conserved_mass", field=hydro.total_energy, every=1
    )
    mixed = mixture.run(stop_time=0.05)
    drift = [
        record["values"]["relative_mass_error"]
        for record in mixed.diagnostics
        if record["instance_id"] == ledger.instance_id
    ]
    mixture_fingerprints = tuple(level.fingerprint for level in mixed.state.levels)
    if len(set(comm.allgather(mixture_fingerprints))) != 1:
        raise RuntimeError("MPI ranks diverged in the mixture run")
    if max(drift) > 1.0e-13:
        raise RuntimeError(f"mixture energy drifted by {max(drift)}")
    check_boundary_ledger(Path(root), comm)
    check_gravity(Path(root), comm)
    if comm.rank == 0:
        print(f"mixture state={'/'.join(map(str, mixture_fingerprints))}")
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
