from __future__ import annotations

from pathlib import Path

import pytest
import pyquokka as qk
from pyquokka.components import build_identity


pytestmark = pytest.mark.skipif(
    build_identity()["dimension"] != 2,
    reason="requires a two-dimensional PyQuokka build",
)


def make_vortex_simulation(
    output: Path,
    *,
    max_level: int = 0,
    regrid_interval: int | None = None,
    plot_interval: int | None = None,
    checkpoint: bool = False,
) -> qk.Simulation:
    simulation = qk.Simulation(
        dimension=2,
        domain=qk.Domain(
            cells=(32, 32),
            lower=(0.0, 0.0),
            upper=(1.0, 1.0),
            periodic=(True, True),
        ),
        amr=qk.AMR(
            max_level=max_level,
            refinement_ratio=2,
            subcycling=True,
            max_grid_size=16,
            regrid_interval=regrid_interval,
        ),
        output_directory=output,
        plot_interval=plot_interval,
    )
    advection = simulation.add(
        "org.pyquokka.advection:vortex_godunov", cfl=0.7
    )
    simulation.set_integrator(
        "org.pyquokka.integrator:subcycled_forward_euler"
    )
    simulation.add_diagnostic(
        "org.pyquokka.diagnostic:conserved_mass",
        field=advection.scalar,
        every=1,
    )

    @simulation.initial_condition(advection.scalar)
    def initialize(ctx):
        for block in ctx.blocks():
            x = block.cell_centers(0)
            y = block.cell_centers(1)
            radius_squared = ((x - 0.5) ** 2 + (y - 0.75) ** 2) / 0.01
            block.array[...] = 1.0 + ctx.xp.exp(-radius_squared)

    if max_level:

        @simulation.refinement_policy(field=advection.scalar)
        def refine(ctx):
            thresholds = (1.01, 1.1)
            for block in ctx.blocks():
                block.tag_where(block.array > thresholds[ctx.level])

    if checkpoint:

        @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def write_checkpoint(status):
            return [qk.RequestCheckpoint()] if status.coarse_step == 2 else []

    return simulation


@pytest.mark.amrex
def test_single_level_vortex_advects_and_conserves_mass(tmp_path: Path) -> None:
    result = make_vortex_simulation(tmp_path).run(stop_time=0.02)
    assert result.final_time == pytest.approx(0.02)
    assert result.coarse_steps > 0
    assert result.diagnostics[-1]["values"]["relative_mass_error"] < 1.0e-12


@pytest.mark.amrex
def test_three_level_vortex_subcycles_refluxes_and_conserves_mass(
    tmp_path: Path,
) -> None:
    result = make_vortex_simulation(tmp_path, max_level=2).run(stop_time=0.01)
    assert result.final_time == pytest.approx(0.01)
    assert result.diagnostics[-1]["values"]["relative_mass_error"] < 1.0e-11


@pytest.mark.amrex
def test_vortex_dynamically_regrids_from_evolved_scalar(tmp_path: Path) -> None:
    result = make_vortex_simulation(
        tmp_path, max_level=2, regrid_interval=1, plot_interval=2
    ).run(stop_time=0.06)
    assert result.coarse_steps >= 2
    assert result.state.fine is not None
    assert len(result.state.levels) == 3
    assert result.plotfiles
    assert (result.plotfiles[0] / "Level_2" / "Cell_H").is_file()
    assert result.diagnostics[-1]["values"]["relative_mass_error"] < 1.0e-10


@pytest.mark.amrex
def test_dynamic_three_level_checkpoint_restart_matches_continuous_run(
    tmp_path: Path,
) -> None:
    continuous = make_vortex_simulation(
        tmp_path / "continuous",
        max_level=2,
        regrid_interval=1,
        checkpoint=True,
    ).run(stop_time=0.08)
    first = make_vortex_simulation(
        tmp_path / "restart",
        max_level=2,
        regrid_interval=1,
        checkpoint=True,
    ).run(stop_time=0.06)
    assert len(first.checkpoints) == 1
    assert (first.checkpoints[0] / "Level_2" / "CellState_old_H").is_file()
    restarted = make_vortex_simulation(
        tmp_path / "restart",
        max_level=2,
        regrid_interval=1,
        checkpoint=True,
    ).run(stop_time=0.08, restart=first.checkpoints[0])
    assert [level.fingerprint for level in restarted.state.levels] == [
        level.fingerprint for level in continuous.state.levels
    ]
