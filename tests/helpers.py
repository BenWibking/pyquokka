from __future__ import annotations

import math
from pathlib import Path

import pyquokka as qk


def make_simulation(
    output_directory: Path,
    *,
    cells: int = 64,
    max_level: int = 1,
    steering: bool = False,
    integrator: str = "org.pyquokka.integrator:subcycled_forward_euler",
) -> qk.Simulation:
    sim = qk.Simulation(
        dimension=1,
        domain=qk.Domain(
            cells=cells,
            lower=(0.0,),
            upper=(1.0,),
            periodic=(True,),
        ),
        amr=qk.AMR(
            max_level=max_level,
            refinement_ratio=2,
            subcycling=True,
            max_grid_size=32,
            regrid_interval=None,
        ),
        output_directory=output_directory,
    )
    advection = sim.add(
        "org.pyquokka.advection:upwind", velocity=(1.0,), cfl=0.8
    )
    sim.set_integrator(integrator)
    diagnostic = sim.add_diagnostic(
        "org.pyquokka.diagnostic:conserved_mass",
        field=advection.scalar,
        every=1,
    )

    @sim.initial_condition(advection.scalar)
    def initialize(ctx):
        for block in ctx.blocks(include_ghosts=False):
            x = block.cell_centers("x")
            block.array[...] = 1.0 + 0.1 * ctx.xp.sin(2.0 * math.pi * x)

    if max_level:

        @sim.refinement_policy
        def refine(ctx):
            for block in ctx.blocks():
                x = block.cell_centers("x")
                block.tag_where((x >= 0.25) & (x < 0.75))

    if steering:

        @sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def steer(status):
            commands = []
            if status.coarse_step == 3:
                commands.append(qk.SetParameter(advection, "cfl", 0.4))
            if status.coarse_step == 4:
                commands.append(qk.SetDiagnosticInterval(diagnostic, every=2))
            if status.coarse_step == 5:
                commands.append(qk.RequestCheckpoint())
            return commands

    return sim
