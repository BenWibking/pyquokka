from pathlib import Path

import pyquokka as qk


sim = qk.Simulation(
    dimension=2,
    domain=qk.Domain(
        cells=(64, 64),
        lower=(0.0, 0.0),
        upper=(1.0, 1.0),
        periodic=(True, True),
    ),
    amr=qk.AMR(
        max_level=2,
        refinement_ratio=2,
        subcycling=True,
        max_grid_size=16,
        regrid_interval=2,
    ),
    output_directory=Path("pyquokka-vortex-output"),
    plot_interval=10,
)

advection = sim.add("org.pyquokka.advection:vortex_godunov", cfl=0.7)
sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")
sim.add_diagnostic(
    "org.pyquokka.diagnostic:conserved_mass",
    field=advection.scalar,
    every=1,
)


@sim.initial_condition(advection.scalar)
def initialize_vortex(ctx):
    for block in ctx.blocks():
        x = block.cell_centers(0)
        y = block.cell_centers(1)
        radius_squared = ((x - 0.5) ** 2 + (y - 0.75) ** 2) / 0.01
        block.array[...] = 1.0 + ctx.xp.exp(-radius_squared)


@sim.refinement_policy(field=advection.scalar)
def refine_vortex(ctx):
    thresholds = (1.01, 1.1, 1.5)
    for block in ctx.blocks():
        block.tag_where(block.array > thresholds[ctx.level])


sim.run(stop_time=2.0)
