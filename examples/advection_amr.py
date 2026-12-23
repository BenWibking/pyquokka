import math
from pathlib import Path

import pyquokka as qk

sim = qk.Simulation(
    dimension=1,
    domain=qk.Domain(
        cells=64,
        lower=(0.0,),
        upper=(1.0,),
        periodic=(True,),
    ),
    amr=qk.AMR(
        max_level=1,
        refinement_ratio=2,
        subcycling=True,
        max_grid_size=32,
        regrid_interval=None,
    ),
    output_directory=Path("pyquokka-output"),
)

advection = sim.add(
    "org.pyquokka.advection:upwind",
    velocity=(1.0,),
    cfl=0.8,
)

integrator = sim.set_integrator(
    "org.pyquokka.integrator:subcycled_forward_euler"
)

mass = sim.add_diagnostic(
    "org.pyquokka.diagnostic:conserved_mass",
    field=advection.scalar,
    every=1,
)


@sim.initial_condition(advection.scalar)
def initialize_scalar(ctx):
    xp = ctx.xp
    for block in ctx.blocks(include_ghosts=False):
        x = block.cell_centers("x")
        block.array[...] = 1.0 + 0.1 * xp.sin(2.0 * math.pi * x)


@sim.refinement_policy
def fixed_refinement(ctx):
    for block in ctx.blocks():
        x = block.cell_centers("x")
        block.tag_where((x >= 0.25) & (x < 0.75))


@sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
def steer(status):
    commands = []
    if status.coarse_step == 3:
        commands.append(qk.SetParameter(advection, "cfl", 0.4))
    if status.coarse_step == 4:
        commands.append(qk.SetDiagnosticInterval(mass, every=2))
    if status.coarse_step == 5:
        commands.append(qk.RequestCheckpoint())
    return commands


sim.run(stop_time=1.0)

