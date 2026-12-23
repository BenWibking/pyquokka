from pathlib import Path

import pyquokka as qk


gamma = 1.4
interface_position = 0.15
inner_density = 0.125
inner_pressure = 0.14
outer_density = 1.0
outer_pressure = 1.0

# Quokka's original problem uses reflecting boundaries on [0, 0.3]^2.  The
# current PyQuokka runtime supports periodic physical boundaries, so this input
# evolves the equivalent even extension on [-0.3, 0.3]^2.  Doubling the cells
# in each direction preserves the resolution of the 512^2 reflecting-wall problem.
sim = qk.Simulation(
    dimension=2,
    domain=qk.Domain(
        cells=(256, 256),
        lower=(-0.3, -0.3),
        upper=(0.3, 0.3),
        periodic=(True, True),
    ),
    amr=qk.AMR(
        max_level=0,
        refinement_ratio=2,
        subcycling=True,
        max_grid_size=32,
    ),
    output_directory=Path("pyquokka-richtmeyer-meshkov-output"),
    plot_interval=100,
)

hydro = sim.add("org.pyquokka.hydro:euler_hllc", gamma=gamma, cfl=0.4)
sim.set_integrator("org.pyquokka.integrator:ssprk2")


@sim.initial_condition(hydro.density)
def initialize_density(ctx):
    for block in ctx.blocks():
        x = block.cell_centers("x")
        y = block.cell_centers("y")
        inside = ctx.xp.abs(x) + ctx.xp.abs(y) <= interface_position
        block.array[...] = ctx.xp.where(inside, inner_density, outer_density)


@sim.initial_condition(hydro.momentum)
def initialize_momentum(ctx):
    for block in ctx.blocks():
        block.array[...] = 0.0


@sim.initial_condition(hydro.total_energy)
def initialize_total_energy(ctx):
    for block in ctx.blocks():
        x = block.cell_centers("x")
        y = block.cell_centers("y")
        inside = ctx.xp.abs(x) + ctx.xp.abs(y) <= interface_position
        pressure = ctx.xp.where(inside, inner_pressure, outer_pressure)
        block.array[...] = pressure / (gamma - 1.0)


sim.run(stop_time=2.5)
