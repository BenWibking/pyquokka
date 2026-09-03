import math
from pathlib import Path

import pyquokka as qk


gamma = 1.4
background_density = 1.0
background_pressure = 1.0
amplitude = 1.0e-4
sound_speed = math.sqrt(gamma * background_pressure / background_density)

sim = qk.Simulation(
    dimension=1,
    domain=qk.Domain(
        cells=128,
        lower=(0.0,),
        upper=(1.0,),
        periodic=(True,),
    ),
    amr=qk.AMR(
        max_level=0,
        refinement_ratio=2,
        subcycling=True,
        max_grid_size=32,
    ),
    output_directory=Path("pyquokka-hydro-output"),
    plot_interval=20,
)

hydro = sim.add("org.pyquokka.hydro:euler_hllc", gamma=gamma, cfl=0.4)
sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")
sim.add_diagnostic(
    "org.pyquokka.diagnostic:conserved_mass",
    field=hydro.density,
    every=1,
)


@sim.initial_condition(hydro.density)
def initialize_density(ctx):
    for block in ctx.blocks():
        x = block.cell_centers(0)
        block.array[...] = background_density + amplitude * ctx.xp.sin(
            2.0 * math.pi * x
        )


@sim.initial_condition(hydro.momentum)
def initialize_momentum(ctx):
    for block in ctx.blocks():
        x = block.cell_centers(0)[..., 0]
        block.array[...] = 0.0
        block.array[..., 0] = amplitude * sound_speed * ctx.xp.sin(
            2.0 * math.pi * x
        )


@sim.initial_condition(hydro.total_energy)
def initialize_total_energy(ctx):
    for block in ctx.blocks():
        x = block.cell_centers(0)
        perturbation = amplitude * ctx.xp.sin(2.0 * math.pi * x)
        density = background_density + perturbation
        momentum = amplitude * sound_speed * ctx.xp.sin(2.0 * math.pi * x)
        pressure = background_pressure + sound_speed * sound_speed * perturbation
        block.array[...] = pressure / (gamma - 1.0) + 0.5 * momentum * momentum / density


sim.run(stop_time=1.0 / sound_speed)
