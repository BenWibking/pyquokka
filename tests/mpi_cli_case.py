# ABOUTME: Minimal output-free case for exercising CLI-owned AMReX and MPI teardown.
# ABOUTME: It intentionally does not import mpi4py so AMReX owns the MPI lifecycle.
import pyquokka as qk


sim = qk.Simulation(
    dimension=1,
    domain=qk.Domain(
        cells=16,
        lower=(0.0,),
        upper=(1.0,),
        periodic=(True,),
    ),
    amr=qk.AMR(
        max_level=0,
        refinement_ratio=2,
        subcycling=True,
        max_grid_size=16,
    ),
)
advection = sim.add(
    "org.pyquokka.advection:upwind",
    velocity=(1.0,),
    cfl=0.8,
)
sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")


@sim.initial_condition(advection.scalar)
def initialize(ctx):
    for block in ctx.blocks(include_ghosts=False):
        block.array[...] = 1.0


sim.run(stop_time=0.001)
