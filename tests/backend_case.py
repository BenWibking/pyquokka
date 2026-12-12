"""Minimal CLI case exercising dimension selection before any backend import."""

import os
import sys

import pyquokka as qk
from pyquokka.errors import ContractError

d = int(os.environ["PYQUOKKA_TEST_DIMENSION"])
assert d in qk.available_dimensions()
assert not any(name.startswith("pyquokka._native_") for name in sys.modules)
sim = qk.Simulation(
    dimension=d,
    domain=qk.Domain((16,) * d, (0.0,) * d, (1.0,) * d, (True,) * d),
    amr=qk.AMR(max_level=0, refinement_ratio=2, subcycling=True, max_grid_size=16),
)
op = sim.add("org.pyquokka.advection:upwind")
sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")


@sim.initial_condition(op.scalar)
def initialize(ctx):
    for block in ctx.blocks():
        assert block.array.ndim == d
        block.array[...] = 1.0


@sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
def save(status):
    return [qk.RequestCheckpoint()]


compiled = sim.compile()
assert qk.build_identity()["dimension"] == d
assert len(compiled.components[op.instance_id].parameters["velocity"]) == d
try:
    qk.build_identity(3 - d)
except ContractError as error:
    assert "separate process" in str(error)
else:
    raise AssertionError("mixed AMReX runtimes in one process")
assert f"pyquokka._native_{3 - d}d" not in sys.modules
sim.run(stop_time=0.001)
