"""Run bounded AMR loops on a sparse hierarchy in either CPU dimension."""

import pytest

import pyquokka as qk


@pytest.mark.amrex
@pytest.mark.parametrize("method", ["subcycled_forward_euler", "ssprk2"])
@pytest.mark.parametrize("finest", [2, 8])
def test_inactive_subcycles_match_shallow_plan(tmp_path, method, finest):
    dimension = qk.build_identity()["dimension"]

    def evolve(depth):
        sim = qk.Simulation(
            dimension=dimension,
            domain=qk.Domain(
                cells=(32,) * dimension,
                lower=(0.0,) * dimension,
                upper=(1.0,) * dimension,
                periodic=(True,) * dimension,
            ),
            amr=qk.AMR(
                max_level=depth, refinement_ratio=2, subcycling=True, max_grid_size=16
            ),
            output_directory=tmp_path / str(depth),
        )
        op = sim.add(
            "org.pyquokka.advection:upwind", velocity=(1.0,) * dimension, cfl=0.4
        )
        sim.set_integrator(f"org.pyquokka.integrator:{method}")

        @sim.initial_condition(op.scalar)
        def initialize(ctx):
            for block in ctx.blocks():
                block.array[...] = 1.0 + 0.1 * ctx.xp.sin(6.0 * block.cell_centers("x"))

        @sim.refinement_policy(field=op.scalar)
        def refine(ctx):
            # Shrink the physical region to keep the cell count fixed per level.
            if ctx.level >= finest:
                return
            radius = 0.25 / 2**ctx.level
            for block in ctx.blocks():
                inside = abs(block.cell_centers("x") - 0.5) < radius
                if dimension == 2:
                    inside = inside & (abs(block.cell_centers("y") - 0.5) < radius)
                block.tag_where(inside)

        return sim.run(stop_time=0.02)

    shallow = evolve(finest)
    deep = evolve(20)
    assert len(deep.state.levels) == finest + 1
    assert deep.state == shallow.state
    assert deep.dt_history == shallow.dt_history
    updates = sum(2**level * state.cells for level, state in enumerate(deep.state.levels))
    assert deep.cell_updates == shallow.cell_updates == deep.coarse_steps * updates


@pytest.mark.amrex
def test_coordinate_only_tagging_is_sparse_at_high_depth(tmp_path):
    from pyquokka.amr_driver import make_amr_core

    dimension = qk.build_identity()["dimension"]
    finest = 14
    sim = qk.Simulation(
        dimension=dimension,
        domain=qk.Domain(
            cells=(32,) * dimension,
            lower=(0.0,) * dimension,
            upper=(1.0,) * dimension,
            periodic=(True,) * dimension,
        ),
        amr=qk.AMR(
            max_level=20, refinement_ratio=2, subcycling=True, max_grid_size=16
        ),
        output_directory=tmp_path,
    )
    op = sim.add(
        "org.pyquokka.advection:upwind", velocity=(1.0,) * dimension, cfl=0.4
    )
    sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")

    @sim.initial_condition(op.scalar)
    def initialize(ctx):
        for block in ctx.blocks():
            block.array[...] = 1.0

    @sim.refinement_policy
    def refine(ctx):
        if ctx.level >= finest:
            return
        radius = 0.25 / 2**ctx.level
        for block in ctx.blocks():
            assert not hasattr(block, "array")
            inside = abs(block.cell_centers("x") - 0.5) < radius
            if dimension == 2:
                inside = inside & (abs(block.cell_centers("y") - 0.5) < radius)
            block.tag_where(inside)

    compiled = sim.compile()
    environment = compiled.backend.RuntimeEnvironment(16)
    try:
        core = make_amr_core(compiled)
        core.init_from_scratch(0.0)
        try:
            assert core.finest_level == finest
        finally:
            core.clear()
    finally:
        environment.close()
