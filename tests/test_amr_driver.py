from __future__ import annotations

import numpy as np
import pytest

from mpi4py import MPI  # Initialize MPI before AMReX so AMReX does not own it.

import pyquokka as qk
from pyquokka import amr_driver
from pyquokka._backend import native_backend
from pyquokka.amr_driver import (
    AMReXBlock,
    AMReXTaggingBlock,
    AMReXTaggingContext,
    _LeaseGeneration,
    make_amr_core,
)
from pyquokka.errors import LeaseExpiredError

from .helpers import make_simulation


@pytest.fixture(scope="module", autouse=True)
def initialized_amrex():
    environment = native_backend(1).RuntimeEnvironment(32)
    try:
        yield
    finally:
        environment.close()


def test_policy_context_is_removed() -> None:
    assert not hasattr(amr_driver, "_PolicyContext")


@pytest.mark.parametrize("components", [(), (3,)])
def test_cell_centers_are_named_by_axis(components: tuple[int, ...]) -> None:
    generation = _LeaseGeneration()
    # Unequal sizes, so that exchanging the axes changes the shapes.
    x, y = np.array([0.25, 0.75]), np.array([1.0, 2.0, 3.0])
    box = ((0, 0), (1, 2))
    block = AMReXBlock(np.zeros((2, 3, *components)), (x, y), box, generation)
    tagging = AMReXTaggingBlock(None, (x, y), box, generation)

    trailing = (1,) * len(components)
    np.testing.assert_array_equal(
        block.cell_centers("x"), x.reshape(2, 1, *trailing)
    )
    np.testing.assert_array_equal(
        block.cell_centers("y"), y.reshape(1, 3, *trailing)
    )
    np.testing.assert_array_equal(tagging.cell_centers("x"), x.reshape(2, 1))
    np.testing.assert_array_equal(tagging.cell_centers("y"), y.reshape(1, 3))

    for each in (block, tagging):
        with pytest.raises(TypeError, match='axis name, "x" or "y", not 0'):
            each.cell_centers(0)
        with pytest.raises(ValueError, match="not 'z'"):
            each.cell_centers("z")


def test_coordinate_only_tagging_block_omits_array_and_expires_lease() -> None:
    generation = _LeaseGeneration()
    centers = (np.array([0.125, 0.375, 0.625, 0.875]),)
    block = AMReXTaggingBlock(None, centers, ((0,), (3,)), generation)
    context = AMReXTaggingContext(level=0, blocks=[block])

    assert not hasattr(block, "array")
    with pytest.raises(AttributeError, match="unavailable unless refinement_policy binds a field"):
        _ = block.array

    x = block.cell_centers("x")
    assert x.shape == (4,)
    block.tag_where(x < 0.25)
    block.tag_where(x > 0.75)
    np.testing.assert_array_equal(block._tags, np.array([True, False, False, True]))

    with pytest.raises(ValueError, match="does not match the block"):
        block.tag_where(np.ones((2,), dtype=np.bool_))

    context.invalidate()
    with pytest.raises(LeaseExpiredError):
        _ = block.array
    with pytest.raises(LeaseExpiredError):
        block.cell_centers("x")
    with pytest.raises(LeaseExpiredError):
        block.tag_where(np.zeros((4,), dtype=np.bool_))
    with pytest.raises(LeaseExpiredError):
        list(context.blocks())


@pytest.mark.amrex
def test_native_amrcore_callbacks_allocate_and_initialize_both_levels(tmp_path) -> None:
    simulation = make_simulation(tmp_path)
    compiled = simulation.compile()
    core = make_amr_core(compiled)
    assert type(core).__module__ == compiled.backend.__name__
    assert type(core._native_hierarchy).__module__ == compiled.backend.__name__
    assert not hasattr(core, "state_old")
    assert not hasattr(core, "state_new")
    core.init_from_scratch(0.0)
    try:
        assert core.finest_level == 1
        assert core.fine_coarse_bounds is not None
        assert 0 <= core.fine_coarse_bounds[0] < core.fine_coarse_bounds[1] <= 64
        assert core.level_min(0) > 0.89
        assert core.level_max(0) < 1.11
        assert core.level_min(1) > 0.89
        assert core.level_max(1) < 1.11
    finally:
        core.clear()


@pytest.mark.amrex
def test_field_based_tagging_exposes_readonly_array(tmp_path) -> None:
    sim = qk.Simulation(
        dimension=1,
        domain=qk.Domain(cells=64, lower=(0.0,), upper=(1.0,), periodic=(True,)),
        amr=qk.AMR(
            max_level=1,
            refinement_ratio=2,
            subcycling=True,
            max_grid_size=32,
        ),
        output_directory=tmp_path,
    )
    advection = sim.add("org.pyquokka.advection:upwind", velocity=(1.0,), cfl=0.8)
    sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")

    @sim.initial_condition(advection.scalar)
    def initialize(ctx):
        for block in ctx.blocks():
            x = block.cell_centers("x")
            block.array[...] = 1.0 + 0.1 * ctx.xp.sin(2.0 * ctx.xp.pi * x)

    observed = []

    @sim.refinement_policy(field=advection.scalar)
    def refine_peak(ctx):
        for block in ctx.blocks():
            arr = block.array
            observed.append((arr.shape, arr.flags.writeable))
            assert arr.shape == block.cell_centers("x").shape
            assert not arr.flags.writeable
            block.tag_where(arr > 1.05)

    compiled = sim.compile()
    core = make_amr_core(compiled)
    core.init_from_scratch(0.0)
    try:
        assert observed
        assert core.finest_level == 1
        assert core.fine_coarse_bounds is not None
        assert core.fine_coarse_bounds[0] < core.fine_coarse_bounds[1]
    finally:
        core.clear()
