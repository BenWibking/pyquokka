# ABOUTME: The AMR schedule in which every level takes the same timestep (ADR 0015).
# ABOUTME: Its plan, timestep after regridding, gravity across refinement edges, restart.
"""Lockstep schedule tests.

What both schedules must do is tested under both, in the hydro, boundary, ledger
and gravity tests. This file covers what only lockstep promises.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pyquokka as qk
from pyquokka.errors import FatalRuntimeError

from . import test_mixture_hydro as mixture_runs
from .test_boundaries import (
    ALL,
    DIMENSION,
    EULER,
        ONE_GAS,
    OUTFLOW,
    THREE_MATERIALS,
    WALL,
    Flow,
    Operator,
    build,
    random_flow,
    stack_components,
    testing,
)
from .test_mixture_hydro import FIVE, simple_wave

pytestmark = pytest.mark.amrex

INTEGRATORS = pytest.mark.parametrize(
    "integrator,stages",
    [
        ("org.pyquokka.integrator:subcycled_forward_euler", 1),
        ("org.pyquokka.integrator:ssprk2", 2),
    ],
    ids=["forward_euler", "ssprk2"],
)


def state_of(path) -> list[np.ndarray]:
    return stack_components(testing.read_plotfile(str(path)))


def uniform(level_shape):
    def gas(level):
        size = tuple(n * 2**level for n in level_shape)
        return Flow(np.ones(size), np.zeros((3,) + size), np.ones(size))

    return gas


@INTEGRATORS
@pytest.mark.parametrize("gravity", [False, True])
@pytest.mark.parametrize("max_level", [0, 1, 3])
def test_plan_puts_every_level_on_one_timestep(
    tmp_path: Path, max_level: int, gravity: bool, integrator: str, stages: int
) -> None:
    shape = (16,) * DIMENSION
    plan = (
        build(
            tmp_path,
            ONE_GAS,
            uniform(shape),
            cells=shape,
            boundaries=[None] * DIMENSION,
            spacing=1.0 / 16,
            tag=lambda x, *_: x < 0.4,
            max_level=max_level,
            integrator=integrator,
            acceleration=[-1.0] * DIMENSION if gravity else None,
            subcycling=False,
        )
        .compile()
        .execution_plan
    )
    down = range(max_level - 1, -1, -1)
    kicks = [("ApplySplitSources", level) for level in range(max_level + 1)] * gravity
    expected = [("BeginCoarseStep", None)]
    if max_level:
        expected.append(("MaybeRegrid", 0))
    expected += [("SelectTimestep", None), *kicks]
    for level in range(max_level + 1):
        if level < max_level:
            expected.append(("ZeroFluxRegister", level))
        expected.append(("FillPatch" if level else "FillGhosts", level))
        expected += [("Advance", level)] * stages
    for level in down:
        expected += [
            ("CommitFineSubstep", level + 1), ("Reflux", level), ("AverageDown", level)
        ]
    expected += [*kicks, *([("AverageDown", level) for level in down] * gravity)]
    expected += [("Diagnostics", None), ("SteeringSafePoint", None)]
    expected += [("OptionalCheckpoint", None), ("CommitCoarseStep", 0)]
    nodes = plan.bound_nodes
    assert [node.op for node in nodes] == [op for op, _ in expected]
    assert all(
        node.level == level for node, (_, level) in zip(nodes, expected) if level is not None
    )
    assert all(node.dt_scale == 1.0 for node in nodes if node.op == "Advance")


@INTEGRATORS
@pytest.mark.parametrize("speed", [0.0, 0.1, 0.4], ids=["fixed", "slow", "sonic"])
@pytest.mark.parametrize("max_level", [1, 2])
@ALL
def test_uniform_gas_falls_exactly_across_refinement_edges(
    tmp_path: Path, operator: Operator, max_level: int, speed: float,
    integrator: str, stages: int,
) -> None:
    """Free fall is exact to roundoff in every cell of every level.

    With subcycling the largest error is only second order, because ghost cells
    are interpolated in time and the energy is quadratic in time. Kicking each
    level inside its own step, or only some levels, brings that error back.
    """
    cells, g, stop_time = 32, 2.0, 0.2
    shape = (cells,) + (8,) * (DIMENSION - 1)
    region = [0.3]
    simulation = build(
        tmp_path,
        operator,
        uniform(shape),
        cells=shape,
        boundaries=[None] * DIMENSION,
        spacing=1.0 / cells,
        tag=lambda x, *_: (x > region[0]) & (x < region[0] + 0.3),
        max_level=max_level,
        regrid_interval=2 if speed else None,
        acceleration=[g] + [0.0] * (DIMENSION - 1),
        plot_interval=1,
        integrator=integrator,
        subcycling=False,
    )

    @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def move(status):
        # `speed` is in coarse cells per time a coarse level alone would step.
        region[0] = 0.3 + speed * status.coarse_step / (cells * 2**max_level)
        return []

    result = simulation.run(stop_time=stop_time)
    first, last = state_of(result.plotfiles[0]), state_of(result.plotfiles[-1])
    assert len(last) == max_level + 1
    moved = not np.array_equal(np.isfinite(first[1][0]), np.isfinite(last[1][0]))
    assert moved == (speed > 0.0)

    gas = uniform(shape)(0)
    masses = [mass.flat[0] for mass in operator.mass(gas)]
    density = sum(masses)
    momentum = density * g * stop_time
    energy = operator.thermal(gas).flat[0] + 0.5 * momentum**2 / density
    exact = np.array([*masses, momentum, 0.0, 0.0, energy])
    for level in last:
        values = level[:, np.isfinite(level[0])]
        assert values.shape[1] > 0
        assert np.abs(values - exact[:, None]).max() < 1.0e-12 * np.abs(exact).max()


@pytest.mark.parametrize("max_level", [1, 2])
def test_a_new_level_limits_the_step_that_creates_it(tmp_path: Path, max_level: int) -> None:
    """The timestep is chosen after regridding.

    Chosen before it, the first step with a new level is up to twice too long for
    each new level. In a uniform gas at rest the limit is proportional to dx.
    """
    shape = (32,) + (8,) * (DIMENSION - 1)
    refine = [False]
    simulation = build(
        tmp_path,
        ONE_GAS,
        uniform(shape),
        cells=shape,
        boundaries=[None] * DIMENSION,
        spacing=1.0 / 32,
        tag=lambda x, *_: (x > 0.3) & (x < 0.6) & refine[0],
        max_level=max_level,
        regrid_interval=4,
        plot_interval=1,
        subcycling=False,
    )

    @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def start(status):
        refine[0] = status.coarse_step >= 2
        return []

    result = simulation.run(stop_time=0.2)
    dt = np.array(result.dt_history)
    depth = np.array([len(state_of(path)) for path in result.plotfiles[1:]])
    assert depth[3] == 1 and depth[4] > 1, depth
    assert depth.max() == max_level + 1
    # The last step is cut short to end on time.
    np.testing.assert_allclose((dt * 2.0 ** (depth - 1))[:-1], dt[0], rtol=1.0e-12)


@pytest.mark.parametrize("gravity", [None, 1.0])
@INTEGRATORS
@ALL
def test_one_active_level_matches_subcycling_bit_for_bit(
    tmp_path: Path, operator: Operator, integrator: str, stages: int, gravity
) -> None:
    """The schedules differ only between levels, even if finer ones may appear."""
    cells = (16,) * DIMENSION
    states = []
    for subcycling in (True, False):
        for tag in (None, lambda x, *_: x > 2.0):
            result = build(
                tmp_path / f"{subcycling}{tag is None}",
                operator,
                random_flow(3, cells),
                cells=cells,
                boundaries=[(WALL, OUTFLOW)] * DIMENSION,
                spacing=1.0 / 16,
                tag=tag,
                regrid_interval=2,
                integrator=integrator,
                acceleration=gravity and [gravity] * DIMENSION,
                subcycling=subcycling,
            ).run(stop_time=0.1)
            assert len(result.state.levels) == 1
            states.append((result.state.levels[0].fingerprint, tuple(result.dt_history)))
    assert len(set(states)) == 1


@pytest.mark.parametrize("max_level", [1, 2])
def test_a_wave_converges_at_second_order_across_levels(
    tmp_path: Path, max_level: int
) -> None:
    """Cells near the refinement edges converge as fast as elsewhere.

    A native test checks the ghost values themselves; a wrong time there changes
    this error by less than a factor of two.
    """
    materials, share = FIVE.take([0, 1]), np.array([0.4, 0.6])
    stop_time, errors = 0.05, []
    for cells in (64, 128, 256):
        _, final = mixture_runs.run_to(
            tmp_path / str(cells),
            stop_time,
            materials,
            simple_wave(materials, share, 0.0),
            cells=cells,
            max_level=max_level,
            subcycling=False,
        )
        edges = np.linspace(0.0, 1.0, cells + 1)
        exact = simple_wave(materials, share, stop_time)(edges[:-1], edges[1:])
        center = 0.5 * (edges[:-1] + edges[1:])
        near = (np.abs(center - 0.25) < 0.06) | (np.abs(center - 0.75) < 0.06)
        error = np.abs(final[0] - exact)[:, near].mean(1)
        errors.append(error / np.ptp(exact, axis=1))
    errors = np.array(errors)
    orders = np.log2(errors[:-1] / errors[1:])
    assert orders[-1].min() > 1.8, (orders, errors)
    assert errors[-1].max() < 5.0e-5, (orders, errors)


@pytest.mark.parametrize("saved", [3, 4], ids=["between_regrids", "on_a_regrid"])
@ALL
def test_restart_is_identical_when_levels_appear_and_vanish(
    tmp_path: Path, operator: Operator, saved: int
) -> None:
    """A restart repeats or skips no regrid and loses no half kick.

    Fine levels exist only for part of the run.
    """
    cells = (32,) * DIMENSION

    def region_after(step: int):
        if 5 <= step < 8:
            return [2.0, 2.0]
        return [0.1 + 0.01 * step, 0.4 + 0.01 * step]

    def case(name: str, first_step: int = 0):
        # Tags are the case's own state, which a restart does not restore.
        region = region_after(first_step)
        simulation = build(
            tmp_path / name,
            operator,
            random_flow(6, cells),
            cells=cells,
            boundaries=[(WALL, WALL)] * DIMENSION,
            spacing=1.0 / 32,
            tag=lambda x, *_: (x > region[0]) & (x < region[1]),
            max_level=2,
            regrid_interval=2,
            acceleration=[-1.0, 0.7][:DIMENSION],
            plot_interval=1,
            subcycling=False,
        )

        @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def move(status):
            step = status.coarse_step
            region[:] = region_after(step)
            return [qk.RequestCheckpoint()] if step == saved else []

        return simulation

    whole = case("whole").run(stop_time=0.06)
    depths = [len(state_of(path)) for path in whole.plotfiles[saved:]]
    assert whole.coarse_steps > 10 and {1, 3} <= set(depths), depths
    resumed = case("resumed", saved).run(stop_time=0.06, restart=whole.checkpoints[0])
    assert resumed.coarse_steps == whole.coarse_steps
    assert resumed.state == whole.state


def test_checkpoint_of_the_other_schedule_is_rejected(tmp_path: Path) -> None:
    cells = (32,) * DIMENSION

    def case(subcycling: bool):
        simulation = build(
            tmp_path / str(subcycling),
            EULER,
            random_flow(1, cells),
            cells=cells,
            boundaries=[None] * DIMENSION,
            spacing=1.0 / 32,
            tag=lambda x, *_: x < 0.4,
            subcycling=subcycling,
        )

        @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def save(status):
            return [qk.RequestCheckpoint()] if status.coarse_step == 1 else []

        return simulation

    saved = case(True).run(stop_time=0.05).checkpoints[0]
    with pytest.raises(FatalRuntimeError, match="checkpoint identity mismatch"):
        case(False).run(stop_time=0.05, restart=saved)
