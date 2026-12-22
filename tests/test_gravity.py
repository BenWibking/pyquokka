# ABOUTME: Constant gravity against exact solutions: free fall, falling frames, columns.
# ABOUTME: Also its place in the plan, timestep limit, zero-gravity identity and rejected inputs.
"""Constant gravity tests.

A uniform periodic gas has no flux divergence, so it tests the source alone. A
flow in a periodic box under constant gravity is the same flow without gravity
seen from a falling frame, which gives an exact nonlinear reference. A column at
rest between walls tests the balance of the source with the pressure flux.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import pyquokka as qk
from pyquokka.errors import ContractError, FatalRuntimeError

from . import test_mixture_hydro as mixture_runs
from .test_boundaries import (
    DIMENSION,
    EULER,
    GAMMA,
    ONE_GAS,
    THREE_MATERIALS,
    WALL,
    Flow,
    Operator,
    build,
    final_state,
    mixture,
    random_flow,
    stack_components,
    testing,
)
from .test_mixture_hydro import FIVE, Materials, cell_average, simple_wave

pytestmark = pytest.mark.amrex

ALL = pytest.mark.parametrize(
    "operator",
    [EULER, ONE_GAS, THREE_MATERIALS],
    ids=["euler", "one_gas", "three_materials"],
)
FLUX = pytest.mark.parametrize("suffix", ["", "_llf"], ids=["hllc", "llf"])
FORWARD_EULER = "org.pyquokka.integrator:subcycled_forward_euler"


def uniform_gas(rng):
    cells = (16,) * DIMENSION
    velocity = rng.uniform(-0.5, 0.5, 3).reshape((3,) + (1,) * DIMENSION)
    flow = Flow(
        np.full(cells, rng.uniform(0.5, 2.0)),
        velocity * np.ones((3,) + cells),
        np.full(cells, rng.uniform(0.5, 2.0)),
    )
    options = dict(cells=cells, boundaries=[None] * DIMENSION, spacing=1.0 / 16)
    return flow, options


@pytest.mark.parametrize("integrator", ["ssprk2", "forward_euler"])
@pytest.mark.parametrize("seed", range(3))
@ALL
def test_uniform_gas_falls_freely(
    tmp_path: Path, operator: Operator, seed: int, integrator: str
) -> None:
    """u gains g t; mass and internal energy are untouched, whatever the integrator.

    Adding the exact change in kinetic energy inside the Runge-Kutta stages heats
    the gas instead, because SSPRK2 averages states that move at different speeds.
    One level only: AMR interpolates ghost cells linearly in time, but the energy
    of a falling gas is quadratic in time.
    """
    rng = np.random.default_rng(seed)
    flow, options = uniform_gas(rng)
    acceleration = rng.uniform(-3.0, 3.0, DIMENSION)
    if integrator == "forward_euler":
        options["integrator"] = FORWARD_EULER
    result = build(
        tmp_path,
        operator,
        lambda level: flow,
        acceleration=acceleration.tolist(),
        plot_interval=1,
        **options,
    ).run(stop_time=0.2)
    (end,) = stack_components(testing.read_plotfile(str(result.plotfiles[-1])))

    masses = operator.mass(flow)
    density = sum(masses)
    velocity = flow.velocity.copy()
    velocity[:DIMENSION] += 0.2 * acceleration.reshape((-1,) + (1,) * DIMENSION)
    energy = operator.thermal(flow) + 0.5 * density * (velocity**2).sum(0)
    assert len(result.dt_history) > 1
    exact = np.stack([*masses, *(density * velocity), energy])
    assert np.abs(end - exact).max() < 1.0e-13 * np.abs(exact).max()


def moving_tag(simulation, start: float, speed: float):
    """Refine 0.3 of the domain in x, moving with the number of coarse steps."""
    region = [start]

    @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def move(status):
        region[0] = start + speed * status.coarse_step
        return [qk.RequestCheckpoint()] if status.coarse_step == 3 else []

    return region


def refined_cells(plotfile) -> np.ndarray:
    return np.isfinite(stack_components(testing.read_plotfile(str(plotfile)))[1][0])


# Cells per coarse step; the hydro CFL number makes 0.4 the speed of sound.
@pytest.mark.parametrize("speed", [0.0, 0.1, 0.4], ids=["fixed", "slow", "sonic"])
@pytest.mark.parametrize("max_level", [1, 2])
@FLUX
def test_uniform_gas_falls_through_refinement_edges(
    tmp_path: Path, suffix: str, max_level: int, speed: float
) -> None:
    """The largest error of any cell is second order.

    Ghost cells filled from the coarse level must include as much gravity as the
    fine cells beside them, which are between two half kicks. If they do not,
    this error is first order, while an average over the domain hides it. What
    remains is the energy, which is quadratic in time but interpolated linearly.
    The same holds when the refined region moves. The exception is a region that
    moves at the speed of sound: the sound wave made by that energy error keeps
    pace with the edge and grows every step, which costs one order.
    """
    operator = replace(ONE_GAS, component=ONE_GAS.component + suffix)
    g, stop_time, errors = 2.0, 0.2, []
    for cells in (32, 64, 128):
        shape = (cells,) + (8,) * (DIMENSION - 1)

        def gas(level):
            size = tuple(n * 2**level for n in shape)
            return Flow(np.ones(size), np.zeros((3,) + size), np.ones(size))

        region = [0.3]
        simulation = build(
            tmp_path / str(cells),
            operator,
            gas,
            cells=shape,
            boundaries=[None] * DIMENSION,
            spacing=1.0 / cells,
            tag=lambda x, *_: (x > region[0]) & (x < region[0] + 0.3),
            max_level=max_level,
            regrid_interval=2 if speed else None,
            acceleration=[g] + [0.0] * (DIMENSION - 1),
            plot_interval=1,
        )
        if speed:
            region = moving_tag(simulation, 0.3, speed / cells)
        result = simulation.run(stop_time=stop_time)
        first, last = (refined_cells(result.plotfiles[k]) for k in (0, -1))
        assert np.array_equal(first, last) == (speed == 0.0)
        state = stack_components(testing.read_plotfile(str(result.plotfiles[-1])))[0]
        kinetic = 0.5 * (state[1:4] ** 2).sum(0) / state[0]
        errors.append(
            [
                np.abs(state[0] - 1.0).max(),
                np.abs(state[1] / state[0] - g * stop_time).max(),
                np.abs(state[4] - kinetic - 1.0 / (GAMMA - 1.0)).max(),
            ]
        )
    errors = np.array(errors)
    orders = np.log2(errors[:-1] / errors[1:])
    assert np.all(orders[-1] > (0.95 if speed == 0.4 else 1.7)), (orders, errors)


@pytest.mark.parametrize("max_level", [0, 1])
@pytest.mark.parametrize("count", [1, 3])
def test_a_falling_wave_converges_at_second_order(
    tmp_path: Path, count: int, max_level: int
) -> None:
    """A nonlinear wave under gravity is the free wave in a falling frame.

    Using u instead of rho u in the energy source, or the density of one
    material, converges to something else. One full kick per step, instead of a
    half before the stages and a half after, gives first order.
    """
    materials = FIVE.take(slice(5 - count, 5))
    share = np.arange(1.0, count + 1.0) / np.arange(1.0, count + 1.0).sum()
    g, stop_time, errors = 32.0, 0.05, []
    drop, gained = 0.5 * g * stop_time**2, g * stop_time

    def exact(lower, upper):
        free = simple_wave(materials, share, stop_time)(lower - drop, upper - drop)
        *partial, mx, my, energy = free
        density = sum(partial)
        return np.array(
            [
                *partial,
                mx + density * gained,
                my,
                energy + mx * gained + 0.5 * density * gained**2,
            ]
        )

    for cells in (64, 128, 256):
        _, final = mixture_runs.run_to(
            tmp_path / str(cells),
            stop_time,
            materials,
            simple_wave(materials, share, 0.0),
            cells=cells,
            max_level=max_level,
            acceleration=[g] + [0.0] * (DIMENSION - 1),
        )
        edges = np.linspace(0.0, 1.0, cells + 1)
        reference = exact(edges[:-1], edges[1:])
        amplitude = np.ptp(reference, axis=1, keepdims=True)
        errors.append(np.mean(np.abs(final[0] - reference) / amplitude, axis=1))
    errors = np.array(errors)
    orders = np.log2(errors[:-1] / errors[1:])
    assert orders[-1].min() > 1.7, orders
    assert errors[-1].max() < 5.0e-3, errors


def layered(materials: Materials, g: float, interface: float) -> tuple[Operator, object]:
    """An isothermal column: the first material above x = interface, others below.

    Hydrostatic balance dP/dx = rho g with rho = (P + P_inf) / ((gamma-1) cv T)
    gives P + P_inf proportional to exp(g x / ((gamma - 1) cv T)). The operator's
    Flow carries cell edges, from which exact cell averages are formed.
    """
    temperature, base = 1.1, 15.0
    scale = g / ((materials.gamma - 1.0) * materials.heat * temperature)
    p_inf = materials.stiffening
    at_interface = (base + p_inf[-1]) * np.exp(scale[-1] * interface) - p_inf[-1]

    def pressure(x):
        below = (base + p_inf[-1]) * np.exp(scale[-1] * x) - p_inf[-1]
        above = (at_interface + p_inf[0]) * np.exp(scale[0] * (x - interface)) - p_inf[0]
        return np.where(x < interface, below, above)

    def averages(flow, kind):
        def values(x):
            p, t = pressure(x), np.full(x.shape, temperature)
            fractions = np.zeros(x.shape + (len(materials),))
            fractions[..., 0], fractions[..., -1] = x >= interface, x < interface
            partial = fractions / materials.volume(p, t)
            if kind == "mass":
                return np.moveaxis(partial, -1, 0)
            return (partial * materials.energy(p, t)).sum(-1)

        return cell_average(values)(flow.density, flow.pressure)

    operator = replace(
        mixture(materials),
        mass=lambda flow: list(averages(flow, "mass")),
        thermal=lambda flow: averages(flow, "energy"),
    )
    return operator, pressure


def single_gas(g: float) -> Operator:
    """An isothermal ideal gas for the single-material operators."""

    def density(flow):
        return cell_average(lambda x: np.exp(g * x))(flow.density, flow.pressure)

    return replace(
        ONE_GAS,
        mass=lambda flow: [density(flow)],
        thermal=lambda flow: density(flow) / (GAMMA - 1.0),
    )


def column(tmp_path: Path, operator: Operator, g: float, cells: int, axis: int, max_level: int):
    """Peak speed, final mean speed and final mean density error of a column."""
    shape = [8] * DIMENSION
    shape[axis] = cells
    acceleration = [0.0] * DIMENSION
    acceleration[axis] = g

    def start(level):
        size = tuple(n * 2**level for n in shape)
        edges = np.linspace(0.0, 1.0, size[axis] + 1)
        along = [1] * DIMENSION
        along[axis] = -1
        lower, upper = (
            np.broadcast_to(e.reshape(along), size) for e in (edges[:-1], edges[1:])
        )
        return Flow(lower, np.zeros((3,) + size), upper)

    result = build(
        tmp_path / f"{cells}",
        operator,
        start,
        cells=tuple(shape),
        boundaries=[(WALL, WALL) if d == axis else None for d in range(DIMENSION)],
        spacing=1.0 / cells,
        tag=(lambda *x: (x[axis] > 0.3) & (x[axis] < 0.6)) if max_level else None,
        acceleration=acceleration,
        plot_interval=1,
    ).run(stop_time=1.0)
    masses = np.array(operator.mass(start(0)))
    speeds = []
    for path in result.plotfiles:
        state = stack_components(testing.read_plotfile(str(path)))[0]
        total = state[: len(masses)].sum(0)
        speeds.append(np.abs(state[len(masses) + axis] / total))
    assert state[: len(masses)].sum() == pytest.approx(masses.sum(), rel=1.0e-13)
    return (
        max(speed.max() for speed in speeds),
        speeds[-1].mean(),
        np.abs(state[: len(masses)] - masses).sum(0).mean() / masses.sum(0).mean(),
    )


@pytest.mark.parametrize("max_level", [0, 1])
@pytest.mark.parametrize("axis", range(DIMENSION))
@FLUX
def test_a_column_at_rest_stays_at_rest(
    tmp_path: Path, suffix: str, axis: int, max_level: int
) -> None:
    """Spurious motion vanishes with resolution.

    PLM flattens the pressure in the cell beside each wall, so that cell first
    feels half of the pressure gradient. Until sound crosses it, it gains about
    g dx / (2 c). That sets the peak speed, which is therefore first order.
    """
    g = -1.0
    operator = single_gas(g)
    operator = replace(operator, component=operator.component + suffix)
    results = np.array(
        [column(tmp_path, operator, g, n, axis, max_level) for n in (32, 64, 128)]
    )
    orders = np.log2(results[:-1] / results[1:])
    assert np.all(orders[:, 0] > 0.95), orders
    assert np.all(orders[:, 1] > 1.8), orders
    assert np.all(orders[:, 2] > 1.5), orders
    kick = abs(g) / 128 / (2.0 * np.sqrt(GAMMA))
    assert results[-1, 0] < 1.2 * kick


@FLUX
def test_two_layers_at_rest_stay_at_rest(tmp_path: Path, suffix: str) -> None:
    """A light gas over a stiff, dense material; the EOS changes at a cell face."""
    materials = Materials([1.4, 3.0], [0.0, 11.0], [0.0, 3.0], [2.0, 0.4])
    g = -1.0
    operator, pressure = layered(materials, g, 0.5)
    operator = replace(operator, component=operator.component + suffix)
    assert pressure(np.array([0.0, 1.0])).min() > 0.0
    results = np.array([column(tmp_path, operator, g, n, 0, 0) for n in (32, 64, 128)])
    orders = np.log2(results[:-1] / results[1:])
    assert np.all(orders[:, 0] > 0.9), orders
    assert results[-1, 0] < 0.01, results


@pytest.mark.parametrize("max_level", [0, 1])
@ALL
def test_zero_gravity_changes_nothing(
    tmp_path: Path, operator: Operator, max_level: int
) -> None:
    cells = (16,) * DIMENSION
    options = dict(
        cells=cells,
        boundaries=[(WALL, WALL)] * DIMENSION,
        spacing=1.0 / 16,
        tag=(lambda x, *_: x < 0.4) if max_level else None,
        stop_time=0.1,
    )
    flow = random_flow(5, cells)
    without = final_state(tmp_path / "a", operator, flow, **options)
    zero = final_state(
        tmp_path / "b", operator, flow, acceleration=[0.0] * DIMENSION, **options
    )
    for a, b in zip(without, zero):
        assert np.array_equal(a, b, equal_nan=True)


def fall_from_rest(tmp_path: Path, axis: int, sound_speed: float):
    """|g| dx = 625, so the limit is dt = sqrt(0.1 dx / |g|) and |g| dt = 7.9."""
    flow, options = uniform_gas(np.random.default_rng(0))
    flow = Flow(
        flow.density, 0.0 * flow.velocity, flow.density * sound_speed**2 / GAMMA
    )
    acceleration = [0.0] * DIMENSION
    acceleration[axis] = -1.0e4
    return build(
        tmp_path,
        ONE_GAS,
        lambda level: flow,
        acceleration=acceleration,
        plot_interval=1,
        **options,
    ).run(stop_time=1.0e-3)


@pytest.mark.parametrize("axis", range(DIMENSION))
def test_strong_gravity_limits_the_timestep(tmp_path: Path, axis: int) -> None:
    """|g| dt^2 <= 0.1 dx; hydro alone would allow a longer first step."""
    sound_speed = 18.0
    first = fall_from_rest(tmp_path, axis, sound_speed).dt_history[0]
    assert first == pytest.approx(np.sqrt(0.1 / 16 / 1.0e4), rel=1.0e-12)
    assert first < 0.4 / 16 / sound_speed


def test_strong_gravity_leaves_cold_gas_alone(tmp_path: Path) -> None:
    """Internal energy survives a step that adds far more kinetic energy.

    Kept as a counterexample: evaluating rho u . g in the stages of SSPRK2 costs
    (g dt)^2 / 2 = 31 of internal energy in the first one. This gas has 1.8, so
    that run stopped.
    """
    result = fall_from_rest(tmp_path, 0, 1.0)
    (state,) = stack_components(testing.read_plotfile(str(result.plotfiles[-1])))
    density, momentum, energy = state[0], state[1:4], state[4]
    kinetic = 0.5 * (momentum**2).sum(0) / density
    assert kinetic.min() / density.max() > 0.99 * 0.5 * (1.0e4 * 1.0e-3) ** 2
    thermal = density / (GAMMA * (GAMMA - 1.0))
    assert np.abs(energy - kinetic - thermal).max() < 1.0e-13 * energy.max()


@pytest.mark.parametrize("integrator", ["ssprk2", "forward_euler"])
@pytest.mark.parametrize("max_level", [0, 1])
def test_gravity_acts_before_and_after_the_stages(
    tmp_path: Path, max_level: int, integrator: str
) -> None:
    flow, options = uniform_gas(np.random.default_rng(0))
    if integrator == "forward_euler":
        options["integrator"] = FORWARD_EULER
    plan = (
        build(
            tmp_path,
            ONE_GAS,
            lambda level: flow,
            acceleration=[-1.0] * DIMENSION,
            tag=(lambda x, *_: x < 0.4) if max_level else None,
            **options,
        )
        .compile()
        .execution_plan
    )
    stages = 1 if integrator == "forward_euler" else 2
    for level in range(max_level + 1):
        nodes = [
            node
            for node in plan.bound_nodes
            if node.level == level
            and node.op in ("ApplySplitSources", "FillGhosts", "FillPatch", "Advance")
        ]
        fill = "FillPatch" if level else "FillGhosts"
        assert [node.op for node in nodes] == [
            "ApplySplitSources", fill, *["Advance"] * stages, "ApplySplitSources"
        ]
        for kick, time in ((nodes[0], 0.0), (nodes[-1], 1.0)):
            assert kick.dt_scale == 0.5 * nodes[2].dt_scale
            assert kick.time_offset == time
            assert [i.task_id for i in kick.invocations] == ["ConstantMaterialGravity"]
        for advance in nodes[2:-1]:
            assert "ConstantMaterialGravity" not in [i.task_id for i in advance.invocations]


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_gravity_is_rejected(tmp_path: Path, value: float) -> None:
    flow, options = uniform_gas(np.random.default_rng(0))
    acceleration = [0.0] * (DIMENSION - 1) + [value]
    with pytest.raises((FatalRuntimeError, ContractError, ValueError)):
        build(
            tmp_path, ONE_GAS, lambda level: flow, acceleration=acceleration, **options
        ).run(stop_time=0.1)


@pytest.mark.parametrize(
    ("operator", "gravity"),
    [
        (EULER, "constant_material"),
        (ONE_GAS, "constant"),
        (THREE_MATERIALS, "constant"),
    ],
    ids=["euler_with_material_gravity", "one_gas_with_euler_gravity", "mixture_with_euler_gravity"],
)
def test_gravity_must_match_the_hydro_fields(
    tmp_path: Path, operator: Operator, gravity: str
) -> None:
    flow, options = uniform_gas(np.random.default_rng(0))
    simulation = build(tmp_path, operator, lambda level: flow, **options)
    simulation.add(f"org.pyquokka.gravity:{gravity}", acceleration=[-1.0] * DIMENSION)
    with pytest.raises(ContractError, match="requires field:"):
        simulation.compile()


@ALL
def test_a_restarted_run_is_identical(tmp_path: Path, operator: Operator) -> None:
    """Restarting between regrids changes no bit; no half kick is lost or repeated."""
    cells = (32,) * DIMENSION

    def case(name: str):
        region = [0.1]
        simulation = build(
            tmp_path / name,
            operator,
            random_flow(6, cells),
            cells=cells,
            boundaries=[(WALL, WALL)] * DIMENSION,
            spacing=1.0 / 32,
            tag=lambda x, *_: (x > region[0]) & (x < region[0] + 0.3),
            regrid_interval=2,
            acceleration=[-1.0, 0.7][:DIMENSION],
            plot_interval=1,
        )
        region = moving_tag(simulation, 0.1, 0.05)
        return simulation

    whole = case("whole").run(stop_time=0.1)
    assert whole.coarse_steps > 6
    saved, last = (refined_cells(whole.plotfiles[k]) for k in (3, -1))
    assert not np.array_equal(saved, last)
    resumed = case("resumed").run(stop_time=0.1, restart=whole.checkpoints[0])
    assert resumed.coarse_steps == whole.coarse_steps
    assert resumed.state == whole.state
