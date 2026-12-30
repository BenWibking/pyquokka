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
from hypothesis import given, settings
from hypothesis import strategies as st

import pyquokka as qk
from pyquokka.errors import ContractError, FatalRuntimeError

from . import test_mixture_hydro as mixture_runs
from .test_boundaries import (
    DIMENSION,
    EULER,
    GAMMA,
    ONE_GAS,
    OUTFLOW,
    SCHEDULES,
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
@SCHEDULES
def test_a_falling_wave_converges_at_second_order(
    tmp_path: Path, count: int, max_level: int, subcycling: bool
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
            subcycling=subcycling,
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


def column(
    tmp_path: Path,
    operator: Operator,
    g: float,
    cells: int,
    axis: int,
    max_level: int,
    subcycling: bool = True,
):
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
        subcycling=subcycling,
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
@SCHEDULES
@FLUX
def test_a_column_at_rest_stays_at_rest(
    tmp_path: Path, suffix: str, axis: int, max_level: int, subcycling: bool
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
        [
            column(tmp_path, operator, g, n, axis, max_level, subcycling)
            for n in (32, 64, 128)
        ]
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
@SCHEDULES
@ALL
def test_zero_gravity_changes_nothing(
    tmp_path: Path, operator: Operator, max_level: int, subcycling: bool
) -> None:
    cells = (16,) * DIMENSION
    options = dict(
        cells=cells,
        boundaries=[(WALL, WALL)] * DIMENSION,
        spacing=1.0 / 16,
        tag=(lambda x, *_: x < 0.4) if max_level else None,
        stop_time=0.1,
        subcycling=subcycling,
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


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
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


@SCHEDULES
@ALL
def test_a_restarted_run_is_identical(
    tmp_path: Path, operator: Operator, subcycling: bool
) -> None:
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
            subcycling=subcycling,
        )
        # Lockstep takes about twice as many steps.
        region = moving_tag(simulation, 0.1, 0.05 if subcycling else 0.025)
        return simulation

    whole = case("whole").run(stop_time=0.1)
    assert whole.coarse_steps > 6
    saved, last = (refined_cells(whole.plotfiles[k]) for k in (3, -1))
    assert not np.array_equal(saved, last)
    resumed = case("resumed").run(stop_time=0.1, restart=whole.checkpoints[0])
    assert resumed.coarse_steps == whole.coarse_steps
    assert resumed.state == whole.state
    whole_end = stack_components(testing.read_plotfile(str(whole.plotfiles[-1])))
    resumed_end = stack_components(testing.read_plotfile(str(resumed.plotfiles[-1])))
    assert len(whole_end) == len(resumed_end)
    for level_a, level_b in zip(whole_end, resumed_end):
        np.testing.assert_array_equal(level_a, level_b)


@pytest.mark.parametrize("bad_cfl", [0.0, -0.1, 1.1, np.nan])
def test_gravity_rejects_invalid_cfl(tmp_path: Path, bad_cfl: float) -> None:
    flow, options = uniform_gas(np.random.default_rng(0))
    simulation = build(
        tmp_path, ONE_GAS, lambda level: flow, **options
    )
    simulation.add(
        "org.pyquokka.gravity:constant_material",
        acceleration=[-10.0] * DIMENSION,
        cfl=bad_cfl,
    )
    with pytest.raises((FatalRuntimeError, ContractError, ValueError)):
        simulation.run(stop_time=0.1)


def test_gravity_cfl_can_be_steered(tmp_path: Path) -> None:
    """Steering gravity cfl at AFTER_COARSE_STEP tightens subsequent timesteps."""
    flow, options = uniform_gas(np.random.default_rng(0))
    simulation = build(tmp_path, EULER, lambda level: flow, **options)
    gravity = simulation.add(
        "org.pyquokka.gravity:constant",
        acceleration=[-1.0e4] + [0.0] * (DIMENSION - 1),
        cfl=0.4,
    )

    @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def tighten(status):
        if status.coarse_step == 1:
            return [qk.SetParameter(gravity, "cfl", 0.025)]
        return []

    result = simulation.run(stop_time=0.01)
    assert len(result.dt_history) >= 3
    # sqrt(0.025 / 0.4) = 0.25, so step 2 dt drops by ~4x.
    assert result.dt_history[1] < 0.3 * result.dt_history[0]


@pytest.mark.parametrize(
    "operator", [EULER, THREE_MATERIALS], ids=["euler", "three_materials"]
)
def test_gravity_passes_contract_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator: Operator
) -> None:
    """PYQUOKKA_AUDIT_CONTRACTS=1 passes with gravity, walls, and AMR
    (including fill_fine_state on an ngrow=0 coarse patch) and changes no bit."""
    cells = (16,) * DIMENSION
    flow = random_flow(7, cells)
    acceleration = [-1.2, 0.7][:DIMENSION]
    states = []
    for audit in "01":
        monkeypatch.setenv("PYQUOKKA_AUDIT_CONTRACTS", audit)
        states.append(
            final_state(
                tmp_path / audit,
                operator,
                flow,
                cells=cells,
                boundaries=[(WALL, WALL)] * DIMENSION,
                spacing=1.0 / 16,
                stop_time=0.05,
                tag=lambda x, *_: (x > 0.25) & (x < 0.75),
                max_level=1,
                acceleration=acceleration,
            )
        )
    for level_a, level_b in zip(*states):
        np.testing.assert_array_equal(level_a, level_b)


# ---------------------------------------------------------------------------
# Property-based tests (Hypothesis)
# ---------------------------------------------------------------------------

EPS = np.finfo(np.float64).eps


def _log_uniform(draw, lo_exp: float, hi_exp: float) -> float:
    return float(10.0 ** draw(st.floats(lo_exp, hi_exp)))


def _unit_vec3(draw) -> np.ndarray:
    vec = np.array(
        [draw(st.floats(-1.0, 1.0)) for _ in range(3)], dtype=np.float64
    )
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return vec / norm


@st.composite
def gravity_pointwise_states(draw):
    """Physically scaled (rho, p, E_int, g, dt) spanning many decades."""
    rho = _log_uniform(draw, -10.0, 10.0)
    sound_speed = _log_uniform(draw, -5.0, 5.0)
    pressure = rho * sound_speed**2 / GAMMA
    internal_energy = pressure / (GAMMA - 1.0)
    mach = draw(
        st.one_of(st.just(0.0), st.floats(-6.0, 2.0).map(lambda e: 10.0**e))
    )
    velocity = mach * sound_speed * _unit_vec3(draw)
    momentum = rho * velocity
    dt_sign = draw(st.sampled_from([-1.0, 1.0]))
    dt = dt_sign * _log_uniform(draw, -8.0, 4.0)
    kick_mach = draw(
        st.one_of(st.just(0.0), st.floats(-8.0, 4.0).map(lambda e: 10.0**e))
    )
    acceleration = (kick_mach * sound_speed / abs(dt)) * _unit_vec3(draw)
    return rho, momentum, internal_energy, acceleration, dt


def _eval_rate(rho, momentum, acceleration, dt):
    return testing.constant_gravity_rate(
        np.asarray([rho], dtype=np.float64),
        np.asarray([momentum], dtype=np.float64),
        np.asarray([acceleration], dtype=np.float64),
        np.asarray([dt], dtype=np.float64),
    )[0]


@settings(max_examples=200)
@given(state=gravity_pointwise_states())
def test_constant_gravity_rate_preserves_internal_energy_and_admissibility(
    state,
) -> None:
    """Internal energy E - |p|^2 / (2 rho) is invariant to roundoff for both
    positive and negative dt across decades of density, Mach, and |g dt|/c_s."""
    rho, momentum, internal_energy, acceleration, dt = state
    ke_before = 0.5 * float(np.dot(momentum, momentum)) / rho
    total_energy = internal_energy + ke_before

    rate = _eval_rate(rho, momentum, acceleration, dt)
    dp_dt, dE_dt = rate[:3], float(rate[3])
    assert np.all(np.isfinite(rate))

    new_momentum = momentum + dt * dp_dt
    new_total_energy = total_energy + dt * dE_dt
    ke_after = 0.5 * float(np.dot(new_momentum, new_momentum)) / rho
    new_internal_energy = new_total_energy - ke_after

    energy_scale = max(total_energy, new_total_energy, ke_before, ke_after, internal_energy)
    assert abs(new_internal_energy - internal_energy) <= 64.0 * EPS * energy_scale
    if internal_energy >= 1.0e-12 * energy_scale:
        assert new_internal_energy > 0.0


@settings(max_examples=200)
@given(state=gravity_pointwise_states())
def test_constant_gravity_rate_is_reversible(state) -> None:
    """Applying +dt followed by -dt recovers momentum and total energy to roundoff."""
    rho, momentum, internal_energy, acceleration, dt = state
    total_energy = internal_energy + 0.5 * float(np.dot(momentum, momentum)) / rho

    fwd = _eval_rate(rho, momentum, acceleration, dt)
    mid_momentum = momentum + dt * fwd[:3]
    mid_energy = total_energy + dt * float(fwd[3])

    bwd = _eval_rate(rho, mid_momentum, acceleration, -dt)
    end_momentum = mid_momentum - dt * bwd[:3]
    end_energy = mid_energy - dt * float(bwd[3])

    mom_scale = max(
        float(np.linalg.norm(momentum)),
        float(np.linalg.norm(mid_momentum)),
        float(np.linalg.norm(dt * fwd[:3])),
        np.finfo(np.float64).tiny,
    )
    energy_scale = max(
        abs(total_energy),
        abs(mid_energy),
        0.5 * float(np.dot(mid_momentum, mid_momentum)) / rho,
        np.finfo(np.float64).tiny,
    )
    assert float(np.linalg.norm(end_momentum - momentum)) <= 32.0 * EPS * mom_scale
    assert abs(end_energy - total_energy) <= 64.0 * EPS * energy_scale


@settings(max_examples=200)
@given(
    state=gravity_pointwise_states(),
    perm=st.permutations([0, 1, 2]),
)
def test_constant_gravity_rate_symmetries(state, perm) -> None:
    """Sign-flip symmetry ((p, g) -> (-p, -g)) and 3D axis-permutation equivariance."""
    rho, momentum, _, acceleration, dt = state
    rate = _eval_rate(rho, momentum, acceleration, dt)

    flipped = _eval_rate(rho, -momentum, -acceleration, dt)
    np.testing.assert_array_equal(flipped[:3], -rate[:3])
    assert flipped[3] == rate[3]

    idx = list(perm)
    permuted = _eval_rate(rho, momentum[idx], acceleration[idx], dt)
    np.testing.assert_array_equal(permuted[:3], rate[:3][idx])
    power_scale = float(
        np.sum(np.abs(acceleration * (momentum + 0.5 * dt * rho * acceleration)))
    ) + np.finfo(np.float64).tiny
    assert abs(float(permuted[3]) - float(rate[3])) <= 8.0 * EPS * power_scale


@settings(max_examples=150)
@given(
    state=gravity_pointwise_states(),
    n_materials=st.integers(1, 6),
    seed=st.integers(0, 2**32 - 1),
)
def test_constant_gravity_material_partition_invariance(
    state, n_materials: int, seed: int
) -> None:
    """Partitioning total density across N materials (in any order) leaves the
    constant-gravity momentum and energy rates unchanged to roundoff."""
    rho, momentum, _, acceleration, dt = state
    rng = np.random.default_rng(seed)
    weights = 10.0 ** rng.uniform(-12.0, 0.0, n_materials)
    if n_materials > 1 and seed % 3 == 0:
        weights[0] = 0.0
    partials = rho * (weights / weights.sum())
    order = rng.permutation(n_materials)

    base = _eval_rate(rho, momentum, acceleration, dt)
    summed = _eval_rate(float(partials[order].sum()), momentum, acceleration, dt)
    mom_scale = float(np.linalg.norm(base[:3])) + np.finfo(np.float64).tiny
    power_scale = (
        float(np.sum(np.abs(acceleration * (momentum + 0.5 * dt * rho * acceleration))))
        + np.finfo(np.float64).tiny
    )
    assert float(np.linalg.norm(summed[:3] - base[:3])) <= 16.0 * EPS * mom_scale
    assert abs(float(summed[3]) - float(base[3])) <= 16.0 * EPS * power_scale


@settings(max_examples=8)
@given(
    rho_exp=st.floats(-3.0, 3.0),
    p_exp=st.floats(-3.0, 3.0),
    mach=st.floats(0.0, 4.0),
    g_scale=st.floats(0.1, 10.0),
    seed=st.integers(0, 2**32 - 1),
)
def test_gravity_free_fall_runtime_properties(
    tmp_path_factory: pytest.TempPathFactory,
    rho_exp: float,
    p_exp: float,
    mach: float,
    g_scale: float,
    seed: int,
) -> None:
    """End-to-end runtime property test: across scaled states, gravity:constant
    and gravity:constant_material agree (material-partition invariance), preserve
    internal energy to roundoff, and obey sign-flip symmetry ((v, g) -> (-v, -g))."""
    rng = np.random.default_rng(seed)
    cells = (8,) * DIMENSION
    density = 10.0**rho_exp
    pressure = 10.0**p_exp
    sound = float(np.sqrt(GAMMA * pressure / density))
    direction = rng.normal(size=3)
    direction /= max(float(np.linalg.norm(direction)), 1.0e-12)
    velocity = (mach * sound * direction).reshape((3,) + (1,) * DIMENSION)
    g_dir = rng.normal(size=DIMENSION)
    g_dir /= max(float(np.linalg.norm(g_dir)), 1.0e-12)
    acceleration = (g_scale * sound * g_dir).tolist()

    # Stop time keeps a few steps across arbitrary sound speed / gravity scales.
    dx = 1.0 / 8
    dt_hydro = 0.4 * dx / (mach * sound + sound)
    dt_grav = float(np.sqrt(0.1 * dx / max(abs(a) for a in acceleration)))
    stop_time = 2.5 * min(dt_hydro, dt_grav)

    def run_case(name: str, operator: Operator, sign: float):
        flow = Flow(
            np.full(cells, density),
            sign * velocity * np.ones((3,) + cells),
            np.full(cells, pressure),
        )
        root = tmp_path_factory.mktemp(name)
        result = build(
            root,
            operator,
            lambda level: flow,
            cells=cells,
            boundaries=[None] * DIMENSION,
            spacing=dx,
            acceleration=[sign * a for a in acceleration],
            plot_interval=1,
        ).run(stop_time=stop_time)
        (end,) = stack_components(testing.read_plotfile(str(result.plotfiles[-1])))
        return end

    weights = 10.0 ** rng.uniform(-3.0, 0.0, 3)
    weights /= weights.sum()
    three_ideal = Materials([GAMMA] * 3, [0.0] * 3, [0.0] * 3, [1.0] * 3)
    partitioned = Operator(
        "org.pyquokka.hydro.material:stiffened_gas",
        three_ideal.as_parameters() | {"cfl": 0.4},
        lambda flow: [w * flow.density for w in weights],
        lambda flow: flow.pressure / (GAMMA - 1.0),
    )

    euler_pos = run_case("euler_pos", EULER, 1.0)
    euler_neg = run_case("euler_neg", EULER, -1.0)
    mix_pos = run_case("mix_pos", partitioned, 1.0)

    # Sign-flip symmetry on gravity:constant.
    e_scale = float(np.max(np.abs(euler_pos[-1]))) + np.finfo(np.float64).tiny
    p_scale = float(np.max(np.abs(euler_pos[1:4]))) + density * sound
    assert np.max(np.abs(euler_neg[0] - euler_pos[0])) <= 64.0 * EPS * density
    assert np.max(np.abs(euler_neg[1:4] + euler_pos[1:4])) <= 256.0 * EPS * p_scale
    assert np.max(np.abs(euler_neg[4] - euler_pos[4])) <= 256.0 * EPS * e_scale

    # Material-partition invariance: total density, momentum, and energy match
    # between gravity:constant (1 scalar density) and gravity:constant_material (3 materials).
    mix_rho = mix_pos[:3].sum(axis=0)
    mix_mom = mix_pos[3:6]
    assert np.max(np.abs(mix_rho - euler_pos[0])) <= 256.0 * EPS * density
    assert np.max(np.abs(mix_mom - euler_pos[1:4])) <= 256.0 * EPS * p_scale
    assert np.max(np.abs(mix_pos[6] - euler_pos[4])) <= 256.0 * EPS * e_scale

    # Internal energy invariance for gravity:constant.
    ke_end = 0.5 * np.sum(euler_pos[1:4] ** 2, axis=0) / euler_pos[0]
    e_int_end = euler_pos[4] - ke_end
    e_int_exact = pressure / (GAMMA - 1.0)
    assert np.max(np.abs(e_int_end - e_int_exact)) <= 512.0 * EPS * e_scale


@pytest.mark.parametrize(
    "operator", [EULER, THREE_MATERIALS], ids=["euler", "three_materials"]
)
def test_gravity_with_outflow_and_boundary_ledger(
    tmp_path: Path, operator: Operator
) -> None:
    """Outflow + gravity + AMR: gas accelerates out the lower side, inflow is
    blocked at the upper side where gravity pulls gas away, and the mass budget
    closes to roundoff with the Boundary Ledger."""
    cells = (16,) * DIMENSION
    spacing = 1.0 / 16

    def flow(level: int) -> Flow:
        shape = tuple(n << level for n in cells)
        return Flow(
            np.full(shape, 1.2),
            np.zeros((3,) + shape),
            np.full(shape, 1.5),
        )

    acceleration = [-2.5] + [0.0] * (DIMENSION - 1)
    boundaries = [(OUTFLOW, OUTFLOW)] + [None] * (DIMENSION - 1)
    simulation = build(
        tmp_path,
        operator,
        flow,
        cells=cells,
        boundaries=boundaries,
        spacing=spacing,
        acceleration=acceleration,
        tag=lambda x, *_: (x < 0.25) | (x > 0.75),
        max_level=1,
        plot_interval=1,
    )
    result = simulation.run(stop_time=0.08)
    assert len(result.state.levels) == 2

    outflow = result.boundary_outflow[simulation.mass]
    # Gravity pulls gas toward x=0 (lower side), so mass leaves through lower x
    # and no mass enters through either outflow side.
    lower_x = outflow.side("x", "lower")
    upper_x = outflow.side("x", "upper")
    assert np.all(np.asarray(lower_x) > 0.0)
    assert np.all(np.asarray(upper_x) >= 0.0)

    before = stack_components(testing.read_plotfile(str(result.plotfiles[0])))[0]
    after = stack_components(testing.read_plotfile(str(result.plotfiles[-1])))[0]
    n_mass = 1 if operator is EULER else 3
    volume = spacing**DIMENSION
    axes = tuple(range(1, DIMENSION + 1))
    mass_before = before[:n_mass].sum(axes) * volume
    mass_after = after[:n_mass].sum(axes) * volume
    mass_left = np.atleast_1d(outflow.total)
    scale = mass_before + np.abs(mass_left)
    assert np.all(np.abs(mass_after + mass_left - mass_before) <= 1.0e-13 * scale)


@pytest.mark.parametrize(
    "operator", [EULER, THREE_MATERIALS], ids=["euler", "three_materials"]
)
def test_gravity_amr_fine_box_touching_wall(
    tmp_path: Path, operator: Operator
) -> None:
    """A fine AMR patch abutting a reflecting wall under non-zero gravity
    exercises coarse_boundary + fine_boundary on the shifted coarse patch and
    conserves mass to roundoff."""
    cells = (16,) * DIMENSION
    spacing = 1.0 / 16

    def flow(level: int) -> Flow:
        shape = tuple(n << level for n in cells)
        return Flow(
            np.full(shape, 1.0),
            np.zeros((3,) + shape),
            np.full(shape, 2.0),
        )

    acceleration = [-1.5] + [0.0] * (DIMENSION - 1)
    boundaries = [(WALL, WALL)] + [None] * (DIMENSION - 1)
    simulation = build(
        tmp_path,
        operator,
        flow,
        cells=cells,
        boundaries=boundaries,
        spacing=spacing,
        acceleration=acceleration,
        tag=lambda x, *_: x < 0.35,
        max_level=1,
        plot_interval=1,
    )
    result = simulation.run(stop_time=0.08)
    assert len(result.state.levels) == 2

    before = stack_components(testing.read_plotfile(str(result.plotfiles[0])))[0]
    after = stack_components(testing.read_plotfile(str(result.plotfiles[-1])))[0]
    n_mass = 1 if operator is EULER else 3
    axes = tuple(range(1, DIMENSION + 1))
    mass_before = before[:n_mass].sum(axes)
    mass_after = after[:n_mass].sum(axes)
    assert np.all(np.isfinite(after))
    assert np.all(np.abs(mass_after - mass_before) <= 1.0e-13 * mass_before)


def test_gravity_steering_rejects_invalid_cfl_and_immutable_acceleration(
    tmp_path: Path,
) -> None:
    """Live steering rejects invalid gravity cfl and non-steerable acceleration."""
    flow, options = uniform_gas(np.random.default_rng(1))

    sim_bad_cfl = build(tmp_path / "bad_cfl", EULER, lambda level: flow, **options)
    gravity_cfl = sim_bad_cfl.add(
        "org.pyquokka.gravity:constant",
        acceleration=[-10.0] + [0.0] * (DIMENSION - 1),
        cfl=0.4,
    )

    @sim_bad_cfl.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def break_cfl(status):
        return [qk.SetParameter(gravity_cfl, "cfl", 0.0)]

    with pytest.raises(FatalRuntimeError):
        sim_bad_cfl.run(stop_time=0.1)

    sim_bad_g = build(tmp_path / "bad_g", EULER, lambda level: flow, **options)
    gravity_acc = sim_bad_g.add(
        "org.pyquokka.gravity:constant",
        acceleration=[-10.0] + [0.0] * (DIMENSION - 1),
        cfl=0.4,
    )

    @sim_bad_g.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def mutate_g(status):
        return [
            qk.SetParameter(
                gravity_acc,
                "acceleration",
                [-20.0] + [0.0] * (DIMENSION - 1),
            )
        ]

    with pytest.raises(FatalRuntimeError):
        sim_bad_g.run(stop_time=0.1)
