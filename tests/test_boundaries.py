# ABOUTME: Runs with outflow and reflecting boundaries for every hydro operator.
# ABOUTME: References are exact Riemann solutions and mirrored periodic domains.
"""Physical boundary tests.

A wall is compared with a run that has no wall: the same flow next to its mirror
image, on a periodic domain twice as long. That needs no knowledge of how ghost
cells are filled, and catches a flipped sign, a wrong component or axis, an
off-by-one mirror, and a fill missing from one AMR path. Outflow is compared
with exact Riemann solutions after the waves have left the domain.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

import pyquokka as qk
from pyquokka._backend import native_backend
from pyquokka.errors import ContractError

from .test_mixture_hydro import FIVE, Materials

testing = pytest.importorskip(f"pyquokka._testing_{native_backend().spacedim}d")
DIMENSION = testing.spacedim
GAMMA = 1.4
OUTFLOW, WALL = qk.Boundary.OUTFLOW, qk.Boundary.REFLECTING

pytestmark = pytest.mark.amrex


@dataclass(frozen=True)
class Flow:
    """Cell values; velocity has a leading axis of length three."""

    density: np.ndarray
    velocity: np.ndarray
    pressure: np.ndarray

    def mirrored(self, axis: int) -> "Flow":
        """This flow followed by its mirror image along ``axis``."""
        image = np.flip(self.velocity, axis + 1).copy()
        image[axis] *= -1.0

        def join(a, b, along):
            return np.concatenate([a, b], along)

        return Flow(
            join(self.density, np.flip(self.density, axis), axis),
            join(self.velocity, image, axis + 1),
            join(self.pressure, np.flip(self.pressure, axis), axis),
        )


@dataclass(frozen=True)
class Operator:
    component: str
    parameters: dict
    mass: Callable[[Flow], list[np.ndarray]]
    thermal: Callable[[Flow], np.ndarray]


def ideal(component: str, **parameters) -> Operator:
    return Operator(
        component,
        {"gamma": GAMMA, "cfl": 0.4} | parameters,
        lambda flow: [flow.density],
        lambda flow: flow.pressure / (GAMMA - 1.0),
    )


def mixture(materials: Materials) -> Operator:
    """Volume fractions vary with density; temperature follows from it."""
    count = len(materials)

    def partial(flow: Flow):
        weight = np.stack([1.0 + k * np.sin(3.0 * flow.density) ** 2 for k in range(count)], -1)
        fractions = weight / weight.sum(-1, keepdims=True)
        temperature = 1.0 / flow.density
        return fractions / materials.volume(flow.pressure, temperature), temperature

    def thermal(flow: Flow):
        densities, temperature = partial(flow)
        return (densities * materials.energy(flow.pressure, temperature)).sum(-1)

    return Operator(
        "org.pyquokka.hydro.material:stiffened_gas",
        materials.as_parameters() | {"cfl": 0.4},
        lambda flow: list(np.moveaxis(partial(flow)[0], -1, 0)),
        thermal,
    )


EULER = ideal("org.pyquokka.hydro:euler_hllc")
GAS = Materials([GAMMA], [0.0], [0.0], [1.0])
ONE_GAS = Operator(
    "org.pyquokka.hydro.material:stiffened_gas",
    mixture(GAS).parameters,
    lambda flow: [flow.density],
    lambda flow: flow.pressure / (GAMMA - 1.0),
)
# Three partial densities: a Field with as many components as a vector.
THREE_MATERIALS = mixture(FIVE.take([0, 1, 2]))

ALL = pytest.mark.parametrize(
    "operator",
    [EULER, ONE_GAS, THREE_MATERIALS],
    ids=["euler", "one_gas", "three_materials"],
)
# The AMR schedules of ADR 0002 and ADR 0015.
SCHEDULES = pytest.mark.parametrize(
    "subcycling", [True, False], ids=["subcycled", "lockstep"]
)
IDEAL_GAS = pytest.mark.parametrize(
    "operator", [EULER, ONE_GAS], ids=["euler", "material"]
)


def build(
    directory: Path,
    operator: Operator,
    flow: Callable[[int], Flow],
    *,
    cells: tuple[int, ...],
    boundaries,
    spacing: float,
    tag=None,
    max_level: int = 1,
    regrid_interval: int | None = None,
    plot_interval: int | None = None,
    acceleration=None,
    integrator: str = "org.pyquokka.integrator:ssprk2",
    subcycling: bool = True,
):
    """``flow(level)`` gives cell values on the whole index domain of a level."""
    simulation = qk.Simulation(
        dimension=DIMENSION,
        domain=qk.Domain(
            cells=cells,
            lower=(0.0,) * DIMENSION,
            upper=tuple(n * spacing for n in cells),
            periodic=tuple(pair is None for pair in boundaries),
            boundaries=tuple(boundaries),
        ),
        amr=qk.AMR(
            max_level=0 if tag is None else max_level,
            refinement_ratio=2,
            subcycling=subcycling,
            max_grid_size=16,
            regrid_interval=regrid_interval,
        ),
        output_directory=directory,
        plot_interval=plot_interval,
    )
    hydro = simulation.add(operator.component, **operator.parameters)
    simulation.set_integrator(integrator)
    mixed = "material" in operator.component
    if acceleration is not None:
        gravity = "constant_material" if mixed else "constant"
        simulation.add(f"org.pyquokka.gravity:{gravity}", acceleration=acceleration)
    mass = hydro.partial_densities if mixed else hydro.density

    axes = ("x", "y")[:DIMENSION]

    def cell_slice(block):
        centers = [np.ravel(block.cell_centers(axis)) for axis in axes]
        level = round(np.log2(spacing / (centers[0][1] - centers[0][0])))
        where = np.ix_(
            *(np.floor(x / spacing * 2**level).astype(int) for x in centers)
        )
        return level, where

    @simulation.initial_condition(mass)
    def initialize_mass(ctx):
        for block in ctx.blocks():
            level, where = cell_slice(block)
            values = operator.mass(flow(level))
            if mixed:
                for name, arr in zip(block.member_names, values):
                    block.member(name)[...] = arr[where]
            else:
                block.array[...] = values[0][where]

    @simulation.initial_condition(hydro.momentum)
    def initialize_momentum(ctx):
        for block in ctx.blocks():
            level, where = cell_slice(block)
            f = flow(level)
            total_mass = sum(operator.mass(f))
            mom = total_mass * f.velocity
            block.array[..., 0] = mom[0][where]
            block.array[..., 1] = mom[1][where]
            block.array[..., 2] = mom[2][where]

    @simulation.initial_condition(hydro.total_energy)
    def initialize_energy(ctx):
        for block in ctx.blocks():
            level, where = cell_slice(block)
            f = flow(level)
            kinetic = 0.5 * sum(operator.mass(f)) * (f.velocity**2).sum(0)
            block.array[...] = (operator.thermal(f) + kinetic)[where]

    if tag is not None:

        @simulation.refinement_policy
        def refine(ctx):
            for block in ctx.blocks():
                mask = tag(*(block.cell_centers(axis) for axis in axes))
                for axis in axes:
                    mask = mask & np.isfinite(block.cell_centers(axis))
                block.tag_where(mask)

    simulation.mass, simulation.momentum, simulation.energy = (
        mass,
        hydro.momentum,
        hydro.total_energy,
    )
    return simulation


def final_state(directory: Path, *args, stop_time: float, **options):
    """Conserved components on every level after a run, and before it."""
    steps = build(directory / "count", *args, **options).run(stop_time=stop_time).coarse_steps
    result = build(directory / "plot", *args, plot_interval=steps, **options).run(
        stop_time=stop_time
    )
    assert result.plotfiles[-1].name == f"plt{steps:05d}"
    data = testing.read_plotfile(str(result.plotfiles[-1]))
    return stack_components(data)


def stack_components(data):
    """Every component as (mass..., momentum, energy) arrays, one per level."""
    order = [
        name
        for key in ("mass_density", "partial_density", "momentum_density", "total_energy")
        for name in sorted(data)
        if key in name
    ]
    assert len(order) == len(data)
    return [np.stack([data[n][level] for n in order]) for level in range(len(data[order[0]]))]


def random_flow(seed: int, shape: tuple[int, ...]) -> Callable[[int], Flow]:
    """Coarse-cell data, repeated on finer levels."""
    rng = np.random.default_rng(seed)
    base = Flow(
        rng.uniform(0.8, 1.2, shape),
        rng.uniform(-0.4, 0.4, (3,) + shape),
        rng.uniform(0.8, 1.2, shape),
    )
    return lambda level: refined(base, 2**level)


def refined(flow: Flow, factor: int) -> Flow:
    def repeat(array, first):
        for axis in range(first, array.ndim):
            array = np.repeat(array, factor, axis)
        return array

    return Flow(repeat(flow.density, 0), repeat(flow.velocity, 1), repeat(flow.pressure, 0))


@pytest.mark.parametrize("max_level", [0, 1])
@pytest.mark.parametrize("walls", ["x"] if DIMENSION == 1 else ["x", "y", "xy"])
@SCHEDULES
@ALL
def test_a_wall_equals_the_mirrored_periodic_flow(
    tmp_path: Path, operator: Operator, walls: str, max_level: int, subcycling: bool
) -> None:
    cells = (32,) * DIMENSION
    axes = ["xy".index(name) for name in walls]
    spacing = 1.0 / 32
    flow = random_flow(7, cells)

    def doubled(level):
        result = flow(level)
        for axis in axes:
            result = result.mirrored(axis)
        return result

    # Fine cells touch the lower wall and end inside the domain.
    def near_wall(*centers):
        return centers[axes[0]] < 0.4

    def near_image(*centers):
        x = centers[axes[0]]
        return (x < 0.4) | (x > 1.6)

    stop_time = 0.05
    wall = final_state(
        tmp_path / "wall",
        operator,
        flow,
        cells=cells,
        boundaries=[(WALL, WALL) if d in axes else None for d in range(DIMENSION)],
        spacing=spacing,
        tag=near_wall if max_level else None,
        subcycling=subcycling,
        stop_time=stop_time,
    )
    periodic = final_state(
        tmp_path / "periodic",
        operator,
        doubled,
        cells=tuple(n * (2 if d in axes else 1) for d, n in enumerate(cells)),
        boundaries=[None] * DIMENSION,
        spacing=spacing,
        tag=near_image if max_level else None,
        subcycling=subcycling,
        stop_time=stop_time,
    )
    assert len(wall) == len(periodic) == max_level + 1
    start = flow(0)
    for level, (a, b) in enumerate(zip(wall, periodic)):
        window = (slice(None),) + tuple(slice(0, n) for n in a.shape[1:])
        b = b[window]
        # Cells a level does not cover are NaN in both.
        assert np.array_equal(np.isnan(a), np.isnan(b)), level
        assert np.isfinite(a).any()
        scale = np.nanmax(np.abs(a), axis=tuple(range(1, a.ndim)), keepdims=True)
        assert np.nanmax(np.abs(a - b) / scale) < 1.0e-11, level
    assert start.density.shape == cells


@pytest.mark.parametrize("max_level", [0, 1])
@SCHEDULES
@ALL
def test_walls_conserve_mass_and_energy(
    tmp_path: Path, operator: Operator, max_level: int, subcycling: bool
) -> None:
    """Momentum is not conserved: the walls push back."""
    cells = (32,) * DIMENSION
    flow = random_flow(11, cells)
    options = dict(
        cells=cells,
        boundaries=[(WALL, WALL)] * DIMENSION,
        spacing=1.0 / 32,
        tag=(lambda x, *_: x > 0.6) if max_level else None,
        subcycling=subcycling,
    )
    end = final_state(tmp_path, operator, flow, stop_time=0.1, **options)[0]
    masses = operator.mass(flow(0))
    kinetic = 0.5 * sum(masses) * (flow(0).velocity ** 2).sum(0)
    for index, before in [*enumerate(masses), (-1, operator.thermal(flow(0)) + kinetic)]:
        assert not np.allclose(end[index], before, rtol=1.0e-3)
        assert end[index].sum() == pytest.approx(before.sum(), rel=1.0e-13)


@ALL
def test_gas_sliding_along_outflow_is_undisturbed(tmp_path: Path, operator: Operator) -> None:
    cells = (16,) * DIMENSION
    velocity = np.array([0.0, -0.4, 0.2]).reshape((3,) + (1,) * DIMENSION)
    uniform = Flow(np.full(cells, 1.3), velocity * np.ones((3,) + cells), np.full(cells, 0.9))
    end = final_state(
        tmp_path,
        operator,
        lambda level: refined(uniform, 2**level),
        cells=cells,
        boundaries=[(OUTFLOW, OUTFLOW)] + [None] * (DIMENSION - 1),
        spacing=1.0 / 16,
        tag=lambda x, *_: x < 0.4,
        stop_time=0.1,
    )
    for state in end:
        for values in state:
            present = values[np.isfinite(values)]
            assert np.ptp(present) <= 1.0e-13 * max(1.0, np.abs(present).max())


@pytest.mark.parametrize("max_level", [0, 1])
@pytest.mark.parametrize("seed", range(3))
@SCHEDULES
@ALL
def test_outflow_never_lets_gas_in(
    tmp_path: Path, operator: Operator, seed: int, max_level: int, subcycling: bool
) -> None:
    """The mass of every material can only fall, step by step.

    Near each side some gas moves in and some out, so copying the nearest cell
    whatever its direction would let mass in.
    """
    cells = (16,) * DIMENSION
    flow = random_flow(seed, cells)
    simulation = build(
        tmp_path,
        operator,
        flow,
        cells=cells,
        boundaries=[(OUTFLOW, OUTFLOW)] * DIMENSION,
        spacing=1.0 / 16,
        tag=(lambda x, *_: x < 0.4) if max_level else None,
        plot_interval=1,
        subcycling=subcycling,
    )
    result = simulation.run(stop_time=0.2)
    assert len(result.plotfiles) > 5
    masses = []
    for path in result.plotfiles:
        data = testing.read_plotfile(str(path))
        names = [n for n in sorted(data) if "mass_density" in n or "partial_density" in n]
        masses.append([data[n][0].sum() for n in names])
    masses = np.array(masses)
    assert np.all(np.diff(masses, axis=0) <= 1.0e-13 * masses[0])
    assert np.all(masses[-1] < masses[0] * (1.0 - 1.0e-4))


def riemann(left, right, speed):
    """Exact ideal-gas solution at x/t = ``speed``: (rho, u, p)."""
    g = GAMMA
    sound = lambda s: np.sqrt(g * s[2] / s[0])

    def change(p, s):
        if p > s[2]:
            return (p - s[2]) * np.sqrt(2.0 / s[0] / ((g + 1.0) * p + (g - 1.0) * s[2]))
        return 2.0 * sound(s) / (g - 1.0) * ((p / s[2]) ** ((g - 1.0) / (2.0 * g)) - 1.0)

    low, high = 1.0e-12, 1.0e3
    for _ in range(200):
        star = 0.5 * (low + high)
        if change(star, left) + change(star, right) + right[1] - left[1] > 0.0:
            high = star
        else:
            low = star
    middle = 0.5 * (left[1] + right[1] + change(star, right) - change(star, left))

    def side(s, sign, xi):
        """Work in the frame where the wave moves toward positive ``xi``."""
        rho, u, p = s[0], sign * s[1], s[2]
        us, c = sign * middle, sound(s)
        if star > p:
            shock = u + c * np.sqrt((g + 1.0) / (2.0 * g) * star / p + (g - 1.0) / (2.0 * g))
            ratio, k = star / p, (g - 1.0) / (g + 1.0)
            inside = (rho * (ratio + k) / (k * ratio + 1.0), us, star)
            return [np.where(xi > shock, a, b) for a, b in zip((rho, u, p), inside)]
        cs = c * (star / p) ** ((g - 1.0) / (2.0 * g))
        fan_c = 2.0 / (g + 1.0) * (c - 0.5 * (g - 1.0) * (u - xi))
        fan = (
            rho * np.maximum(fan_c / c, 1.0e-30) ** (2.0 / (g - 1.0)),
            2.0 / (g + 1.0) * (-c + 0.5 * (g - 1.0) * u + xi),
            p * np.maximum(fan_c / c, 1.0e-30) ** (2.0 * g / (g - 1.0)),
        )
        inside = (rho * (star / p) ** (1.0 / g), us, star)
        return [
            np.where(xi > u + c, a, np.where(xi > us + cs, b, d))
            for a, b, d in zip((rho, u, p), fan, inside)
        ]

    behind = side(left, -1.0, -speed)
    ahead = side(right, 1.0, speed)
    rho, u, p = (np.where(speed < middle, a, b) for a, b in zip(behind, ahead))
    return rho, np.where(speed < middle, -u, u), p


def tube_error(
    directory: Path,
    operator,
    left,
    right,
    origin,
    stop_time,
    boundary,
    cells,
    flip,
    window=1.0,
):
    """Mean density error over x < ``window``, against the exact solution on a line."""
    shape = (cells,) + (8,) * (DIMENSION - 1)
    # Eight samples per cell stand in for the cell average.
    x = (np.arange(8 * cells) + 0.5) / (8 * cells)

    def along_x(values):
        values = values[::-1] if flip else values
        return np.broadcast_to(values.reshape((cells,) + (1,) * (DIMENSION - 1)), shape)

    def start(level):
        assert level == 0
        inside = (np.arange(cells) + 0.5) / cells < origin
        rho, u, p = (along_x(np.where(inside, a, b)) for a, b in zip(left, right))
        zero = np.zeros(shape)
        return Flow(rho, np.stack([-u if flip else u, zero, zero]), p)

    pair = boundary[::-1] if flip else boundary
    end = final_state(
        directory,
        operator,
        start,
        cells=shape,
        boundaries=[pair] + [None] * (DIMENSION - 1),
        spacing=1.0 / cells,
        stop_time=stop_time,
    )[0]
    exact = riemann(left, right, (x - origin) / stop_time)[0].reshape(cells, 8).mean(1)
    within = along_x((np.arange(cells) + 0.5) / cells < window)
    return np.abs(end[0] - along_x(exact))[within].mean()


@pytest.mark.parametrize("flip", [False, True], ids=["upper", "lower"])
@IDEAL_GAS
def test_a_shock_leaves_through_outflow(tmp_path: Path, operator: Operator, flip: bool) -> None:
    """Sod's shock crosses the boundary at t = 0.114; the rest converges after it.

    A wall there instead reflects the shock, which the second check shows is
    far outside the error allowed.
    """
    problem = ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.8, 0.18)
    coarse, fine = (
        tube_error(tmp_path / str(n), operator, *problem, (OUTFLOW, OUTFLOW), n, flip)
        for n in (64, 128)
    )
    assert fine < 0.75 * coarse
    assert fine < 0.01
    wrong = tube_error(tmp_path / "wall", operator, *problem, (OUTFLOW, WALL), 128, flip)
    assert wrong > 3.0 * fine


@pytest.mark.parametrize("flip", [False, True], ids=["lower", "upper"])
@pytest.mark.parametrize("side", [WALL, OUTFLOW], ids=["wall", "outflow"])
@pytest.mark.parametrize("speed", [-1.5, 0.5], ids=["toward", "away"])
@IDEAL_GAS
def test_a_side_that_blocks_gas_matches_riemann(
    tmp_path: Path, operator: Operator, side, speed: float, flip: bool
) -> None:
    """Gas meeting a wall, or moving in from outflow, against half a Riemann problem.

    The exact solution is symmetric about x = 0. Gas moving toward the wall
    drives a shock back. Gas moving away leaves a rarefaction, because nothing
    replaces it; copying the nearest cell would let it flow in and stay uniform.
    """
    if side is OUTFLOW and speed < 0.0:
        pytest.skip("gas leaves through this side; covered by the shock tube")
    # The far side disturbs the gas too, but not x < 0.4 by this time.
    problem = ((1.0, -speed, 1.0), (1.0, speed, 1.0), 0.0, 0.2)
    coarse, fine = (
        tube_error(
            tmp_path / str(n), operator, *problem, (side, WALL), n, flip, window=0.4
        )
        for n in (64, 128)
    )
    assert fine < 0.75 * coarse
    assert fine < 0.04


def test_hllc_is_closer_than_llf_to_an_exact_shock_tube(tmp_path: Path) -> None:
    """Sod's shock tube with HLLC and LLF, before any wave reaches a side."""
    problem = ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.5, 0.2)
    errors = {
        name: [
            tube_error(
                tmp_path / f"run{name}{n}",
                replace(ONE_GAS, component=ONE_GAS.component + name),
                *problem,
                (OUTFLOW, OUTFLOW),
                n,
                False,
            )
            for n in (64, 128)
        ]
        for name in ("", "_llf")
    }
    for coarse, fine in errors.values():
        assert fine < 0.75 * coarse, errors
    hllc, llf = (np.array(errors[name]) for name in ("", "_llf"))
    assert np.all(hllc < 0.95 * llf), errors


@pytest.mark.parametrize(
    "periodic,pair,message",
    [
        (False, None, "axis 0 is not periodic, so it needs"),
        (True, (OUTFLOW, WALL), "axis 0 is periodic, so its boundaries must be None"),
        (False, ("sticky", WALL), "'sticky' is not a valid Boundary"),
    ],
)
def test_boundaries_must_match_periodicity(tmp_path: Path, periodic, pair, message) -> None:
    domain = qk.Domain(
        cells=(16,) * DIMENSION,
        lower=(0.0,) * DIMENSION,
        upper=(1.0,) * DIMENSION,
        periodic=(periodic,) + (True,) * (DIMENSION - 1),
        boundaries=(pair,) + (None,) * (DIMENSION - 1),
    )
    with pytest.raises(ValueError, match=message):
        domain.validate(DIMENSION)


def test_plan_records_boundaries_only_when_there_are_some(tmp_path: Path) -> None:
    def compiled_plan(boundaries):
        return build(
            tmp_path,
            EULER,
            random_flow(1, (16,) * DIMENSION),
            cells=(16,) * DIMENSION,
            boundaries=boundaries,
            spacing=1.0 / 16,
        ).compile().execution_plan

    def plan(boundaries):
        return compiled_plan(boundaries).canonical()

    rest = [None] * (DIMENSION - 1)
    wall_plan = compiled_plan([(OUTFLOW, WALL)] + rest)
    wall = wall_plan.canonical()
    assert wall["mesh"]["boundaries"][0] == ["outflow", "reflecting"]
    assert wall_plan.mesh.boundaries[0] == ("outflow", "reflecting")
    momentum = ["org.pyquokka.hydro.momentum_density.cell_average@1"]

    def marked(canonical, key):
        return [item["semantic_type_id"] for item in canonical["storage"] if key in item]

    assert marked(wall, "reflects_as_vector") == momentum
    assert marked(wall, "decides_outflow") == momentum
    assert marked(wall, "blocks_inflow") == ["org.pyquokka.hydro.mass_density.cell_average@1"]
    assert [s.semantic_type_id for s in wall_plan.storage if s.reflects_as_vector] == momentum
    assert [s.semantic_type_id for s in wall_plan.storage if s.decides_outflow] == momentum
    assert [s.semantic_type_id for s in wall_plan.storage if s.blocks_inflow] == [
        "org.pyquokka.hydro.mass_density.cell_average@1"
    ]
    assert marked(plan([(WALL, WALL)] + rest), "decides_outflow") == []
    periodic_plan = compiled_plan([None] + rest)
    periodic = periodic_plan.canonical()
    assert "boundaries" not in periodic["mesh"]
    assert periodic_plan.mesh.boundaries == ()
    assert marked(periodic, "reflects_as_vector") == []


def test_outflow_needs_a_momentum(tmp_path: Path) -> None:
    """Scalar advection has none, so inflow could not be blocked."""
    simulation = qk.Simulation(
        dimension=DIMENSION,
        domain=qk.Domain(
            cells=(16,) * DIMENSION,
            lower=(0.0,) * DIMENSION,
            upper=(1.0,) * DIMENSION,
            periodic=(False,) + (True,) * (DIMENSION - 1),
            boundaries=((OUTFLOW, OUTFLOW),) + (None,) * (DIMENSION - 1),
        ),
        amr=qk.AMR(max_level=0, refinement_ratio=2, subcycling=True, max_grid_size=16),
        output_directory=tmp_path,
    )
    advection = simulation.add("org.pyquokka.advection:upwind", velocity=(1.0,) * DIMENSION, cfl=0.4)
    simulation.set_integrator("org.pyquokka.integrator:ssprk2")
    simulation.initial_condition(advection.scalar)(lambda ctx: None)
    with pytest.raises(ContractError, match="exactly one spatial_vector field"):
        simulation.compile()


def test_a_wall_needs_as_many_cells_as_ghost_cells(tmp_path: Path) -> None:
    cells = (1,) + (16,) * (DIMENSION - 1)
    simulation = build(
        tmp_path,
        EULER,
        random_flow(1, cells),
        cells=cells,
        boundaries=[(WALL, WALL)] + [None] * (DIMENSION - 1),
        spacing=1.0 / 16,
    )
    with pytest.raises(ContractError, match="needs at least 2 cells"):
        simulation.compile()


def test_domain_rejects_empty_and_non_sequence_boundaries() -> None:
    with pytest.raises(ValueError, match="does not match dimension"):
        qk.Domain(
            cells=(16,) * DIMENSION,
            lower=(0.0,) * DIMENSION,
            upper=(1.0,) * DIMENSION,
            periodic=(True,) * DIMENSION,
            boundaries=(),
        ).validate(DIMENSION)
    with pytest.raises(ValueError, match="does not match dimension"):
        qk.Domain(
            cells=(16,) * DIMENSION,
            lower=(0.0,) * DIMENSION,
            upper=(1.0,) * DIMENSION,
            periodic=(True,) * DIMENSION,
            boundaries=42,  # type: ignore[arg-type]
        ).validate(DIMENSION)
    with pytest.raises(ValueError, match="needs a \\(lower, upper\\) pair"):
        qk.Domain(
            cells=(16,) * DIMENSION,
            lower=(0.0,) * DIMENSION,
            upper=(1.0,) * DIMENSION,
            periodic=(False,) + (True,) * (DIMENSION - 1),
            boundaries=(42,) + (None,) * (DIMENSION - 1),
        ).validate(DIMENSION)


@pytest.mark.parametrize(
    "operator", [EULER, THREE_MATERIALS], ids=["euler", "three_materials"]
)
def test_physical_boundaries_pass_contract_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator: Operator
) -> None:
    """PYQUOKKA_AUDIT_CONTRACTS=1 passes with reflecting + outflow boundaries
    and AMR, and changes no bit of the evolved state."""
    cells = (16,) * DIMENSION
    flow = random_flow(2, cells)
    states = []
    for audit in "01":
        monkeypatch.setenv("PYQUOKKA_AUDIT_CONTRACTS", audit)
        states.append(
            final_state(
                tmp_path / audit,
                operator,
                flow,
                cells=cells,
                boundaries=[(WALL, OUTFLOW)] * DIMENSION,
                spacing=1.0 / 16,
                tag=lambda x, *_: (x < 0.25) | (x > 0.75),
                stop_time=0.05,
            )
        )
    for plain, audited in zip(*states):
        np.testing.assert_array_equal(plain, audited)
