# ABOUTME: Property-based tests that run whole 2D simulations through the native runtime.
# ABOUTME: They check symmetries that per-direction indexing and ghost-cell bugs break.
"""Runtime-level property tests for the stock operators.

The pointwise tests in ``test_hydro_properties.py`` cannot see a plugin's
wiring: which neighbor each direction's stencil reads, how many ghost cells
it uses, and how its fluxes enter the stage update. These tests run complete
simulations and compare pairs of runs that must agree:

* **Transpose equivariance.** Swapping x and y in the initial data (and in
  the momentum components or advection velocity) must swap them in the
  result. A stencil offset that is set for one direction and not another,
  such as the ``#if AMREX_SPACEDIM == 2`` offset in the hydro kernel or the
  ``else`` direction branch in the advection kernel, breaks this.
* **Box-decomposition invariance.** Changing ``max_grid_size`` must not
  change any bit of the result. An understated footprint or a ghost-cell
  error breaks this.

Each example builds a random admissible initial state, runs one coarse step
with the timestep fixed by ``stop_time`` so that both runs use the same dt,
and reads the final plotfile back. Initial data are piecewise constant on the
coarse cells so that every AMR level sees the same transposed data.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, note, settings
from hypothesis import strategies as st

import pyquokka as qk
from pyquokka._backend import native_backend
from pyquokka.errors import FatalRuntimeError

testing = pytest.importorskip(f"pyquokka._testing_{native_backend().spacedim}d")

pytestmark = [
    pytest.mark.amrex,
    pytest.mark.skipif(
        testing.spacedim != 2,
        reason="transpose symmetry needs a 2D build",
    ),
]

CELLS = 16
GAMMA = 1.4
CFL = 0.4
EPS = np.finfo(np.float64).eps

# Each example runs two full simulations, so keep the count modest.
runtime_settings = settings(max_examples=25)

seeds = st.integers(0, 2**32 - 1)
grid_sizes = st.sampled_from([4, 8, 16])
levels = st.sampled_from([0, 1])


def coarse_lookup(values: np.ndarray, block) -> np.ndarray:
    """Values at a block's cells, from coarse-cell data, at any AMR level."""
    i = np.floor(np.ravel(block.cell_centers("x")) * CELLS).astype(int)
    j = np.floor(np.ravel(block.cell_centers("y")) * CELLS).astype(int)
    return values[np.ix_(i, j)]


def run_once(configure, *, max_level: int, max_grid_size: int, stop_time: float):
    """Run one coarse step and return {variable: [level arrays]} from its plotfile."""
    with tempfile.TemporaryDirectory() as directory:
        simulation = qk.Simulation(
            dimension=2,
            domain=qk.Domain(
                cells=(CELLS, CELLS),
                lower=(0.0, 0.0),
                upper=(1.0, 1.0),
                periodic=(True, True),
            ),
            amr=qk.AMR(
                max_level=max_level,
                refinement_ratio=2,
                subcycling=True,
                max_grid_size=max_grid_size,
                regrid_interval=None,
            ),
            output_directory=Path(directory),
            plot_interval=1,
        )
        configure(simulation)
        if max_level:
            # A square region is its own transpose.
            @simulation.refinement_policy
            def refine_center(ctx):
                for block in ctx.blocks():
                    x, y = block.cell_centers("x"), block.cell_centers("y")
                    block.tag_where(
                        (x >= 0.25) & (x < 0.75) & (y >= 0.25) & (y < 0.75)
                    )

        result = simulation.run(stop_time=stop_time)
        assert result.coarse_steps == 1
        return read_plotfile(result.plotfiles[-1], max_level)


def read_plotfile(path: Path, max_level: int) -> dict[str, list[np.ndarray]]:
    data = testing.read_plotfile(str(path))
    for name, arrays in data.items():
        assert len(arrays) == max_level + 1, (
            f"plotfile variable {name!r} has {len(arrays)} levels, expected {max_level + 1}"
        )
    return data


# ---------------------------------------------------------------------------
# Euler hydro
# ---------------------------------------------------------------------------


@st.composite
def euler_states(draw):
    """Random admissible coarse-cell primitive data with drawn contrasts."""
    rng = np.random.default_rng(draw(seeds))
    density_decades = draw(st.floats(0.0, 4.0))
    pressure_decades = draw(st.floats(0.0, 4.0))
    mach = 10.0 ** draw(st.floats(-3.0, 1.0))
    shape = (CELLS, CELLS)
    density = 10.0 ** (density_decades * rng.uniform(-1.0, 1.0, shape))
    pressure = 10.0 ** (pressure_decades * rng.uniform(-1.0, 1.0, shape))
    sound_speed = np.sqrt(GAMMA * pressure / density)
    velocity = mach * sound_speed[..., None] * rng.uniform(-1.0, 1.0, (*shape, 3))
    return density, velocity, pressure


def transpose_euler(state):
    density, velocity, pressure = state
    swapped = velocity.transpose(1, 0, 2)[..., [1, 0, 2]]
    return density.T, swapped, pressure.T


def euler_stop_time(state) -> float:
    """A stop time below the CFL step, so dt is set by stop_time alone."""
    density, velocity, pressure = state
    signal = np.linalg.norm(velocity, axis=-1) + np.sqrt(GAMMA * pressure / density)
    # The finest level has half the spacing and takes two half steps.
    return 0.5 * CFL * (1.0 / CELLS) / signal.max()


def euler_case(
    state,
    integrator="ssprk2",
    component="org.pyquokka.hydro:euler_hllc",
):
    """Configure an ideal-gas Euler operator."""
    density, velocity, pressure = state
    momentum = density[..., None] * velocity
    energy = pressure / (GAMMA - 1.0) + 0.5 * density * np.sum(velocity**2, axis=-1)
    parameters = {"gamma": GAMMA, "cfl": CFL}

    def configure(simulation):
        hydro = simulation.add(component, **parameters)
        simulation.set_integrator(f"org.pyquokka.integrator:{integrator}")

        @simulation.initial_condition(hydro.density)
        def initialize_density(ctx):
            for block in ctx.blocks():
                block.array[...] = coarse_lookup(density, block)

        @simulation.initial_condition(hydro.momentum)
        def initialize_momentum(ctx):
            for block in ctx.blocks():
                block.array[...] = coarse_lookup(momentum, block)

        @simulation.initial_condition(hydro.total_energy)
        def initialize_energy(ctx):
            for block in ctx.blocks():
                block.array[...] = coarse_lookup(energy, block)

    return configure


def euler_variables(data):
    """Plotfile arrays keyed by role, in the order (rho, mx, my, mz, E)."""
    names = sorted(data)
    density = next(n for n in names if "mass_density" in n)
    momentum = sorted(n for n in names if "momentum_density" in n)
    energy = next(n for n in names if "total_energy" in n)
    return [data[density], *(data[n] for n in momentum), data[energy]]


def euler_scales(variables):
    """Per-variable, per-level scales matching the acoustic momentum flux scale.

    At low Mach number, momentum flux F = rho * v^2 + p is O(p), so a 1-ULP
    pressure roundoff causes O(EPS * rho * c_s) momentum roundoff regardless of
    how small |m| = Mach * rho * c_s is.
    """
    rho_levels, mx_levels, my_levels, mz_levels, energy_levels = variables
    tiny = np.finfo(np.float64).tiny
    density_scales = []
    momentum_scales = []
    energy_scales = []
    for rho, mx, my, mz, energy in zip(
        rho_levels, mx_levels, my_levels, mz_levels, energy_levels
    ):
        momentum_mag = np.sqrt(mx**2 + my**2 + mz**2)
        internal_energy = np.maximum(energy - 0.5 * momentum_mag**2 / rho, 0.0)
        pressure = (GAMMA - 1.0) * internal_energy
        acoustic_momentum = np.sqrt(GAMMA * rho * pressure)
        density_scales.append(float(np.nanmax(np.abs(rho))) + tiny)
        momentum_scales.append(float(np.nanmax(momentum_mag + acoustic_momentum)) + tiny)
        energy_scales.append(float(np.nanmax(np.abs(energy))) + tiny)
    return [
        density_scales,
        momentum_scales,
        momentum_scales,
        momentum_scales,
        energy_scales,
    ]


def assert_transposed(
    original,
    transposed,
    swap: tuple[int, int] | None,
    rtol: float,
    scales: list[list[float]] | None = None,
):
    """``transposed`` equals ``original`` with axes and ``swap`` components exchanged."""
    expected = list(original)
    if swap is not None:
        a, b = swap
        expected[a], expected[b] = expected[b], expected[a]
    for index, (want_levels, got_levels) in enumerate(zip(expected, transposed)):
        for level, (want, got) in enumerate(zip(want_levels, got_levels)):
            want = want.T
            # Cells a fine level does not cover are NaN in both runs.
            assert np.array_equal(np.isnan(got), np.isnan(want)), (
                f"level {level} covers different cells after transposition"
            )
            scale = (
                scales[index][level]
                if scales is not None
                else np.nanmax(np.abs(want)) + np.finfo(np.float64).tiny
            )
            error = np.nan_to_num(np.abs(got - want) / scale)
            worst = np.unravel_index(np.argmax(error), error.shape)
            assert error[worst] <= rtol, (
                f"variable {index} on level {level} breaks transpose symmetry: "
                f"relative error {error[worst]:.3e} at transposed cell {worst}"
            )


@runtime_settings
@given(state=euler_states(), max_grid_size=grid_sizes, max_level=levels)
def test_euler_is_transpose_equivariant(state, max_grid_size, max_level) -> None:
    stop_time = euler_stop_time(state)
    options = dict(max_level=max_level, max_grid_size=max_grid_size, stop_time=stop_time)
    original = euler_variables(run_once(euler_case(state), **options))
    transposed = euler_variables(run_once(euler_case(transpose_euler(state)), **options))
    # Single-level 2D steps are bit-exact under transpose; AMR interpolation,
    # refluxing, and averaging down introduce O(EPS) roundoff in x/y order.
    rtol = 0.0 if max_level == 0 else 64.0 * EPS
    assert_transposed(
        original, transposed, swap=(1, 2), rtol=rtol, scales=euler_scales(original)
    )


def test_euler_low_mach_amr_is_transpose_equivariant() -> None:
    """Regression test: low-Mach uniform pressure/density with AMR subcycling."""
    rng = np.random.default_rng(12345)
    shape = (CELLS, CELLS)
    density = np.ones(shape)
    pressure = np.ones(shape)
    sound_speed = np.sqrt(GAMMA * pressure / density)
    velocity = 1.0e-3 * sound_speed[..., None] * rng.uniform(-1.0, 1.0, (*shape, 3))
    state = (density, velocity, pressure)
    options = dict(max_level=1, max_grid_size=4, stop_time=euler_stop_time(state))
    original = euler_variables(run_once(euler_case(state), **options))
    transposed = euler_variables(run_once(euler_case(transpose_euler(state)), **options))
    assert_transposed(
        original,
        transposed,
        swap=(1, 2),
        rtol=64.0 * EPS,
        scales=euler_scales(original),
    )


@runtime_settings
@given(state=euler_states(), sizes=st.permutations([4, 8, 16]), max_level=levels)
def test_euler_is_independent_of_box_decomposition(state, sizes, max_level) -> None:
    stop_time = euler_stop_time(state)
    first, second = (
        euler_variables(
            run_once(euler_case(state), max_level=max_level, max_grid_size=size, stop_time=stop_time)
        )
        for size in sizes[:2]
    )
    note(f"max_grid_size {sizes[0]} vs {sizes[1]}")
    for index, (left_levels, right_levels) in enumerate(zip(first, second)):
        for level, (left, right) in enumerate(zip(left_levels, right_levels)):
            # Cells a fine level does not cover are NaN in both runs.
            mismatch = np.argwhere((left != right) & ~(np.isnan(left) & np.isnan(right)))
            assert mismatch.size == 0, (
                f"variable {index} on level {level} depends on the box decomposition "
                f"at {len(mismatch)} cells, first at {tuple(mismatch[0])}"
            )


def euler_reference_step(state, dt: float) -> list[np.ndarray]:
    """One forward-Euler step from the pointwise kernels, indexed with np.roll."""
    density, velocity, pressure = state
    momentum = density[..., None] * velocity
    energy = pressure / (GAMMA - 1.0) + 0.5 * density * np.sum(velocity**2, axis=-1)
    conserved = np.stack([density, *np.moveaxis(momentum, -1, 0), energy], axis=-1)
    rows = np.ascontiguousarray(conserved.reshape(-1, 5))
    primitive = testing.conserved_to_primitive(rows, GAMMA).reshape(conserved.shape)
    updated = conserved.copy()
    for axis in (0, 1):
        stencil = np.stack(
            [np.roll(primitive, 1, axis), primitive, np.roll(primitive, -1, axis)],
            axis=2,
        ).reshape(-1, 3, 5)
        low, high = (
            testing.reconstruct_plm(stencil, side, GAMMA).reshape(conserved.shape)
            for side in (-1, 1)
        )
        # flux[i] is at the low face of cell i, between cells i - 1 and i.
        left = np.ascontiguousarray(np.roll(high, 1, axis).reshape(-1, 5))
        right = np.ascontiguousarray(low.reshape(-1, 5))
        flux = testing.hllc_flux(left, right, GAMMA, axis).reshape(conserved.shape)
        updated -= dt * CELLS * (np.roll(flux, -1, axis) - flux)
    return list(np.moveaxis(updated, -1, 0))


@runtime_settings
@given(state=euler_states(), max_grid_size=grid_sizes)
def test_euler_step_matches_the_pointwise_kernels(state, max_grid_size) -> None:
    """Each face takes its left state from the cell below and right from above.

    Catches a wiring error that keeps every other property here: reading the
    wrong edge or the wrong cell, or using one side's state twice.
    """
    dt = euler_stop_time(state)
    expected = euler_reference_step(state, dt)
    actual = euler_variables(
        run_once(
            euler_case(state, "subcycled_forward_euler"),
            max_level=0,
            max_grid_size=max_grid_size,
            stop_time=dt,
        )
    )
    scales = euler_scales([[values] for values in expected])
    for index, (want, got) in enumerate(zip(expected, actual)):
        error = np.max(np.abs(got[0] - want)) / scales[index][0]
        assert error <= 1.0e-12, f"variable {index} differs by {error:.3e}"


# ---------------------------------------------------------------------------
# N-material hydro
# ---------------------------------------------------------------------------


@st.composite
def mixture_cases(draw):
    """Random mixtures with every material present in every cell.

    Then the softest material is the same everywhere, so each first
    reconstructed face is in the EOS domain, by the operator's own guarantee.
    """
    rng = np.random.default_rng(draw(seeds))
    count = draw(st.sampled_from([1, 2, 3, 5]))
    decades = draw(st.floats(0.0, 0.5))
    mach = 10.0 ** draw(st.floats(-3.0, 0.5))
    shape = (CELLS, CELLS)
    gamma = rng.uniform(1.1, 4.4, count)
    stiffening = rng.uniform(0.0, 5.0, count)
    offset = draw(st.sampled_from([0.0, 10.0])) * rng.uniform(-1.0, 1.0, count)
    heat = rng.uniform(0.3, 3.0, count)
    fractions = 10.0 ** (decades * rng.uniform(-1.0, 1.0, (*shape, count)))
    fractions /= fractions.sum(axis=-1, keepdims=True)
    pressure = 10.0 ** (decades * rng.uniform(-1.0, 1.0, (*shape, 1)))
    temperature = 10.0 ** (decades * rng.uniform(-1.0, 1.0, (*shape, 1)))
    total = pressure + stiffening
    partial = fractions * total / ((gamma - 1.0) * heat * temperature)
    density = partial.sum(axis=-1)
    # An upper bound on the mixture sound speed.
    sound = np.sqrt((gamma * total).max(axis=-1) / density)
    velocity = mach * sound[..., None] * rng.uniform(-1.0, 1.0, (*shape, 3))
    energy = (
        fractions * (pressure + gamma * stiffening) / (gamma - 1.0) + partial * offset
    ).sum(axis=-1) + 0.5 * density * (velocity**2).sum(axis=-1)
    signal = np.linalg.norm(velocity, axis=-1) + sound
    names = [f"m{i}" for i in range(count)]
    return dict(
        parameters=dict(
            gamma=dict(zip(names, gamma.tolist())),
            stiffening_pressure=dict(zip(names, stiffening.tolist())),
            energy_offset=dict(zip(names, offset.tolist())),
            specific_heat=dict(zip(names, heat.tolist())),
            cfl=CFL,
        ),
        partial=partial,
        momentum=density[..., None] * velocity,
        energy=energy,
        mach=mach,
        stop_time=0.5 * CFL / CELLS / signal.max(),
        scales=(
            density.max(),
            (density * signal).max(),
            (np.abs(energy) + density * np.abs(offset).max() + total.max(axis=-1)).max(),
        ),
    )


def run_mixture(case, *, transpose=False, **options):
    """Final (rho_1 .. rho_N, mx, my, mz, E), or None if the operator stopped."""
    partial, momentum, energy = (case[k] for k in ("partial", "momentum", "energy"))
    if transpose:
        partial = partial.transpose(1, 0, 2)
        momentum = momentum.transpose(1, 0, 2)[..., [1, 0, 2]]
        energy = energy.T
    count = partial.shape[-1]

    def configure(simulation):
        hydro = simulation.add(
            "org.pyquokka.hydro.material:stiffened_gas",
            **case["parameters"],
        )
        simulation.set_integrator("org.pyquokka.integrator:ssprk2")

        def initialize(field, values):
            @simulation.initial_condition(field)
            def fill(ctx):
                for block in ctx.blocks():
                    block.array[...] = coarse_lookup(values, block)

        initialize(hydro.partial_densities, partial)
        initialize(hydro.momentum, momentum)
        initialize(hydro.total_energy, energy)

    try:
        data = run_once(configure, stop_time=case["stop_time"], **options)
    except FatalRuntimeError as error:
        assert "outside the EOS domain" in str(error)
        assert case["mach"] > 0.3, "a gentle flow must not leave the EOS domain"
        return None
    names = [
        *sorted(n for n in data if "partial_density" in n),
        *sorted(n for n in data if "momentum_density" in n),
        *(n for n in data if "total_energy" in n),
    ]
    assert len(names) == count + 4
    return [data[name] for name in names]


@runtime_settings
@given(case=mixture_cases(), max_grid_size=grid_sizes, max_level=levels)
def test_mixture_is_transpose_equivariant(case, max_grid_size, max_level) -> None:
    options = dict(max_level=max_level, max_grid_size=max_grid_size)
    original = run_mixture(case, **options)
    transposed = run_mixture(case, transpose=True, **options)
    assert (original is None) == (transposed is None)
    if original is None:
        return
    count = case["partial"].shape[-1]
    mass, momentum, energy = case["scales"]
    scales = [[s] * (max_level + 1) for s in [mass] * count + [momentum] * 3 + [energy]]
    rtol = 0.0 if max_level == 0 else 64.0 * EPS
    assert_transposed(
        original, transposed, swap=(count, count + 1), rtol=rtol, scales=scales
    )


@runtime_settings
@given(case=mixture_cases(), sizes=st.permutations([4, 8, 16]), max_level=levels)
def test_mixture_is_independent_of_box_decomposition(case, sizes, max_level) -> None:
    first, second = (
        run_mixture(case, max_level=max_level, max_grid_size=size)
        for size in sizes[:2]
    )
    assert (first is None) == (second is None)
    if first is None:
        return
    for left_levels, right_levels in zip(first, second):
        for left, right in zip(left_levels, right_levels):
            np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("offset", [-5.0, 5.0, -100.0])
@pytest.mark.parametrize("seed", range(8))
def test_energy_offset_does_not_change_an_amr_run(seed, offset) -> None:
    """With AMR too, moving the energy zero only adds rho q to the energy.

    Interpolating density and total energy with separate limiters breaks this:
    E - rho q is then unbounded in fine ghost cells, and flows as gentle as
    these left the EOS domain (28 of 60 at q = -5).
    """
    rng = np.random.default_rng(seed)
    shape = (CELLS, CELLS)
    density = 10.0 ** (0.5 * rng.uniform(-1.0, 1.0, shape))
    pressure = 10.0 ** (0.5 * rng.uniform(-1.0, 1.0, shape))
    sound = np.sqrt(GAMMA * pressure / density)
    velocity = 0.1 * sound[..., None] * rng.uniform(-1.0, 1.0, (*shape, 3))
    momentum = density[..., None] * velocity
    base_energy = pressure / (GAMMA - 1.0) + 0.5 * density * np.sum(
        velocity**2, axis=-1
    )
    signal = np.linalg.norm(velocity, axis=-1) + sound

    def make_case(q: float):
        return dict(
            parameters=dict(
                gamma={"gas": GAMMA},
                stiffening_pressure={"gas": 0.0},
                energy_offset={"gas": q},
                specific_heat={"gas": 1.0},
                cfl=CFL,
            ),
            partial=density[..., None],
            momentum=momentum,
            energy=base_energy + density * q,
            mach=0.1,
            stop_time=0.5 * CFL / CELLS / signal.max(),
        )

    options = dict(max_grid_size=8, max_level=1)
    base = run_mixture(make_case(0.0), **options)
    moved = run_mixture(make_case(offset), **options)
    for level in range(2):
        shifted = base[4][level] + offset * base[0][level]
        scale = np.nanmax(np.abs(base[4][level])) + abs(offset) * density.max()
        np.testing.assert_allclose(
            moved[4][level], shifted, rtol=0.0, atol=1.0e-12 * scale
        )
        for index in range(4):
            np.testing.assert_allclose(
                moved[index][level], base[index][level], rtol=0.0, atol=1.0e-12 * scale
            )


# ---------------------------------------------------------------------------
# Scalar advection
# ---------------------------------------------------------------------------


@st.composite
def advection_cases(draw):
    rng = np.random.default_rng(draw(seeds))
    scalar = 1.0 + rng.uniform(0.0, 1.0, (CELLS, CELLS))
    velocity = draw(
        st.tuples(*[st.floats(-2.0, 2.0).filter(lambda v: abs(v) > 1.0e-3)] * 2)
    )
    return scalar, velocity


def advection_case(scalar, velocity):
    def configure(simulation):
        advection = simulation.add(
            "org.pyquokka.advection:upwind", velocity=tuple(velocity), cfl=CFL
        )
        simulation.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")

        @simulation.initial_condition(advection.scalar)
        def initialize(ctx):
            for block in ctx.blocks():
                block.array[...] = coarse_lookup(scalar, block)

    return configure


@runtime_settings
@given(case=advection_cases(), max_grid_size=grid_sizes, max_level=levels)
def test_advection_is_transpose_equivariant(case, max_grid_size, max_level) -> None:
    scalar, (vx, vy) = case
    stop_time = 0.5 * CFL * (1.0 / CELLS) / max(abs(vx), abs(vy))
    options = dict(max_level=max_level, max_grid_size=max_grid_size, stop_time=stop_time)
    original = list(run_once(advection_case(scalar, (vx, vy)), **options).values())
    transposed = list(run_once(advection_case(scalar.T, (vy, vx)), **options).values())
    assert_transposed(original, transposed, swap=None, rtol=64.0 * EPS)


# ---------------------------------------------------------------------------
# Constant gravity (split source)
# ---------------------------------------------------------------------------

gravity_runtime_settings = settings(max_examples=12)
gravity_accelerations = st.tuples(
    st.floats(-5.0, 5.0),
    st.floats(-5.0, 5.0),
).filter(lambda g: max(abs(g[0]), abs(g[1])) > 1.0e-3)


def gravity_stop_time(hydro_stop_time: float, acceleration: tuple[float, float]) -> float:
    """Ensure dt is fixed by stop_time even when gravity's own limit is tighter."""
    g_max = max(abs(acceleration[0]), abs(acceleration[1]))
    # Finest level has spacing 1 / (2 * CELLS) and cfl = 0.1.
    grav_dt = float(np.sqrt(0.1 * (0.5 / CELLS) / g_max))
    return min(hydro_stop_time, 0.5 * grav_dt)


def euler_gravity_case(state, acceleration: tuple[float, float]):
    base = euler_case(state)

    def configure(simulation):
        base(simulation)
        simulation.add(
            "org.pyquokka.gravity:constant",
            acceleration=list(acceleration),
        )

    return configure


@gravity_runtime_settings
@given(
    state=euler_states(),
    acceleration=gravity_accelerations,
    max_grid_size=grid_sizes,
    max_level=levels,
)
def test_euler_gravity_is_transpose_equivariant(
    state, acceleration, max_grid_size, max_level
) -> None:
    gx, gy = acceleration
    stop_time = gravity_stop_time(euler_stop_time(state), acceleration)
    options = dict(max_level=max_level, max_grid_size=max_grid_size, stop_time=stop_time)
    original = euler_variables(run_once(euler_gravity_case(state, (gx, gy)), **options))
    transposed = euler_variables(
        run_once(euler_gravity_case(transpose_euler(state), (gy, gx)), **options)
    )
    assert_transposed(
        original, transposed, swap=(1, 2), rtol=128.0 * EPS, scales=euler_scales(original)
    )


@gravity_runtime_settings
@given(
    state=euler_states(),
    acceleration=gravity_accelerations,
    sizes=st.permutations([4, 8, 16]),
    max_level=levels,
)
def test_euler_gravity_is_independent_of_box_decomposition(
    state, acceleration, sizes, max_level
) -> None:
    stop_time = gravity_stop_time(euler_stop_time(state), acceleration)
    first, second = (
        euler_variables(
            run_once(
                euler_gravity_case(state, acceleration),
                max_level=max_level,
                max_grid_size=size,
                stop_time=stop_time,
            )
        )
        for size in sizes[:2]
    )
    for left_levels, right_levels in zip(first, second):
        for left, right in zip(left_levels, right_levels):
            np.testing.assert_array_equal(left, right)


def run_mixture_gravity(case, acceleration: tuple[float, float], *, transpose=False, **options):
    partial, momentum, energy = (case[k] for k in ("partial", "momentum", "energy"))
    gx, gy = acceleration
    if transpose:
        partial = partial.transpose(1, 0, 2)
        momentum = momentum.transpose(1, 0, 2)[..., [1, 0, 2]]
        energy = energy.T
        gx, gy = gy, gx
    count = partial.shape[-1]

    def configure(simulation):
        hydro = simulation.add(
            "org.pyquokka.hydro.material:stiffened_gas",
            **case["parameters"],
        )
        simulation.add(
            "org.pyquokka.gravity:constant_material",
            acceleration=[gx, gy],
        )
        simulation.set_integrator("org.pyquokka.integrator:ssprk2")

        def initialize(field, values):
            @simulation.initial_condition(field)
            def fill(ctx):
                for block in ctx.blocks():
                    block.array[...] = coarse_lookup(values, block)

        initialize(hydro.partial_densities, partial)
        initialize(hydro.momentum, momentum)
        initialize(hydro.total_energy, energy)

    stop_time = gravity_stop_time(case["stop_time"], acceleration)
    try:
        data = run_once(configure, stop_time=stop_time, **options)
    except FatalRuntimeError as error:
        assert "outside the EOS domain" in str(error)
        assert case["mach"] > 0.3, "a gentle flow must not leave the EOS domain"
        return None
    names = [
        *sorted(n for n in data if "partial_density" in n),
        *sorted(n for n in data if "momentum_density" in n),
        *(n for n in data if "total_energy" in n),
    ]
    assert len(names) == count + 4
    return [data[name] for name in names]


@gravity_runtime_settings
@given(
    case=mixture_cases(),
    acceleration=gravity_accelerations,
    max_grid_size=grid_sizes,
    max_level=levels,
)
def test_mixture_gravity_is_transpose_equivariant(
    case, acceleration, max_grid_size, max_level
) -> None:
    options = dict(max_level=max_level, max_grid_size=max_grid_size)
    original = run_mixture_gravity(case, acceleration, **options)
    transposed = run_mixture_gravity(case, acceleration, transpose=True, **options)
    assert (original is None) == (transposed is None)
    if original is None:
        return
    count = case["partial"].shape[-1]
    mass, momentum, energy = case["scales"]
    g_max = max(abs(acceleration[0]), abs(acceleration[1]))
    dt = gravity_stop_time(case["stop_time"], acceleration)
    momentum = momentum + mass * g_max * dt
    energy = energy + momentum * g_max * dt
    scales = [[s] * (max_level + 1) for s in [mass] * count + [momentum] * 3 + [energy]]
    assert_transposed(
        original, transposed, swap=(count, count + 1), rtol=128.0 * EPS, scales=scales
    )


@gravity_runtime_settings
@given(
    case=mixture_cases(),
    acceleration=gravity_accelerations,
    sizes=st.permutations([4, 8, 16]),
    max_level=levels,
)
def test_mixture_gravity_is_independent_of_box_decomposition(
    case, acceleration, sizes, max_level
) -> None:
    first, second = (
        run_mixture_gravity(
            case, acceleration, max_level=max_level, max_grid_size=size
        )
        for size in sizes[:2]
    )
    assert (first is None) == (second is None)
    if first is None:
        return
    for left_levels, right_levels in zip(first, second):
        for left, right in zip(left_levels, right_levels):
            np.testing.assert_array_equal(left, right)
