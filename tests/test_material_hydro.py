# ABOUTME: Runs of the stiffened-gas operators against independent references.
# ABOUTME: An exact simple wave, Quokka's own output, AMR conservation, and failures.
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pyquokka as qk
from pyquokka._backend import native_backend
from pyquokka.errors import FatalRuntimeError

testing = pytest.importorskip(f"pyquokka._testing_{native_backend().spacedim}d")
DIMENSION = testing.spacedim
COMPONENT = "org.pyquokka.hydro.material:stiffened_gas"  # HLLE

pytestmark = pytest.mark.amrex


@pytest.fixture(params=["hlle", "llf", "hllc"], autouse=True)
def solver(request, monkeypatch) -> str:
    """Every test here holds for every interface flux."""
    if request.param != "hlle":
        monkeypatch.setitem(globals(), "COMPONENT", f"{COMPONENT}_{request.param}")
    return request.param


def build(
    directory: Path,
    eos: tuple[float, float, float],
    averages,
    *,
    cells: int,
    max_level: int = 0,
    cfl: float = 0.4,
    transverse_cells: int = 8,
    plot_interval: int | None = None,
):
    """A run whose state varies along x only.

    ``averages(lower, upper)`` returns cell averages of (rho, m_x, m_y, E), each
    with the shape of its arguments.
    """
    simulation = qk.Simulation(
        dimension=DIMENSION,
        domain=qk.Domain(
            cells=(cells,) + (transverse_cells,) * (DIMENSION - 1),
            lower=(0.0,) * DIMENSION,
            # Square cells, so the timestep is the same in 1D and 2D.
            upper=(1.0,) + (transverse_cells / cells,) * (DIMENSION - 1),
            periodic=(True,) * DIMENSION,
        ),
        amr=qk.AMR(
            max_level=max_level,
            refinement_ratio=2,
            subcycling=True,
            max_grid_size=16,
        ),
        output_directory=directory,
        plot_interval=plot_interval,
    )
    gamma, stiffening, offset = eos
    hydro = simulation.add(
        COMPONENT,
        gamma=gamma,
        stiffening_pressure=stiffening,
        energy_offset=offset,
        cfl=cfl,
    )
    simulation.set_integrator("org.pyquokka.integrator:ssprk2")

    def at_cells(block):
        x = np.asarray(block.cell_centers(0))
        # Every level's spacing divides the coarse one by a power of two.
        centers = np.unique(np.ravel(x))
        half = 0.5 * (centers[1] - centers[0])
        return averages(x - half, x + half)

    @simulation.initial_condition(hydro.density)
    def initialize_density(ctx):
        for block in ctx.blocks():
            block.array[...] = at_cells(block)[0]

    @simulation.initial_condition(hydro.momentum)
    def initialize_momentum(ctx):
        for block in ctx.blocks():
            _, mx, my, _ = at_cells(block)
            block.array[...] = 0.0
            block.array[..., 0] = mx[..., 0]
            block.array[..., 1] = my[..., 0]

    @simulation.initial_condition(hydro.total_energy)
    def initialize_energy(ctx):
        for block in ctx.blocks():
            block.array[...] = at_cells(block)[3]

    if max_level:

        @simulation.refinement_policy
        def refine_center(ctx):
            for block in ctx.blocks():
                x = block.cell_centers(0)
                mask = (x >= 0.25) & (x < 0.75)
                for direction in range(1, DIMENSION):
                    mask = mask & np.isfinite(block.cell_centers(direction))
                block.tag_where(mask)

    return simulation, hydro


def run_to(directory: Path, stop_time: float, *args, **options):
    """Final coarse-level (rho, m_x, m_y, E) along x, and the step count.

    Plotfiles are written on a step interval only, so a first run counts the
    steps and a second one writes the last step.
    """
    first, _ = build(directory / "count", *args, **options)
    steps = first.run(stop_time=stop_time).coarse_steps
    second, _ = build(directory / "plot", *args, plot_interval=steps, **options)
    result = second.run(stop_time=stop_time)
    assert result.coarse_steps == steps
    assert result.final_time == pytest.approx(stop_time, rel=1.0e-14)
    assert result.plotfiles[-1].name == f"plt{steps:05d}"
    return profile(result), steps


def profile(result) -> np.ndarray:
    """Read the last plotfile; the state must not vary in y."""
    data = testing.read_plotfile(str(result.plotfiles[-1]))
    names = sorted(data)
    momentum = [n for n in names if "momentum_density" in n]
    columns = [
        next(n for n in names if "mass_density" in n),
        momentum[0],
        momentum[1],
        next(n for n in names if "total_energy" in n),
    ]
    rows = []
    for name in columns:
        array = data[name][0]
        if array.ndim == 2:
            assert np.array_equal(array, np.repeat(array[:, :1], array.shape[1], 1))
            array = array[:, 0]
        rows.append(array)
    return np.array(rows)


def cell_average(function, lower, upper):
    """Average of ``function(x)`` (a tuple) by 5-point Gauss quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(5)
    center, half = 0.5 * (lower + upper), 0.5 * (upper - lower)
    samples = [function(center + half * node) for node in nodes]
    return tuple(
        sum(0.5 * weight * sample[k] for weight, sample in zip(weights, samples))
        for k in range(len(samples[0]))
    )


# A water-like stiffened gas with a negative specific energy throughout.
WATER = (4.4, 6.0, -20.0)


def simple_wave(time: float):
    """Exact right-going simple wave on a moving background.

    With P + P_inf ~ rho^gamma, u - 2c/(gamma-1) is uniform and each density
    value travels at its own u + c. This is solved without any code from the
    kernel under test.
    """
    gamma, stiffening, offset = WATER
    amplitude, background_pressure, drift = 0.05, 1.0, -0.7
    c0 = np.sqrt(gamma * (background_pressure + stiffening))

    def density_at(origin):
        return 1.0 + amplitude * np.sin(2.0 * np.pi * origin)

    def characteristic(origin):
        sound = c0 * density_at(origin) ** (0.5 * (gamma - 1.0))
        return drift + 2.0 / (gamma - 1.0) * (sound - c0), sound

    def state(x):
        origin = np.array(x, dtype=float)
        for _ in range(200):
            velocity, sound = characteristic(origin)
            origin = x - (velocity + sound) * time
        assert np.allclose(origin + sum(characteristic(origin)) * time, x, atol=1e-13)
        density = density_at(origin)
        velocity, _ = characteristic(origin)
        total_pressure = (background_pressure + stiffening) * density**gamma
        # rho (e - q) = (P + P_inf) / (gamma - 1) + P_inf
        energy = total_pressure / (gamma - 1.0) + stiffening + density * offset
        return (
            density,
            density * velocity,
            0.3 * density,  # a passive transverse velocity
            energy + 0.5 * density * (velocity**2 + 0.09),
        )

    return lambda lower, upper: cell_average(state, lower, upper)


def simple_wave_errors(tmp_path: Path, resolutions) -> np.ndarray:
    """L1 errors, relative to each variable's wave amplitude."""
    stop_time = 0.1  # the wave crosses about half the domain; it breaks at 0.21
    errors = []
    for cells in resolutions:
        final, _ = run_to(
            tmp_path / str(cells), stop_time, WATER, simple_wave(0.0), cells=cells
        )
        edges = np.linspace(0.0, 1.0, cells + 1)
        exact = np.array(simple_wave(stop_time)(edges[:-1], edges[1:]))
        amplitude = np.ptp(exact, axis=1, keepdims=True)
        errors.append(np.mean(np.abs(final - exact) / amplitude, axis=1))
    return np.array(errors)


def test_simple_wave_converges_at_second_order(tmp_path: Path) -> None:
    """Every conserved variable converges to an exact nonlinear solution.

    Donor-cell reconstruction would give order 1. A wrong pressure law, such as
    dropping gamma * P_inf, would converge to a different wave and stall.
    """
    errors = simple_wave_errors(tmp_path, (64, 128, 256))
    orders = np.log2(errors[:-1] / errors[1:])
    assert np.all(orders[-1] > 1.8), (errors, orders)
    assert np.all(errors[-1] < 1.0e-3), (errors, orders)


@pytest.mark.skipif(DIMENSION != 1, reason="the Quokka reference run is 1D")
def test_contact_matches_quokka(tmp_path: Path, solver: str) -> None:
    """Quokka's HydroMaterialEOS problem, run by Quokka with PLM and LLF.

    Quokka's two materials keep constant mass fractions there, so they act as
    one stiffened gas with energy offset X0 - 8 = -7.75.
    """
    if solver != "llf":
        pytest.skip("the Quokka reference used LLF")
    reference = np.loadtxt(
        Path(__file__).with_name("data") / "quokka_material_contact_plm.csv",
        delimiter=",",
    ).T
    speed, offset = 32.0, -7.75

    def averages(lower, upper):
        # Quokka's test samples cell centers, so do the same.
        density = 2.0 + 0.1 * np.sin(np.pi * (lower + upper))
        energy = 5.0 + density * offset + 0.5 * density * speed**2
        return density, density * speed, np.zeros_like(density), energy

    final, steps = run_to(
        tmp_path, 1.0 / speed, (2.0, 2.0, offset), averages, cells=128
    )
    assert steps == 338
    density, momentum, _, energy = final
    difference = np.abs(np.array([density, momentum, energy]) - reference)
    relative = difference.max(axis=1) / np.abs(reference).max(axis=1)
    # Roundoff over 338 steps. PLM's own error on this problem is about 5e-4.
    assert np.all(relative < 1.0e-12), relative


def test_amr_run_conserves_and_passes_the_contract_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(name: str):
        simulation, hydro = build(
            tmp_path / name,
            WATER,
            simple_wave(0.0),
            cells=32,
            max_level=1,
            transverse_cells=16,
        )
        ledgers = [
            simulation.add_diagnostic(
                "org.pyquokka.diagnostic:conserved_mass", field=field, every=1
            )
            for field in (hydro.density, hydro.total_energy)
        ]
        result = simulation.run(stop_time=0.05)
        assert len(result.state.levels) == 2
        drift = {
            record["instance_id"]: record["values"]["relative_mass_error"]
            for record in result.diagnostics
        }
        for ledger in ledgers:
            assert drift[ledger.instance_id] < 1.0e-13
        return [level.fingerprint for level in result.state.levels]

    monkeypatch.setenv("PYQUOKKA_AUDIT_CONTRACTS", "0")
    plain = run("plain")
    monkeypatch.setenv("PYQUOKKA_AUDIT_CONTRACTS", "1")
    assert run("audited") == plain


def uniform(density: float, energy: float):
    def averages(lower, upper):
        one = np.ones_like(lower)
        return density * one, 0.0 * one, 0.0 * one, energy * one

    return averages


def limiter_overshoot(lower, upper):
    """The pinned stencil of test_plm_face_can_leave_the_eos_domain, tiled."""
    cell = np.rint(lower * 16).astype(int) % 4
    density = np.array([3.5, 2.0, 0.5, 2.0])[cell]
    specific = np.array([0.51, 0.51, 2.1, 0.51])[cell]
    zero = np.zeros_like(density)
    return density, zero, zero, density * specific


@pytest.mark.parametrize(
    "eos,averages,options,message",
    [
        ((1.4, 1.0, 0.0), uniform(1.0, 0.5), {}, "a cell is outside the EOS domain"),
        ((2.0, 1.0, 0.0), limiter_overshoot, {}, "a reconstructed face state is"),
        ((1.0, 0.0, 0.0), uniform(1.0, 1.0), {}, "requires finite gamma > 1"),
        ((1.4, -1.0, 0.0), uniform(1.0, 1.0), {}, "stiffening_pressure >= 0"),
        ((1.4, 0.0, 0.0), uniform(1.0, 1.0), {"cfl": 1.01 / DIMENSION}, "0 < cfl"),
    ],
)
def test_invalid_input_stops_the_run(
    tmp_path: Path, eos, averages, options, message
) -> None:
    """Nothing is floored or repaired, and Python sees an ordinary exception."""
    simulation, _ = build(tmp_path, eos, averages, cells=16, **options)
    with pytest.raises(FatalRuntimeError, match=message):
        simulation.run(stop_time=0.01)
