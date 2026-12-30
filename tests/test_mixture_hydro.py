# ABOUTME: Runs of the N-material stiffened-gas operator against exact solutions.
# ABOUTME: Simple waves, contacts, per-material conservation, symmetries and failures.
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pyquokka as qk
from pyquokka._backend import native_backend
from pyquokka.errors import ContractError, FatalRuntimeError, LeaseExpiredError

testing = pytest.importorskip(f"pyquokka._testing_{native_backend().spacedim}d")
DIMENSION = testing.spacedim
COMPONENT = "org.pyquokka.hydro.material:stiffened_gas"  # HLLC
EPS = np.finfo(np.float64).eps

pytestmark = pytest.mark.amrex


@pytest.fixture(params=["hllc", "llf"], autouse=True)
def solver(request, monkeypatch) -> str:
    """Every test here holds for both interface fluxes."""
    if request.param != "hllc":
        monkeypatch.setitem(globals(), "COMPONENT", f"{COMPONENT}_{request.param}")
    return request.param


class Materials:
    """Per-material parameters and the textbook relations between them."""

    def __init__(self, gamma, stiffening, offset, heat, names=None):
        self.gamma, self.stiffening, self.offset, self.heat = (
            np.asarray(p, float) for p in (gamma, stiffening, offset, heat)
        )
        if names is None:
            self.names = tuple(f"m{i}" for i in range(len(self.gamma)))
        else:
            self.names = tuple(names)
        assert len(self.names) == len(self.gamma)

    def __len__(self) -> int:
        return len(self.gamma)

    def take(self, index, names=None) -> "Materials":
        if names is None:
            if isinstance(index, slice):
                selected_names = self.names[index]
            else:
                selected_names = tuple(self.names[i] for i in index)
        else:
            selected_names = tuple(names)
        return Materials(
            *(p[index] for p in (self.gamma, self.stiffening, self.offset, self.heat)),
            names=selected_names,
        )

    def mapping(self, values) -> dict[str, float]:
        return {name: float(val) for name, val in zip(self.names, values)}

    def as_parameters(self) -> dict[str, dict[str, float]]:
        return dict(
            gamma=self.mapping(self.gamma),
            stiffening_pressure=self.mapping(self.stiffening),
            energy_offset=self.mapping(self.offset),
            specific_heat=self.mapping(self.heat),
        )

    def volume(self, pressure, temperature):
        """Specific volume of each material; the last axis is the material."""
        pressure, temperature = np.asarray(pressure), np.asarray(temperature)
        return (
            (self.gamma - 1.0)
            * self.heat
            * temperature[..., None]
            / (pressure[..., None] + self.stiffening)
        )

    def energy(self, pressure, temperature):
        pressure, temperature = np.asarray(pressure), np.asarray(temperature)
        total = pressure[..., None] + self.stiffening
        return self.offset + self.heat * temperature[..., None] * (
            total + (self.gamma - 1.0) * self.stiffening
        ) / total

    def conserved(self, fractions, pressure, temperature, velocity):
        """(rho_1 .. rho_N, m_x, m_y, E) from volume fractions, P, T and u."""
        partial = np.asarray(fractions) / self.volume(pressure, temperature)
        density = partial.sum(axis=-1)
        thermal = (partial * self.energy(pressure, temperature)).sum(axis=-1)
        transverse = 0.3
        return np.concatenate(
            [
                np.moveaxis(partial, -1, 0),
                [
                    density * velocity,
                    density * transverse,
                    thermal + 0.5 * density * (velocity**2 + transverse**2),
                ],
            ]
        )

    def recover(self, state):
        """Pressure, temperature and u from a conserved profile."""
        partial, (mx, my, energy) = state[: len(self)], state[len(self) :]
        density = partial.sum(axis=0)
        thermal = energy - 0.5 * (mx**2 + my**2) / density
        thermal = thermal - (partial * self.offset[:, None]).sum(axis=0)
        result = testing.mixture_state(
            np.ascontiguousarray(partial.T),
            np.ascontiguousarray(thermal),
            [list(p) for p in (self.gamma, self.stiffening, self.heat)],
        )
        assert np.all(result[:, 3] == 1.0)
        return result[:, 0], result[:, 1], mx / density


# Unlike in every parameter; the first alone cannot be in tension.
FIVE = Materials(
    gamma=[1.4, 4.4, 2.0, 5.0 / 3.0, 3.0],
    stiffening=[0.0, 6.0, 2.0, 0.5, 11.0],
    offset=[0.0, -20.0, 7.0, -1.0, 3.0],
    heat=[2.0, 0.7, 1.5, 3.0, 0.4],
    names=("gas", "water", "ice", "vapor", "rock"),
)
TWO = FIVE.take([0, 1])


def build(
    directory: Path,
    materials: Materials,
    averages,
    *,
    cells: int,
    max_level: int = 0,
    cfl: float = 0.4,
    transverse_cells: int = 8,
    max_grid_size: int = 16,
    plot_interval: int | None = None,
    acceleration=None,
    subcycling: bool = True,
    **parameters,
):
    """A run whose state varies along x only; see ``Materials.conserved``."""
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
            subcycling=subcycling,
            max_grid_size=max_grid_size,
        ),
        output_directory=directory,
        plot_interval=plot_interval,
    )
    arguments = materials.as_parameters() | dict(cfl=cfl)
    hydro = simulation.add(COMPONENT, **(arguments | parameters))
    if acceleration is not None:
        simulation.add(
            "org.pyquokka.gravity:constant_material", acceleration=acceleration
        )
    simulation.set_integrator("org.pyquokka.integrator:ssprk2")
    count = len(materials)

    def eval_rows(block, rows):
        x = np.ravel(block.cell_centers("x"))
        half = 0.5 * (x[1] - x[0])
        shape = (len(x),) + (1,) * (DIMENSION - 1)
        return [value.reshape(shape) for value in averages(x - half, x + half)[rows]]

    @simulation.initial_condition(hydro.partial_densities)
    def initialize_partial_densities(ctx):
        for block in ctx.blocks():
            values = eval_rows(block, slice(0, count))
            for name, value in zip(block.member_names, values):
                block.member(name)[...] = value

    @simulation.initial_condition(hydro.momentum)
    def initialize_momentum(ctx):
        for block in ctx.blocks():
            mx, my = eval_rows(block, slice(count, count + 2))
            block.array[...] = 0.0
            block.array[..., 0] = mx
            block.array[..., 1] = my

    @simulation.initial_condition(hydro.total_energy)
    def initialize_energy(ctx):
        for block in ctx.blocks():
            (energy,) = eval_rows(block, slice(count + 2, count + 3))
            block.array[...] = energy

    if max_level:

        @simulation.refinement_policy
        def refine_center(ctx):
            for block in ctx.blocks():
                x = block.cell_centers("x")
                mask = (x >= 0.25) & (x < 0.75)
                if DIMENSION == 2:
                    mask = mask & np.isfinite(block.cell_centers("y"))
                block.tag_where(mask)

    return simulation, hydro


def levels(path: Path, count: int) -> list[np.ndarray]:
    """Conserved profiles per level: (rho_1 .. rho_N, m_x, m_y, E) along x."""
    data = testing.read_plotfile(str(path))
    partial = [n for n in data if "partial_density" in n]
    if count > 1:
        partial.sort(key=lambda name: int(name.rsplit("_", 1)[1]))
    assert len(partial) == count
    momentum = sorted(n for n in data if "momentum_density" in n)
    energy = next(n for n in data if "total_energy" in n)
    result = []
    for level in range(len(data[energy])):
        rows = []
        for name in (*partial, *momentum[:2], energy):
            array = data[name][level]
            if array.ndim == 2:
                same = array == array[:, :1]
                assert np.all(same | np.isnan(array)), "state varies along y"
                array = array[:, 0]
            rows.append(array)
        result.append(np.array(rows))
    return result


def run_to(directory: Path, stop_time: float, materials, averages, **options):
    """Initial and final profiles per level.

    Plotfiles are written on a step interval only, so a first run counts the
    steps and a second one writes the last step.
    """
    first, _ = build(directory / "count", materials, averages, **options)
    steps = first.run(stop_time=stop_time).coarse_steps
    second, _ = build(
        directory / "plot", materials, averages, plot_interval=steps, **options
    )
    result = second.run(stop_time=stop_time)
    assert result.coarse_steps == steps
    assert result.plotfiles[-1].name == f"plt{steps:05d}"
    return tuple(
        levels(path, len(materials)) for path in (result.plotfiles[0], result.plotfiles[-1])
    )


def cell_average(function):
    """Turn point values into cell averages by 5-point Gauss quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(5)

    def averages(lower, upper):
        center, half = 0.5 * (lower + upper), 0.5 * (upper - lower)
        return sum(
            0.5 * weight * function(center + half * node)
            for node, weight in zip(nodes, weights)
        )

    return averages


def simple_wave(materials: Materials, mass_fractions, time: float):
    """Exact right-going simple wave in a uniform mixture on a moving background.

    Along the isentrope through (P0, T0) the mixture entropy
    sum X_k cv_k [gamma_k ln T - (gamma_k - 1) ln(P + P_inf_k)] is constant,
    which gives T(P) in closed form. Then du = dP / (rho c), and each pressure
    value travels at its own u + c. None of this uses the kernel's algebra: it
    never solves for P from the energy.
    """
    share = np.asarray(mass_fractions, float)
    background, base_temperature, drift, amplitude = 1.0, 1.3, -0.7, 0.4
    gamma, heat = materials.gamma, materials.heat
    capacity = (share * heat * gamma).sum()  # cp

    def temperature_at(pressure):
        ratio = np.log(
            (pressure[..., None] + materials.stiffening)
            / (background + materials.stiffening)
        )
        return base_temperature * np.exp(
            (share * heat * (gamma - 1.0) * ratio).sum(axis=-1) / capacity
        )

    def density_and_sound(pressure):
        temperature = temperature_at(pressure)
        volumes = share * materials.volume(pressure, temperature)
        volume = volumes.sum(axis=-1)
        dv_dp = -(volumes / (pressure[..., None] + materials.stiffening)).sum(axis=-1)
        compliance = -(dv_dp + volume**2 / (temperature * capacity))
        return 1.0 / volume, volume / np.sqrt(compliance)

    def slope(pressure):
        density, sound = density_and_sound(pressure)
        return 1.0 / (density * sound)

    chebyshev = np.polynomial.chebyshev.Chebyshev.interpolate(
        slope, 40, domain=[background - amplitude, background + amplitude]
    )
    assert np.abs(chebyshev.coef[-3:]).max() < 1.0e-14 * np.abs(chebyshev.coef).max()
    velocity_change = chebyshev.integ(lbnd=background)

    def pressure_at(origin):
        return background + amplitude * np.sin(2.0 * np.pi * origin)

    def state(x):
        origin = np.array(x, dtype=float)
        for _ in range(300):
            pressure = pressure_at(origin)
            density, sound = density_and_sound(pressure)
            velocity = drift + velocity_change(pressure)
            previous, origin = origin, x - (velocity + sound) * time
            if np.abs(origin - previous).max() < 1.0e-15:
                break
        assert np.abs(origin - previous).max() < 1.0e-13
        temperature = temperature_at(pressure)
        fractions = share * materials.volume(pressure, temperature) * density[..., None]
        return materials.conserved(fractions, pressure, temperature, velocity)

    return cell_average(state)


# The AMR schedules of ADR 0002 and ADR 0015.
SCHEDULES = pytest.mark.parametrize(
    "subcycling", [True, False], ids=["subcycled", "lockstep"]
)

@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_simple_wave_converges_at_second_order(tmp_path: Path, count: int) -> None:
    """Every conserved variable converges to an exact nonlinear solution.

    One build runs every member count. Donor-cell reconstruction would give
    order 1; averaging the materials' pressures or sound speeds would converge
    to a different wave and stall.
    """
    materials = FIVE.take(slice(5 - count, 5))
    share = np.arange(1.0, count + 1.0)
    share /= share.sum()
    stop_time, errors = 0.05, []
    for cells in (64, 128, 256):
        _, final = run_to(
            tmp_path / str(cells),
            stop_time,
            materials,
            simple_wave(materials, share, 0.0),
            cells=cells,
        )
        edges = np.linspace(0.0, 1.0, cells + 1)
        exact = simple_wave(materials, share, stop_time)(edges[:-1], edges[1:])
        amplitude = np.ptp(exact, axis=1, keepdims=True)
        errors.append(np.mean(np.abs(final[0] - exact) / amplitude, axis=1))
    errors = np.array(errors)
    orders = np.log2(errors[:-1] / errors[1:])
    assert np.all(orders[-1] > 1.8), (errors, orders)
    assert np.all(errors[-1] < 2.0e-3), (errors, orders)


def bands(count: int):
    """Volume fractions: material k fills band k, with sharp edges."""

    def fractions(x):
        band = np.minimum((np.mod(x, 1.0) * count).astype(int), count - 1)
        return np.eye(count)[band]

    return fractions


def contact(materials: Materials, velocity: float):
    """Pure materials side by side at one pressure, temperature and velocity."""
    pressure, temperature = 0.8, 1.7

    def averages(lower, upper):
        x = 0.5 * (lower + upper)
        one = np.ones_like(x)
        return materials.conserved(
            bands(len(materials))(x), pressure * one, temperature * one, velocity * one
        )

    return averages, pressure, temperature


@pytest.mark.parametrize("velocity", [0.0, 1.9])
@pytest.mark.parametrize("max_level", [0, 1])
@SCHEDULES
def test_two_material_contact_stays_in_equilibrium(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    solver: str,
    velocity: float,
    max_level: int,
    subcycling: bool,
) -> None:
    """P, T and u stay uniform to roundoff while the materials mix.

    Evolving one mixture gamma as a passive scalar, or limiting specific energy
    apart from the partial densities, makes the pressure oscillate here.
    """
    if solver == "hllc" and velocity == 0.0 and max_level and not subcycling:
        # Not strict: whether rounding ends below zero depends on the platform.
        request.node.add_marker(
            pytest.mark.xfail(
                raises=FatalRuntimeError,
                strict=False,
                reason="reflux can leave a partial density of about -1e-270 where a "
                "material is absent, which stops the run; needs failure handling",
            )
        )
    averages, pressure, temperature = contact(TWO, velocity)
    initial, final = run_to(
        tmp_path,
        0.2,
        TWO,
        averages,
        cells=32,
        max_level=max_level,
        transverse_cells=16,
        subcycling=subcycling,
    )
    if solver != "hllc" or velocity != 0.0:  # HLLC keeps a contact at rest sharp
        assert np.abs(final[0] - initial[0]).max() > 0.01, "the contact did not evolve"
    for level in final:
        level = level[:, np.isfinite(level[0])]
        assert np.all(level[: len(TWO)] >= 0.0)
        got_pressure, got_temperature, got_velocity = TWO.recover(level)
        assert np.abs(got_pressure - pressure).max() < 1.0e-11
        assert np.abs(got_temperature - temperature).max() < 1.0e-11
        assert np.abs(got_velocity - velocity).max() < 1.0e-12


@pytest.mark.parametrize("max_level", [0, 1])
@SCHEDULES
def test_only_hllc_keeps_a_contact_at_rest_exactly(
    tmp_path: Path, solver: str, max_level: int, subcycling: bool
) -> None:
    """Two materials at one pressure and different temperatures, side by side.

    EOS, density, heat capacity and energy offset all jump. On one grid HLLC must
    not change one bit. With AMR, refluxing sums dt * area * pressure in pieces,
    which leaves rounding in the momentum. The values are sums of a few powers of two, so that
    both sides compute the same binary64 pressure; otherwise the last-digit
    difference is itself a small sound wave.
    """
    materials = Materials(
        gamma=[1.5, 3.0], stiffening=[0.0, 4.0], offset=[0.0, -16.0], heat=[2.0, 0.5]
    )
    densities = np.array([0.25, 2.0])
    # rho (e - q) = (P + gamma P_inf) / (gamma - 1) with P = 1
    thermal = np.array([2.0, 6.5])

    def averages(lower, upper):
        fractions = bands(2)(0.5 * (lower + upper))
        partial = (fractions * densities).T
        energy = fractions @ (thermal + densities * materials.offset)
        zero = np.zeros_like(energy)
        return np.array([*partial, zero, zero, energy])

    initial, final = run_to(
        tmp_path,
        0.2,
        materials,
        averages,
        cells=32,
        max_level=max_level,
        transverse_cells=16,
        subcycling=subcycling,
    )
    pressure, temperature, _ = materials.recover(initial[0])
    assert np.all(pressure == 1.0) and np.ptp(temperature) > 0.5
    if solver == "hllc":
        for before, after in zip(initial, final):
            if max_level == 0:
                assert np.array_equal(before, after)
            else:
                assert np.nanmax(np.abs(after - before)) < 1.0e-15
    else:
        assert np.abs(final[0] - initial[0]).max() > 1.0e-2


def test_contacts_among_many_materials_run(tmp_path: Path) -> None:
    """Three or more materials: positive and admissible, uniform only roughly."""
    averages, pressure, _ = contact(FIVE, 1.9)
    _, final = run_to(tmp_path, 0.2, FIVE, averages, cells=64)
    assert np.all(final[0][: len(FIVE)] >= 0.0)
    got_pressure, _, _ = FIVE.recover(final[0])
    assert np.abs(got_pressure - pressure).max() < 0.2 * pressure


def composite_totals(profiles: list[np.ndarray]) -> np.ndarray:
    """Integral of each variable, using the fine level where it exists."""
    coarse = profiles[0].copy()
    if len(profiles) > 1:
        fine = profiles[1]
        averaged = 0.5 * (fine[:, ::2] + fine[:, 1::2])
        covered = np.isfinite(averaged[0])
        assert covered.any() and not covered.all()
        coarse[:, covered] = averaged[:, covered]
    return coarse.mean(axis=1)


def interacting(materials: Materials):
    """Contacts with a pressure and velocity wave running through them."""
    count = len(materials)

    def averages(lower, upper):
        x = 0.5 * (lower + upper)
        wave = np.sin(2.0 * np.pi * x)
        fractions = 0.7 * bands(count)(x) + 0.3 / count
        return materials.conserved(
            fractions, 1.0 + 0.2 * wave, 1.3 + 0.1 * wave, 0.5 + 0.2 * wave
        )

    return averages


@pytest.mark.parametrize("count", [2, 3, 5])
@SCHEDULES
def test_each_material_is_conserved_across_amr_levels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int, subcycling: bool
) -> None:
    """Every partial mass, momentum and energy; and auditing changes no bit."""
    materials = FIVE.take(slice(0, count))
    results = []
    for audit in "01":
        monkeypatch.setenv("PYQUOKKA_AUDIT_CONTRACTS", audit)
        initial, final = run_to(
            tmp_path / audit,
            0.1,
            materials,
            interacting(materials),
            cells=32,
            max_level=1,
            transverse_cells=16,
            subcycling=subcycling,
        )
        before, after = composite_totals(initial), composite_totals(final)
        scale = np.abs(initial[0]).max(axis=1)
        assert np.all(np.abs(after - before) < 1.0e-13 * scale), (after - before) / scale
        assert np.abs(final[0] - initial[0]).max() > 0.01
        results.append(final)
    for plain, audited in zip(*results):
        np.testing.assert_array_equal(plain, audited)


def single(tmp_path: Path, name: str, materials: Materials, averages) -> np.ndarray:
    return run_to(tmp_path / name, 0.1, materials, averages, cells=32)[1][0]


@SCHEDULES
def test_energy_offsets_only_relabel_energy_with_amr(
    tmp_path: Path, subcycling: bool
) -> None:
    """The offset identity on two levels, across sharp composition jumps."""
    materials, shift = FIVE.take([0, 1, 2]), np.array([3.0, -40.0, 11.0])
    shifted_materials = Materials(
        materials.gamma, materials.stiffening, materials.offset + shift, materials.heat
    )
    options = dict(cells=32, max_level=1, transverse_cells=16, subcycling=subcycling)
    _, base = run_to(
        tmp_path / "base", 0.1, materials, interacting(materials), **options
    )
    _, shifted = run_to(
        tmp_path / "shifted",
        0.1,
        shifted_materials,
        interacting(shifted_materials),
        **options,
    )
    for want, got in zip(base, shifted):
        want[-1] += (shift[:, None] * want[:3]).sum(axis=0)
        scale = np.nanmax(np.abs(want), axis=1) + np.nanmax(np.abs(want[-1]))
        assert np.all(np.nanmax(np.abs(got - want), axis=1) < 1.0e-12 * scale)


def test_reordering_and_splitting_materials_change_nothing(tmp_path: Path) -> None:
    materials = FIVE.take([0, 1, 2])
    base = single(tmp_path, "base", materials, interacting(materials))
    scale = np.abs(base).max(axis=1)

    order = [2, 0, 1]
    initial = interacting(materials)
    permuted = single(
        tmp_path,
        "permuted",
        materials.take(order),
        lambda lo, hi: initial(lo, hi)[[*order, 3, 4, 5]],
    )
    rows = np.argsort([*order, 3, 4, 5])
    assert np.all(np.abs(permuted[rows] - base).max(axis=1) < 1.0e-12 * scale)

    # Relabel a fixed 30% of material 1 as a fourth material.
    def divided(lower, upper):
        state = initial(lower, upper)
        return np.array([state[0], 0.7 * state[1], state[2], 0.3 * state[1], *state[3:]])

    split = single(
        tmp_path,
        "split",
        materials.take([0, 1, 2, 1], names=("gas", "water_a", "ice", "water_b")),
        divided,
    )
    merged = np.array([split[0], split[1] + split[3], split[2], *split[4:]])
    assert np.all(np.abs(merged - base).max(axis=1) < 1.0e-12 * scale)


def test_energy_offsets_only_relabel_energy(tmp_path: Path) -> None:
    """Shifting q_k by d_k adds sum rho_k d_k to E and changes nothing else."""
    materials, shift = FIVE.take([0, 1, 2]), np.array([3.0, -40.0, 11.0])
    base = single(tmp_path, "base", materials, interacting(materials))
    shifted_materials = Materials(
        materials.gamma,
        materials.stiffening,
        materials.offset + shift,
        materials.heat,
    )
    shifted = single(
        tmp_path, "shifted", shifted_materials, interacting(shifted_materials)
    )
    expected = base.copy()
    expected[-1] += (shift[:, None] * base[:3]).sum(axis=0)
    scale = np.abs(expected).max(axis=1) + np.abs(base).max(axis=1)
    assert np.all(np.abs(shifted - expected).max(axis=1) < 1.0e-12 * scale)


def soft_neighbor(lower, upper):
    """A pure stiff cell between a hot stiff cell and a cold soft one.

    Each cell is in the EOS domain, but the limited thermal energy at the stiff
    cell's upper face, 0.725, is below its stiffening pressure of 1.
    """
    cell = np.rint(lower * 16).astype(int) % 4
    zero = np.zeros(len(cell))
    stiff = np.array([1.0, 1.0, 0.0, 1.0])[cell]
    thermal = np.array([2.1, 1.1, 0.1, 1.1])[cell]
    return np.array([1.0 - stiff, stiff, zero, zero, thermal])


def test_a_face_beside_a_softer_material_can_stop_the_run(tmp_path: Path) -> None:
    """The documented limit of the reconstruction, pinned."""
    materials = Materials([1.4, 2.0], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0])
    simulation, _ = build(tmp_path, materials, soft_neighbor, cells=16)
    with pytest.raises(FatalRuntimeError, match="a reconstructed face state is"):
        simulation.run(stop_time=0.01)


def outside(lower, upper):
    """Thermal energy 0.5 per volume, below the stiffening pressure of 1."""
    one = np.ones_like(lower)
    return np.array([one, one, 0.0 * one, 0.0 * one, 0.5 * one])


@pytest.mark.parametrize(
    "parameters,message",
    [
        ({}, "a cell is outside the EOS domain"),
        ({"gamma": {"m0": 1.4, "m1": 1.0}}, "gamma > 1"),
        (
            {"stiffening_pressure": {"m0": 1.0, "m1": -1.0}},
            "stiffening_pressure >= 0",
        ),
        ({"specific_heat": {"m0": 0.0, "m1": 1.0}}, "specific_heat > 0"),
        ({"cfl": 1.01 / DIMENSION}, "0 < cfl"),
    ],
)
def test_invalid_input_stops_the_run(tmp_path: Path, parameters, message) -> None:
    materials = Materials([1.4, 2.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0])
    simulation, _ = build(tmp_path, materials, outside, cells=16, **parameters)
    with pytest.raises(FatalRuntimeError, match=message):
        simulation.run(stop_time=0.01)


@pytest.mark.parametrize(
    "parameters,message",
    [
        ({"gamma": {"gas": 1.4}}, "disagree on the members of materials"),
        (
            {"gamma": {"gas": 1.4, "water": 4.4, "ice": 2.0}},
            "disagree on the members of materials",
        ),
        (
            {"gamma": {"water": 4.4, "gas": 1.4}},
            "disagree on the members of materials",
        ),
        (
            {"gamma": {"gas": 1.4, "rock": 4.4}},
            "disagree on the members of materials",
        ),
        ({"specific_heat": {}}, "non-empty ordered mapping"),
        ({"gamma": 1.4}, "non-empty ordered mapping"),
        ({"gamma": [1.4, 4.4]}, "non-empty ordered mapping"),
        ({"gamma": [["gas", 1.4], ["water", 4.4]]}, "non-empty ordered mapping"),
        ({"gamma": {1: 1.4, "water": 4.4}}, "non-empty strings"),
        ({"gamma": {"": 1.4, "water": 4.4}}, "non-empty strings"),
        ({"gamma": {"gas": True, "water": 4.4}}, "must be numeric"),
        ({"gamma": {"gas": "bad", "water": 4.4}}, "must be numeric"),
        ({"gamma": {"gas": float("nan"), "water": 4.4}}, "must be finite"),
        ({"gamma": {"gas": float("inf"), "water": 4.4}}, "must be finite"),
    ],
)
def test_material_count_errors_are_raised_before_the_run(
    tmp_path: Path, parameters, message
) -> None:
    simulation, _ = build(tmp_path, TWO, outside, cells=16, **parameters)
    with pytest.raises(ContractError, match=message):
        simulation.compile()


def test_family_omission_defaults_normalization_and_diagnostic_rejection(
    tmp_path: Path,
) -> None:
    def make_sim(name: str, **params):
        sim = qk.Simulation(
            dimension=DIMENSION,
            domain=qk.Domain(
                cells=(16,) + (8,) * (DIMENSION - 1),
                lower=(0.0,) * DIMENSION,
                upper=(1.0,) + (0.5,) * (DIMENSION - 1),
                periodic=(True,) * DIMENSION,
            ),
            amr=qk.AMR(
                max_level=0,
                refinement_ratio=2,
                subcycling=True,
                max_grid_size=16,
            ),
            output_directory=tmp_path / name,
        )
        hydro = sim.add(COMPONENT, **params)
        sim.set_integrator("org.pyquokka.integrator:ssprk2")

        @sim.initial_condition(hydro.partial_densities)
        def init_p(ctx):
            for block in ctx.blocks():
                for member_name in block.member_names:
                    block.member(member_name)[...] = 1.0

        @sim.initial_condition(hydro.momentum)
        def init_m(ctx):
            for block in ctx.blocks():
                block.array[...] = 0.0

        @sim.initial_condition(hydro.total_energy)
        def init_e(ctx):
            for block in ctx.blocks():
                block.array[...] = 5.0

        @sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def checkpoint_step_1(status):
            return [qk.RequestCheckpoint()] if status.coarse_step == 1 else []

        return sim, hydro

    # Omitting every per-member parameter of a family is a contract error.
    all_omitted, _ = make_sim("all_omitted")
    with pytest.raises(ContractError, match="must supply at least one"):
        all_omitted.compile()

    # Omitted sibling parameters materialize defaults identically to explicit
    # mappings, and integer literals normalize to float.
    omitted_sim, omitted_hydro = make_sim(
        "omitted",
        gamma={"water": 2, "gas": 1.4},
    )
    explicit_sim, explicit_hydro = make_sim(
        "explicit",
        gamma={"water": 2.0, "gas": 1.4},
        stiffening_pressure={"water": 0.0, "gas": 0.0},
        energy_offset={"water": 0.0, "gas": 0.0},
        specific_heat={"water": 1.0, "gas": 1.0},
    )
    omitted_compiled = omitted_sim.compile()
    explicit_compiled = explicit_sim.compile()
    assert omitted_compiled.plan_hash == explicit_compiled.plan_hash
    assert omitted_compiled.resolved_plan.sha256 == explicit_compiled.resolved_plan.sha256
    assert (
        omitted_compiled.semantic_graph.canonical()
        == explicit_compiled.semantic_graph.canonical()
    )

    # CompiledSimulation.components[...].parameters holds insertion-ordered
    # dict[str, float] immediately after compile(), run(), and restore().
    params = omitted_compiled.components[omitted_hydro.instance_id].parameters
    assert params["gamma"] == {"water": 2.0, "gas": 1.4}
    assert list(params["gamma"].keys()) == ["water", "gas"]
    assert all(type(v) is float for v in params["gamma"].values())
    assert params["specific_heat"] == {"water": 1.0, "gas": 1.0}
    assert list(params["specific_heat"].keys()) == ["water", "gas"]

    from pyquokka.runtime import ExecutionRuntime

    ran_compiled = omitted_sim.compile()
    ran = ExecutionRuntime(omitted_sim, ran_compiled).run(stop_time=0.01)
    ran_params = ran_compiled.components[omitted_hydro.instance_id].parameters
    assert ran_params["gamma"] == {"water": 2.0, "gas": 1.4}
    assert list(ran_params["gamma"].keys()) == ["water", "gas"]
    assert all(type(v) is float for v in ran_params["gamma"].values())

    restarted_sim, restarted_hydro = make_sim(
        "restarted", gamma={"water": 2, "gas": 1.4}
    )
    restarted_compiled = restarted_sim.compile()
    ExecutionRuntime(restarted_sim, restarted_compiled).run(
        stop_time=0.02, restart=ran.checkpoints[0]
    )
    restarted_params = restarted_compiled.components[
        restarted_hydro.instance_id
    ].parameters
    assert restarted_params["gamma"] == {"water": 2.0, "gas": 1.4}
    assert list(restarted_params["gamma"].keys()) == ["water", "gas"]
    assert restarted_params["specific_heat"] == {"water": 1.0, "gas": 1.0}

    # conserved_mass cannot bind a family Field (even for N = 1).
    one_mat, one_hydro = make_sim("one_diag", gamma={"gas": 1.4})
    one_mat.add_diagnostic(
        "org.pyquokka.diagnostic:conserved_mass",
        field=one_hydro.partial_densities,
        every=1,
    )
    with pytest.raises(ContractError, match="non-family read binding"):
        one_mat.compile()


def test_python_family_member_views_and_shapes(tmp_path: Path) -> None:
    """ADR 0009 decision 7: trailing member axis for N=1, block.member(name),
    block.member_names, and error semantics across IC and tagging callbacks."""
    spatial_shape = (16,) if DIMENSION == 1 else (16, 8)
    for count, names in ((1, ("solo",)), (2, ("water", "gas"))):
        mats = FIVE.take(slice(0, count), names=names)
        observed: dict[str, object] = {}
        leaked: dict[str, object] = {}

        sim = qk.Simulation(
            dimension=DIMENSION,
            domain=qk.Domain(
                cells=spatial_shape,
                lower=(0.0,) * DIMENSION,
                upper=(1.0,) + (0.5,) * (DIMENSION - 1),
                periodic=(True,) * DIMENSION,
            ),
            amr=qk.AMR(
                max_level=1,
                refinement_ratio=2,
                subcycling=True,
                max_grid_size=16,
            ),
            output_directory=tmp_path / f"views_{count}",
        )
        hydro = sim.add(COMPONENT, **mats.as_parameters())
        sim.set_integrator("org.pyquokka.integrator:ssprk2")

        @sim.initial_condition(hydro.partial_densities)
        def init_partial(ctx):
            for block in ctx.blocks():
                if "ic_partial_shape" not in observed:
                    observed["ic_partial_shape"] = block.array.shape
                    observed["ic_partial_names"] = block.member_names
                    leaked["ic_block"] = block
                    with pytest.raises(KeyError):
                        block.member("missing")
                for idx, name in enumerate(block.member_names):
                    view = block.member(name)
                    assert view.shape == block.array.shape[:-1]
                    view[...] = 1.0 + idx
                    np.testing.assert_array_equal(view, block.array[..., idx])

        @sim.initial_condition(hydro.momentum)
        def init_momentum(ctx):
            for block in ctx.blocks():
                block.array[...] = 0.0

        @sim.initial_condition(hydro.total_energy)
        def init_energy(ctx):
            for block in ctx.blocks():
                if "ic_energy_shape" not in observed:
                    observed["ic_energy_shape"] = block.array.shape
                    observed["ic_energy_names"] = block.member_names
                    with pytest.raises(ValueError):
                        block.member("solo")
                block.array[...] = 10.0

        @sim.refinement_policy(field=hydro.partial_densities)
        def tag_family(ctx):
            for block in ctx.blocks():
                if "tag_partial_shape" not in observed:
                    observed["tag_partial_shape"] = block.array.shape
                    observed["tag_partial_names"] = block.member_names
                    leaked["tag_block"] = block
                    assert not block.array.flags.writeable
                    view = block.member(names[0])
                    assert not view.flags.writeable
                    with pytest.raises(ValueError):
                        view[...] = 0.0
                    with pytest.raises(KeyError):
                        block.member("missing")
                block.tag_where(block.member(names[0]) < 0.0)

        sim.run(stop_time=0.001)
        assert observed["ic_partial_shape"] == (*spatial_shape, count)
        assert observed["ic_partial_names"] == names
        assert observed["ic_energy_shape"] == spatial_shape
        assert observed["ic_energy_names"] == ()
        assert observed["tag_partial_shape"] == (*spatial_shape, count)
        assert observed["tag_partial_names"] == names
        with pytest.raises(LeaseExpiredError):
            _ = leaked["ic_block"].member_names
        with pytest.raises(LeaseExpiredError):
            leaked["ic_block"].member(names[0])
        with pytest.raises(LeaseExpiredError):
            _ = leaked["tag_block"].member_names
        with pytest.raises(LeaseExpiredError):
            leaked["tag_block"].member(names[0])

    # Unbound tagging block raises AttributeError; non-family bound tagging
    # block returns () for member_names and raises ValueError for member().
    for bind_energy in (False, True):
        sim = qk.Simulation(
            dimension=DIMENSION,
            domain=qk.Domain(
                cells=spatial_shape,
                lower=(0.0,) * DIMENSION,
                upper=(1.0,) + (0.5,) * (DIMENSION - 1),
                periodic=(True,) * DIMENSION,
            ),
            amr=qk.AMR(
                max_level=1,
                refinement_ratio=2,
                subcycling=True,
                max_grid_size=16,
            ),
            output_directory=tmp_path / f"tag_nonfamily_{bind_energy}",
        )
        hydro = sim.add(COMPONENT, **TWO.as_parameters())
        sim.set_integrator("org.pyquokka.integrator:ssprk2")

        @sim.initial_condition(hydro.partial_densities)
        def init_p2(ctx):
            for block in ctx.blocks():
                for member_name in block.member_names:
                    block.member(member_name)[...] = 1.0

        @sim.initial_condition(hydro.momentum)
        def init_m2(ctx):
            for block in ctx.blocks():
                block.array[...] = 0.0

        @sim.initial_condition(hydro.total_energy)
        def init_e2(ctx):
            for block in ctx.blocks():
                block.array[...] = 10.0

        checked = {"done": False}
        if bind_energy:

            @sim.refinement_policy(field=hydro.total_energy)
            def tag_energy(ctx):
                for block in ctx.blocks():
                    assert block.member_names == ()
                    with pytest.raises(ValueError):
                        block.member("gas")
                    checked["done"] = True
                    block.tag_where(np.zeros(block.array.shape, dtype=bool))

        else:

            @sim.refinement_policy
            def tag_unbound(ctx):
                for block in ctx.blocks():
                    with pytest.raises(AttributeError):
                        _ = block.member_names
                    with pytest.raises(AttributeError):
                        block.member("gas")
                    checked["done"] = True
                    x = block.cell_centers("x")
                    mask = x < -1.0
                    if DIMENSION == 2:
                        mask = mask & np.isfinite(block.cell_centers("y"))
                    block.tag_where(mask)

        sim.run(stop_time=0.001)
        assert checked["done"]


def test_plan_records_what_energy_is_interpolated_relative_to(tmp_path: Path) -> None:
    """Only the declaring Field's storage changes in the Execution Plan."""
    simulation, _ = build(tmp_path, TWO, outside, cells=16)
    storage = {
        item.semantic_type_id: item.canonical()
        for item in simulation.compile().execution_plan.storage
    }
    relation = "interpolated_relative_to"
    carrier = "org.pyquokka.hydro.partial_density.cell_average@1"
    energy = storage.pop("org.pyquokka.hydro.total_energy_density.cell_average@1")
    assert energy[relation]["carrier"] == carrier
    assert list(energy[relation]["coefficients"]) == TWO.offset.tolist()
    assert carrier in storage
    assert storage[carrier]["member_count"] == 2
    assert storage[carrier]["member_components"] == 1
    assert storage[carrier]["member_names"] == list(TWO.names)
    assert all(relation not in item for item in storage.values())


def test_restart_requires_the_same_materials(tmp_path: Path) -> None:
    def with_checkpoint(name: str, materials: Materials):
        simulation, _ = build(
            tmp_path / name, materials, interacting(materials), cells=32
        )

        @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def steer(status):
            return [qk.RequestCheckpoint()] if status.coarse_step == 2 else []

        return simulation

    three = FIVE.take([0, 1, 2])
    first = with_checkpoint("first", three).run(stop_time=0.05)
    restart = dict(stop_time=0.05, restart=first.checkpoints[0])
    again = with_checkpoint("same", three).run(**restart)
    assert again.state == first.state
    renamed = three.take([0, 1, 2], names=("gas", "water", "solid"))
    for name, other in (
        ("fewer", TWO),
        ("reordered", FIVE.take([1, 0, 2])),
        ("renamed", renamed),
    ):
        with pytest.raises(FatalRuntimeError, match="checkpoint identity mismatch"):
            with_checkpoint(name, other).run(**restart)


def test_family_mapping_handles_numpy_scalars_and_int_overflow(tmp_path: Path) -> None:
    """NumPy real scalars are accepted; overflowing Python ints and bools raise ContractError."""
    def make_sim(gamma_map):
        sim = qk.Simulation(
            dimension=DIMENSION,
            domain=qk.Domain(
                cells=(8,) * DIMENSION,
                lower=(0.0,) * DIMENSION,
                upper=(1.0,) * DIMENSION,
                periodic=(True,) * DIMENSION,
            ),
            amr=qk.AMR(
                max_level=0,
                refinement_ratio=2,
                subcycling=True,
                max_grid_size=8,
            ),
            output_directory=tmp_path / "out",
        )
        hydro = sim.add(
            COMPONENT,
            gamma=gamma_map,
            stiffening_pressure={"gas": np.float32(0.0)},
            specific_heat={"gas": np.int64(1)},
            energy_offset={"gas": np.int32(0)},
        )
        sim.set_integrator("org.pyquokka.integrator:ssprk2")

        @sim.initial_condition(hydro.partial_densities)
        def init_p(ctx):
            for block in ctx.blocks():
                for member_name in block.member_names:
                    block.member(member_name)[...] = 1.0

        @sim.initial_condition(hydro.momentum)
        def init_m(ctx):
            for block in ctx.blocks():
                block.array[...] = 0.0

        @sim.initial_condition(hydro.total_energy)
        def init_e(ctx):
            for block in ctx.blocks():
                block.array[...] = 5.0

        return sim

    compiled = make_sim({"gas": np.float32(1.4)}).compile()
    assert compiled.plan_hash

    with pytest.raises(ContractError, match="overflows float"):
        make_sim({"gas": 10**400}).compile()

    with pytest.raises(ContractError, match="must be numeric"):
        make_sim({"gas": np.bool_(True)}).compile()


def stiffened_riemann(left_eos, left, right_eos, right, xi):
    """Exact 1D two-material stiffened-gas Riemann solution at x/t = ``xi``.

    ``left_eos`` / ``right_eos`` are ``(gamma, stiffening)``; ``left`` / ``right``
    are ``(rho, u, p)``. Returns ``(rho_left, rho_right, u, p)``.
    """
    gl, pl_inf = left_eos
    gr, pr_inf = right_eos

    def sound(eos, state):
        g, pinf = eos
        return np.sqrt(g * (state[2] + pinf) / state[0])

    def wave_dv(p_star, eos, state):
        g, pinf = eos
        rho, _, p = state
        pe = p + pinf
        ps = p_star + pinf
        if p_star > p:
            return (p_star - p) * np.sqrt(
                2.0 / rho / ((g + 1.0) * ps + (g - 1.0) * pe)
            )
        c = sound(eos, state)
        return 2.0 * c / (g - 1.0) * ((ps / pe) ** ((g - 1.0) / (2.0 * g)) - 1.0)

    low = -min(pl_inf, pr_inf) + 1.0e-12
    high = max(left[2], right[2]) * 100.0 + max(pl_inf, pr_inf) + 10.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        if (
            wave_dv(mid, left_eos, left)
            + wave_dv(mid, right_eos, right)
            + right[1]
            - left[1]
            > 0.0
        ):
            high = mid
        else:
            low = mid
    p_star = 0.5 * (low + high)
    u_star = 0.5 * (
        left[1]
        + right[1]
        + wave_dv(p_star, right_eos, right)
        - wave_dv(p_star, left_eos, left)
    )

    def side(eos, state, sign, speed):
        g, pinf = eos
        rho, u, p = state[0], sign * state[1], state[2]
        us = sign * u_star
        c = sound(eos, state)
        pe, ps = p + pinf, p_star + pinf
        if p_star > p:
            shock = u + c * np.sqrt(
                (g + 1.0) / (2.0 * g) * ps / pe + (g - 1.0) / (2.0 * g)
            )
            ratio, k = ps / pe, (g - 1.0) / (g + 1.0)
            inside = (rho * (ratio + k) / (k * ratio + 1.0), us, p_star)
            return [np.where(speed > shock, a, b) for a, b in zip((rho, u, p), inside)]
        cs = c * (ps / pe) ** ((g - 1.0) / (2.0 * g))
        fan_c = 2.0 / (g + 1.0) * (c - 0.5 * (g - 1.0) * (u - speed))
        ratio = np.maximum(fan_c / c, 1.0e-30)
        fan = (
            rho * ratio ** (2.0 / (g - 1.0)),
            2.0 / (g + 1.0) * (-c + 0.5 * (g - 1.0) * u + speed),
            pe * ratio ** (2.0 * g / (g - 1.0)) - pinf,
        )
        inside = (rho * (ps / pe) ** (1.0 / g), us, p_star)
        return [
            np.where(speed > u + c, a, np.where(speed > us + cs, b, d))
            for a, b, d in zip((rho, u, p), fan, inside)
        ]

    behind = side(left_eos, left, -1.0, -xi)
    ahead = side(right_eos, right, 1.0, xi)
    on_left = xi < u_star
    rho_l = np.where(on_left, behind[0], 0.0)
    rho_r = np.where(on_left, 0.0, ahead[0])
    u = np.where(on_left, -behind[1], ahead[1])
    p = np.where(on_left, behind[2], ahead[2])
    return rho_l, rho_r, u, p


def test_two_material_riemann_shock_tube_converges_to_exact_solution(
    tmp_path: Path,
) -> None:
    """Two-material stiffened-gas shock tube (Pi_L != Pi_R, gamma_L != gamma_R)
    converges to the exact analytical Riemann solution.

    Catches a wrong cross-material HLLC/LLF flux, wrong carried-mass compression
    factor, or broken mixture EOS pressure/sound-speed recovery across a shock
    and contact discontinuity.
    """
    mats = Materials(
        gamma=[4.4, 1.4],
        stiffening=[6.0, 0.0],
        offset=[-20.0, 0.0],
        heat=[0.7, 2.0],
        names=("water", "gas"),
    )
    left_state = (1.0, 0.0, 10.0)
    right_state = (0.5, 0.0, 1.0)
    stop_time = 0.02

    def initial_averages(lower, upper):
        x = 0.5 * (lower + upper)
        on_left = x < 0.5
        rho_w = np.where(on_left, left_state[0], 0.0)
        rho_g = np.where(on_left, 0.0, right_state[0])
        p = np.where(on_left, left_state[2], right_state[2])
        # rho (e - q) = (P + gamma P_inf) / (gamma - 1) for pure material cells.
        e_w = (p + mats.gamma[0] * mats.stiffening[0]) / (mats.gamma[0] - 1.0)
        e_g = (p + mats.gamma[1] * mats.stiffening[1]) / (mats.gamma[1] - 1.0)
        energy = np.where(on_left, e_w + rho_w * mats.offset[0], e_g + rho_g * mats.offset[1])
        zero = np.zeros_like(x)
        return np.array([rho_w, rho_g, zero, zero, energy])

    errors = []
    for cells in (64, 128):
        _, final = run_to(
            tmp_path / f"n{cells}", stop_time, mats, initial_averages, cells=cells
        )
        state = final[0]
        x = (np.arange(cells) + 0.5) / cells
        window = (x > 0.25) & (x < 0.75)
        xi = (x[window] - 0.5) / stop_time
        ex_w, ex_g, ex_u, ex_p = stiffened_riemann(
            (mats.gamma[0], mats.stiffening[0]),
            left_state,
            (mats.gamma[1], mats.stiffening[1]),
            right_state,
            xi,
        )
        got_p, _, got_u = mats.recover(state[:, window])
        err = (
            np.mean(np.abs(state[0, window] - ex_w))
            + np.mean(np.abs(state[1, window] - ex_g))
            + np.mean(np.abs(got_u - ex_u))
            + np.mean(np.abs(got_p - ex_p)) / 10.0
        )
        errors.append(err)

    assert errors[1] < 0.7 * errors[0], f"shock tube did not converge: {errors}"
    assert errors[1] < 0.15, f"shock tube error too large: {errors}"
