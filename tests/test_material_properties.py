# ABOUTME: Property-based tests of the stiffened-gas EOS, energy PLM and interface fluxes.
# ABOUTME: Hypothesis picks a region of state space; NumPy and C++ sweep a batch in it.
"""Property-based tests for ``material_llf.hpp`` and the interface fluxes.

States are drawn from the EOS domain itself: density, thermal energy and
stiffening pressure are log-uniform, so the batch covers strong tension
(``P`` close to ``-P_inf``) as well as nearly ideal gas, and the energy zero is
arbitrary, so the specific energy is often negative.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyquokka._backend import native_backend

from .test_hydro_properties import (
    BATCH,
    EPS,
    VELOCITY,
    VX,
    log_uniform,
    reflect,
    report_failure,
    seeds,
    spreads,
)

testing = pytest.importorskip(f"pyquokka._testing_{native_backend().spacedim}d")

DENSITY, ENERGY = 0, 4
gammas = st.sampled_from([1.01, 1.4, 5.0 / 3.0, 2.0, 4.4])
sides = st.sampled_from([-1, 1])
ALL = pytest.mark.parametrize("solver", ["hlle", "llf", "hllc"])
SHARP = pytest.mark.parametrize("solver", ["hlle", "hllc"])


@st.composite
def cases(draw, cells: int):
    """An EOS and a batch of ``cells`` adjacent admissible cells per row.

    Returns ``(eos, states, thermal)`` with ``states`` of shape
    ``(BATCH, cells, 5)`` and ``thermal`` the energy density above the cold
    curve, ``rho (e - q) - P_inf``, which is positive by construction.
    """
    gamma = draw(gammas)
    stiffening = draw(st.one_of(st.just(0.0), log_uniform(-6, 6)))
    offset = draw(st.one_of(st.just(0.0), st.floats(-1.0e3, 1.0e3)))
    density0 = draw(log_uniform(-6, 6))
    thermal0 = draw(log_uniform(-6, 6))
    mach = draw(st.one_of(st.just(0.0), log_uniform(-6, 1.5)))
    spread = draw(spreads)
    rng = np.random.default_rng(draw(seeds))
    shape = (BATCH, cells)
    density = density0 * 10.0 ** (spread * rng.uniform(-1.0, 1.0, shape))
    thermal = thermal0 * 10.0 ** (spread * rng.uniform(-1.0, 1.0, shape))
    sound = np.sqrt(gamma * (gamma - 1.0) * thermal / density)
    states = np.empty((*shape, 5))
    states[..., DENSITY] = density
    states[..., VELOCITY] = (
        mach * sound[..., None] * rng.uniform(-1.0, 1.0, (*shape, 3))
    )
    states[..., ENERGY] = offset + (thermal + stiffening) / density
    return (gamma, stiffening, offset), states, thermal


def energy_scale(eos, states) -> np.ndarray:
    """Largest term in the energy density; bounds its absolute roundoff."""
    _, stiffening, offset = eos
    density = states[..., DENSITY]
    return (
        density * (np.abs(states[..., ENERGY]) + abs(offset))
        + stiffening
        + density * np.sum(states[..., VELOCITY] ** 2, axis=-1)
    )


def evaluate(eos, states):
    """Pressure and sound speed; every state must be inside the EOS domain."""
    result = testing.stiffened_gas_state(states, eos)
    return result[:, 0], result[:, 1], result[:, 2] == 1.0


def physical_flux(eos, states, normal: int) -> np.ndarray:
    """Independent NumPy Euler flux with the textbook stiffened-gas pressure."""
    gamma, stiffening, offset = eos
    density, energy = states[:, DENSITY], states[:, ENERGY]
    velocity = states[:, VELOCITY]
    pressure = (gamma - 1.0) * density * (energy - offset) - gamma * stiffening
    total = density * (energy + 0.5 * np.sum(velocity**2, axis=1))
    flux = np.empty_like(states)
    flux[:, 0] = density * velocity[:, normal]
    flux[:, VELOCITY] = flux[:, :1] * velocity
    flux[:, VX + normal] += pressure
    flux[:, 4] = velocity[:, normal] * (total + pressure)
    return flux


def flux_scale(eos, states) -> np.ndarray:
    """Magnitude of each flux component, including the terms that cancel."""
    gamma = eos[0]
    scale_energy = gamma * energy_scale(eos, states)
    density = states[:, DENSITY]
    sound = evaluate(eos, states)[1]
    speed = np.linalg.norm(states[:, VELOCITY], axis=1) + sound
    scale = np.empty_like(states)
    scale[:, 0] = density * speed
    scale[:, VELOCITY] = (density * speed**2 + scale_energy)[:, None]
    scale[:, 4] = scale_energy * speed
    return scale


def interface_scale(eos, left, right) -> np.ndarray:
    """Magnitude of the terms of any flux, from the largest signal speed."""
    states = (left, right)
    speed = np.maximum(
        *(
            np.linalg.norm(s[:, VELOCITY], axis=1) + evaluate(eos, s)[1]
            for s in states
        )
    )
    # The Roe average can exceed both states' signals by a multiple of the jump.
    jump = np.linalg.norm(left[:, VELOCITY] - right[:, VELOCITY], axis=1)
    speed = speed + np.sqrt(eos[0]) * jump
    density = np.maximum(left[:, DENSITY], right[:, DENSITY])
    energy = eos[0] * np.maximum(*(energy_scale(eos, s) for s in states))
    scale = np.empty_like(left)
    scale[:, 0] = density * speed
    scale[:, VELOCITY] = (density * speed**2 + energy)[:, None]
    scale[:, 4] = energy * speed
    return scale


def hlle_speeds(eos, left, right, normal: int = 0):
    """HLLE wave speeds, clipped at zero, from the textbook Roe average.

    The enthalpy is built from P + P_inf, which turns a stiffened gas into an
    ideal one. The kernel instead averages sound speeds.
    """
    gamma, stiffening, offset = eos
    roots, velocities, enthalpies, signals = [], [], [], []
    for states, sign in ((left, -1.0), (right, 1.0)):
        density, velocity = states[:, DENSITY], states[:, VELOCITY]
        thermal = density * (states[:, ENERGY] - offset) - stiffening
        roots.append(np.sqrt(density))
        velocities.append(velocity)
        enthalpies.append(gamma * thermal / density + 0.5 * (velocity**2).sum(1))
        sound = np.sqrt(gamma * (gamma - 1.0) * thermal / density)
        signals.append(velocity[:, normal] + sign * sound)
    total = roots[0] + roots[1]
    velocity = (roots[0][:, None] * velocities[0] + roots[1][:, None] * velocities[1])
    velocity /= total[:, None]
    enthalpy = (roots[0] * enthalpies[0] + roots[1] * enthalpies[1]) / total
    # Zero if roundoff exceeds it, at high Mach number.
    sound = np.sqrt(
        np.maximum((gamma - 1.0) * (enthalpy - 0.5 * (velocity**2).sum(1)), 0.0)
    )
    down = np.minimum(np.minimum(signals[0], velocity[:, normal] - sound), 0.0)
    up = np.maximum(np.maximum(signals[1], velocity[:, normal] + sound), 0.0)
    return down, up


@given(cases(1))
def test_eos_matches_the_thermodynamic_definitions(case) -> None:
    """P is the textbook formula and c^2 = dP/drho|_e + (P / rho^2) dP/de|_rho.

    The sound-speed identity holds for any EOS. It catches the ideal-gas form
    c^2 = gamma P / rho, which drops P_inf.
    """
    eos, states, thermal = case
    states, thermal = states[:, 0], thermal[:, 0]
    gamma, stiffening, offset = eos
    density, energy = states[:, DENSITY], states[:, ENERGY]
    pressure, sound, valid = evaluate(eos, states)
    noise = 16.0 * EPS * energy_scale(eos, states)
    # States within roundoff of the cold curve may be classified either way.
    assert np.all(valid | (thermal <= noise))
    dp_drho = (gamma - 1.0) * (energy - offset)
    dp_de = (gamma - 1.0) * density
    expected_pressure = (gamma - 1.0) * thermal - stiffening
    expected_c2 = dp_drho + expected_pressure / density**2 * dp_de
    margin = np.minimum(
        gamma * noise - np.abs(pressure - expected_pressure),
        gamma**2 * noise - np.abs(density * (sound**2 - expected_c2)),
    ) / (gamma**2 * noise)
    report_failure(np.where(valid, margin, 1.0), states, eos=eos)


@given(cases(1), st.floats(1.0e-6, 10.0))
def test_eos_rejects_states_below_the_cold_curve(case, depth) -> None:
    eos, states, _ = case
    states = states[:, 0].copy()
    _, stiffening, offset = eos
    below = depth * (1.0 + stiffening / states[:, DENSITY] + abs(offset))
    states[:, ENERGY] = offset + stiffening / states[:, DENSITY] - below
    assert not evaluate(eos, states)[2].any()


def test_eos_rejects_bad_density_and_nonfinite_input() -> None:
    states = np.tile([1.0, 0.0, 0.0, 0.0, 5.0], (5, 1))
    states[:3, DENSITY] = [0.0, -1.0, np.nan]
    states[3:, ENERGY] = [np.nan, np.inf]
    assert not evaluate((1.4, 1.0, 0.0), states)[2].any()


@given(cases(3), sides)
def test_plm_faces_are_bounded_and_density_is_positive(case, side) -> None:
    eos, stencils, _ = case
    faces = testing.reconstruct_material_plm(stencils, side)
    center, neighbor = stencils[:, 1], stencils[:, 1 + side]
    low, high = np.minimum(center, neighbor), np.maximum(center, neighbor)
    tolerance = 4.0 * EPS * np.maximum(np.abs(low), np.abs(high))
    width = high - low + tolerance + np.finfo(np.float64).tiny
    margin = np.minimum(faces - low + tolerance, high + tolerance - faces) / width
    report_failure(margin.min(axis=1), stencils, eos=eos, side=side)
    assert np.all(faces[:, DENSITY] > 0.0)


@given(cases(1), sides)
def test_plm_preserves_a_uniform_stencil(case, side) -> None:
    states = case[1][:, 0]
    stencils = np.repeat(states[:, None], 3, axis=1)
    assert np.array_equal(testing.reconstruct_material_plm(stencils, side), states)


def test_plm_face_can_leave_the_eos_domain() -> None:
    """The documented limitation: three admissible cells, one bad face.

    Density falls toward the upper face while the limiter holds the specific
    energy flat, so rho (e - q) = 1.25 * 0.51 < P_inf = 1 at the face.
    """
    eos = (2.0, 1.0, 0.0)
    stencil = np.zeros((1, 3, 5))
    stencil[0, :, DENSITY] = [3.5, 2.0, 0.5]
    stencil[0, :, ENERGY] = [0.51, 0.51, 2.1]
    assert evaluate(eos, stencil[0])[2].all()
    face = testing.reconstruct_material_plm(stencil, 1)
    np.testing.assert_allclose(face[0, [DENSITY, ENERGY]], [1.25, 0.51])
    assert not evaluate(eos, face)[2].any()


@ALL
@given(cases(1), st.sampled_from([0, 1, 2]))
def test_flux_is_consistent_with_the_physical_flux(solver, case, normal) -> None:
    """F(U, U) = f(U), with f evaluated independently in NumPy."""
    eos, states, _ = case
    states = states[:, 0]
    states = states[evaluate(eos, states)[2]]
    if not len(states):
        return
    numerical = testing.material_flux(states, states, eos, normal, solver)
    error = np.abs(numerical - physical_flux(eos, states, normal))
    margin = 16.0 * EPS - (error / flux_scale(eos, states)).max(axis=1)
    report_failure(margin / EPS, states, eos=eos, normal=normal)


@ALL
@given(cases(2), st.sampled_from([0, 1, 2]))
def test_flux_is_symmetric_under_reflection(solver, case, normal) -> None:
    """Mirroring the Riemann problem mirrors its flux.

    Equal only to roundoff: the compiler may fuse a*b - c*d into one operation,
    which rounds the two products differently and so depends on their order.
    """
    eos, pair, _ = case
    left, right = pair[:, 0], pair[:, 1]
    keep = evaluate(eos, left)[2] & evaluate(eos, right)[2]
    left, right = left[keep], right[keep]
    flux = testing.material_flux(left, right, eos, normal, solver)
    mirrored = testing.material_flux(
        reflect(right, normal), reflect(left, normal), eos, normal, solver
    )
    expected = -flux
    expected[:, VX + normal] *= -1.0
    if not len(left):
        return
    scale = interface_scale(eos, left, right)
    margin = 4.0 * EPS - (np.abs(mirrored - expected) / scale).max(axis=1)
    report_failure(margin / EPS, pair[keep], eos=eos, normal=normal)


@ALL
@given(cases(2), st.floats(-1.0e3, 1.0e3))
def test_flux_is_invariant_under_an_energy_shift(solver, case, shift) -> None:
    """Moving the energy zero adds shift * mass flux to the energy flux only."""
    eos, pair, _ = case
    gamma, stiffening, offset = eos
    shifted_eos = (gamma, stiffening, offset + shift)
    shifted = pair.copy()
    shifted[..., ENERGY] += shift
    keep = np.ones(BATCH, dtype=bool)
    for side in (0, 1):
        keep &= evaluate(eos, pair[:, side])[2]
        keep &= evaluate(shifted_eos, shifted[:, side])[2]
    pair, shifted = pair[keep], shifted[keep]
    if not len(pair):
        return
    flux = testing.material_flux(pair[:, 0], pair[:, 1], eos, 0, solver)
    moved = testing.material_flux(shifted[:, 0], shifted[:, 1], shifted_eos, 0, solver)
    expected = flux.copy()
    expected[:, 4] += shift * flux[:, 0]
    # The sound speed inherits the roundoff of the thermal energy, which is a
    # small difference of large terms, so errors grow by their ratio.
    amplification = np.zeros(len(pair))
    for parameters, both in ((eos, pair), (shifted_eos, shifted)):
        for side in (0, 1):
            states = both[:, side]
            thermal = (evaluate(parameters, states)[0] + stiffening) / (gamma - 1.0)
            amplification = np.maximum(
                amplification, energy_scale(parameters, states) / thermal
            )
    scale = np.maximum(
        interface_scale(eos, pair[:, 0], pair[:, 1]),
        interface_scale(shifted_eos, shifted[:, 0], shifted[:, 1]),
    )
    error = (np.abs(moved - expected) / scale).max(axis=1)
    margin = 32.0 * EPS * amplification - error
    report_failure(margin / (EPS * amplification), pair, eos=eos, shift=shift)


@SHARP
@given(
    gammas,
    st.floats(0.0, 100.0),
    st.floats(-10.0, 10.0),
    st.floats(1.001, 50.0),
    st.sampled_from([0, 1, 2]),
    st.booleans(),
)
def test_sharp_fluxes_keep_a_stationary_shock(
    solver, gamma, stiffening, offset, mach, normal, mirror
) -> None:
    """Across a shock at rest, the flux is the physical flux of either side.

    The two states come from the Rankine-Hugoniot relations. Einfeldt's constant
    1/2 in the averaged sound speed, instead of (gamma - 1) / 2, fails for
    gamma > 2, and so does the ideal-gas sound speed. LLF smears any shock.
    """
    eos = (gamma, stiffening, offset)
    # P + P_inf = 1 upstream, in units where the upstream density is 1.
    ratio = (gamma + 1.0) * mach**2 / ((gamma - 1.0) * mach**2 + 2.0)
    total = np.array([1.0, 1.0 + 2.0 * gamma / (gamma + 1.0) * (mach**2 - 1.0)])
    density = np.array([1.0, ratio])
    speed = mach * np.sqrt(gamma) / density
    states = np.zeros((2, 5))
    states[:, DENSITY] = density
    states[:, VELOCITY] = 0.7
    states[:, VX + normal] = speed
    states[:, ENERGY] = offset + (total / (gamma - 1.0) + stiffening) / density
    left, right = states[:1], states[1:]
    if mirror:
        left, right = reflect(right, normal), reflect(left, normal)
    exact = physical_flux(eos, left, normal)
    scale = interface_scale(eos, left, right)
    noise = 64.0 * EPS * (1.0 + stiffening * (gamma - 1.0))
    # Independent check that the states are a shock.
    assert np.all(np.abs(physical_flux(eos, right, normal) - exact) <= noise * scale)
    flux = testing.material_flux(left, right, eos, normal, solver)
    assert np.all(np.abs(flux - exact) <= noise * scale), (flux - exact) / scale
    if mach > 1.5 and gamma > 1.1:
        smeared = testing.material_flux(left, right, eos, normal, "llf")
        assert np.abs(smeared - exact)[0, 0] > 1.0e-2 * np.abs(exact[0, 0])


@given(cases(2), st.sampled_from([0, 1, 2]), st.booleans())
def test_hllc_is_exact_for_a_contact_and_shear(case, normal, at_rest) -> None:
    """Equal pressure and normal velocity: the flux is the upwind physical flux.

    Density, energy and transverse velocity jump. At rest nothing crosses, and
    only the pressure is left. A middle speed that drops the pressure difference
    or averages the velocities without the swept masses fails elsewhere; mixing
    in any of the other side's state fails here, as HLLE does.
    """
    eos, pair, thermal = case
    gamma, stiffening, offset = eos
    left, right = pair[:, 0].copy(), pair[:, 1].copy()
    right[:, ENERGY] = offset + (thermal[:, 0] + stiffening) / right[:, DENSITY]
    keep = evaluate(eos, left)[2] & evaluate(eos, right)[2]
    speed = 0.0 if at_rest else left[:, VX + normal]
    left[:, VX + normal] = right[:, VX + normal] = speed
    left, right = left[keep], right[keep]
    if not len(left):
        return
    upwind = np.where(left[:, VX + normal, None] >= 0.0, left, right)
    exact = physical_flux(eos, upwind, normal)
    scale = interface_scale(eos, left, right)
    error = np.abs(testing.material_flux(left, right, eos, normal, "hllc") - exact)
    # Rounding makes the two pressures differ, which moves the contact by
    # (dP / rho c) and so changes each flux by a few units of its scale. The
    # thermal energy, and with it c, is a difference of larger terms.
    amplification = np.maximum(
        *(energy_scale(eos, s) / thermal[keep, 0] for s in (left, right))
    )
    # The denser side sweeps up more mass for the same signal speed.
    density = np.maximum(left[:, DENSITY], right[:, DENSITY])
    contrast = density / np.minimum(left[:, DENSITY], right[:, DENSITY])
    margin = 64.0 - (error / scale).max(axis=1) / (EPS * amplification * contrast)
    report_failure(margin, np.stack([left, right], 1), eos=eos, normal=normal)
    if at_rest:
        # With equal binary64 pressures there is no rounding at all.
        pressures = [evaluate(eos, s)[0] for s in (left, right)]
        equal = pressures[0] == pressures[1]
        flux = testing.material_flux(left, right, eos, normal, "hllc")
        only_pressure = np.zeros_like(flux)
        only_pressure[:, VX + normal] = pressures[0]
        assert np.array_equal(flux[equal], only_pressure[equal])
        jump = np.abs(left[:, DENSITY] - right[:, DENSITY]) > 0.1 * density
        smeared = testing.material_flux(left, right, eos, normal, "hlle")[:, 0]
        assert np.all((np.abs(smeared) > 0.0) | ~jump)


@SHARP
@given(cases(2), st.sampled_from([0, 1, 2]))
def test_sharp_fluxes_are_upwind_in_supersonic_flow(solver, case, normal) -> None:
    """If every signal moves to the right, the flux is that of the left state.

    A large jump in transverse velocity raises the Roe average's signal speed, so
    a supersonic normal velocity on both sides is not enough. Half the rows have
    no such jump.
    """
    eos, pair, _ = case
    left, right = pair[:, 0].copy(), pair[:, 1].copy()
    sounds = [evaluate(eos, s)[1] for s in (left, right)]
    keep = evaluate(eos, left)[2] & evaluate(eos, right)[2]
    fast = 3.0 * np.sqrt(eos[0]) * np.maximum(*sounds)
    left[:, VX + normal] = fast
    right[:, VX + normal] = 1.1 * fast
    for axis in {0, 1, 2} - {normal}:
        right[::2, VX + axis] = left[::2, VX + axis]
    left, right = left[keep], right[keep]
    one_way = hlle_speeds(eos, left, right, normal)[0] == 0.0
    left, right = left[one_way], right[one_way]
    if not len(left):
        return
    flux = testing.material_flux(left, right, eos, normal, solver)
    error = np.abs(flux - physical_flux(eos, left, normal)) / flux_scale(eos, left)
    report_failure(16.0 - error.max(axis=1) / EPS, left, eos=eos, normal=normal)


@ALL
@given(cases(3), st.floats(0.01, 1.0))
def test_donor_cell_update_stays_in_the_eos_domain(solver, case, cfl) -> None:
    """Forward Euler with piecewise-constant data is admissible for cfl <= 1.

    For HLLE and HLLC, cfl counts the waves that enter the cell from both faces.

    Fails if the dissipation speed omits |u| or uses c^2 = gamma P / rho.
    """
    eos, cells, _ = case
    _, stiffening, offset = eos
    keep = np.ones(BATCH, dtype=bool)
    speed = np.zeros(BATCH)
    for n in range(3):
        _, sound, valid = evaluate(eos, cells[:, n])
        keep &= valid
        speed = np.maximum(speed, np.abs(cells[:, n, VX]) + sound)
    cells, speed = cells[keep], speed[keep]
    if not len(cells):
        return
    center = cells[:, 1]
    if solver != "llf":
        speed = (
            hlle_speeds(eos, cells[:, 0], center)[1]
            - hlle_speeds(eos, center, cells[:, 2])[0]
        )
    conserved = np.empty_like(center)
    conserved[:, 0] = center[:, DENSITY]
    conserved[:, VELOCITY] = center[:, :1] * center[:, VELOCITY]
    conserved[:, 4] = center[:, 0] * (
        center[:, ENERGY] + 0.5 * np.sum(center[:, VELOCITY] ** 2, axis=1)
    )
    ratio = (cfl / speed)[:, None]
    lower = testing.material_flux(cells[:, 0], center, eos, 0, solver)
    upper = testing.material_flux(center, cells[:, 2], eos, 0, solver)
    updated = conserved - ratio * (upper - lower)
    density = updated[:, 0]
    assert np.all(density > 0.0)
    kinetic = 0.5 * np.sum(updated[:, VELOCITY] ** 2, axis=1) / density
    thermal = updated[:, 4] - kinetic - density * offset - stiffening
    noise = 64.0 * EPS * (
        np.max([energy_scale(eos, cells[:, n]) for n in range(3)], axis=0)
        + np.abs(updated[:, 4])
        + kinetic
        + np.abs(ratio[:, 0]) * (np.abs(upper[:, 4]) + np.abs(lower[:, 4]))
    )
    report_failure((thermal + noise) / noise, cells, eos=eos, cfl=cfl)


@given(cases(1))
def test_primitive_recovery_loses_only_roundoff(case) -> None:
    eos, states, _ = case
    states = states[:, 0]
    density = states[:, DENSITY]
    conserved = states.copy()
    conserved[:, VELOCITY] *= density[:, None]
    conserved[:, 4] = density * (
        states[:, ENERGY] + 0.5 * np.sum(states[:, VELOCITY] ** 2, axis=1)
    )
    recovered = testing.material_primitive(conserved)
    error = np.abs(recovered[:, ENERGY] - states[:, ENERGY]) * density
    margin = 8.0 * EPS * energy_scale(eos, states) - error
    report_failure(margin / (EPS * energy_scale(eos, states)), states, eos=eos)
    np.testing.assert_allclose(
        recovered[:, :4], states[:, :4], rtol=4.0 * EPS, atol=0.0
    )
