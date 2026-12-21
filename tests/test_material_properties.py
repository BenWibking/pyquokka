# ABOUTME: Property-based tests of the stiffened-gas EOS, energy PLM and LLF kernels.
# ABOUTME: Hypothesis picks a region of state space; NumPy and C++ sweep a batch in it.
"""Property-based tests for ``include/pyquokka/hydro/material_llf.hpp``.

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
    """Magnitude of the LLF terms: both sides use the larger signal speed."""
    states = (left, right)
    speed = np.maximum(
        *(
            np.linalg.norm(s[:, VELOCITY], axis=1) + evaluate(eos, s)[1]
            for s in states
        )
    )
    density = np.maximum(left[:, DENSITY], right[:, DENSITY])
    energy = eos[0] * np.maximum(*(energy_scale(eos, s) for s in states))
    scale = np.empty_like(left)
    scale[:, 0] = density * speed
    scale[:, VELOCITY] = (density * speed**2 + energy)[:, None]
    scale[:, 4] = energy * speed
    return scale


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


@given(cases(1), st.sampled_from([0, 1, 2]))
def test_llf_is_consistent_with_the_physical_flux(case, normal) -> None:
    """F(U, U) = f(U), with f evaluated independently in NumPy."""
    eos, states, _ = case
    states = states[:, 0]
    states = states[evaluate(eos, states)[2]]
    if not len(states):
        return
    numerical = testing.material_llf_flux(states, states, eos, normal)
    error = np.abs(numerical - physical_flux(eos, states, normal))
    margin = 16.0 * EPS - (error / flux_scale(eos, states)).max(axis=1)
    report_failure(margin / EPS, states, eos=eos, normal=normal)


@given(cases(2), st.sampled_from([0, 1, 2]))
def test_llf_is_symmetric_under_reflection(case, normal) -> None:
    """Mirroring the Riemann problem mirrors its flux.

    Equal only to roundoff: the compiler may fuse a*b - c*d into one operation,
    which rounds the two products differently and so depends on their order.
    """
    eos, pair, _ = case
    left, right = pair[:, 0], pair[:, 1]
    keep = evaluate(eos, left)[2] & evaluate(eos, right)[2]
    left, right = left[keep], right[keep]
    flux = testing.material_llf_flux(left, right, eos, normal)
    mirrored = testing.material_llf_flux(
        reflect(right, normal), reflect(left, normal), eos, normal
    )
    expected = -flux
    expected[:, VX + normal] *= -1.0
    if not len(left):
        return
    scale = interface_scale(eos, left, right)
    margin = 4.0 * EPS - (np.abs(mirrored - expected) / scale).max(axis=1)
    report_failure(margin / EPS, pair[keep], eos=eos, normal=normal)


@given(cases(2), st.floats(-1.0e3, 1.0e3))
def test_llf_is_invariant_under_an_energy_shift(case, shift) -> None:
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
    flux = testing.material_llf_flux(pair[:, 0], pair[:, 1], eos, 0)
    moved = testing.material_llf_flux(shifted[:, 0], shifted[:, 1], shifted_eos, 0)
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


@given(cases(3), st.floats(0.01, 1.0))
def test_donor_cell_llf_update_stays_in_the_eos_domain(case, cfl) -> None:
    """Forward Euler with piecewise-constant data is admissible for cfl <= 1.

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
    conserved = np.empty_like(center)
    conserved[:, 0] = center[:, DENSITY]
    conserved[:, VELOCITY] = center[:, :1] * center[:, VELOCITY]
    conserved[:, 4] = center[:, 0] * (
        center[:, ENERGY] + 0.5 * np.sum(center[:, VELOCITY] ** 2, axis=1)
    )
    ratio = (cfl / speed)[:, None]
    lower = testing.material_llf_flux(cells[:, 0], center, eos, 0)
    upper = testing.material_llf_flux(center, cells[:, 2], eos, 0)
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
