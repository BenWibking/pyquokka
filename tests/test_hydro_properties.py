# ABOUTME: Property-based tests of the ideal-gas PLM and HLLC device functions.
# ABOUTME: Hypothesis picks a region of state space; NumPy and C++ sweep a batch in it.
"""Property-based tests for ``include/pyquokka/hydro/ideal_gas_hllc.hpp``.

Each Hypothesis example draws a base state and a seed. The seed expands, in
NumPy, into a batch of ``BATCH`` states scattered around the base, and one call
into the selected test module evaluates the whole batch in C++. Hypothesis
therefore spends its per-example overhead choosing *where* to look, and the
batch supplies volume. ``hypothesis.target`` steers generation toward the
smallest margin by which each property holds.

A failure reports the single failing row with full precision, so it can be
pinned as an ``@example`` regression test.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, note, target
from hypothesis import strategies as st

from pyquokka._backend import native_backend

testing = pytest.importorskip(f"pyquokka._testing_{native_backend().spacedim}d")

BATCH = 4096
EPS = np.finfo(np.float64).eps

DENSITY, VX, VY, VZ, PRESSURE = range(5)
VELOCITY = slice(VX, VZ + 1)


def log_uniform(low_exponent: float, high_exponent: float) -> st.SearchStrategy[float]:
    """Magnitudes spread evenly in decades; shrinks toward 1.0."""
    return st.floats(low_exponent, high_exponent).map(lambda e: 10.0**e)


gammas = st.sampled_from([1.0001, 1.1, 1.4, 5.0 / 3.0, 3.0])
# The MC limiter is excluded until test_mc_face_is_positive_at_extreme_contrast
# passes; add it back here when it does.
limiters = pytest.mark.parametrize("limiter", ["minmod", "sweby"])
seeds = st.integers(0, 2**32 - 1)
# Decades by which a batch is scattered around its base state.
spreads = st.floats(0.0, 3.0)


@st.composite
def cell(draw, max_mach: float = 100.0) -> np.ndarray:
    """One admissible primitive cell with a Mach number from ~0 to ``max_mach``."""
    density = draw(log_uniform(-20, 20))
    pressure = draw(log_uniform(-20, 20))
    mach = draw(st.one_of(st.just(0.0), log_uniform(-8, np.log10(max_mach))))
    direction = np.array(
        draw(st.tuples(*[st.floats(-1.0, 1.0)] * 3)), dtype=np.float64
    )
    norm = np.linalg.norm(direction)
    direction = direction / norm if norm > 0.0 else np.array([1.0, 0.0, 0.0])
    # Sound speed at gamma = 5/3; the exact gamma only rescales the Mach number.
    sound_speed = np.sqrt(5.0 / 3.0 * pressure / density)
    row = np.empty(5)
    row[DENSITY] = density
    row[VELOCITY] = mach * sound_speed * direction
    row[PRESSURE] = pressure
    return row


@st.composite
def stencil(draw) -> np.ndarray:
    """Three primitive cells with independent, possibly extreme, contrasts."""
    return np.stack([draw(cell()) for _ in range(3)])


def scatter(base: np.ndarray, seed: int, spread: float) -> np.ndarray:
    """Expand ``base`` (shape (..., 5)) into ``BATCH`` admissible nearby states.

    Row 0 is the base itself. Density and pressure are scaled by up to
    ``spread`` decades and velocities are perturbed by up to ``spread`` times
    each cell's own speed scale.
    """
    rng = np.random.default_rng(seed)
    batch = np.broadcast_to(base, (BATCH, *base.shape)).copy()
    shape = (BATCH - 1, *base.shape[:-1])
    for column in (DENSITY, PRESSURE):
        batch[1:, ..., column] *= 10.0 ** (spread * rng.uniform(-1.0, 1.0, shape))
    speed_scale = np.sqrt(base[..., PRESSURE] / base[..., DENSITY]) + np.linalg.norm(
        base[..., VELOCITY], axis=-1
    )
    batch[1:, ..., VELOCITY] += (
        spread * speed_scale[..., None] * rng.uniform(-1.0, 1.0, (*shape, 3))
    )
    return batch


def report_failure(margin: np.ndarray, inputs: np.ndarray, **context) -> None:
    """Steer toward small margins and fail with the worst row, if it fails."""
    worst = int(np.argmin(margin))
    target(-float(np.clip(margin[worst], -1.0e300, 1.0e300)), label="negative margin")
    if margin[worst] < 0.0:
        with np.printoptions(precision=17, floatmode="unique"):
            detail = ", ".join(f"{key}={value!r}" for key, value in context.items())
            raise AssertionError(
                f"property violated (margin {margin[worst]:.3e}) at row {worst} "
                f"with {detail}:\n{inputs[worst]!r}"
            )


def flux_scale(primitive: np.ndarray, gamma: float) -> np.ndarray:
    """Per-row magnitude of each flux component, for relative tolerances."""
    density = primitive[:, DENSITY]
    pressure = primitive[:, PRESSURE]
    speed = np.linalg.norm(primitive[:, VELOCITY], axis=1) + np.sqrt(
        gamma * pressure / density
    )
    energy = pressure / (gamma - 1.0) + 0.5 * density * speed**2
    scale = np.empty_like(primitive)
    scale[:, DENSITY] = density * speed
    scale[:, VELOCITY] = (density * speed**2 + pressure)[:, None]
    scale[:, PRESSURE] = (energy + pressure) * speed
    return scale


@limiters
@given(
    base=stencil(),
    seed=seeds,
    spread=spreads,
    gamma=gammas,
    side=st.sampled_from([-1, 1]),
)
def test_plm_faces_are_positive_for_positive_cells(
    base, seed, spread, gamma, limiter, side
) -> None:
    """Positive cell density and pressure reconstruct to positive face values."""
    stencils = scatter(base, seed, spread)
    faces = testing.reconstruct_plm(stencils, side, gamma, limiter)
    center = stencils[:, 1]
    # Relative to the center cell, so tiny-but-positive faces still steer search.
    margin = np.minimum(
        faces[:, DENSITY] / center[:, DENSITY],
        faces[:, PRESSURE] / center[:, PRESSURE],
    )
    report_failure(margin, stencils, gamma=gamma, limiter=limiter, side=side)


@limiters
@given(
    base=stencil(),
    seed=seeds,
    spread=spreads,
    gamma=gammas,
    side=st.sampled_from([-1, 1]),
)
def test_plm_faces_are_bounded_by_adjacent_cells(
    base, seed, spread, gamma, limiter, side
) -> None:
    """A TVD-limited face value lies between the two cells sharing that face."""
    stencils = scatter(base, seed, spread)
    faces = testing.reconstruct_plm(stencils, side, gamma, limiter)
    center = stencils[:, 1]
    neighbor = stencils[:, 2] if side == 1 else stencils[:, 0]
    low = np.minimum(center, neighbor)
    high = np.maximum(center, neighbor)
    # Allow a few ulps for the rounding of center + slope / 2.
    tolerance = 4.0 * EPS * np.maximum(np.abs(low), np.abs(high))
    width = high - low + tolerance + np.finfo(np.float64).tiny
    margin = np.minimum(faces - (low - tolerance), (high + tolerance) - faces) / width
    report_failure(margin.min(axis=1), stencils, gamma=gamma, limiter=limiter, side=side)


@given(cell(), seeds, spreads, gammas)
def test_hllc_is_consistent_with_the_physical_flux(base, seed, spread, gamma) -> None:
    """F(U, U) equals the physical flux f(U)."""
    states = scatter(base, seed, spread)
    numerical = testing.hllc_flux(states, states, gamma, 0)
    physical = testing.physical_flux(states, gamma, 0)
    relative = np.abs(numerical - physical) / flux_scale(states, gamma)
    margin = 1.0e-12 - relative.max(axis=1)
    report_failure(margin, states, gamma=gamma)


def reflect(primitive: np.ndarray, normal: int) -> np.ndarray:
    reflected = primitive.copy()
    reflected[:, VX + normal] *= -1.0
    return reflected


# gamma = 1.0001 is excluded until test_hllc_wave_ordering_near_isothermal
# passes; use ``gammas`` here when it does.
@given(cell(), cell(), seeds, spreads, st.sampled_from([1.1, 1.4, 5.0 / 3.0, 3.0]))
def test_hllc_is_symmetric_under_reflection(left, right, seed, spread, gamma) -> None:
    """Mirroring the Riemann problem mirrors its flux.

    Swapping the sides and negating the normal velocity negates the mass,
    energy, and transverse-momentum fluxes and preserves the normal-momentum
    flux. The HLLC star pressure multiplies the nearly cancelling
    ``star_speed - u`` by ``density * wave_speed``, so the roundoff asymmetry
    grows like the square root of the density contrast.
    """
    normal = 0
    pair = scatter(np.stack([left, right]), seed, spread)
    left_states, right_states = pair[:, 0], pair[:, 1]
    flux = testing.hllc_flux(left_states, right_states, gamma, normal)
    mirrored = testing.hllc_flux(
        reflect(right_states, normal), reflect(left_states, normal), gamma, normal
    )
    expected = -flux
    expected[:, VX + normal] *= -1.0
    scale = np.maximum(flux_scale(left_states, gamma), flux_scale(right_states, gamma))
    relative = np.abs(mirrored - expected) / scale
    contrast = np.maximum(
        left_states[:, DENSITY] / right_states[:, DENSITY],
        right_states[:, DENSITY] / left_states[:, DENSITY],
    )
    tolerance = 64.0 * EPS * (1.0 + np.sqrt(contrast))
    margin = tolerance - relative.max(axis=1)
    note(f"worst relative asymmetry {relative.max():.3e}")
    report_failure(margin, pair, gamma=gamma)


# Counterexamples found by the property tests above, pinned so they fail the
# same way on every checkout, with or without a Hypothesis database. Each is
# strict: fixing the kernel makes it pass, which fails the suite until the
# xfail is removed and the excluded case is restored to its property test.


@pytest.mark.xfail(strict=True, reason="MC face value rounds to zero")
def test_mc_face_is_positive_at_extreme_contrast() -> None:
    """With sigma = 2, ``plus - center`` rounds to ``-center`` at contrast 1e17.

    The limited slope is then exactly ``-2 * center``, so the upper face value
    ``center + slope / 2`` is exactly zero although both neighbors are positive.
    """
    stencil = np.array([[[4.0, 0.0, 0.0, 0.0, 1.0],
                         [1.0, 0.0, 0.0, 0.0, 1.0],
                         [1.0e-17, 0.0, 0.0, 0.0, 1.0]]])
    face = testing.reconstruct_plm(stencil, 1, 1.4, "mc")
    assert face[0, DENSITY] > 0.0
    assert face[0, PRESSURE] > 0.0


@pytest.mark.xfail(strict=True, reason="HLLC star speed lies outside [S_L, S_R]")
def test_hllc_wave_ordering_near_isothermal() -> None:
    """The Roe/Batten estimates give S_L = 0.028 > S* = -0.058 here.

    The solver's branch order assumes S_L <= S* <= S_R. Here the original
    problem returns F_L, but its mirror image takes the S* > 0 branch and
    returns the left star flux instead of F_R.
    """
    gamma = 1.0001
    left = np.array([[6.3012414523876412e-03, 2.2554533918939241e00,
                      3.7425582754722519e-01, 1.7588966186266002e00,
                      1.0022593620554513e-03]])
    right = np.array([[1.0665248551225789e-01, 2.8171095188335729e00,
                       -3.7705963320765667e-01, -2.2343118077479396e00,
                       9.4773620897710242e-01]])
    flux = testing.hllc_flux(left, right, gamma, 0)
    mirrored = testing.hllc_flux(reflect(right, 0), reflect(left, 0), gamma, 0)
    expected = -flux
    expected[:, VX] *= -1.0
    np.testing.assert_allclose(mirrored, expected, rtol=1.0e-10)


@given(cell(), seeds, spreads, gammas)
def test_primitive_conserved_round_trip_is_admissible_and_accurate(
    base, seed, spread, gamma
) -> None:
    """Primitive -> conserved -> primitive is admissible and loses only roundoff.

    The pressure error grows with the ratio of kinetic to internal energy, so
    the tolerance does too. Above Mach ~100 the stock operator, which has no
    dual-energy update, does not promise admissibility.
    """
    states = scatter(base, seed, spread)
    recovered = testing.conserved_to_primitive(
        testing.primitive_to_conserved(states, gamma), gamma
    )
    kinetic_ratio = (
        0.5
        * states[:, DENSITY]
        * np.sum(states[:, VELOCITY] ** 2, axis=1)
        * (gamma - 1.0)
        / states[:, PRESSURE]
    )
    pressure_error = np.abs(recovered[:, PRESSURE] / states[:, PRESSURE] - 1.0)
    density_error = np.abs(recovered[:, DENSITY] / states[:, DENSITY] - 1.0)
    margin = np.minimum(
        64.0 * EPS * (1.0 + kinetic_ratio) - pressure_error,
        4.0 * EPS - density_error,
    )
    # An inadmissible result is reported as pressure -1 and fails both bounds.
    report_failure(margin, states, gamma=gamma)


def permute_velocity(rows: np.ndarray, order: tuple[int, int, int]) -> np.ndarray:
    permuted = rows.copy()
    permuted[:, VELOCITY] = rows[:, [VX + i for i in order]]
    return permuted


@given(
    cell(),
    cell(),
    seeds,
    spreads,
    gammas,
    st.permutations((0, 1, 2)),
)
def test_hydro_kernels_are_permutation_invariant(
    left, right, seed, spread, gamma, order
) -> None:
    """3-component velocity/momentum norms are bit-exact under axis permutations."""
    pair = scatter(np.stack([left, right]), seed, spread)
    left_states, right_states = pair[:, 0], pair[:, 1]

    conserved = testing.primitive_to_conserved(left_states, gamma)
    permuted_conserved = testing.primitive_to_conserved(
        permute_velocity(left_states, order), gamma
    )
    assert np.array_equal(
        permuted_conserved, permute_velocity(conserved, order), equal_nan=True
    )

    recovered = testing.conserved_to_primitive(conserved, gamma)
    permuted_recovered = testing.conserved_to_primitive(permuted_conserved, gamma)
    assert np.array_equal(
        permuted_recovered, permute_velocity(recovered, order), equal_nan=True
    )

    # Swapping transverse velocity components (vy, vz) preserves normal=0 HLLC flux bit-for-bit.
    transverse_swap = (0, 2, 1)
    flux_x = testing.hllc_flux(left_states, right_states, gamma, 0)
    flux_x_swapped = testing.hllc_flux(
        permute_velocity(left_states, transverse_swap),
        permute_velocity(right_states, transverse_swap),
        gamma,
        0,
    )
    assert np.array_equal(
        flux_x_swapped, permute_velocity(flux_x, transverse_swap), equal_nan=True
    )

    if testing.spacedim >= 2:
        xy_swap = (1, 0, 2)
        flux_y = testing.hllc_flux(
            permute_velocity(left_states, xy_swap),
            permute_velocity(right_states, xy_swap),
            gamma,
            1,
        )
        assert np.array_equal(
            flux_y, permute_velocity(flux_x, xy_swap), equal_nan=True
        )
