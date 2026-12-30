# ABOUTME: Property-based tests of the pressure-temperature equilibrium closure.
# ABOUTME: Mixtures are manufactured from (P, T, volume fractions), then recovered.
"""Property-based tests for ``include/pyquokka/hydro/material_mixture.hpp``.

A mixture is built from its answer: draw P, T and the volume fractions, and
compute partial densities and thermal energy from each material's own equations
of state. The closure must then return P and T. Trace materials go down to
1e-200 of the volume, and some are absent.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyquokka._backend import native_backend

from .test_hydro_properties import EPS, report_failure, seeds

testing = pytest.importorskip(f"pyquokka._testing_{native_backend().spacedim}d")

BATCH = 1024
material_counts = st.sampled_from([1, 2, 3, 5, 12])


class Mixture:
    """Rows of mixtures of the same materials at known pressure and temperature.

    ``excess`` is P plus the smallest stiffening pressure present, ``soft``. It
    is positive exactly in the EOS domain and is drawn directly, so states in
    strong tension are covered without cancellation.
    """

    def __init__(self, eos, fractions, excess, temperature):
        gamma, stiffening, heat = self.eos = tuple(np.asarray(p, float) for p in eos)
        self.excess, self.temperature = excess, temperature
        self.soft = np.where(fractions > 0.0, stiffening, np.inf).min(axis=1)
        self.stiffer = np.where(
            fractions > 0.0, stiffening - self.soft[:, None], 0.0
        )
        total = excess[:, None] + self.stiffer  # P + P_inf of each material
        # v_k = (gamma_k - 1) cv_k T / (P + P_inf_k), and rho_k = f_k / v_k.
        self.partial = fractions * total / ((gamma - 1.0) * heat * temperature[:, None])
        # rho_k (e_k - q_k) = f_k (P + gamma_k P_inf_k) / (gamma_k - 1).
        self.above = (
            fractions * (excess[:, None] + gamma * self.stiffer) / (gamma - 1.0)
        ).sum(axis=1)
        self.thermal = self.above + self.soft

    def solve(self, order=None):
        order = np.arange(len(self.eos[0])) if order is None else order
        return solve([p[order] for p in self.eos], self.partial[:, order], self.thermal)

    def conditioning(self) -> np.ndarray:
        """Relative error of ``excess`` and T per relative error of the input.

        Finite-difference free: d log(thermal - soft) / d log(excess) at fixed
        composition, from the partial derivatives of e and v.
        """
        gamma, _, heat = self.eos
        x = self.excess[:, None]
        share, rest = x / (x + self.stiffer), self.stiffer / (x + self.stiffer)
        capacity = self.partial * heat
        gas = capacity * (gamma - 1.0)
        near, cross, far = (
            (gas * w).sum(axis=1) for w in (share**2, share * rest, rest**2)
        )
        slope = near * capacity.sum(axis=1) + np.maximum(near * far - cross**2, 0.0)
        slope /= (capacity * (share + gamma * rest)).sum(axis=1)
        slope /= (gas * share).sum(axis=1)
        return (1.0 + self.soft / self.above) / slope + self.soft / self.excess


def solve(eos, partial, thermal):
    result = testing.mixture_state(
        np.ascontiguousarray(partial), thermal, [list(map(float, p)) for p in eos]
    )
    return result[:, 0], result[:, 1], result[:, 2], result[:, 3] == 1.0


@st.composite
def mixtures(draw) -> Mixture:
    count = draw(material_counts)
    trace_decades = draw(st.sampled_from([1.0, 30.0, 200.0]))
    rng = np.random.default_rng(draw(seeds))
    eos = (
        rng.choice([1.01, 1.4, 5.0 / 3.0, 2.0, 4.4], count),
        np.where(rng.random(count) < 0.3, 0.0, 10.0 ** rng.uniform(-6.0, 6.0, count)),
        10.0 ** rng.uniform(-3.0, 3.0, count),
    )
    fractions = 10.0 ** rng.uniform(-trace_decades, 0.0, (BATCH, count))
    fractions[rng.random((BATCH, count)) < 0.2] = 0.0
    empty = fractions.sum(axis=1) == 0.0
    fractions[empty, 0] = 1.0
    fractions /= fractions.sum(axis=1, keepdims=True)
    return Mixture(
        eos,
        fractions,
        10.0 ** rng.uniform(-6.0, 6.0, BATCH),
        10.0 ** rng.uniform(-3.0, 3.0, BATCH),
    )


@given(mixtures())
def test_closure_recovers_the_pressure_and_temperature(mixture) -> None:
    """Fails if any material is skipped or the volume constraint is dropped."""
    pressure, temperature, _, valid = mixture.solve()
    assert np.all(valid)
    noise = EPS * mixture.conditioning()
    error = np.maximum(
        np.abs(pressure + mixture.soft - mixture.excess) / mixture.excess,
        np.abs(temperature - mixture.temperature) / mixture.temperature,
    )
    rows = np.column_stack([mixture.partial, mixture.thermal])
    report_failure(64.0 - error / noise, rows, eos=mixture.eos)


@given(mixtures())
def test_sound_speed_satisfies_the_thermodynamic_identity(mixture) -> None:
    """1 / (rho c)^2 = -(v_P + T v_T^2 / cp) at fixed composition.

    This holds for any equilibrium mixture. Volume-averaging c^2, or freezing
    each material's temperature, breaks it.
    """
    gamma, _, heat = mixture.eos
    _, _, sound, valid = mixture.solve()
    assert np.all(valid)
    density = mixture.partial.sum(axis=1)
    share = mixture.partial / density[:, None]
    total = mixture.excess[:, None] + mixture.stiffer
    temperature = mixture.temperature
    volume = share * (gamma - 1.0) * heat * temperature[:, None] / total
    dv_dp = -(volume / total).sum(axis=1)
    dv_dt = volume.sum(axis=1) / temperature
    heat_at_pressure = (share * gamma * heat).sum(axis=1)
    compliance = -(dv_dp + temperature * dv_dt**2 / heat_at_pressure)
    # -v_P exceeds T v_T^2 / cp, but they can nearly cancel.
    cancellation = -dv_dp / compliance
    expected = volume.sum(axis=1) / np.sqrt(compliance)
    noise = EPS * (mixture.conditioning() + cancellation)
    error = np.abs(sound - expected) / expected
    rows = np.column_stack([mixture.partial, mixture.thermal])
    report_failure(64.0 - error / noise, rows, eos=mixture.eos)


@given(mixtures())
def test_gruneisen_parameter_is_the_pressure_derivative(mixture) -> None:
    """dP/du at fixed partial densities is -v_T / (v_P rho cv).

    The mass-weighted mean of gamma_k - 1 differs unless every P_inf is equal.
    """
    gamma, _, heat = mixture.eos
    got = testing.mixture_state(
        mixture.partial, mixture.thermal, [v.tolist() for v in mixture.eos]
    )[:, 4]
    density = mixture.partial.sum(axis=1)
    share = mixture.partial / density[:, None]
    total = mixture.excess[:, None] + mixture.stiffer
    temperature = mixture.temperature
    volume = share * (gamma - 1.0) * heat * temperature[:, None] / total
    compression = (volume / total).sum(axis=1)  # -v_P
    expansion = volume.sum(axis=1) / temperature
    at_pressure = (share * gamma * heat).sum(axis=1)
    at_volume = at_pressure - temperature * expansion**2 / compression
    expected = expansion / (compression * density * at_volume)
    noise = EPS * (mixture.conditioning() + at_pressure / at_volume)
    rows = np.column_stack([mixture.partial, mixture.thermal])
    report_failure(64.0 - np.abs(got - expected) / expected / noise, rows, eos=mixture.eos)


@given(mixtures())
def test_one_material_matches_the_stiffened_gas(mixture) -> None:
    """N = 1 is the EOS of the single-material operator."""
    gamma, stiffening, heat = (p[:1] for p in mixture.eos)
    density = mixture.partial.sum(axis=1)
    thermal = stiffening[0] + mixture.excess / (gamma[0] - 1.0)
    pressure, temperature, sound, valid = solve(
        (gamma, stiffening, heat), density[:, None], thermal
    )
    states = np.zeros((BATCH, 5))
    states[:, 0], states[:, 4] = density, thermal / density
    single = testing.stiffened_gas_state(states, (gamma[0], stiffening[0], 0.0))
    # Both lose the digits that cancel in thermal - P_inf.
    keep = valid & (single[:, 2] == 1.0)
    noise = EPS * (1.0 + stiffening[0] / mixture.excess) * gamma[0]
    assert np.all(keep | (noise > 1.0e-3))
    scale = mixture.excess + stiffening[0]
    assert np.all((np.abs(pressure - single[:, 0]) / scale / noise)[keep] < 16.0)
    assert np.all((np.abs(sound / single[:, 1] - 1.0) / noise)[keep] < 16.0)
    expected = mixture.excess / ((gamma[0] - 1.0) * density * heat[0])
    assert np.all((np.abs(temperature / expected - 1.0) / noise)[keep] < 16.0)


@given(mixtures(), seeds)
def test_order_and_splitting_do_not_matter(mixture, seed) -> None:
    """Materials are a set: permute them, or label parts of one separately."""
    rng = np.random.default_rng(seed)
    base = mixture.solve()
    count = len(mixture.eos[0])
    permuted = mixture.solve(rng.permutation(count))
    split = rng.integers(count)
    part = rng.random(BATCH) * mixture.partial[:, split]
    partial = np.column_stack([mixture.partial, part])
    partial[:, split] -= part
    divided = solve(
        [np.append(p, p[split]) for p in mixture.eos], partial, mixture.thermal
    )
    noise = EPS * mixture.conditioning()
    for other in (permuted, divided):
        assert np.all(other[3])
        error = np.maximum(
            np.abs(other[0] - base[0]) / mixture.excess,
            np.maximum(np.abs(other[1] / base[1] - 1.0), np.abs(other[2] / base[2] - 1.0)),
        )
        assert np.all(error < 64.0 * noise), (error / noise).max()


@given(mixtures())
def test_absent_materials_have_no_effect(mixture) -> None:
    """An absent material must not widen the EOS domain, even if it is softest."""
    eos = [np.append(p, extra) for p, extra in zip(mixture.eos, (1.1, 0.0, 1.0e3))]
    partial = np.column_stack([mixture.partial, np.zeros(BATCH)])
    for want, got in zip(mixture.solve(), solve(eos, partial, mixture.thermal)):
        np.testing.assert_array_equal(got, want)


@given(mixtures())
def test_states_outside_the_domain_are_reported(mixture) -> None:
    """At thermal <= the softest P_inf present there is no equilibrium."""
    assert not np.any(solve(mixture.eos, mixture.partial, mixture.soft)[3])
    assert not np.any(solve(mixture.eos, mixture.partial, 0.5 * mixture.soft)[3])
    for bad in (-1.0, np.nan, np.inf):
        partial = mixture.partial.copy()
        partial[:, -1] = bad
        assert not np.any(solve(mixture.eos, partial, mixture.thermal)[3])
        assert not np.any(
            solve(mixture.eos, mixture.partial, np.full(BATCH, bad))[3]
        )
    empty = np.zeros_like(mixture.partial)
    assert not np.any(solve(mixture.eos, empty, mixture.thermal)[3])


def test_newton_overshoot_is_bracketed() -> None:
    """A state whose Newton step from the first guess underflows to zero.

    An earlier version had no lower bound on the root and rejected this
    admissible state.
    """
    excess, stiffer = 2.0188044217479664e-06, 1.63370532
    gamma = np.array([2.0, 4.4, 4.4])
    capacity = np.array([6.41847752e-10, 2.47934138e-10, 1.58408864e-04])
    difference = np.array([0.0, 0.0, stiffer])
    numerator = (capacity * (excess + gamma * difference) / (excess + difference)).sum()
    denominator = (capacity * (gamma - 1.0) / (excess + difference)).sum()
    pressure, _, _, valid = solve(
        (gamma, difference, np.ones(3)),
        capacity[None, :],
        np.array([numerator / denominator]),
    )
    assert valid[0]
    assert pressure[0] == pytest.approx(excess, rel=1.0e-9)


def test_underflowed_root_below_dbl_min_is_rejected() -> None:
    """A trace soft material whose true root x* < DBL_MIN must not return valid.

    Regression test: clamping `low` to DBL_MIN and exiting on bracket collapse
    without checking the residual returned valid=True with ratio ~ 2.0 (2x
    energy error) and a sound speed off by 150 orders of magnitude.
    """
    eos = (np.array([1.4, 2.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0]))
    partial = np.array([[1.0e-312, 1.0]])
    thermal = np.array([1.0])
    _, _, _, valid = solve(eos, partial, thermal)
    assert not valid[0]


@pytest.mark.parametrize(
    ("density", "thermal"),
    [
        (1.0e-165, 1.0),
        (1.0e165, 1.0),
        (1.0e100, 1.0e160),
    ],
)
def test_extreme_binary64_scales_stay_valid_and_exact(
    density: float, thermal: float
) -> None:
    """Dimensionless ratio/slope/sound-speed formulas avoid squaring rho*cv or u.

    Regression test: unnormalized `(sums.near * present.heat) / (sums.n * sums.s)`
    and `(target + x) * x` overflowed or underflowed at 1e+/-154 even for N=1.
    """
    gamma = 1.4
    result = testing.mixture_state(
        np.array([[density]]),
        np.array([thermal]),
        [[gamma], [0.0], [1.0]],
    )
    pressure, temperature, sound, valid, gruneisen = result[0]
    assert valid == 1.0
    assert np.isclose(pressure, (gamma - 1.0) * thermal, rtol=1.0e-13, atol=0.0)
    assert np.isclose(temperature, thermal / density, rtol=1.0e-13, atol=0.0)
    assert np.isclose(
        sound,
        np.sqrt(gamma * (gamma - 1.0) * (thermal / density)),
        rtol=1.0e-13,
        atol=0.0,
    )
    assert np.isclose(gruneisen, gamma - 1.0, rtol=1.0e-13, atol=0.0)


def test_large_stiffening_pressure_does_not_overflow_share_and_rest() -> None:
    """When x + d > DBL_MAX, rescaling by max(x, d) keeps stiff materials in the sums.

    Regression test: unscaled `x / (x + d)` and `d / (x + d)` overflowed to 0.0
    and silently dropped the stiff material while returning valid=True.
    """
    gamma = np.array([1.4, 1.4])
    stiff = np.array([0.0, 1.5e308])
    cv = np.array([1.0, 1.0])
    partial = np.array([[1.0, 1.0]])
    thermal = np.array([1.0e308])

    result = testing.mixture_state(partial, thermal, [gamma, stiff, cv])
    pressure, temperature, sound, valid, gruneisen = result[0]
    assert valid == 1.0

    # Check the exact mixture energy identity with rescaled x / (x + d):
    # u = sum_k rho_k cv_k T (P + gamma_k Pi_k) / (P + Pi_k)
    #   and sum_k rho_k (gamma_k - 1) cv_k T / (P + Pi_k) = 1.
    x = float(pressure)
    assert x > 0.0
    shares = np.array(
        [1.0 / (1.0 + d / x) if x >= d else (x / d) / (1.0 + x / d) for d in stiff]
    )
    rests = np.array(
        [(d / x) / (1.0 + d / x) if x >= d else 1.0 / (1.0 + x / d) for d in stiff]
    )
    reconstructed_volume = float(np.sum(partial[0] * (gamma - 1.0) * cv * (temperature / x) * shares))
    reconstructed_thermal = float(np.sum(partial[0] * cv * temperature * (shares + gamma * rests)))
    assert np.isclose(reconstructed_volume, 1.0, rtol=1.0e-12, atol=0.0)
    assert np.isclose(reconstructed_thermal, thermal[0], rtol=1.0e-12, atol=0.0)
    # If material 1 were dropped, pressure would equal 0.4 * thermal = 4e307;
    # with material 1 included, pressure is strictly smaller.
    assert x < 0.35 * thermal[0]
    assert np.isfinite(sound) and sound > 0.0
    assert np.isfinite(gruneisen) and gruneisen > 0.0
