// ABOUTME: Pressure-temperature equilibrium closure for a mixture of stiffened gases.
// ABOUTME: The number of materials is set at run time; see ADR 0009.
#pragma once

// Not a port: Quokka has no multi-material closure at commit 13fe55313475.

#include <pyquokka/family.hpp>
#include <pyquokka/hydro/ideal_gas_hllc.hpp>

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <limits>

namespace pyquokka::hydro {

// The family of materials.
struct Materials {
  static constexpr char const *name = "materials";
};
using MaterialIndex = pyquokka::FamilyIndex<Materials>;

struct MixtureState {
  amrex::Real pressure = 0.0;
  amrex::Real temperature = 0.0;
  // Isentropic sound speed at fixed composition with P and T equilibrated.
  amrex::Real sound_speed = 0.0;
  // dP/du at fixed partial densities, with P and T equilibrated.
  amrex::Real gruneisen = 0.0;
  bool valid = false;
};

// Stiffened gases sharing one pressure P and temperature T. With
// Pi_k = stiffening pressure, each material obeys
//   v_k = (gamma_k - 1) cv_k T / (P + Pi_k)          specific volume
//   e_k = q_k + cv_k T (P + gamma_k Pi_k) / (P + Pi_k)
// and the mixture satisfies sum rho_k v_k = 1, sum rho_k (e_k - q_k) = u,
// where rho_k is the partial density (mass of k per total volume) and u the
// thermal energy per total volume, which excludes every q_k.
//
// Let Pi be the smallest Pi_k among materials present (rho_k > 0),
// d_k = Pi_k - Pi >= 0 and x = P + Pi > 0. Eliminating T leaves one equation,
//   H(x) = N(x) / S(x) = u - Pi,
//   N = sum rho_k cv_k (x + gamma_k d_k) / (x + d_k),
//   S = sum rho_k cv_k (gamma_k - 1) / (x + d_k),
// in which every term is positive. H increases from 0 to infinity, so a
// solution exists and is unique exactly when u > Pi. That is the EOS domain.
//
// Guarantees: the root is bracketed and found to roundoff, or `valid` is false.
// For one material, or equal Pi_k, it is found without iterating.
// Materials with rho_k = 0 have no effect.
// Limitations: stiffened gases only; a material present only as a trace still
// lowers Pi if it is softer than the rest.
struct StiffenedGasMixture {
  pyquokka::FamilyValues<Materials> gamma;
  pyquokka::FamilyValues<Materials> stiffening_pressure;
  pyquokka::FamilyValues<Materials> specific_heat;

  // `partial_density` maps a MaterialIndex to that material's partial density.
  template <typename PartialDensity>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE MixtureState
  from_thermal_energy(PartialDensity const &partial_density,
                      amrex::Real thermal_energy) const noexcept {
    struct Present {
      amrex::Real density = 0.0;
      amrex::Real heat = 0.0;     // sum rho_k cv_k
      amrex::Real gas = 0.0;      // sum rho_k cv_k (gamma_k - 1)
      amrex::Real softest = std::numeric_limits<amrex::Real>::infinity();
      amrex::Real gamma_max = 0.0;
      bool admissible = true;
      AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Present &
      operator+=(Present const &other) noexcept {
        density += other.density;
        heat += other.heat;
        gas += other.gas;
        softest = amrex::min(softest, other.softest);
        gamma_max = amrex::max(gamma_max, other.gamma_max);
        admissible = admissible && other.admissible;
        return *this;
      }
    };
    struct Sums {
      amrex::Real n = 0.0, s = 0.0, near = 0.0, cross = 0.0, far = 0.0;
      AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Sums &
      operator+=(Sums const &other) noexcept {
        n += other.n;
        s += other.s;
        near += other.near;
        cross += other.cross;
        far += other.far;
        return *this;
      }
    };

    MixtureState result{};
    auto const materials = members_;
    auto const present = pyquokka::fold_family<Present>(
        materials, [&](MaterialIndex k) noexcept {
          Present term{};
          amrex::Real const rho = partial_density(k);
          if (!(rho >= 0.0) || !std::isfinite(rho)) {
            term.admissible = false;
          } else if (rho > 0.0) {
            term.density = rho;
            term.heat = rho * specific_heat[k];
            term.gas = term.heat * (gamma[k] - 1.0);
            term.softest = stiffening_pressure[k];
            term.gamma_max = gamma[k];
          }
          return term;
        });
    amrex::Real const target = thermal_energy - present.softest;
    if (!present.admissible || !(present.density > 0.0) ||
        !(present.heat > 0.0) || !std::isfinite(present.heat) ||
        !(present.gas > 0.0) || !std::isfinite(present.gas) ||
        !(target > 0.0) || !std::isfinite(target)) {
      return result;
    }

    // N, x S and the sums that give d log H / d log x. Scaling S by x keeps
    // every term bounded as x tends to zero.
    auto const sums_at = [&](amrex::Real x) noexcept {
      return pyquokka::fold_family<Sums>(
          materials, [&](MaterialIndex k) noexcept {
            Sums term{};
            amrex::Real const rho = partial_density(k);
            if (rho > 0.0) {
              amrex::Real const heat = rho * specific_heat[k];
              amrex::Real const d = stiffening_pressure[k] - present.softest;
              // Scale by max(x, d) so x + d cannot overflow to +inf when both
              // approach DBL_MAX.
              amrex::Real share = 0.0;
              amrex::Real rest = 0.0;
              if (x >= d) {
                amrex::Real const r = d / x;
                share = amrex::Real(1.0) / (amrex::Real(1.0) + r);
                rest = r * share;
              } else {
                amrex::Real const r = x / d;
                rest = amrex::Real(1.0) / (amrex::Real(1.0) + r);
                share = r * rest;
              }
              term.n = heat * (share + gamma[k] * rest);
              amrex::Real const gas = heat * (gamma[k] - 1.0);
              term.s = gas * share;
              term.near = gas * share * share;
              term.cross = gas * share * rest;
              term.far = gas * rest * rest;
            }
            return term;
          });
    };

    // Bracket the root. H(x) >= x / (gamma_max - 1) bounds it above. Below,
    // N <= gamma_max sum rho_k cv_k, and x S is at least the contribution of
    // the softest materials, which does not depend on x.
    auto const softest_gas = pyquokka::fold_family<Sums>(
        materials, [&](MaterialIndex k) noexcept {
          Sums term{};
          amrex::Real const rho = partial_density(k);
          if (rho > 0.0 && stiffening_pressure[k] == present.softest) {
            term.s = rho * specific_heat[k] * (gamma[k] - 1.0);
          }
          return term;
        });
    amrex::Real high = target * (present.gamma_max - 1.0);
    // The smallest normal number only matters for traces near underflow.
    amrex::Real low = amrex::max(
        target * (softest_gas.s / (present.gamma_max * present.heat)),
        std::numeric_limits<amrex::Real>::min());
    if (!(high > 0.0) || !std::isfinite(high) || !(low <= high)) {
      return result;
    }
    // Exact when all d_k vanish.
    amrex::Real x =
        amrex::Clamp(target * (present.gas / present.heat), low, high);
    constexpr amrex::Real tolerance =
        8.0 * std::numeric_limits<amrex::Real>::epsilon();
    constexpr amrex::Real bracket_residual_limit = 64.0 * tolerance;
    constexpr int maximum_iterations = 200;
    for (int iteration = 0; iteration < maximum_iterations; ++iteration) {
      Sums const sums = sums_at(x);
      if (!(sums.n > 0.0) || !std::isfinite(sums.n) || !(sums.s > 0.0) ||
          !std::isfinite(sums.s)) {
        return result;
      }
      // Keep every factor dimensionless so extreme rho * cv or target scales do
      // not overflow or underflow intermediate products.
      amrex::Real const ratio = (x / target) * (sums.n / sums.s);
      // d log H / d log x, which lies in (0, 1]. This form is a sum of two
      // non-negative terms (the second by the Cauchy-Schwarz inequality), so
      // it stays accurate when only a trace of the softest material is present.
      amrex::Real const near_s = sums.near / sums.s;
      amrex::Real const far_n = sums.far / sums.n;
      amrex::Real const cross_s = sums.cross / sums.s;
      amrex::Real const cross_n = sums.cross / sums.n;
      amrex::Real const spread =
          amrex::max(near_s * far_n - cross_s * cross_n, amrex::Real(0.0));
      amrex::Real const slope = near_s * (present.heat / sums.n) + spread;
      if (!(ratio > 0.0) || !std::isfinite(ratio) || !(slope > 0.0) ||
          !std::isfinite(slope)) {
        return result;
      }
      bool const residual_converged = std::abs(ratio - 1.0) <= tolerance;
      bool const bracket_collapsed = high - low <= tolerance * high;
      if (residual_converged || bracket_collapsed) {
        // Reject a collapsed bracket whose residual is still large (for
        // example when the true root underflowed below DBL_MIN).
        if (!residual_converged &&
            std::abs(ratio - 1.0) > bracket_residual_limit) {
          return result;
        }
        result.pressure = x - present.softest;
        result.temperature = x / sums.s;
        result.gruneisen = (x / target) / slope;
        amrex::Real const enthalpy =
            (target / present.density) + (x / present.density);
        result.sound_speed = std::sqrt(result.gruneisen * enthalpy);
        result.valid = std::isfinite(result.pressure) &&
                       std::isfinite(result.temperature) &&
                       std::isfinite(result.gruneisen) &&
                       std::isfinite(result.sound_speed) &&
                       result.temperature > 0.0 && result.gruneisen > 0.0 &&
                       result.sound_speed > 0.0;
        return result;
      }
      if (ratio > 1.0) {
        high = x;
      } else {
        low = x;
      }
      // Newton's method in log x, or bisection in log x if that leaves the
      // bracket.
      amrex::Real next = x * std::exp(-std::log(ratio) / slope);
      if (!(next > low && next < high)) {
        next = std::sqrt(low) * std::sqrt(high);
      }
      x = next;
    }
    return result;
  }

  StiffenedGasMixture(
      pyquokka::FamilyValues<Materials> gamma_values,
      pyquokka::FamilyValues<Materials> stiffening_values,
      pyquokka::FamilyValues<Materials> heat_values)
      : gamma(gamma_values), stiffening_pressure(stiffening_values),
        specific_heat(heat_values), members_(gamma_values.members()) {}

private:
  pyquokka::Family<Materials> members_;
};

} // namespace pyquokka::hydro
