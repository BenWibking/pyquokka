// ABOUTME: Pointwise constant-gravity momentum and kinetic-energy source rates.
// ABOUTME: Host- and device-callable so property tests exercise the exact kernel math.
#pragma once

#include <AMReX_Array.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace pyquokka::hydro {

struct GravitySourceRate {
  amrex::GpuArray<amrex::Real, 3> momentum{};
  amrex::Real total_energy = 0.0;
};

// Constant-acceleration split source rate over interval `dt` (positive or
// negative):
//   momentum_rate = rho * g
//   energy_rate   = g . (p + 0.5 * dt * rho * g)
//
// Applying U' = U + dt * rate gives:
//   p' = p + dt * rho * g
//   E' = E + (|p'|^2 - |p|^2) / (2 * rho)
// without dividing by rho or subtracting two large kinetic energies.
//
// Guarantees:
// - Internal energy E - |p|^2 / (2 * rho) is invariant to roundoff for any
//   finite (rho > 0, p, g, dt), including negative dt.
// - Applying +dt then -dt is exact-reversible to roundoff.
// - Negating (p, g) negates momentum_rate and preserves energy_rate.
// - Permuting axes of (p, g) permutes momentum_rate identically and preserves
//   energy_rate.
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE GravitySourceRate
constant_gravity_rate(amrex::Real density,
                      amrex::GpuArray<amrex::Real, 3> const &momentum,
                      amrex::GpuArray<amrex::Real, 3> const &acceleration,
                      amrex::Real dt) noexcept {
  amrex::Real const half_dt = 0.5 * dt;
  amrex::GpuArray<amrex::Real, 3> const force{
      density * acceleration[0],
      density * acceleration[1],
      density * acceleration[2],
  };
  amrex::Real const power =
      acceleration[0] * (momentum[0] + half_dt * force[0]) +
      acceleration[1] * (momentum[1] + half_dt * force[1]) +
      acceleration[2] * (momentum[2] + half_dt * force[2]);
  return GravitySourceRate{force, power};
}

} // namespace pyquokka::hydro
