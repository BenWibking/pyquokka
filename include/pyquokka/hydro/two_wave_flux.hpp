// ABOUTME: Two-wave interface fluxes for any EOS: HLLE (the default) and LLF.
// ABOUTME: Both average the two physical fluxes and differ only in their weights.
#pragma once

// LLF follows Quokka's src/hydro/LLF.hpp; see material_llf.hpp. HLLE is not a
// port: Quokka has none at that commit. It follows Harten, Lax & van Leer (SIAM
// Rev. 25, 35, 1983) with the wave speeds of Einfeldt et al. (J. Comput. Phys.
// 92, 273, 1991).

#include <pyquokka/hydro/ideal_gas_hllc.hpp>

#include <AMReX_Algorithm.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>

namespace pyquokka::hydro {

// F = left F(l) + right F(r) - dissipation (r - l), for any conserved density
// and its flux. Because this is linear, a flux of mass and the energy it
// carries stay in proportion.
struct TwoWaveWeights {
  amrex::Real left = 0.5;
  amrex::Real right = 0.5;
  amrex::Real dissipation = 0.0;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  flux(amrex::Real flux_left, amrex::Real flux_right, amrex::Real state_left,
       amrex::Real state_right) const noexcept {
    return left * flux_left + right * flux_right -
           dissipation * (state_right - state_left);
  }
};

// Local Lax-Friedrichs (Rusanov): both waves move at the larger signal speed.
struct Llf {
  template <pyquokka::Axis Normal>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static TwoWaveWeights
  weights(PrimitiveState const &l, PrimitiveState const &r,
          amrex::Real /*gruneisen*/) noexcept {
    static_assert(static_cast<std::size_t>(Normal) < 3,
                  "Llf::weights needs a normal in {x, y, z}");
    amrex::Real const speed = amrex::max(
        std::abs(pyquokka::component_along<Normal>(l.velocity)) + l.sound_speed,
        std::abs(pyquokka::component_along<Normal>(r.velocity)) + r.sound_speed);
    return {0.5, 0.5, 0.5 * speed};
  }
};

// HLLE: the outermost of each state's own signal and the Roe average's.
//
// `gruneisen` is dP/d(rho e) at fixed density. The Roe-averaged sound speed is
//   c^2 = <c^2> + gruneisen / 2 * w_l w_r |u_r - u_l|^2,   w ~ sqrt(rho),
// which is exact for a stiffened gas and an approximation otherwise. The term
// in u_r - u_l is Einfeldt's, whose coefficient 1/2 is too small for
// gamma > 2, as in water.
//
// Guarantees
// - One stiffened gas: an isolated shock at rest gives exactly the physical
//   flux, so it is not smeared.
// - One stiffened gas, piecewise-constant data, forward Euler in 1D: a cell stays
//   in the EOS domain if dt / dx times the sum of the wave speeds entering it
//   from both faces is at most 1.
// - If every signal, the Roe average's included, moves one way, the flux is the
//   physical flux of the upstream state.
// Limitation: like LLF, it smears contacts and shear, even at rest.
struct Hlle {
  template <pyquokka::Axis Normal>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static TwoWaveWeights
  weights(PrimitiveState const &l, PrimitiveState const &r,
          amrex::Real gruneisen) noexcept {
    static_assert(static_cast<std::size_t>(Normal) < 3,
                  "Hlle::weights needs a normal in {x, y, z}");
    amrex::Real const root_left = std::sqrt(l.density);
    amrex::Real const root_right = std::sqrt(r.density);
    amrex::Real const share_left = root_left / (root_left + root_right);
    amrex::Real const share_right = root_right / (root_left + root_right);
    amrex::Real const u_left = pyquokka::component_along<Normal>(l.velocity);
    amrex::Real const u_right = pyquokka::component_along<Normal>(r.velocity);
    amrex::GpuArray<amrex::Real, 3> const jump{
        r.velocity[0] - l.velocity[0], r.velocity[1] - l.velocity[1],
        r.velocity[2] - l.velocity[2]};
    amrex::Real const roe_velocity = share_left * u_left + share_right * u_right;
    amrex::Real const roe_sound =
        std::sqrt(share_left * l.sound_speed * l.sound_speed +
                  share_right * r.sound_speed * r.sound_speed +
                  0.5 * gruneisen * share_left * share_right *
                      squared_norm(jump));
    amrex::Real const down = amrex::min(
        amrex::min(u_left - l.sound_speed, roe_velocity - roe_sound),
        amrex::Real(0.0));
    amrex::Real const up = amrex::max(
        amrex::max(u_right + r.sound_speed, roe_velocity + roe_sound),
        amrex::Real(0.0));
    // Never zero: roe_sound > 0, so the Roe signals cannot both be clipped.
    amrex::Real const width = up - down;
    return {up / width, -down / width, -up * (down / width)};
  }
};

template <pyquokka::Axis Normal>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE EulerFlux
two_wave_flux(TwoWaveWeights const &weights, PrimitiveState const &l,
              PrimitiveState const &r) noexcept {
  static_assert(static_cast<std::size_t>(Normal) < 3,
                "two_wave_flux needs a normal in {x, y, z}");
  EulerFlux const fl = physical_flux<Normal>(l);
  EulerFlux const fr = physical_flux<Normal>(r);
  EulerFlux result{};
  result.mass = weights.flux(fl.mass, fr.mass, l.density, r.density);
  for (int component = 0; component < 3; ++component) {
    result.momentum[component] = weights.flux(
        fl.momentum[component], fr.momentum[component],
        l.density * l.velocity[component], r.density * r.velocity[component]);
  }
  result.total_energy = weights.flux(fl.total_energy, fr.total_energy,
                                     l.total_energy, r.total_energy);
  return result;
}

} // namespace pyquokka::hydro
