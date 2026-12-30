// ABOUTME: Local Lax-Friedrichs (Rusanov) interface flux for any EOS.
// ABOUTME: Diffusive fallback for material hydro when HLLC is not wanted.
#pragma once

// LLF follows Quokka's src/hydro/LLF.hpp at commit 13fe55313475. Quokka is
// Copyright 2020 Benjamin Wibking and is distributed under the MIT License.
// Compared with Quokka's LLF.hpp, this implements the identical Euler Rusanov
// flux and omits Quokka's dual-energy internal-energy flux and passive-scalar
// loop (partial densities are advected via TwoWaveWeights::carried).

#include <pyquokka/hydro/ideal_gas_hllc.hpp>

#include <AMReX_Algorithm.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <cstddef>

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

  // Flux of a density carried with the gas, such as one material's.
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  carried(amrex::Real state_left, amrex::Real state_right,
          amrex::Real velocity_left, amrex::Real velocity_right) const noexcept {
    return flux(state_left * velocity_left, state_right * velocity_right,
                state_left, state_right);
  }

  template <pyquokka::Axis Normal>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE EulerFlux
  euler(PrimitiveState const &l, PrimitiveState const &r) const noexcept {
    static_assert(static_cast<std::size_t>(Normal) < 3,
                  "TwoWaveWeights::euler needs a normal in {x, y, z}");
    EulerFlux const fl = physical_flux<Normal>(l);
    EulerFlux const fr = physical_flux<Normal>(r);
    EulerFlux result{};
    result.mass = flux(fl.mass, fr.mass, l.density, r.density);
    for (int component = 0; component < 3; ++component) {
      result.momentum[component] = flux(
          fl.momentum[component], fr.momentum[component],
          l.density * l.velocity[component], r.density * r.velocity[component]);
    }
    result.total_energy = flux(fl.total_energy, fr.total_energy,
                               l.total_energy, r.total_energy);
    return result;
  }
};

// Local Lax-Friedrichs (Rusanov): both waves move at the larger signal speed.
//
// Guarantees
// - Consistent, symmetric under reflection, and linear in carried energy
//   offsets.
// - One stiffened gas, piecewise-constant data, forward Euler in 1D: a cell
//   stays in the EOS domain for dt (|u| + c) / dx <= 1.
// Limitation: smears shocks, contacts, and shear layers, even at rest.
struct Llf {
  template <pyquokka::Axis Normal>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static TwoWaveWeights
  fan(PrimitiveState const &l, PrimitiveState const &r,
      amrex::Real /*gruneisen*/) noexcept {
    static_assert(static_cast<std::size_t>(Normal) < 3,
                  "Llf::fan needs a normal in {x, y, z}");
    amrex::Real const speed = amrex::max(
        std::abs(pyquokka::component_along<Normal>(l.velocity)) + l.sound_speed,
        std::abs(pyquokka::component_along<Normal>(r.velocity)) + r.sound_speed);
    return {0.5, 0.5, 0.5 * speed};
  }
};

} // namespace pyquokka::hydro
