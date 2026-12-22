// ABOUTME: HLLC interface flux for any EOS, which keeps contacts and shear sharp.
// ABOUTME: Shares its outer wave speeds with HLLE.
#pragma once

// Standard HLLC: Toro, Spruce & Speares (Shock Waves 4, 25, 1994), in the form
// of Batten et al. (SIAM J. Sci. Comput. 18, 1553, 1997). Compared with Quokka's
// src/hydro/HLLC.hpp at commit 13fe55313475 it omits
// - the EOS derivatives at fixed pressure used in the Roe average,
// - the extra wave speed in compressions (Rider 1999),
// - the low-Mach pressure correction and the shock sensor that blends toward HLL
//   (Minoshima & Miyoshi 2021).

#include <pyquokka/hydro/ideal_gas_hllc.hpp>
#include <pyquokka/hydro/two_wave_flux.hpp>

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace pyquokka::hydro {

// The state at the interface: one of the two inputs, compressed by an outer wave
// or unchanged. It moves at `velocity`, so that is what carries mass.
struct HllcFan {
  bool from_left = true;
  amrex::Real compression = 1.0; // density relative to the input state
  amrex::Real velocity = 0.0;    // normal
  amrex::Real pressure = 0.0;
  amrex::Real work = 0.0; // energy density gained besides the compression

  // Flux of a density carried with the gas, such as one material's.
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  carried(amrex::Real left, amrex::Real right, amrex::Real /*velocity_left*/,
          amrex::Real /*velocity_right*/) const noexcept {
    return (from_left ? left : right) * compression * velocity;
  }

  template <pyquokka::Axis Normal>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE EulerFlux
  euler(PrimitiveState const &l, PrimitiveState const &r) const noexcept {
    static_assert(static_cast<std::size_t>(Normal) < 3,
                  "HllcFan::euler needs a normal in {x, y, z}");
    constexpr int normal = static_cast<int>(Normal);
    PrimitiveState const &state = from_left ? l : r;
    EulerFlux result{};
    result.mass = state.density * compression * velocity;
    for (int component = 0; component < 3; ++component) {
      result.momentum[component] =
          component == normal ? result.mass * velocity + pressure
                              : result.mass * state.velocity[component];
    }
    result.total_energy =
        velocity * (state.total_energy * compression + work + pressure);
    return result;
  }
};

// HLLC with the signal speeds of HLLE. The middle wave moves at the velocity of
// the HLL average, which needs only pressures, densities and velocities.
//
// Guarantees
// - Any EOS: an isolated contact or shear layer gives the physical flux of its
//   upwind side. At rest with equal binary64 pressures this holds to the last
//   bit: the flux is the pressure and exact zeros.
// - Mass of every material is upwinded with one velocity.
// - The guarantees of HLLE for one stiffened gas: stationary shocks, upwinding,
//   and first-order admissibility under the same timestep condition.
// Limitations: less dissipative than HLLE, so a second-order update is more
// likely to leave the EOS domain. Strong shocks along the grid can grow
// carbuncles in 2D, and nothing here detects them.
struct Hllc {
  template <pyquokka::Axis Normal>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static HllcFan
  fan(PrimitiveState const &l, PrimitiveState const &r,
      amrex::Real gruneisen) noexcept {
    static_assert(static_cast<std::size_t>(Normal) < 3,
                  "Hllc::fan needs a normal in {x, y, z}");
    SignalSpeeds const signal = signal_speeds<Normal>(l, r, gruneisen);
    amrex::Real const u_left = pyquokka::component_along<Normal>(l.velocity);
    amrex::Real const u_right = pyquokka::component_along<Normal>(r.velocity);
    if (signal.down >= 0.0) {
      return {true, 1.0, u_left, l.pressure, 0.0};
    }
    if (signal.up <= 0.0) {
      return {false, 1.0, u_right, r.pressure, 0.0};
    }
    // Mass per area and time swept up by each outer wave; both are positive.
    amrex::Real const swept_left = l.density * (u_left - signal.down);
    amrex::Real const swept_right = r.density * (signal.up - u_right);
    // Subtract the pressures first. In cold stiff matter each is far larger than
    // the momentum terms, which would otherwise be lost to rounding.
    amrex::Real const middle = (swept_left * u_left + swept_right * u_right +
                                (l.pressure - r.pressure)) /
                               (swept_left + swept_right);

    bool const from_left = middle >= 0.0;
    PrimitiveState const &state = from_left ? l : r;
    amrex::Real const velocity =
        pyquokka::component_along<Normal>(state.velocity);
    amrex::Real const outer = from_left ? signal.down : signal.up;
    amrex::Real const pressure =
        state.pressure +
        state.density * (outer - velocity) * (middle - velocity);
    return {from_left, (outer - velocity) / (outer - middle), middle, pressure,
            (pressure * middle - state.pressure * velocity) / (outer - middle)};
  }
};

} // namespace pyquokka::hydro
