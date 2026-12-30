// ABOUTME: HLLC interface flux for any EOS, which keeps contacts and shear sharp.
// ABOUTME: Uses Einfeldt/Roe outer wave speeds that need only dP/d(rho e).
#pragma once

// Standard HLLC: Toro, Spruce & Speares (Shock Waves 4, 25, 1994), in the form
// of Batten et al. (SIAM J. Sci. Comput. 18, 1553, 1997), with outer wave
// speeds following Einfeldt et al. (J. Comput. Phys. 92, 273, 1991). Compared
// with Quokka's src/hydro/HLLC.hpp at commit 13fe55313475 it omits
// - the EOS derivatives at fixed pressure used in the Roe average,
// - the extra wave speed in compressions (Rider 1999),
// - the low-Mach pressure correction and the shock sensor that blends toward HLL
//   (Minoshima & Miyoshi 2021).

#include <pyquokka/hydro/ideal_gas_hllc.hpp>

#include <AMReX_Algorithm.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <cstddef>
#include <limits>

namespace pyquokka::hydro {

struct SignalSpeeds {
  amrex::Real down = 0.0;
  amrex::Real up = 0.0;
};

// Evaluates w_l * v_l + w_r * v_r with a canonical operand order so FMA
// contraction cannot break reflection symmetry when (l, r) swap.
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
symmetric_weighted_sum(amrex::Real w_l, amrex::Real v_l, amrex::Real w_r,
                       amrex::Real v_r) noexcept {
  if (w_l == w_r) {
    return w_l * (v_l + v_r);
  }
  return w_l < w_r ? (w_l * v_l + w_r * v_r) : (w_r * v_r + w_l * v_l);
}

// Outer wave speeds of HLLC: the outermost of the Roe average's signal and each
// side's Rankine-Hugoniot pressure-jump shock speed. down < up always, because
// roe_sound > 0.
//
// `gruneisen` is dP/d(rho e) at fixed density. The Roe-averaged sound speed is
//   c^2 = <c^2> + gruneisen / 2 * w_l w_r |u_r - u_l|^2,   w ~ sqrt(rho),
// which is exact for a stiffened gas and an approximation otherwise. The term
// in u_r - u_l is Einfeldt's, whose coefficient 1/2 is too small for
// gamma > 2, as in water.
//
// Each side also bounds the shock speed driven by a positive pressure jump into
// that side:
//   c_shock^2 = c^2 + (1 + gruneisen / 2) * max(P_other - P, 0) / rho,
// and bounds S_L <= u_r, S_R >= u_l. Together these guarantee S_L < S_* < S_R
// unconditionally across arbitrary stiffening pressures and converging
// collisions (including near gamma = 1), vanish for equal pressures (preserving
// contacts bit for bit), and preserve exact stationary stiffened-gas shocks.
template <pyquokka::Axis Normal>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE SignalSpeeds
signal_speeds(PrimitiveState const &l, PrimitiveState const &r,
              amrex::Real gruneisen) noexcept {
  static_assert(static_cast<std::size_t>(Normal) < 3,
                "signal_speeds needs a normal in {x, y, z}");
  amrex::Real const root_left = std::sqrt(l.density);
  amrex::Real const root_right = std::sqrt(r.density);
  amrex::Real const share_left = root_left / (root_left + root_right);
  amrex::Real const share_right = root_right / (root_left + root_right);
  amrex::Real const u_left = pyquokka::component_along<Normal>(l.velocity);
  amrex::Real const u_right = pyquokka::component_along<Normal>(r.velocity);
  amrex::GpuArray<amrex::Real, 3> const jump{
      r.velocity[0] - l.velocity[0], r.velocity[1] - l.velocity[1],
      r.velocity[2] - l.velocity[2]};
  amrex::Real const roe_velocity =
      symmetric_weighted_sum(share_left, u_left, share_right, u_right);
  amrex::Real const c2_avg = symmetric_weighted_sum(
      share_left, l.sound_speed * l.sound_speed, share_right,
      r.sound_speed * r.sound_speed);
  amrex::Real const roe_sound =
      std::sqrt(c2_avg + 0.5 * gruneisen * (share_left * share_right) *
                             squared_norm(jump));
  amrex::Real const shock_factor = 1.0 + 0.5 * gruneisen;
  amrex::Real const left_shock = std::sqrt(
      l.sound_speed * l.sound_speed +
      shock_factor * amrex::max(r.pressure - l.pressure, amrex::Real(0.0)) /
          l.density);
  amrex::Real const right_shock = std::sqrt(
      r.sound_speed * r.sound_speed +
      shock_factor * amrex::max(l.pressure - r.pressure, amrex::Real(0.0)) /
          r.density);
  return {amrex::min(amrex::min(u_left - left_shock, roe_velocity - roe_sound),
                     u_right),
          amrex::max(amrex::max(u_right + right_shock, roe_velocity + roe_sound),
                     u_left)};
}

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

// HLLC with Einfeldt/Roe outer wave speeds. The middle wave moves at the
// velocity of the HLL average, which needs only pressures, densities and
// velocities.
//
// Guarantees
// - Any EOS: an isolated contact or shear layer gives the physical flux of its
//   upwind side. At rest with equal binary64 pressures this holds to the last
//   bit: the flux is the pressure and exact zeros.
// - Mass of every material is upwinded with one velocity.
// - One stiffened gas: stationary shocks give the exact physical flux; supersonic
//   flows upwind cleanly; piecewise-constant forward Euler in 1D stays in the EOS
//   domain if dt / dx times the sum of incoming wave speeds is at most 1.
// Limitations: less dissipative than LLF, so a second-order update is more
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
    amrex::Real const denominator = swept_left + swept_right;
    if (!(denominator > 0.0) || !std::isfinite(denominator)) {
      amrex::Real const nan = std::numeric_limits<amrex::Real>::quiet_NaN();
      return {true, nan, nan, nan, nan};
    }
    // Subtract the pressures first. In cold stiff matter each is far larger than
    // the momentum terms, which would otherwise be lost to rounding.
    amrex::Real const middle =
        (symmetric_weighted_sum(swept_left, u_left, swept_right, u_right) +
         (l.pressure - r.pressure)) /
        denominator;

    bool const from_left = middle >= 0.0;
    PrimitiveState const &state = from_left ? l : r;
    amrex::Real const velocity =
        pyquokka::component_along<Normal>(state.velocity);
    amrex::Real const outer = from_left ? signal.down : signal.up;
    amrex::Real const pressure =
        state.pressure +
        state.density * (outer - velocity) * (middle - velocity);
    amrex::Real const wave_gap = outer - middle;
    if (wave_gap == 0.0 || !std::isfinite(wave_gap)) {
      amrex::Real const nan = std::numeric_limits<amrex::Real>::quiet_NaN();
      return {from_left, nan, nan, nan, nan};
    }
    return {from_left, (outer - velocity) / wave_gap, middle, pressure,
            (pressure * middle - state.pressure * velocity) / wave_gap};
  }
};

} // namespace pyquokka::hydro
