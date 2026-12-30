#pragma once

// This ideal-gas Euler kernel is derived from Quokka's HydroSystem and HLLC
// solver at commit e2ab9becc8df. Quokka is Copyright 2020 Benjamin Wibking
// and is distributed under the MIT License.

#include <AMReX_Array.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <pyquokka/source/v1/quantity.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace pyquokka::hydro {

struct ConservedState {
  amrex::Real density = 0.0;
  amrex::GpuArray<amrex::Real, 3> momentum{};
  amrex::Real total_energy = 0.0;
};

struct PrimitiveState {
  amrex::Real density = 0.0;
  amrex::GpuArray<amrex::Real, 3> velocity{};
  amrex::Real pressure = 0.0;
  amrex::Real sound_speed = 0.0;
  amrex::Real total_energy = 0.0;
};

struct EulerFlux {
  amrex::Real mass = 0.0;
  amrex::GpuArray<amrex::Real, 3> momentum{};
  amrex::Real total_energy = 0.0;
};

enum class SlopeLimiter { minmod, sweby, mc };

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
squared_norm(amrex::GpuArray<amrex::Real, 3> const &vector) noexcept {
  // Sort component squares before summing so the 3-way norm is invariant under
  // any axis permutation and avoids asymmetric FMA contraction of a*a + b*b.
  amrex::Real a = vector[0] * vector[0];
  amrex::Real b = vector[1] * vector[1];
  amrex::Real c = vector[2] * vector[2];
  auto order = [](amrex::Real &first, amrex::Real &second) noexcept {
    if (first > second) {
      amrex::Real const tmp = first;
      first = second;
      second = tmp;
    }
  };
  order(a, b);
  order(b, c);
  order(a, b);
  return (a + b) + c;
}

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
valid_gamma(amrex::Real gamma) noexcept {
  return std::isfinite(gamma) && gamma > 1.0;
}

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE PrimitiveState
conserved_to_primitive(ConservedState const &state,
                       amrex::Real gamma) noexcept {
  PrimitiveState result{};
  result.density = state.density;
  result.total_energy = state.total_energy;
  if (!valid_gamma(gamma) || !(state.density > 0.0) ||
      !std::isfinite(state.total_energy)) {
    result.pressure = -1.0;
    return result;
  }
  for (int component = 0; component < 3; ++component) {
    result.velocity[component] = state.momentum[component] / state.density;
  }
  amrex::Real const momentum_squared = squared_norm(state.momentum);
  amrex::Real const internal_energy =
      state.total_energy - 0.5 * momentum_squared / state.density;
  result.pressure = (gamma - 1.0) * internal_energy;
  if (!(result.pressure > 0.0) || !std::isfinite(result.pressure)) {
    result.pressure = -1.0;
    return result;
  }
  result.sound_speed = std::sqrt(gamma * result.pressure / result.density);
  return result;
}

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
valid(PrimitiveState const &state) noexcept {
  return state.density > 0.0 && state.pressure > 0.0 &&
         state.sound_speed > 0.0 && std::isfinite(state.density) &&
         std::isfinite(state.pressure) && std::isfinite(state.sound_speed) &&
         std::isfinite(state.total_energy);
}

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int
sign(amrex::Real value) noexcept {
  return (0.0 < value) - (value < 0.0);
}

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
minmod(amrex::Real first, amrex::Real second,
       amrex::Real third) noexcept {
  if (sign(first) == sign(second) && sign(first) == sign(third)) {
    return static_cast<amrex::Real>(sign(first)) *
           amrex::min(amrex::min(std::abs(first), std::abs(second)),
                      std::abs(third));
  }
  return 0.0;
}

// This is Quokka's PLM slope family: sigma=1 is minmod, sigma=1.5 is the
// default Sweby limiter, and sigma=2 is monotonized central (MC).
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
plm_slope(amrex::Real forward, amrex::Real backward,
          SlopeLimiter limiter = SlopeLimiter::sweby) noexcept {
  if (!std::isfinite(forward) || !std::isfinite(backward)) {
    return std::numeric_limits<amrex::Real>::quiet_NaN();
  }
  amrex::Real sigma = 1.5;
  if (limiter == SlopeLimiter::minmod) {
    sigma = 1.0;
  } else if (limiter == SlopeLimiter::mc) {
    sigma = 2.0;
  }
  return minmod(sigma * forward, 0.5 * (forward + backward),
                sigma * backward);
}

// Reconstruct a primitive state from a cell center to either face. A side of
// -1 selects the lower face and +1 the upper face. As in Quokka, density,
// velocity, and pressure are reconstructed; total energy and sound speed are
// then derived consistently from the reconstructed gamma-law state.
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE PrimitiveState
reconstruct_plm(PrimitiveState const &minus, PrimitiveState const &center,
                PrimitiveState const &plus, int side, amrex::Real gamma,
                SlopeLimiter limiter = SlopeLimiter::sweby) noexcept {
  PrimitiveState result{};
  amrex::Real const factor = 0.5 * static_cast<amrex::Real>(side);
  result.density =
      center.density +
      factor * plm_slope(plus.density - center.density,
                         center.density - minus.density, limiter);
  result.pressure =
      center.pressure +
      factor * plm_slope(plus.pressure - center.pressure,
                         center.pressure - minus.pressure, limiter);
  for (int component = 0; component < 3; ++component) {
    result.velocity[component] =
        center.velocity[component] +
        factor *
            plm_slope(plus.velocity[component] - center.velocity[component],
                      center.velocity[component] - minus.velocity[component],
                      limiter);
  }
  amrex::Real const velocity_squared = squared_norm(result.velocity);
  if (!valid_gamma(gamma) || !(result.density > 0.0) ||
      !(result.pressure > 0.0)) {
    result.pressure = -1.0;
    return result;
  }
  result.sound_speed =
      std::sqrt(gamma * result.pressure / result.density);
  result.total_energy = result.pressure / (gamma - 1.0) +
                        0.5 * result.density * velocity_squared;
  return result;
}

// Flux through a face whose normal points along axis Normal.
template <pyquokka::Axis Normal>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE EulerFlux
physical_flux(PrimitiveState const &state) noexcept {
  static_assert(static_cast<std::size_t>(Normal) < 3,
                "physical_flux needs a normal in {x, y, z}");
  constexpr int normal = static_cast<int>(Normal);
  EulerFlux result{};
  amrex::Real const velocity_normal = component_along<Normal>(state.velocity);
  result.mass = state.density * velocity_normal;
  for (int component = 0; component < 3; ++component) {
    result.momentum[component] = result.mass * state.velocity[component] +
                                 (component == normal ? state.pressure : 0.0);
  }
  result.total_energy = velocity_normal * (state.total_energy + state.pressure);
  return result;
}

// HLLC follows the Quokka solver's Roe/Batten wave-speed estimates, nonlinear
// compression correction, and low-Mach pressure correction. The
// multidimensional carbuncle sensor remains intentionally deferred.
template <pyquokka::Axis Normal>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE EulerFlux
hllc_flux(PrimitiveState const &left, PrimitiveState const &right,
          amrex::Real gamma) noexcept {
  static_assert(static_cast<std::size_t>(Normal) < AMREX_SPACEDIM,
                "hllc_flux needs a normal along a simulated axis");
  constexpr int normal = static_cast<int>(Normal);
  EulerFlux invalid_flux{};
  amrex::Real const nan = std::numeric_limits<amrex::Real>::quiet_NaN();
  invalid_flux.mass = nan;
  invalid_flux.total_energy = nan;
  invalid_flux.momentum = {nan, nan, nan};
  if (!valid_gamma(gamma) || !valid(left) || !valid(right)) {
    return invalid_flux;
  }
  amrex::Real const normal_left = component_along<Normal>(left.velocity);
  amrex::Real const normal_right = component_along<Normal>(right.velocity);

  amrex::Real const weight_left = std::sqrt(left.density);
  amrex::Real const weight_right = std::sqrt(right.density);
  amrex::Real const inverse_weight = 1.0 / (weight_left + weight_right);
  amrex::GpuArray<amrex::Real, 3> roe_velocity{};
  for (int component = 0; component < 3; ++component) {
    roe_velocity[component] = (weight_left * left.velocity[component] +
                               weight_right * right.velocity[component]) *
                              inverse_weight;
  }
  amrex::Real const roe_normal = component_along<Normal>(roe_velocity);
  amrex::Real const roe_speed_squared = squared_norm(roe_velocity);
  amrex::Real const enthalpy_left =
      (left.total_energy + left.pressure) / left.density;
  amrex::Real const enthalpy_right =
      (right.total_energy + right.pressure) / right.density;
  amrex::Real const roe_enthalpy =
      (weight_left * enthalpy_left + weight_right * enthalpy_right) *
      inverse_weight;
  amrex::Real const roe_sound_squared =
      (gamma - 1.0) * (roe_enthalpy - 0.5 * roe_speed_squared);
  amrex::Real const roe_sound =
      roe_sound_squared > 0.0 ? std::sqrt(roe_sound_squared)
                              : 0.5 * (left.sound_speed + right.sound_speed);

  amrex::Real const compression =
      amrex::max(normal_left - normal_right, 0.0);
  amrex::Real const fundamental_derivative = 0.5 * (gamma + 1.0);
  amrex::Real const nonlinear_correction =
      0.5 * fundamental_derivative * compression;
  amrex::Real const speed_left = amrex::min(
      normal_left - (left.sound_speed + nonlinear_correction),
      roe_normal - (roe_sound + nonlinear_correction));
  amrex::Real const speed_right = amrex::max(
      normal_right + (right.sound_speed + nonlinear_correction),
      roe_normal + (roe_sound + nonlinear_correction));

  amrex::Real const denominator =
      left.density * (speed_left - normal_left) -
      right.density * (speed_right - normal_right);
  if (denominator == 0.0 || !std::isfinite(denominator)) {
    return invalid_flux;
  }
  amrex::Real const star_speed = ((right.pressure - left.pressure) +
                                  left.density * normal_left *
                                      (speed_left - normal_left) -
                                  right.density * normal_right *
                                      (speed_right - normal_right)) /
                                 denominator;

  amrex::Real const maximum_sound_speed =
      amrex::max(left.sound_speed, right.sound_speed);
  amrex::Real const velocity_left_squared = squared_norm(left.velocity);
  amrex::Real const velocity_right_squared = squared_norm(right.velocity);
  amrex::Real const mach =
      amrex::min(1.0, amrex::max(std::sqrt(velocity_left_squared),
                                 std::sqrt(velocity_right_squared)) /
                          maximum_sound_speed);
  amrex::Real const pressure_weight = mach * (2.0 - mach);
  amrex::Real const star_pressure =
      0.5 * (left.pressure + right.pressure) +
      0.5 * pressure_weight *
          (left.density * (speed_left - normal_left) *
               (star_speed - normal_left) +
           right.density * (speed_right - normal_right) *
               (star_speed - normal_right));

  auto star_flux = [=] AMREX_GPU_HOST_DEVICE(
                       PrimitiveState const &state, amrex::Real wave_speed,
                       EulerFlux const &flux) noexcept -> EulerFlux {
    EulerFlux result{};
    amrex::Real const divisor = wave_speed - star_speed;
    if (divisor == 0.0 || !std::isfinite(divisor)) {
      return invalid_flux;
    }
    result.mass =
        (star_speed * (wave_speed * state.density - flux.mass)) / divisor;
    for (int component = 0; component < 3; ++component) {
      amrex::Real const conserved = state.density * state.velocity[component];
      amrex::Real const pressure_direction =
          component == normal ? star_pressure : 0.0;
      result.momentum[component] =
          (star_speed * (wave_speed * conserved - flux.momentum[component]) +
           wave_speed * pressure_direction) /
          divisor;
    }
    result.total_energy =
        (star_speed * (wave_speed * state.total_energy - flux.total_energy) +
         wave_speed * star_pressure * star_speed) /
        divisor;
    return result;
  };

  EulerFlux const flux_left = physical_flux<Normal>(left);
  EulerFlux const flux_right = physical_flux<Normal>(right);
  if (speed_left > 0.0) {
    return flux_left;
  }
  if (star_speed > 0.0) {
    return star_flux(left, speed_left, flux_left);
  }
  if (speed_right >= 0.0) {
    return star_flux(right, speed_right, flux_right);
  }
  return flux_right;
}

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
signal_speed(PrimitiveState const &state) noexcept {
  return std::sqrt(squared_norm(state.velocity)) + state.sound_speed;
}

} // namespace pyquokka::hydro
