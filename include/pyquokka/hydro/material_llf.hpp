// ABOUTME: Energy-based single-material hydro device functions: EOS, PLM and LLF.
// ABOUTME: The EOS is a template parameter; StiffenedGas is the only model so far.
#pragma once

// Derived from Quokka's energy-based material EOS path at commit
// 13fe55313475 (src/hydro/EOS.hpp, src/hydro/hydro_system.hpp,
// src/hydro/LLF.hpp, src/hyperbolic_system.hpp, and the StiffenedGas model in
// src/problems/HydroMaterialEOS/testHydroMaterialEOS.cpp). Quokka is Copyright
// 2020 Benjamin Wibking and is distributed under the MIT License.
//
// Omitted: mass scalars and composition, temperature and the temperature
// floor, PPM, shock flattening, the auxiliary internal energy, first-order flux
// correction and retry, artificial and physical viscosity.
//
// Numerical differences: none known for smooth flow with PLM. Quokka flattens
// slopes at shocks; this kernel does not.

#include <pyquokka/hydro/ideal_gas_hllc.hpp>

#include <AMReX_Array.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>

namespace pyquokka::hydro {

// What the hydro update needs from an EOS at one density and specific energy.
// `valid` is false when the point lies outside the model's domain; the other
// members must not be used then. Pressure may be zero or negative (tension).
struct MaterialState {
  amrex::Real pressure = 0.0;
  amrex::Real sound_speed = 0.0;
  bool valid = false;
};

// Stiffened gas with an arbitrary energy zero q:
//   P   = (gamma - 1) rho (e - q) - gamma P_inf
//   c^2 = gamma (P + P_inf) / rho
// The domain is rho > 0 and rho (e - q) > P_inf, which is T > 0 and also
// P > -P_inf. The specific energy e may be negative.
struct StiffenedGas {
  amrex::Real gamma = 0.0;
  amrex::Real stiffening_pressure = 0.0;
  amrex::Real energy_offset = 0.0;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
  valid_parameters() const noexcept {
    return valid_gamma(gamma) && std::isfinite(stiffening_pressure) &&
           stiffening_pressure >= 0.0 && std::isfinite(energy_offset);
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE MaterialState
  from_density_energy(amrex::Real density,
                      amrex::Real specific_energy) const noexcept {
    MaterialState result{};
    if (!(density > 0.0) || !std::isfinite(density) ||
        !std::isfinite(specific_energy)) {
      return result;
    }
    // rho cv T: the energy density above the cold curve.
    amrex::Real const thermal =
        density * (specific_energy - energy_offset) - stiffening_pressure;
    result.pressure = (gamma - 1.0) * thermal - stiffening_pressure;
    result.sound_speed = std::sqrt(gamma * (gamma - 1.0) * thermal / density);
    result.valid = thermal > 0.0 && std::isfinite(result.pressure) &&
                   std::isfinite(result.sound_speed) &&
                   result.sound_speed > 0.0;
    return result;
  }
};

// The variables that are reconstructed. Pressure is always derived from these.
struct MaterialPrimitive {
  amrex::Real density = 0.0;
  amrex::GpuArray<amrex::Real, 3> velocity{};
  amrex::Real specific_energy = 0.0;
};

// Requires density > 0; the caller checks the EOS domain.
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE MaterialPrimitive
material_primitive(ConservedState const &state) noexcept {
  MaterialPrimitive result{};
  result.density = state.density;
  for (int component = 0; component < 3; ++component) {
    result.velocity[component] = state.momentum[component] / state.density;
  }
  result.specific_energy =
      (state.total_energy - 0.5 * squared_norm(state.momentum) / state.density) /
      state.density;
  return result;
}

// PLM of density, velocity and specific energy to the lower (side = -1) or
// upper (side = +1) face. Each face value lies between the two cells beside the
// face, so density stays positive. The face point (rho, e) is NOT guaranteed to
// lie in the EOS domain: the domain boundary e = q + P_inf / rho is curved, and
// limiting rho and e separately can step over it. Callers must check.
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE MaterialPrimitive
reconstruct_material_plm(MaterialPrimitive const &minus,
                         MaterialPrimitive const &center,
                         MaterialPrimitive const &plus, int side) noexcept {
  amrex::Real const factor = 0.5 * static_cast<amrex::Real>(side);
  auto face_value = [factor](amrex::Real lower, amrex::Real middle,
                             amrex::Real upper) noexcept {
    return middle + factor * plm_slope(upper - middle, middle - lower);
  };
  MaterialPrimitive result{};
  result.density = face_value(minus.density, center.density, plus.density);
  result.specific_energy = face_value(
      minus.specific_energy, center.specific_energy, plus.specific_energy);
  for (int component = 0; component < 3; ++component) {
    result.velocity[component] =
        face_value(minus.velocity[component], center.velocity[component],
                   plus.velocity[component]);
  }
  return result;
}

// Dissipation speed of the LLF flux: the larger normal signal speed.
template <pyquokka::Axis Normal>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
llf_speed(PrimitiveState const &left, PrimitiveState const &right) noexcept {
  static_assert(static_cast<std::size_t>(Normal) < 3,
                "llf_speed needs a normal in {x, y, z}");
  return amrex::max(
      std::abs(pyquokka::component_along<Normal>(left.velocity)) +
          left.sound_speed,
      std::abs(pyquokka::component_along<Normal>(right.velocity)) +
          right.sound_speed);
}

// Local Lax-Friedrichs (Rusanov) flux. Uses only pressure and sound speed, so
// it needs no EOS derivatives. All members of both states must be set.
template <pyquokka::Axis Normal>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE EulerFlux
llf_flux(PrimitiveState const &l, PrimitiveState const &r) noexcept {
  static_assert(static_cast<std::size_t>(Normal) < 3,
                "llf_flux needs a normal in {x, y, z}");
  EulerFlux const fl = physical_flux<Normal>(l);
  EulerFlux const fr = physical_flux<Normal>(r);
  amrex::Real const speed = llf_speed<Normal>(l, r);
  EulerFlux result{};
  result.mass =
      0.5 * (fl.mass + fr.mass) - 0.5 * speed * (r.density - l.density);
  for (int component = 0; component < 3; ++component) {
    result.momentum[component] =
        0.5 * (fl.momentum[component] + fr.momentum[component]) -
        0.5 * speed *
            (r.density * r.velocity[component] -
             l.density * l.velocity[component]);
  }
  result.total_energy = 0.5 * (fl.total_energy + fr.total_energy) -
                        0.5 * speed * (r.total_energy - l.total_energy);
  return result;
}

// `llf_flux` between two reconstructed states. `left_eos` and `right_eos` must
// be valid.
template <pyquokka::Axis Normal>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE EulerFlux
material_llf_flux(MaterialPrimitive const &left, MaterialState const &left_eos,
                  MaterialPrimitive const &right,
                  MaterialState const &right_eos) noexcept {
  static_assert(static_cast<std::size_t>(Normal) < 3,
                "material_llf_flux needs a normal in {x, y, z}");
  auto complete = [](MaterialPrimitive const &primitive,
                     MaterialState const &eos) noexcept {
    PrimitiveState result{};
    result.density = primitive.density;
    result.velocity = primitive.velocity;
    result.pressure = eos.pressure;
    result.sound_speed = eos.sound_speed;
    result.total_energy =
        primitive.density * (primitive.specific_energy +
                             0.5 * squared_norm(primitive.velocity));
    return result;
  };
  return llf_flux<Normal>(complete(left, left_eos), complete(right, right_eos));
}

} // namespace pyquokka::hydro
