// ABOUTME: Domain-scoped hydrodynamic nominal quantities and constitutive conversions.
// ABOUTME: Enforces authoritative internal-energy recovery and complete flux returns.
#pragma once

#include <pyquokka/hydro/ideal_gas_hllc.hpp>
#include <pyquokka/source/v1/quantity.hpp>

#include <cmath>

namespace pyquokka::hydro {

struct AdvectedScalarTag {};
struct MassDensityTag {};
struct MomentumDensityTag {};
struct HydroTotalEnergyTag {};
struct InternalEnergyTag {};
struct PressureTag {};

using AdvectedScalar = pyquokka::Quantity<AdvectedScalarTag>;
using Density = pyquokka::Quantity<MassDensityTag>;
using Momentum = pyquokka::Vec3Quantity<MomentumDensityTag>;
using TotalEnergy = pyquokka::Quantity<HydroTotalEnergyTag>;
using InternalEnergy = pyquokka::Quantity<InternalEnergyTag>;
using Pressure = pyquokka::Quantity<PressureTag>;

// Authoritative pure-hydro internal energy recovery. Accepts only
// hydro::TotalEnergy (not raw Real and not any future MHD total-energy type).
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    pyquokka::Checked<InternalEnergy>
    recover_internal_energy(TotalEnergy total, Momentum momentum,
                            Density density) noexcept {
  if (!(density.raw() > 0.0) || !std::isfinite(density.raw()) ||
      !std::isfinite(total.raw())) {
    return pyquokka::Checked<InternalEnergy>::invalid();
  }
  amrex::Real const momentum_sq = squared_norm(momentum.raw());
  amrex::Real const eint = total.raw() - 0.5 * momentum_sq / density.raw();
  if (!(eint > 0.0) || !std::isfinite(eint)) {
    return pyquokka::Checked<InternalEnergy>::invalid();
  }
  return pyquokka::Checked<InternalEnergy>::ok_value(
      pyquokka::QuantityAccess::make<InternalEnergy>(eint));
}

// Ideal-gas EOS pressure requires InternalEnergy; cannot be called with
// TotalEnergy or raw amrex::Real.
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    pyquokka::Checked<Pressure>
    ideal_gas_pressure(Density density, InternalEnergy internal_energy,
                       amrex::Real gamma) noexcept {
  if (!valid_gamma(gamma) || !(density.raw() > 0.0) ||
      !std::isfinite(density.raw()) || !(internal_energy.raw() > 0.0) ||
      !std::isfinite(internal_energy.raw())) {
    return pyquokka::Checked<Pressure>::invalid();
  }
  amrex::Real const p = (gamma - 1.0) * internal_energy.raw();
  if (!(p > 0.0) || !std::isfinite(p)) {
    return pyquokka::Checked<Pressure>::invalid();
  }
  return pyquokka::Checked<Pressure>::ok_value(
      pyquokka::QuantityAccess::make<Pressure>(p));
}

// Boundary conversion from guarded hydro quantities to the plain-Real
// PrimitiveState consumed by the PLM/HLLC solver.
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE PrimitiveState
conserved_to_primitive(Density density, Momentum momentum,
                       TotalEnergy total_energy, amrex::Real gamma) noexcept {
  PrimitiveState result{};
  result.density = density.raw();
  result.total_energy = total_energy.raw();
  auto const eint = recover_internal_energy(total_energy, momentum, density);
  if (!eint.ok()) {
    result.pressure = -1.0;
    return result;
  }
  auto const p = ideal_gas_pressure(density, eint.value_unchecked(), gamma);
  if (!p.ok()) {
    result.pressure = -1.0;
    return result;
  }
  for (int component = 0; component < 3; ++component) {
    result.velocity[component] = momentum[component] / density.raw();
  }
  result.pressure = p.value_unchecked().raw();
  result.sound_speed = std::sqrt(gamma * result.pressure / result.density);
  return result;
}

// Non-default-constructible Euler flux bundle: every conserved flux component
// must be explicitly constructed.
struct EulerFaceFlux {
  pyquokka::FluxOf<Density> mass;
  pyquokka::FluxOf<Momentum> momentum;
  pyquokka::FluxOf<TotalEnergy> total_energy;

  EulerFaceFlux() = delete;

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr EulerFaceFlux(
      pyquokka::FluxOf<Density> mass_flux,
      pyquokka::FluxOf<Momentum> momentum_flux,
      pyquokka::FluxOf<TotalEnergy> energy_flux) noexcept
      : mass(mass_flux), momentum(momentum_flux), total_energy(energy_flux) {}
};

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE EulerFaceFlux
euler_hllc_flux(PrimitiveState const &left, PrimitiveState const &right,
                amrex::Real gamma, pyquokka::Axis axis) noexcept {
  EulerFlux const raw =
      hllc_flux(left, right, gamma, static_cast<int>(axis));
  return EulerFaceFlux{
      pyquokka::FluxOf<Density>::from_raw(raw.mass),
      pyquokka::FluxOf<Momentum>::from_raw(raw.momentum),
      pyquokka::FluxOf<TotalEnergy>::from_raw(raw.total_energy),
  };
}

} // namespace pyquokka::hydro
