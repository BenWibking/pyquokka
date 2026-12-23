#include <pyquokka/hydro/ideal_gas_hllc.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>

namespace {

bool close(amrex::Real left, amrex::Real right,
           amrex::Real tolerance = 1.0e-12) {
  return std::abs(left - right) <=
         tolerance * std::max({1.0, std::abs(left), std::abs(right)});
}

pyquokka::hydro::ConservedState
conserved(amrex::Real density, amrex::GpuArray<amrex::Real, 3> velocity,
          amrex::Real pressure, amrex::Real gamma) {
  pyquokka::hydro::ConservedState result{};
  result.density = density;
  amrex::Real kinetic = 0.0;
  for (int component = 0; component < 3; ++component) {
    result.momentum[component] = density * velocity[component];
    kinetic += 0.5 * density * velocity[component] * velocity[component];
  }
  result.total_energy = pressure / (gamma - 1.0) + kinetic;
  return result;
}

} // namespace

int main() {
  using namespace pyquokka::hydro;
  constexpr amrex::Real gamma = 1.4;

  auto const uniform_conserved = conserved(2.0, {3.0, -0.5, 0.25}, 5.0, gamma);
  auto const uniform = conserved_to_primitive(uniform_conserved, gamma);
  assert(valid(uniform));
  assert(close(uniform.density, 2.0));
  assert(close(uniform.velocity[0], 3.0));
  assert(close(uniform.velocity[1], -0.5));
  assert(close(uniform.velocity[2], 0.25));
  assert(close(uniform.pressure, 5.0));
  assert(close(uniform.sound_speed, std::sqrt(3.5)));

  auto const uniform_flux = hllc_flux<pyquokka::Axis::x>(uniform, uniform, gamma);
  auto const expected_flux = physical_flux<pyquokka::Axis::x>(uniform);
  assert(close(uniform_flux.mass, expected_flux.mass));
  assert(close(uniform_flux.total_energy, expected_flux.total_energy));
  for (int component = 0; component < 3; ++component) {
    assert(close(uniform_flux.momentum[component],
                 expected_flux.momentum[component]));
  }

  auto const contact_left = conserved_to_primitive(
      conserved(1.0, {0.0, 0.0, 0.0}, 2.0, gamma), gamma);
  auto const contact_right = conserved_to_primitive(
      conserved(4.0, {0.0, 0.0, 0.0}, 2.0, gamma), gamma);
  auto const contact_flux =
      hllc_flux<pyquokka::Axis::x>(contact_left, contact_right, gamma);
  assert(close(contact_flux.mass, 0.0));
  assert(close(contact_flux.momentum[0], 2.0));
  assert(close(contact_flux.momentum[1], 0.0));
  assert(close(contact_flux.momentum[2], 0.0));
  assert(close(contact_flux.total_energy, 0.0));

  assert(close(plm_slope(1.0, 1.0), 1.0));
  assert(close(plm_slope(-1.0, 1.0), 0.0));
  assert(close(plm_slope(4.0, 1.0, SlopeLimiter::minmod), 1.0));
  assert(close(plm_slope(4.0, 1.0, SlopeLimiter::sweby), 1.5));
  assert(close(plm_slope(4.0, 1.0, SlopeLimiter::mc), 2.0));

  auto const linear_minus = conserved_to_primitive(
      conserved(1.0, {0.0, 0.0, 0.0}, 1.0, gamma), gamma);
  auto const linear_center = conserved_to_primitive(
      conserved(2.0, {1.0, -0.5, 0.25}, 2.0, gamma), gamma);
  auto const linear_plus = conserved_to_primitive(
      conserved(3.0, {2.0, -1.0, 0.5}, 3.0, gamma), gamma);
  auto const upper = reconstruct_plm(linear_minus, linear_center, linear_plus,
                                     +1, gamma);
  assert(close(upper.density, 2.5));
  assert(close(upper.velocity[0], 1.5));
  assert(close(upper.velocity[1], -0.75));
  assert(close(upper.velocity[2], 0.375));
  assert(close(upper.pressure, 2.5));
  amrex::Real const upper_velocity_squared =
      1.5 * 1.5 + 0.75 * 0.75 + 0.375 * 0.375;
  assert(close(upper.total_energy,
               2.5 / (gamma - 1.0) +
                   0.5 * 2.5 * upper_velocity_squared));
  assert(close(upper.sound_speed, std::sqrt(gamma)));

  auto invalid = uniform_conserved;
  invalid.total_energy = 0.0;
  assert(!valid(conserved_to_primitive(invalid, gamma)));
  assert(!valid_gamma(1.0));
  return 0;
}
