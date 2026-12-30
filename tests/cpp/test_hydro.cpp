#include <pyquokka/hydro/hllc_flux.hpp>
#include <pyquokka/hydro/ideal_gas_hllc.hpp>
#include <pyquokka/hydro/llf_flux.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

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
  // Non-finite differences (NaN or +-Inf) must propagate NaN rather than
  // clamping to a finite slope inside minmod.
  {
    constexpr amrex::Real inf = std::numeric_limits<amrex::Real>::infinity();
    constexpr amrex::Real nan = std::numeric_limits<amrex::Real>::quiet_NaN();
    assert(std::isnan(plm_slope(nan, 1.0)));
    assert(std::isnan(plm_slope(1.0, nan)));
    assert(std::isnan(plm_slope(inf, 1.0)));
    assert(std::isnan(plm_slope(-inf, 1.0)));
    assert(std::isnan(plm_slope(1.0, inf)));
    assert(std::isnan(plm_slope(1.0, -inf)));
  }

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

  // General-EOS HllcFan::carried and Llf::fan::carried across all four wave
  // regimes (supersonic right, subsonic S_* >= 0, subsonic S_* < 0, supersonic
  // left) and cross-EOS states (Pi_L != Pi_R, gamma_L != gamma_R).
  {
    auto make_stiff = [](amrex::Real rho, amrex::Real u, amrex::Real p,
                         amrex::Real g, amrex::Real pinf) {
      PrimitiveState s{};
      s.density = rho;
      s.velocity = {u, 0.25, -0.5};
      s.pressure = p;
      s.sound_speed = std::sqrt(g * (p + pinf) / rho);
      s.total_energy =
          (p + g * pinf) / (g - 1.0) +
          0.5 * rho * (u * u + 0.25 * 0.25 + 0.5 * 0.5);
      return s;
    };
    struct Regime {
      PrimitiveState l;
      PrimitiveState r;
      amrex::Real gruneisen;
      bool expect_from_left;
      bool expect_supersonic;
    };
    std::array<Regime, 4> const regimes = {{
        // 0 <= S_L (supersonic rightward)
        {make_stiff(1.5, 12.0, 2.0, 4.4, 6.0),
         make_stiff(0.8, 10.0, 1.5, 1.4, 0.0), 3.4, true, true},
        // S_L < 0 <= S_* (subsonic rightward)
        {make_stiff(1.5, 0.5, 5.0, 4.4, 6.0),
         make_stiff(0.8, 0.1, 1.0, 1.4, 0.0), 3.4, true, false},
        // S_* < 0 < S_R (subsonic leftward)
        {make_stiff(0.8, -0.1, 1.0, 1.4, 0.0),
         make_stiff(1.5, -0.5, 5.0, 4.4, 6.0), 3.4, false, false},
        // S_R <= 0 (supersonic leftward)
        {make_stiff(0.8, -10.0, 1.5, 1.4, 0.0),
         make_stiff(1.5, -12.0, 2.0, 4.4, 6.0), 3.4, false, true},
    }};
    for (auto const &c : regimes) {
      auto const hllc_fan = Hllc::fan<pyquokka::Axis::x>(c.l, c.r, c.gruneisen);
      auto const hllc_euler = hllc_fan.euler<pyquokka::Axis::x>(c.l, c.r);
      assert(hllc_fan.from_left == c.expect_from_left);
      if (c.expect_supersonic) {
        assert(close(hllc_fan.compression, 1.0));
      }
      amrex::Real const l1 = 0.3 * c.l.density;
      amrex::Real const l2 = 0.7 * c.l.density;
      amrex::Real const r1 = 0.6 * c.r.density;
      amrex::Real const r2 = 0.4 * c.r.density;
      amrex::Real const f1 =
          hllc_fan.carried(l1, r1, c.l.velocity[0], c.r.velocity[0]);
      amrex::Real const f2 =
          hllc_fan.carried(l2, r2, c.l.velocity[0], c.r.velocity[0]);
      assert(close(f1 + f2, hllc_euler.mass));
      if (c.expect_from_left) {
        assert(hllc_fan.carried(l1, 999.0, c.l.velocity[0], c.r.velocity[0]) ==
               f1);
        assert(hllc_fan.carried(0.0, r2, c.l.velocity[0], c.r.velocity[0]) ==
               0.0);
      } else {
        assert(hllc_fan.carried(999.0, r1, c.l.velocity[0], c.r.velocity[0]) ==
               f1);
        assert(hllc_fan.carried(l2, 0.0, c.l.velocity[0], c.r.velocity[0]) ==
               0.0);
      }

      auto const llf_fan = Llf::fan<pyquokka::Axis::x>(c.l, c.r, c.gruneisen);
      auto const llf_euler = llf_fan.euler<pyquokka::Axis::x>(c.l, c.r);
      amrex::Real const lf1 =
          llf_fan.carried(l1, r1, c.l.velocity[0], c.r.velocity[0]);
      amrex::Real const lf2 =
          llf_fan.carried(l2, r2, c.l.velocity[0], c.r.velocity[0]);
      assert(close(lf1 + lf2, llf_euler.mass));
    }

    // Cross-EOS stationary contact: carried flux is bit-exact zero in HLLC.
    auto const stat_l = make_stiff(2.0, 0.0, 2.0, 4.4, 6.0);
    auto const stat_r = make_stiff(0.5, 0.0, 2.0, 1.4, 0.0);
    auto const stat_fan = Hllc::fan<pyquokka::Axis::x>(stat_l, stat_r, 3.4);
    assert(stat_fan.carried(stat_l.density, 0.0, 0.0, 0.0) == 0.0);
    assert(stat_fan.carried(0.0, stat_r.density, 0.0, 0.0) == 0.0);

    // Extreme rarefaction where u_left - left_shock rounds to u_left and
    // u_right + right_shock rounds to u_right: swept_left + swept_right == 0
    // must return NaN cleanly rather than dividing by zero.
    auto const rare_l = make_stiff(1.0, -1.0e18, 1.0, 1.4, 0.0);
    auto const rare_r = make_stiff(1.0, 1.0e18, 1.0, 1.4, 0.0);
    auto const rare_fan = Hllc::fan<pyquokka::Axis::x>(rare_l, rare_r, 0.4);
    assert(std::isnan(rare_fan.compression));
    assert(std::isnan(rare_fan.velocity));
    assert(std::isnan(rare_fan.pressure));
    assert(std::isnan(rare_fan.work));
  }
  return 0;
}
