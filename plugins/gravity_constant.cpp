// This prototype is not a canonical style reference.
// Read RISKS.md and docs/plugin-authoring.md before adapting this code.

#include <AMReX_Gpu.H>

#include <pyquokka/family.hpp>
#include <pyquokka/hydro/material_mixture.hpp>
#include <pyquokka/physics/hydro.hpp>
#include <pyquokka/source/v1/plugin.hpp>

#include <cmath>
#include <limits>
#include <string>

namespace {

using pyquokka::CellRateView;
using pyquokka::CellReadView;
using pyquokka::FamilyReadView;
using pyquokka::LoopCell;
using pyquokka::RateOf;
using pyquokka::hydro::Density;
using pyquokka::hydro::MaterialIndex;
using pyquokka::hydro::Materials;
using pyquokka::hydro::Momentum;
using pyquokka::hydro::TotalEnergy;
using pyquokka::plugin::ParameterLookup;
using pyquokka::plugin::RealParameter;
using pyquokka::plugin::RealVectorParameter;
using pyquokka::plugin::TaskContext;

struct PartialDensityTag {};
using PartialDensity = pyquokka::Quantity<PartialDensityTag>;

struct Sum {
  amrex::Real value = 0.0;
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Sum &
  operator+=(Sum const &other) noexcept {
    value += other.value;
    return *this;
  }
};

struct GasViews {
  CellReadView<Density> density;
  CellReadView<Momentum> momentum;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  total_density(LoopCell cell) const noexcept {
    return density.at(cell).raw();
  }
};

struct MixtureViews {
  FamilyReadView<PartialDensity, Materials> partial_density;
  CellReadView<Momentum> momentum;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  total_density(LoopCell cell) const noexcept {
    return pyquokka::fold_family<Sum>(partial_density.members(),
                                      [&](MaterialIndex k) noexcept {
                                        return Sum{
                                            partial_density.at(cell, k).raw()};
                                      })
        .value;
  }
};

struct GravitySources {
  CellRateView<RateOf<Momentum>> momentum;
  CellRateView<RateOf<TotalEnergy>> total_energy;
};

struct GravityParameters {
  RealVectorParameter<AMREX_SPACEDIM> acceleration{"acceleration", {}};
  RealParameter cfl{"cfl", 0.1};
};

amrex::GpuArray<amrex::Real, 3>
checked_acceleration(ParameterLookup const &lookup,
                     GravityParameters const &parameters) {
  auto const values = lookup.get(parameters.acceleration);
  amrex::GpuArray<amrex::Real, 3> result{};
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    result[direction] = values[direction];
    if (!std::isfinite(result[direction])) {
      amrex::Abort("constant gravity requires a finite acceleration");
    }
  }
  return result;
}

// The velocity gained in one step may cross at most `cfl` of a cell in it:
// |g| dt^2 <= cfl dx. Hydro's own limit sees only the velocity before the step.
amrex::Real dt_constraint(TaskContext const &context,
                          ParameterLookup const &lookup,
                          GravityParameters const &parameters) {
  auto const acceleration = checked_acceleration(lookup, parameters);
  amrex::Real const cfl = lookup.get(parameters.cfl);
  if (!(cfl > 0.0 && cfl <= 1.0)) {
    amrex::Abort("constant gravity requires 0 < cfl <= 1");
  }
  amrex::Real result = std::numeric_limits<amrex::Real>::infinity();
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    amrex::Real const magnitude = std::abs(acceleration[direction]);
    if (magnitude > 0.0) {
      result = amrex::min(result,
                          std::sqrt(cfl * context.dx[direction] / magnitude));
    }
  }
  return result;
}

template <typename Views>
int evaluate_rhs(TaskContext const &context, ParameterLookup const &lookup,
                 Views const &views, GravitySources const &sources,
                 GravityParameters const &parameters) {
  auto const acceleration = checked_acceleration(lookup, parameters);
  amrex::Real const half_dt = 0.5 * context.dt;
  auto const momentum_rate = sources.momentum;
  auto const energy_rate = sources.total_energy;
  pyquokka::for_each_cell(
      momentum_rate, [=] AMREX_GPU_DEVICE(LoopCell cell) noexcept {
        amrex::Real const density = views.total_density(cell);
        auto const momentum = views.momentum.at(cell).raw();
        amrex::GpuArray<amrex::Real, 3> force{};
        amrex::Real power = 0.0;
        for (int component = 0; component < 3; ++component) {
          force[component] = density * acceleration[component];
          // Work done at the mean of the old and new velocities, which is the
          // exact change in kinetic energy divided by dt.
          power += acceleration[component] *
                   (momentum[component] + half_dt * force[component]);
        }
        momentum_rate.store(cell, RateOf<Momentum>::from_raw(force));
        energy_rate.store(cell, RateOf<TotalEnergy>::from_raw(power));
      });
  amrex::Gpu::streamSynchronize();
  return 0;
}

// Constant acceleration g, applied as a split source: half a step before the
// Runge-Kutta stages and half after. Each half adds rho g dt to the momentum
// and exactly the resulting change in kinetic energy to the total energy, which
// excludes gravitational energy. Two operators, for hydro that evolves one mass
// density and for hydro that evolves partial densities.
//
// The energy treatment follows Quokka's applyPoissonGravityAtLevel
// (src/QuokkaSimulation.hpp at 70e72a0a2; MIT License, copyright 2020 Benjamin
// Wibking). Quokka applies one full kick after the hydro step; two halves make
// the split second order in time.
//
// Guarantees
// - Masses are untouched, and internal energy is unchanged to roundoff however
//   large g dt is. Gravity itself cannot take gas out of the EOS domain.
// - A uniform gas falls exactly. The result does not depend on how the mass is
//   divided among materials.
//
// Valid input: any finite g. Density and momentum are not checked here.
//
// Limitations
// - Not well balanced: a column at rest is held only to truncation error. PLM
//   flattens the pressure in the cells beside a wall, so there the error is
//   first order.
// - Kinetic plus gravitational energy is not conserved to roundoff, and the
//   Boundary Ledger does not record what this source adds.
// - 1D and 2D on CPU.
pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Field density("org.pyquokka.hydro.mass_density.cell_average@1");
  Field partial_density("org.pyquokka.hydro.partial_density.cell_average@1");
  partial_density.members<Materials>();
  Field momentum("org.pyquokka.hydro.momentum_density.cell_average@1");
  momentum.spatial_vector();
  Field total_energy("org.pyquokka.hydro.total_energy_density.cell_average@1");

  GravityParameters parameters;
  parameters.cfl.mutable_at("AFTER_COARSE_STEP");

  Plugin plugin("org.pyquokka.gravity", "0.1.0");
  // The hydro operator owns the Fields; gravity only contributes to them.
  auto const add_operator = [&]<typename Views>(std::string const &id,
                                                char const *task,
                                                Field const &mass, auto read) {
    plugin.add(Component::operator_component(id))
        .requirements({Capability::field(mass), Capability::field(momentum),
                       Capability::field(total_energy)})
        .provides({Capability::physical_source(momentum),
                   Capability::physical_source(total_energy)})
        .task(typed_task(task)
                  .split_source()
                  .scope(Scope::level)
                  .template reads<Views>(read, read_field<Momentum>(momentum))
                  .template contributes_source<GravitySources>(
                      source_field<Momentum>(momentum),
                      source_field<TotalEnergy>(total_energy))
                  .timestep([parameters](TaskContext const &context,
                                         ParameterLookup const &lookup,
                                         Views const &) {
                    return dt_constraint(context, lookup, parameters);
                  })
                  .evaluate_rhs([parameters](TaskContext const &context,
                                             ParameterLookup const &lookup,
                                             Views const &views,
                                             GravitySources const &sources) {
                    return evaluate_rhs(context, lookup, views, sources,
                                        parameters);
                  })
                  .build())
        .parameter(parameters.acceleration)
        .parameter(parameters.cfl);
  };
  add_operator.operator()<GasViews>("org.pyquokka.gravity:constant",
                                    "ConstantGravity", density,
                                    read_field<Density>(density));
  add_operator.operator()<MixtureViews>(
      "org.pyquokka.gravity:constant_material_mixture",
      "ConstantMixtureGravity", partial_density,
      read_family<PartialDensity, Materials>(partial_density));
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
