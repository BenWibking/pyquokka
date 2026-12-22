// This prototype is not a canonical style reference.
// Read RISKS.md and docs/plugin-authoring.md before adapting this code.

#include <AMReX_Gpu.H>
#include <AMReX_GpuBuffer.H>
#include <AMReX_Reduce.H>

#include <pyquokka/hydro/hllc_flux.hpp>
#include <pyquokka/hydro/material_llf.hpp>
#include <pyquokka/physics/hydro.hpp>
#include <pyquokka/source/v1/plugin.hpp>

#include <cmath>
#include <limits>
#include <string>

namespace {

using pyquokka::Axis;
using pyquokka::CellReadView;
using pyquokka::DirectionalFluxView;
using pyquokka::hydro::Density;
using pyquokka::hydro::MaterialPrimitive;
using pyquokka::hydro::Momentum;
using pyquokka::hydro::StiffenedGas;
using pyquokka::hydro::TotalEnergy;
using pyquokka::plugin::ParameterLookup;
using pyquokka::plugin::RealParameter;
using pyquokka::plugin::TaskContext;

constexpr pyquokka::Stencil material_stencil =
    pyquokka::plugin::isotropic_stencil(2);

struct MaterialViews {
  CellReadView<Density, material_stencil> density;
  CellReadView<Momentum, material_stencil> momentum;
  CellReadView<TotalEnergy, material_stencil> total_energy;
};

struct MaterialFluxes {
  DirectionalFluxView<Density> density;
  DirectionalFluxView<Momentum> momentum;
  DirectionalFluxView<TotalEnergy> total_energy;
};

struct MaterialParameters {
  RealParameter gamma{"gamma", 5.0 / 3.0};
  RealParameter stiffening_pressure{"stiffening_pressure", 0.0};
  RealParameter energy_offset{"energy_offset", 0.0};
  RealParameter cfl{"cfl", 0.4};
};

struct VelocityTag {};
struct SpecificEnergyTag {};
using Velocity = pyquokka::Vec3Quantity<VelocityTag>;
using SpecificEnergy = pyquokka::Quantity<SpecificEnergyTag>;

struct PrimitiveViews {
  CellReadView<Density, material_stencil> density;
  CellReadView<Velocity, material_stencil> velocity;
  CellReadView<SpecificEnergy, material_stencil> specific_energy;
};

template <int normal, Axis A>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE MaterialPrimitive
primitive_beside(PrimitiveViews const &views,
                 pyquokka::LoopFace<A> face) noexcept {
  return {views.density.template neighbor<normal>(face).raw(),
          views.velocity.template neighbor<normal>(face).raw(),
          views.specific_energy.template neighbor<normal>(face).raw()};
}

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE MaterialPrimitive
to_primitive(Density density, Momentum momentum, TotalEnergy energy) noexcept {
  return pyquokka::hydro::material_primitive(
      {density.raw(), momentum.raw(), energy.raw()});
}

// Physical restrictions on parameters; cfl can change after a coarse step.
StiffenedGas checked_eos(ParameterLookup const &lookup,
                         MaterialParameters const &parameters) {
  StiffenedGas const eos{lookup.get(parameters.gamma),
                         lookup.get(parameters.stiffening_pressure),
                         lookup.get(parameters.energy_offset)};
  if (!eos.valid_parameters()) {
    amrex::Abort("material hydro requires finite gamma > 1, "
                 "stiffening_pressure >= 0 and a finite energy_offset");
  }
  return eos;
}

amrex::Real dt_constraint(TaskContext const &context,
                          ParameterLookup const &lookup,
                          MaterialViews const &views,
                          MaterialParameters const &parameters) {
  StiffenedGas const eos = checked_eos(lookup, parameters);
  amrex::Real const cfl = lookup.get(parameters.cfl);
  if (!(cfl > 0.0 && cfl * AMREX_SPACEDIM <= 1.0)) {
    amrex::Abort("material hydro requires 0 < cfl <= 1 / dimension");
  }
  amrex::Real minimum_spacing = std::numeric_limits<amrex::Real>::infinity();
  pyquokka::for_each_axis([&](auto axis_tag) {
    constexpr Axis A = axis_tag.value;
    minimum_spacing = amrex::min(minimum_spacing, context.dx.along<A>());
  });

  auto const density = views.density;
  auto const momentum = views.momentum;
  auto const energy = views.total_energy;
  amrex::Real const maximum_signal =
      pyquokka::reduce_cells<amrex::ReduceOpMax>(
          density,
          [=] AMREX_GPU_DEVICE(pyquokka::LoopCell cell) noexcept -> amrex::Real {
            auto const primitive = to_primitive(
                density.at(cell), momentum.at(cell), energy.at(cell));
            auto const state = eos.from_density_energy(
                primitive.density, primitive.specific_energy);
            amrex::Real const signal =
                std::sqrt(pyquokka::hydro::squared_norm(primitive.velocity)) +
                state.sound_speed;
            return state.valid && std::isfinite(signal)
                       ? signal
                       : std::numeric_limits<amrex::Real>::infinity();
          });
  if (!std::isfinite(maximum_signal)) {
    amrex::Abort("material hydro: a cell is outside the EOS domain");
  }
  return cfl * minimum_spacing / maximum_signal;
}

template <typename Solver>
int evaluate_rhs(ParameterLookup const &lookup, MaterialViews const &views,
                 MaterialFluxes const &fluxes,
                 MaterialParameters const &parameters, Solver solver) {
  StiffenedGas const eos = checked_eos(lookup, parameters);
  auto const density = views.density;
  auto const momentum = views.momentum;
  auto const energy = views.total_energy;

  auto const scratch =
      pyquokka::derive_cells<material_stencil, Velocity, SpecificEnergy>(
          density,
          [=] AMREX_GPU_DEVICE(
              pyquokka::GrownCell<material_stencil> cell) noexcept {
            auto const primitive = to_primitive(
                density.at(cell), momentum.at(cell), energy.at(cell));
            return amrex::makeTuple(
                pyquokka::QuantityAccess::make<Velocity>(primitive.velocity),
                pyquokka::QuantityAccess::make<SpecificEnergy>(
                    primitive.specific_energy));
          });
  PrimitiveViews const primitives{density, scratch.template view<Velocity>(),
                                  scratch.template view<SpecificEnergy>()};

  // Set by any face whose state leaves the EOS domain. for_each_face runs its
  // kernel in a noexcept lambda, so the abort has to wait until the loop ends.
  amrex::Gpu::Buffer<int> invalid_face({0});
  int *const invalid = invalid_face.data();

  pyquokka::for_each_axis([&](auto axis_tag) {
    constexpr Axis A = axis_tag.value;
    auto const density_flux = fluxes.density.axis<A>();
    auto const momentum_flux = fluxes.momentum.axis<A>();
    auto const energy_flux = fluxes.total_energy.axis<A>();
    pyquokka::for_each_face(
        density_flux, [=] AMREX_GPU_DEVICE(pyquokka::LoopFace<A> face) noexcept {
          auto const left_center = primitive_beside<-1>(primitives, face);
          auto const right_center = primitive_beside<0>(primitives, face);
          auto const left = pyquokka::hydro::reconstruct_material_plm(
              primitive_beside<-2>(primitives, face), left_center,
              right_center, +1);
          auto const right = pyquokka::hydro::reconstruct_material_plm(
              left_center, right_center,
              primitive_beside<1>(primitives, face), -1);
          auto const left_eos =
              eos.from_density_energy(left.density, left.specific_energy);
          auto const right_eos =
              eos.from_density_energy(right.density, right.specific_energy);
          if (!left_eos.valid || !right_eos.valid) {
            amrex::Gpu::Atomic::Max(invalid, 1);
            return;
          }
          auto const flux = pyquokka::hydro::material_flux<A>(
              solver, left, left_eos, right, right_eos);
          density_flux.store(face,
                             pyquokka::FluxOf<Density>::from_raw(flux.mass));
          momentum_flux.store(
              face, pyquokka::FluxOf<Momentum>::from_raw(flux.momentum));
          energy_flux.store(
              face, pyquokka::FluxOf<TotalEnergy>::from_raw(flux.total_energy));
        });
  });
  if (*invalid_face.copyToHost() != 0) {
    amrex::Abort("material hydro: a reconstructed face state is outside the "
                 "EOS domain");
  }
  return 0;
}

// Compressible Euler equations for one stiffened gas, evolving density,
// momentum and total energy; pressure comes from (rho, e) at each face.
// `stiffened_gas` uses the HLLE flux, `stiffened_gas_llf` the more diffusive LLF
// flux, and `stiffened_gas_hllc` the HLLC flux, which keeps contacts sharp.
//
// Guarantees
// - Conservation of all three Fields to roundoff (flux form).
// - Face density, velocity and specific energy lie between the two cells beside
//   the face. The flux is consistent and symmetric under reflection.
// - Shifting energy_offset by d and total_energy by rho d leaves density and
//   momentum unchanged to roundoff.
// - With piecewise-constant data and forward Euler in 1D, the flux alone keeps
//   every cell in the EOS domain: LLF for dt (|u| + c) / dx <= 1, HLLE and
//   HLLC for the condition in two_wave_flux.hpp.
// - A state outside the EOS domain stops the run; it is never repaired.
//
// Valid input: rho > 0 and rho (e - energy_offset) > stiffening_pressure in
// every cell; energy, pressure and offset may be negative.
//
// Limitations
// - Second order for smooth flow. With PLM the domain is not guaranteed, so
//   strong shocks and rarefactions into near-vacuum can stop the run.
// - HLLE and LLF smear contacts, even at rest. One material; 1D and 2D on CPU.
pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  // The same Fields as org.pyquokka.hydro:euler_hllc.
  Field density("org.pyquokka.hydro.mass_density.cell_average@1");
  density.dimensions(DimensionSpec::mass_density())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);

  Field momentum("org.pyquokka.hydro.momentum_density.cell_average@1");
  momentum.spatial_vector()
      .dimensions(DimensionSpec::momentum_density())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);

  Field total_energy("org.pyquokka.hydro.total_energy_density.cell_average@1");
  total_energy.dimensions(DimensionSpec::energy_density())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);

  MaterialParameters parameters;
  parameters.cfl.mutable_at("AFTER_COARSE_STEP");

  // Interpolate the energy without the offset part, whose zero is arbitrary.
  total_energy.interpolate_relative_to(density, parameters.energy_offset);

  Plugin plugin("org.pyquokka.hydro.material", "0.1.0");
  // One operator per interface flux; they differ in nothing else.
  auto const add_operator = [&](std::string const &id, char const *task,
                                auto solver) {
    plugin
        .add(Component::operator_component(id))
        .field(density)
        .field(momentum)
        .field(total_energy)
        .provides({Capability::dt_constraint(density), Capability::flux(density),
                   Capability::flux(momentum), Capability::flux(total_energy)})
        .task(typed_task(task)
                  .method_of_lines()
                  .scope(Scope::level)
                  .reads<MaterialViews>(
                      read_field<Density, material_stencil>(density),
                      read_field<Momentum, material_stencil>(momentum),
                      read_field<TotalEnergy, material_stencil>(total_energy))
                  .contributes_flux<MaterialFluxes>(
                      flux_field<Density>(density), flux_field<Momentum>(momentum),
                      flux_field<TotalEnergy>(total_energy))
                  .timestep([parameters](TaskContext const &context,
                                         ParameterLookup const &lookup,
                                         MaterialViews const &views) {
                    return dt_constraint(context, lookup, views, parameters);
                  })
                  .evaluate_rhs([parameters, solver](TaskContext const &,
                                             ParameterLookup const &lookup,
                                             MaterialViews const &views,
                                             MaterialFluxes const &fluxes) {
                    return evaluate_rhs(lookup, views, fluxes, parameters,
                                        solver);
                  })
                  .build())
        .parameter(parameters.gamma)
        .parameter(parameters.stiffening_pressure)
        .parameter(parameters.energy_offset)
        .parameter(parameters.cfl)
        .expose_field("density", density)
        .expose_field("momentum", momentum)
        .expose_field("total_energy", total_energy);
  };
  std::string const name = "org.pyquokka.hydro.material:stiffened_gas";
  add_operator(name, "StiffenedGasHlleFlux", pyquokka::hydro::Hlle{});
  add_operator(name + "_llf", "StiffenedGasLlfFlux", pyquokka::hydro::Llf{});
  add_operator(name + "_hllc", "StiffenedGasHllcFlux", pyquokka::hydro::Hllc{});
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
