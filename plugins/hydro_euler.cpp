// This prototype is not a canonical style reference.
// Read RISKS.md and docs/plugin-authoring.md before adapting this code.

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Reduce.H>

#include <pyquokka/physics/hydro.hpp>
#include <pyquokka/source/v1/plugin.hpp>

#include <cmath>
#include <limits>

namespace {

using pyquokka::Axis;
using pyquokka::CellReadView;
using pyquokka::DirectionalFluxView;
using pyquokka::hydro::Density;
using pyquokka::hydro::EulerFaceFlux;
using pyquokka::hydro::Momentum;
using pyquokka::hydro::TotalEnergy;

constexpr int reconstruction_ghost_cells = 2;

constexpr pyquokka::Stencil hydro_stencil =
    pyquokka::plugin::isotropic_stencil(reconstruction_ghost_cells);

struct HydroViews {
  CellReadView<Density, hydro_stencil> density;
  CellReadView<Momentum, hydro_stencil> momentum;
  CellReadView<TotalEnergy, hydro_stencil> total_energy;
};

struct HydroFluxes {
  DirectionalFluxView<Density> density;
  DirectionalFluxView<Momentum> momentum;
  DirectionalFluxView<TotalEnergy> total_energy;
};

// The derived part of a cell's PrimitiveState, kept in plugin-private scratch
// so each cell is converted once per stage and not once per face that reads
// it. These are the raw PrimitiveState members: an inadmissible cell carries
// the solver's pressure sentinel of -1, which is why the pressure is not a
// hydro::Pressure.
struct PrimitiveVelocityTag {};
struct PrimitivePressureTag {};
struct PrimitiveSoundSpeedTag {};
using PrimitiveVelocity = pyquokka::Vec3Quantity<PrimitiveVelocityTag>;
using PrimitivePressure = pyquokka::Quantity<PrimitivePressureTag>;
using PrimitiveSoundSpeed = pyquokka::Quantity<PrimitiveSoundSpeedTag>;

struct PrimitiveViews {
  CellReadView<Density, hydro_stencil> density;
  CellReadView<PrimitiveVelocity, hydro_stencil> velocity;
  CellReadView<PrimitivePressure, hydro_stencil> pressure;
  CellReadView<PrimitiveSoundSpeed, hydro_stencil> sound_speed;
  CellReadView<TotalEnergy, hydro_stencil> total_energy;
};

// Primitive state of the cell at (face index + normal) along the face's axis.
template <int normal, Axis A>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    pyquokka::hydro::PrimitiveState
    primitive_beside(PrimitiveViews const &views,
                     pyquokka::LoopFace<A> face) noexcept {
  pyquokka::hydro::PrimitiveState result{};
  result.density = views.density.template neighbor<normal>(face).raw();
  result.velocity = views.velocity.template neighbor<normal>(face).raw();
  result.pressure = views.pressure.template neighbor<normal>(face).raw();
  result.sound_speed = views.sound_speed.template neighbor<normal>(face).raw();
  result.total_energy =
      views.total_energy.template neighbor<normal>(face).raw();
  return result;
}

bool periodic_domain(pyquokka::plugin::TaskContext const &context) {
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    if (context.periodic[direction] == 0) {
      return false;
    }
  }
  return true;
}

amrex::Real
dt_constraint(pyquokka::plugin::TaskContext const &context,
              pyquokka::plugin::ParameterLookup const &parameters,
              HydroViews const &views,
              pyquokka::plugin::RealParameter const &gamma_parameter,
              pyquokka::plugin::RealParameter const &cfl_parameter) {
  auto const gamma = parameters.get(gamma_parameter);
  auto const cfl = parameters.get(cfl_parameter);

  if (!pyquokka::hydro::valid_gamma(gamma) || !(cfl > 0.0 && cfl <= 1.0) ||
      !periodic_domain(context)) {
    amrex::Abort(
        "hydro requires valid gamma, CFL in (0, 1], and periodic boundaries");
  }

  amrex::Real minimum_spacing = std::numeric_limits<amrex::Real>::infinity();
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    if (!(context.dx[direction] > 0.0)) {
      amrex::Abort("hydro cell spacing must be positive");
    }
    minimum_spacing = amrex::min(minimum_spacing, context.dx[direction]);
  }

  auto const density_view = views.density;
  auto const momentum_view = views.momentum;
  auto const energy_view = views.total_energy;
  if (density_view.region() != momentum_view.region() ||
      density_view.region() != energy_view.region()) {
    amrex::Abort("invalid hydro state views");
  }

  amrex::Real const maximum_signal =
      pyquokka::reduce_cells<amrex::ReduceOpMax>(
          density_view,
          [=] AMREX_GPU_DEVICE(pyquokka::LoopCell cell) noexcept -> amrex::Real {
            auto const primitive = pyquokka::hydro::conserved_to_primitive(
                density_view.at(cell), momentum_view.at(cell),
                energy_view.at(cell), gamma);
            return pyquokka::hydro::valid(primitive)
                       ? pyquokka::hydro::signal_speed(primitive)
                       : std::numeric_limits<amrex::Real>::infinity();
          });
  if (!(maximum_signal > 0.0) || !std::isfinite(maximum_signal)) {
    amrex::Abort("hydro state produced an invalid signal speed");
  }

  return cfl * minimum_spacing / maximum_signal;
}

int evaluate_rhs(pyquokka::plugin::TaskContext const &context,
                 pyquokka::plugin::ParameterLookup const &parameters,
                 HydroViews const &views, HydroFluxes const &fluxes,
                 pyquokka::plugin::RealParameter const &gamma_parameter,
                 pyquokka::plugin::RealParameter const &cfl_parameter) {
  auto const gamma = parameters.get(gamma_parameter);
  auto const cfl = parameters.get(cfl_parameter);
  if (!pyquokka::hydro::valid_gamma(gamma) || !(cfl > 0.0 && cfl <= 1.0) ||
      context.dt < 0.0 || !periodic_domain(context)) {
    amrex::Abort("invalid hydro parameters, timestep, or periodic boundaries");
  }

  auto const density_view = views.density;
  auto const momentum_view = views.momentum;
  auto const energy_view = views.total_energy;
  if (density_view.region() != momentum_view.region() ||
      density_view.region() != energy_view.region()) {
    amrex::Abort("invalid hydro state views");
  }

  using PrimitiveCell = pyquokka::GrownCell<hydro_stencil>;
  auto const primitive_scratch = pyquokka::derive_cells<
      hydro_stencil, PrimitiveVelocity, PrimitivePressure, PrimitiveSoundSpeed>(
      density_view, [=] AMREX_GPU_DEVICE(PrimitiveCell cell) noexcept {
        auto const primitive = pyquokka::hydro::conserved_to_primitive(
            density_view.at(cell), momentum_view.at(cell),
            energy_view.at(cell), gamma);
        return amrex::makeTuple(
            pyquokka::QuantityAccess::make<PrimitiveVelocity>(
                primitive.velocity),
            pyquokka::QuantityAccess::make<PrimitivePressure>(
                primitive.pressure),
            pyquokka::QuantityAccess::make<PrimitiveSoundSpeed>(
                primitive.sound_speed));
      });
  PrimitiveViews const primitives{
      density_view, primitive_scratch.view<0>(), primitive_scratch.view<1>(),
      primitive_scratch.view<2>(), energy_view};

  pyquokka::for_each_axis([&](auto axis_tag) {
    constexpr Axis A = axis_tag.value;
    auto const density_flux = fluxes.density.axis<A>();
    auto const momentum_flux = fluxes.momentum.axis<A>();
    auto const energy_flux = fluxes.total_energy.axis<A>();
    auto const valid =
        amrex::enclosedCells(density_flux.region(), static_cast<int>(A));
    if (momentum_flux.region() != density_flux.region() ||
        energy_flux.region() != density_flux.region() ||
        !density_view.region().contains(
            amrex::grow(valid, reconstruction_ghost_cells))) {
      amrex::Abort("invalid hydro face-flux views");
    }

    pyquokka::for_each_face(
        density_flux,
        [=] AMREX_GPU_DEVICE(pyquokka::LoopFace<A> face) noexcept {
          auto const left_minus = primitive_beside<-2>(primitives, face);
          auto const left_center = primitive_beside<-1>(primitives, face);
          auto const right_center = primitive_beside<0>(primitives, face);
          auto const right_plus = primitive_beside<1>(primitives, face);

          auto const primitive_left = pyquokka::hydro::reconstruct_plm(
              left_minus, left_center, right_center, +1, gamma);
          auto const primitive_right = pyquokka::hydro::reconstruct_plm(
              left_center, right_center, right_plus, -1, gamma);

          EulerFaceFlux const flux = pyquokka::hydro::euler_hllc_flux(
              primitive_left, primitive_right, gamma, A);

          density_flux.store(face, flux.mass);
          momentum_flux.store(face, flux.momentum);
          energy_flux.store(face, flux.total_energy);
        });
  });
  amrex::Gpu::streamSynchronize();
  return 0;
}

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Field density("org.pyquokka.hydro.mass_density.cell_average@1");
  density.dimensions(DimensionSpec::mass_density())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);

  Field momentum("org.pyquokka.hydro.momentum_density.cell_average@1");
  momentum.shape({3})
      .dimensions(DimensionSpec::momentum_density())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);

  Field total_energy("org.pyquokka.hydro.total_energy_density.cell_average@1");
  total_energy.dimensions(DimensionSpec::energy_density())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);

  RealParameter gamma("gamma", 5.0 / 3.0);
  RealParameter cfl("cfl", 0.4);
  cfl.mutable_at("AFTER_COARSE_STEP");

  Plugin plugin("org.pyquokka.hydro", "0.1.0");
  auto &component =
      plugin.add(Component::operator_component("org.pyquokka.hydro:euler_hllc"));

  component.field(density)
      .field(momentum)
      .field(total_energy)
      .provides({Capability::dt_constraint(density), Capability::flux(density),
                 Capability::flux(momentum), Capability::flux(total_energy)})
      .task(typed_task("EulerHllcFlux")
                .method_of_lines()
                .scope(Scope::level)
                .reads<HydroViews>(
                    read_field<Density, hydro_stencil>(density),
                    read_field<Momentum, hydro_stencil>(momentum),
                    read_field<TotalEnergy, hydro_stencil>(total_energy))
                .contributes_flux<HydroFluxes>(
                    flux_field<Density>(density), flux_field<Momentum>(momentum),
                    flux_field<TotalEnergy>(total_energy))
                .timestep([gamma, cfl](TaskContext const &context,
                                       ParameterLookup const &params,
                                       HydroViews const &views) {
                  return dt_constraint(context, params, views, gamma, cfl);
                })
                .evaluate_rhs([gamma, cfl](TaskContext const &context,
                                           ParameterLookup const &params,
                                           HydroViews const &views,
                                           HydroFluxes const &fluxes) {
                  return evaluate_rhs(context, params, views, fluxes, gamma,
                                      cfl);
                })
                .build())
      .parameter(gamma)
      .parameter(cfl)
      .expose_field("density", density)
      .expose_field("momentum", momentum)
      .expose_field("total_energy", total_energy);
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
