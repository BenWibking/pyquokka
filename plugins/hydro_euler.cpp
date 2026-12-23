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

// One PrimitiveState per cell, stored as separate quantities.
template <pyquokka::Stencil S> struct PrimitiveViews {
  CellReadView<Density, S> density;
  CellReadView<PrimitiveVelocity, S> velocity;
  CellReadView<PrimitivePressure, S> pressure;
  CellReadView<PrimitiveSoundSpeed, S> sound_speed;
  CellReadView<TotalEnergy, S> total_energy;
};

// Assembles the PrimitiveState that `read` finds in each view.
template <pyquokka::Stencil S, typename Read>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    pyquokka::hydro::PrimitiveState
    read_primitive(PrimitiveViews<S> const &views, Read const &read) noexcept {
  pyquokka::hydro::PrimitiveState result{};
  result.density = read(views.density).raw();
  result.velocity = read(views.velocity).raw();
  result.pressure = read(views.pressure).raw();
  result.sound_speed = read(views.sound_speed).raw();
  result.total_energy = read(views.total_energy).raw();
  return result;
}

// Primitive state of the cell `offset` steps along axis A.
template <Axis A, int offset, pyquokka::Stencil S, typename Cell>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    pyquokka::hydro::PrimitiveState
    primitive_along(PrimitiveViews<S> const &views, Cell cell) noexcept {
  return read_primitive(views, [=](auto const &view) noexcept {
    return view.template along<A, offset>(cell);
  });
}

// Primitive state of the cell at (face index + normal) along the face's axis.
template <int normal, pyquokka::Stencil S, Axis A>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    pyquokka::hydro::PrimitiveState
    primitive_beside(PrimitiveViews<S> const &views,
                     pyquokka::LoopFace<A> face) noexcept {
  return read_primitive(views, [=](auto const &view) noexcept {
    return view.template neighbor<normal>(face);
  });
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
  PrimitiveViews<hydro_stencil> const primitives{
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

    // Reconstruct each cell once along this axis, storing the states just
    // inside its low and high faces. One cell beyond the update box is needed
    // so that every face has a cell on both sides.
    constexpr auto reach = pyquokka::plugin::axis_stencil(A, 1);
    auto const edges = pyquokka::derive_cells<
        reach, Density, PrimitiveVelocity, PrimitivePressure,
        PrimitiveSoundSpeed, TotalEnergy, Density, PrimitiveVelocity,
        PrimitivePressure, PrimitiveSoundSpeed, TotalEnergy>(
        density_view,
        [=] AMREX_GPU_DEVICE(pyquokka::GrownCell<reach> cell) noexcept {
          auto const minus = primitive_along<A, -1>(primitives, cell);
          auto const center = primitive_along<A, 0>(primitives, cell);
          auto const plus = primitive_along<A, 1>(primitives, cell);
          auto const low =
              pyquokka::hydro::reconstruct_plm(minus, center, plus, -1, gamma);
          auto const high =
              pyquokka::hydro::reconstruct_plm(minus, center, plus, +1, gamma);
          using pyquokka::QuantityAccess;
          return amrex::makeTuple(
              QuantityAccess::make<Density>(low.density),
              QuantityAccess::make<PrimitiveVelocity>(low.velocity),
              QuantityAccess::make<PrimitivePressure>(low.pressure),
              QuantityAccess::make<PrimitiveSoundSpeed>(low.sound_speed),
              QuantityAccess::make<TotalEnergy>(low.total_energy),
              QuantityAccess::make<Density>(high.density),
              QuantityAccess::make<PrimitiveVelocity>(high.velocity),
              QuantityAccess::make<PrimitivePressure>(high.pressure),
              QuantityAccess::make<PrimitiveSoundSpeed>(high.sound_speed),
              QuantityAccess::make<TotalEnergy>(high.total_energy));
        });
    PrimitiveViews<reach> const low_edge{
        edges.template view<0>(), edges.template view<1>(),
        edges.template view<2>(), edges.template view<3>(),
        edges.template view<4>()};
    PrimitiveViews<reach> const high_edge{
        edges.template view<5>(), edges.template view<6>(),
        edges.template view<7>(), edges.template view<8>(),
        edges.template view<9>()};

    pyquokka::for_each_face(
        density_flux,
        [=] AMREX_GPU_DEVICE(pyquokka::LoopFace<A> face) noexcept {
          auto const primitive_left = primitive_beside<-1>(high_edge, face);
          auto const primitive_right = primitive_beside<0>(low_edge, face);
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
