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

struct HydroViews {
  CellReadView<Density> density;
  CellReadView<Momentum> momentum;
  CellReadView<TotalEnergy> total_energy;
};

struct HydroFluxes {
  DirectionalFluxView<Density> density;
  DirectionalFluxView<Momentum> momentum;
  DirectionalFluxView<TotalEnergy> total_energy;
};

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

  auto const valid = density_view.valid_box(reconstruction_ghost_cells);
  if (!valid.ok()) {
    amrex::Abort("invalid hydro stencil region");
  }

  amrex::ReduceOps<amrex::ReduceOpMax> reduce_ops;
  amrex::ReduceData<amrex::Real> reduce_data(reduce_ops);

  reduce_ops.eval(valid, reduce_data,
                  [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                      -> amrex::GpuTuple<amrex::Real> {
                    auto const primitive =
                        pyquokka::hydro::conserved_to_primitive(
                            density_view.at(i, j, k),
                            momentum_view.at(i, j, k),
                            energy_view.at(i, j, k), gamma);
                    return {pyquokka::hydro::valid(primitive)
                                ? pyquokka::hydro::signal_speed(primitive)
                                : std::numeric_limits<amrex::Real>::infinity()};
                  });

  amrex::Real const maximum_signal = amrex::get<0>(reduce_data.value());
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

    auto const face_box = density_flux.region();
    amrex::ParallelFor(
        face_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          constexpr int di = (A == Axis::x) ? 1 : 0;
          constexpr int dj = (A == Axis::y) ? 1 : 0;
          constexpr int dk = (A == Axis::z) ? 1 : 0;

          auto primitive_at = [&](int ci, int cj, int ck) noexcept {
            return pyquokka::hydro::conserved_to_primitive(
                density_view.at(ci, cj, ck), momentum_view.at(ci, cj, ck),
                energy_view.at(ci, cj, ck), gamma);
          };

          auto const left_minus =
              primitive_at(i - 2 * di, j - 2 * dj, k - 2 * dk);
          auto const left_center = primitive_at(i - di, j - dj, k - dk);
          auto const right_center = primitive_at(i, j, k);
          auto const right_plus = primitive_at(i + di, j + dj, k + dk);

          auto const primitive_left = pyquokka::hydro::reconstruct_plm(
              left_minus, left_center, right_center, +1, gamma);
          auto const primitive_right = pyquokka::hydro::reconstruct_plm(
              left_center, right_center, right_plus, -1, gamma);

          EulerFaceFlux const flux = pyquokka::hydro::euler_hllc_flux(
              primitive_left, primitive_right, gamma, A);

          density_flux.store(i, j, k, flux.mass);
          momentum_flux.store(i, j, k, flux.momentum);
          energy_flux.store(i, j, k, flux.total_energy);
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

  auto const stencil = isotropic_stencil(reconstruction_ghost_cells);
  component.field(density)
      .field(momentum)
      .field(total_energy)
      .provides({Capability::dt_constraint(density), Capability::flux(density),
                 Capability::flux(momentum), Capability::flux(total_energy)})
      .task(typed_task("EulerHllcFlux")
                .method_of_lines()
                .scope(Scope::level)
                .reads<HydroViews>(read_field<Density>(density, stencil),
                                   read_field<Momentum>(momentum, stencil),
                                   read_field<TotalEnergy>(total_energy, stencil))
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
