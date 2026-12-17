// This prototype is not a canonical style reference.
// Read RISKS.md and docs/plugin-authoring.md before adapting this code.

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Reduce.H>

#include <pyquokka/hydro/ideal_gas_hllc.hpp>
#include <pyquokka/source/v1/plugin.hpp>

#include <cmath>
#include <limits>

namespace {

using pyquokka::hydro::ConservedState;
using pyquokka::hydro::EulerFlux;

constexpr int reconstruction_ghost_cells = 2;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE pyquokka::hydro::PrimitiveState
primitive_at(amrex::Array4<amrex::Real const> const &rho,
             amrex::Array4<amrex::Real const> const &momentum,
             amrex::Array4<amrex::Real const> const &total_energy, int i, int j,
             int k, amrex::Real gamma) noexcept {
  ConservedState state{};
  state.density = rho(i, j, k);
  state.total_energy = total_energy(i, j, k);
  for (int component = 0; component < 3; ++component) {
    state.momentum[component] = momentum(i, j, k, component);
  }
  return pyquokka::hydro::conserved_to_primitive(state, gamma);
}

bool periodic_domain(pyquokka::plugin::TaskContext const &context) {
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    if (context.periodic[direction] == 0) {
      return false;
    }
  }
  return true;
}

bool valid_views(pyquokka::RealCellReadView const &density,
                 pyquokka::RealCellReadView const &momentum,
                 pyquokka::RealCellReadView const &energy) {
  return density.ok() && density.components() == 1 && momentum.ok() &&
         momentum.components() == 3 && energy.ok() &&
         energy.components() == 1 && density.region() == momentum.region() &&
         density.region() == energy.region();
}

amrex::Real
dt_constraint(pyquokka::plugin::OperatorInvocation const &invocation,
              pyquokka::plugin::Field const &density,
              pyquokka::plugin::Field const &momentum,
              pyquokka::plugin::Field const &energy,
              pyquokka::plugin::RealParameter const &gamma_parameter,
              pyquokka::plugin::RealParameter const &cfl_parameter) {
  auto const gamma = invocation.get(gamma_parameter);
  auto const cfl = invocation.get(cfl_parameter);
  auto const &context = invocation.context();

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

  auto const &density_view = invocation.read(density);
  auto const &momentum_view = invocation.read(momentum);
  auto const &energy_view = invocation.read(energy);
  if (!valid_views(density_view, momentum_view, energy_view)) {
    amrex::Abort("invalid hydro state views");
  }

  auto valid = density_view.region();
  valid.grow(-reconstruction_ghost_cells);
  if (!valid.ok()) {
    amrex::Abort("invalid hydro stencil region");
  }

  auto const rho = density_view.array();
  auto const mom = momentum_view.array();
  auto const total_energy = energy_view.array();

  amrex::ReduceOps<amrex::ReduceOpMax> reduce_ops;
  amrex::ReduceData<amrex::Real> reduce_data(reduce_ops);

  reduce_ops.eval(valid, reduce_data,
                  [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                      -> amrex::GpuTuple<amrex::Real> {
                    ConservedState state{};
                    state.density = rho(i, j, k);
                    state.total_energy = total_energy(i, j, k);
                    for (int component = 0; component < 3; ++component) {
                      state.momentum[component] = mom(i, j, k, component);
                    }
                    auto const primitive =
                        pyquokka::hydro::conserved_to_primitive(state, gamma);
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

int evaluate_rhs(pyquokka::plugin::OperatorInvocation const &invocation,
                 pyquokka::plugin::Field const &density,
                 pyquokka::plugin::Field const &momentum,
                 pyquokka::plugin::Field const &energy,
                 pyquokka::plugin::RealParameter const &gamma_parameter,
                 pyquokka::plugin::RealParameter const &cfl_parameter) {
  auto const gamma = invocation.get(gamma_parameter);
  auto const cfl = invocation.get(cfl_parameter);
  auto const &context = invocation.context();
  if (!pyquokka::hydro::valid_gamma(gamma) || !(cfl > 0.0 && cfl <= 1.0) ||
      context.dt < 0.0 || !periodic_domain(context)) {
    amrex::Abort("invalid hydro parameters, timestep, or periodic boundaries");
  }

  auto const &density_view = invocation.read(density);
  auto const &momentum_view = invocation.read(momentum);
  auto const &energy_view = invocation.read(energy);
  if (!valid_views(density_view, momentum_view, energy_view)) {
    amrex::Abort("invalid hydro state views");
  }

  auto const rho = density_view.array();
  auto const mom = momentum_view.array();
  auto const total_energy = energy_view.array();

  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    auto const &density_flux_view = invocation.flux(density, direction);
    auto const &momentum_flux_view = invocation.flux(momentum, direction);
    auto const &energy_flux_view = invocation.flux(energy, direction);
    auto const valid =
        amrex::enclosedCells(density_flux_view.region(), direction);
    if (!density_flux_view.ok() || density_flux_view.components() != 1 ||
        !momentum_flux_view.ok() || momentum_flux_view.components() != 3 ||
        !energy_flux_view.ok() || energy_flux_view.components() != 1 ||
        momentum_flux_view.region() != density_flux_view.region() ||
        energy_flux_view.region() != density_flux_view.region() ||
        !density_view.region().contains(
            amrex::grow(valid, reconstruction_ghost_cells))) {
      amrex::Abort("invalid hydro face-flux views");
    }

    auto const mass_flux = density_flux_view.array();
    auto const momentum_flux = momentum_flux_view.array();
    auto const total_energy_flux = energy_flux_view.array();
    auto const face_box = density_flux_view.region();

    amrex::ParallelFor(
        face_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          int delta_i = 0;
          int delta_j = 0;
          if (direction == 0) {
            delta_i = 1;
          }
#if AMREX_SPACEDIM == 2
          if (direction == 1) {
            delta_j = 1;
          }
#endif

          auto const left_minus = primitive_at(
              rho, mom, total_energy, i - 2 * delta_i, j - 2 * delta_j, k,
              gamma);
          auto const left_center = primitive_at(
              rho, mom, total_energy, i - delta_i, j - delta_j, k, gamma);
          auto const right_center =
              primitive_at(rho, mom, total_energy, i, j, k, gamma);
          auto const right_plus = primitive_at(
              rho, mom, total_energy, i + delta_i, j + delta_j, k, gamma);

          auto const primitive_left = pyquokka::hydro::reconstruct_plm(
              left_minus, left_center, right_center, +1, gamma);
          auto const primitive_right = pyquokka::hydro::reconstruct_plm(
              left_center, right_center, right_plus, -1, gamma);

          EulerFlux const flux = pyquokka::hydro::hllc_flux(
              primitive_left, primitive_right, gamma, direction);

          mass_flux(i, j, k) = flux.mass;
          total_energy_flux(i, j, k) = flux.total_energy;
          for (int component = 0; component < 3; ++component) {
            momentum_flux(i, j, k, component) = flux.momentum[component];
          }
        });
  }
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
      .task(Task("EulerHllcFlux")
                .method_of_lines()
                .reads({density, momentum, total_energy})
                .contributes_flux(
                    {density.flux(), momentum.flux(), total_energy.flux()})
                .footprint(-2, 2)
                .scope(Scope::level)
                .timestep([density, momentum, total_energy, gamma,
                           cfl](OperatorInvocation const &call) {
                  return dt_constraint(call, density, momentum, total_energy,
                                       gamma, cfl);
                })
                .evaluate_rhs([density, momentum, total_energy, gamma,
                               cfl](OperatorInvocation const &call) {
                  return evaluate_rhs(call, density, momentum, total_energy,
                                      gamma, cfl);
                }))
      .parameter(gamma)
      .parameter(cfl)
      .expose_field("density", density)
      .expose_field("momentum", momentum)
      .expose_field("total_energy", total_energy);
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
