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
    return -1.0;
  }

  amrex::Real minimum_spacing = std::numeric_limits<amrex::Real>::infinity();
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    if (!(context.dx[direction] > 0.0)) {
      return -1.0;
    }
    minimum_spacing = amrex::min(minimum_spacing, context.dx[direction]);
  }

  auto const &density_view = invocation.read(density);
  auto const &momentum_view = invocation.read(momentum);
  auto const &energy_view = invocation.read(energy);
  if (!valid_views(density_view, momentum_view, energy_view)) {
    return -1.0;
  }

  auto valid = density_view.region();
  valid.grow(-1);
  if (!valid.ok()) {
    return -1.0;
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
    return -1.0;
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
    return 1;
  }

  auto const &density_view = invocation.read(density);
  auto const &momentum_view = invocation.read(momentum);
  auto const &energy_view = invocation.read(energy);
  if (!valid_views(density_view, momentum_view, energy_view)) {
    return 1;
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
        !density_view.region().contains(amrex::grow(valid, 1))) {
      return 1;
    }

    auto const mass_flux = density_flux_view.array();
    auto const momentum_flux = momentum_flux_view.array();
    auto const total_energy_flux = energy_flux_view.array();
    auto const face_box = density_flux_view.region();

    amrex::ParallelFor(
        face_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          int left_i = i;
          int left_j = j;
          int left_k = k;

          if (direction == 0) {
            --left_i;
          }
#if AMREX_SPACEDIM == 2
          if (direction == 1) {
            --left_j;
          }
#endif

          ConservedState left{};
          left.density = rho(left_i, left_j, left_k);
          left.total_energy = total_energy(left_i, left_j, left_k);
          for (int component = 0; component < 3; ++component) {
            left.momentum[component] = mom(left_i, left_j, left_k, component);
          }

          ConservedState right{};
          right.density = rho(i, j, k);
          right.total_energy = total_energy(i, j, k);
          for (int component = 0; component < 3; ++component) {
            right.momentum[component] = mom(i, j, k, component);
          }

          auto const primitive_left =
              pyquokka::hydro::conserved_to_primitive(left, gamma);
          auto const primitive_right =
              pyquokka::hydro::conserved_to_primitive(right, gamma);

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

struct EulerHllcComponent;

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Field density("org.pyquokka.hydro.mass_density.cell_average@1");
  density.dimensions("mass_per_volume")
      .centering(Centering::cell, "cell_average")
      .persistence(Persistence::checkpointed)
      .conservation_role("conserved");

  Field momentum("org.pyquokka.hydro.momentum_density.cell_average@1");
  momentum.shape({3})
      .dimensions("mass_per_area_per_time")
      .centering(Centering::cell, "cell_average")
      .persistence(Persistence::checkpointed)
      .conservation_role("conserved");

  Field total_energy("org.pyquokka.hydro.total_energy_density.cell_average@1");
  total_energy.dimensions("energy_per_volume")
      .centering(Centering::cell, "cell_average")
      .persistence(Persistence::checkpointed)
      .conservation_role("conserved");

  RealParameter gamma("gamma", 5.0 / 3.0);
  RealParameter cfl("cfl", 0.4);
  cfl.mutable_at("AFTER_COARSE_STEP");

  Plugin plugin("org.pyquokka.hydro", "0.1.0");
  auto &component =
      plugin.add(Component::operator_component<EulerHllcComponent>(
          "org.pyquokka.hydro:euler_hllc"));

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
                .footprint(-1, 1)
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
