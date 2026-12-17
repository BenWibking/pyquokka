// This prototype is not a canonical style reference.
// Read RISKS.md and docs/plugin-authoring.md before adapting this code.

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

#include <pyquokka/physics/hydro.hpp>
#include <pyquokka/source/v1/plugin.hpp>

#include <cmath>
#include <limits>

namespace {

using pyquokka::Axis;
using pyquokka::FluxOf;
using pyquokka::hydro::AdvectedScalar;

amrex::Real
dt_constraint(pyquokka::plugin::OperatorInvocation const &invocation,
              pyquokka::plugin::RealVectorParameter<AMREX_SPACEDIM> const
                  &velocity_parameter,
              pyquokka::plugin::RealParameter const &cfl_parameter) {
  auto const velocity = invocation.get(velocity_parameter);
  auto const cfl = invocation.get(cfl_parameter);
  auto const &context = invocation.context();
  if (cfl <= 0.0 || cfl > 1.0) {
    amrex::Abort("advection CFL must be in (0, 1]");
  }
  amrex::Real constraint = std::numeric_limits<amrex::Real>::infinity();
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    if (context.dx[direction] <= 0.0) {
      amrex::Abort("advection cell spacing must be positive");
    }
    if (velocity[direction] != 0.0) {
      constraint = amrex::min(constraint, cfl * context.dx[direction] /
                                              std::abs(velocity[direction]));
    }
  }
  return constraint;
}

int evaluate_rhs(pyquokka::plugin::OperatorInvocation const &invocation,
                 pyquokka::plugin::Field const &scalar,
                 pyquokka::plugin::RealVectorParameter<AMREX_SPACEDIM> const
                     &velocity_parameter,
                 pyquokka::plugin::RealParameter const &cfl_parameter) {
  auto const velocity = invocation.get(velocity_parameter);
  auto const cfl = invocation.get(cfl_parameter);
  auto const &context = invocation.context();
  auto const old_state = invocation.read_as<AdvectedScalar>(scalar);
  auto const first_flux = invocation.flux_as<AdvectedScalar, Axis::x>(scalar);
  auto const valid_box = amrex::enclosedCells(first_flux.region(), 0);
  if (!old_state.region().contains(amrex::grow(valid_box, 1)) ||
      context.dt < 0.0 || cfl <= 0.0 || cfl > 1.0) {
    amrex::Abort("invalid advection state, flux, or timestep binding");
  }

  pyquokka::for_each_axis([&](auto axis_tag) {
    constexpr Axis A = axis_tag.value;
    constexpr int direction = static_cast<int>(A);
    auto const face_flux = invocation.flux_as<AdvectedScalar, A>(scalar);
    if (face_flux.region() != amrex::surroundingNodes(valid_box, direction) ||
        context.dx[direction] <= 0.0) {
      amrex::Abort("invalid advection face geometry");
    }
    auto const flux_box = face_flux.region();
    auto const speed = velocity[direction];
    amrex::ParallelFor(
        flux_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          constexpr int di = (A == Axis::x) ? 1 : 0;
          constexpr int dj = (A == Axis::y) ? 1 : 0;
          constexpr int dk = (A == Axis::z) ? 1 : 0;
          int const shift = speed >= 0.0 ? -1 : 0;
          auto const upwind =
              old_state.at(i + shift * di, j + shift * dj, k + shift * dk);
          face_flux.store(
              i, j, k, FluxOf<AdvectedScalar>::from_raw(speed * upwind.raw()));
        });
  });

  amrex::Gpu::streamSynchronize();
  return 0;
}

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Field scalar("org.pyquokka.test.advected_scalar.cell_average@1");
  scalar.dimensions(DimensionSpec::dimensionless())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);
  SemanticType velocity_type("org.pyquokka.test.constant_advection_velocity@1");
  velocity_type.shape({AMREX_SPACEDIM})
      .dimensions(DimensionSpec::velocity())
      .centering(Centering::cell, Sampling::constant)
      .persistence(Persistence::transient)
      .frame(Frame::grid);
  RealParameter cfl("cfl", 0.8);
  cfl.mutable_at("AFTER_COARSE_STEP");
#if (AMREX_SPACEDIM == 1)
  RealVectorParameter<AMREX_SPACEDIM> velocity("velocity", {1.0});
#else
  RealVectorParameter<AMREX_SPACEDIM> velocity("velocity", {1.0, 0.0});
#endif

  Plugin plugin("org.pyquokka.advection", "0.1.0");
  auto &component =
      plugin.add(Component::operator_component("org.pyquokka.advection:upwind"));
  component.field(scalar)
      .semantic_type(velocity_type)
      .provides({Capability::service(velocity_type),
                 Capability::dt_constraint(scalar), Capability::flux(scalar)})
      .task(Task("UpwindAdvance")
                .method_of_lines()
                .reads({scalar})
                .contributes_flux({scalar.flux()})
                .footprint(-1, 1)
                .scope(Scope::level)
                .timestep(
                    [scalar, velocity, cfl](OperatorInvocation const &call) {
                      return dt_constraint(call, velocity, cfl);
                    })
                .evaluate_rhs(
                    [scalar, velocity, cfl](OperatorInvocation const &call) {
                      return evaluate_rhs(call, scalar, velocity, cfl);
                    }))
      .parameter(cfl)
      .parameter(velocity)
      .expose_field("scalar", scalar);
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
