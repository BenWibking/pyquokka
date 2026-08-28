#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

#include <pyquokka/plugin.hpp>

#include <cmath>
#include <limits>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":" PYQUOKKA_STRINGIFY(
        PYQUOKKA_SPACEDIM) ",\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
                           "\",\"manifest_schema\":1,\"plugin_id\":\"org."
                           "pyquokka.advection\","
                           "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":"
                           "\"26.08\","
                           "\"real_precision\":\"double\",\"sdk_build_id\":"
                           "\"" PYQUOKKA_SDK_BUILD_ID "\"}")

namespace {

amrex::Real
dt_constraint(pyquokka::plugin::OperatorInvocation const &invocation,
              pyquokka::plugin::RealVectorParameter<AMREX_SPACEDIM> const
                  &velocity_parameter,
              pyquokka::plugin::RealParameter const &cfl_parameter) {
  auto const velocity = invocation.get(velocity_parameter);
  auto const cfl = invocation.get(cfl_parameter);
  auto const &context = invocation.context();
  if (cfl <= 0.0 || cfl > 1.0) {
    return -1.0;
  }
  amrex::Real constraint = std::numeric_limits<amrex::Real>::infinity();
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    if (context.dx[direction] <= 0.0) {
      return -1.0;
    }
    if (velocity[direction] != 0.0) {
      constraint = amrex::min(constraint, cfl * context.dx[direction] /
                                              std::abs(velocity[direction]));
    }
  }
  return constraint;
}

int advance(pyquokka::plugin::OperatorInvocation const &invocation,
            pyquokka::plugin::Semantic const &scalar,
            pyquokka::plugin::RealVectorParameter<AMREX_SPACEDIM> const
                &velocity_parameter,
            pyquokka::plugin::RealParameter const &cfl_parameter) {
  auto const velocity = invocation.get(velocity_parameter);
  auto const cfl = invocation.get(cfl_parameter);
  auto const &context = invocation.context();
  auto const &old_state = invocation.read(scalar);
  auto const &next_state = invocation.create(scalar);
  auto const &valid_box = next_state.region();
  if (!old_state.ok() || !next_state.ok() ||
      !old_state.region().contains(amrex::grow(valid_box, 1)) ||
      context.dt < 0.0) {
    return 1;
  }

  auto const old = old_state.array();
  auto const next = next_state.array();
  amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM> flux{};
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    auto const &view = invocation.flux(scalar, direction);
    if (view.region() != amrex::surroundingNodes(valid_box, direction) ||
        context.dx[direction] <= 0.0) {
      return 1;
    }
    flux[direction] = view.array();
    auto const flux_box = view.region();
    auto const speed = velocity[direction];
    amrex::ParallelFor(
        flux_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          int source_i = i;
          int source_j = j;
          if (direction == 0) {
            source_i += speed >= 0.0 ? -1 : 0;
          } else {
            source_j += speed >= 0.0 ? -1 : 0;
          }
          flux[direction](i, j, k) = speed * old(source_i, source_j, k);
        });
  }

  amrex::ParallelFor(
      valid_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        amrex::Real divergence =
            (flux[0](i + 1, j, k) - flux[0](i, j, k)) / context.dx[0];
#if (AMREX_SPACEDIM == 2)
        divergence += (flux[1](i, j + 1, k) - flux[1](i, j, k)) / context.dx[1];
#endif
        next(i, j, k) = old(i, j, k) - context.dt * divergence;
      });
  amrex::Gpu::streamSynchronize();
  return 0;
}

struct UpwindComponent;

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Semantic scalar("org.pyquokka.test.advected_scalar.cell_average@1");
  scalar.dimensions("dimensionless")
      .centering(Centering::cell, "cell_average")
      .persistence(Persistence::checkpointed)
      .conservation_role("conserved");
  Semantic flux("org.pyquokka.test.advected_scalar.face_flux@1");
  flux.dimensions("scalar_per_time")
      .centering(Centering::face, "face_average")
      .persistence(Persistence::transient)
      .conservation_role("flux");
  Semantic velocity_semantic("org.pyquokka.test.constant_advection_velocity@1");
  velocity_semantic.shape({AMREX_SPACEDIM})
      .dimensions("length_per_time")
      .centering(Centering::cell, "constant")
      .persistence(Persistence::transient);
  RealParameter cfl("cfl", 0.8);
  cfl.mutable_at("AFTER_COARSE_STEP");
#if (AMREX_SPACEDIM == 1)
  RealVectorParameter<AMREX_SPACEDIM> velocity("velocity", {1.0});
#else
  RealVectorParameter<AMREX_SPACEDIM> velocity("velocity", {1.0, 0.0});
#endif

  Plugin plugin;
  auto &component = plugin.add(Component::operator_component<UpwindComponent>(
      "org.pyquokka.advection:upwind"));
  component.semantic(scalar)
      .semantic(flux)
      .semantic(velocity_semantic)
      .field(Field(scalar))
      .owns({scalar})
      .provides({Capability::field(scalar),
                 Capability::service(velocity_semantic),
                 Capability::explicit_advance(scalar),
                 Capability::dt_constraint(scalar), Capability::flux(scalar)})
      .task(
          Task("UpwindAdvance")
              .reads({scalar})
              .creates({scalar.next()})
              .contributes({scalar.flux()})
              .footprint(-1, 1)
              .scope(Scope::level)
              .timestep(
                  [scalar, velocity, cfl](OperatorInvocation const &call) {
                    return dt_constraint(call, velocity, cfl);
                  })
              .advance([scalar, velocity, cfl](OperatorInvocation const &call) {
                return advance(call, scalar, velocity, cfl);
              }))
      .parameter(cfl)
      .parameter(velocity)
      .expose_field("scalar", scalar);
  return plugin;
}

} // namespace

PYQUOKKA_PLUGIN(plugin_definition)
