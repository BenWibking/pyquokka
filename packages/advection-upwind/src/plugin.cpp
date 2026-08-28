#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

#include <pyquokka/plugin.hpp>

#include <cmath>
#include <cstring>
#include <limits>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":" PYQUOKKA_STRINGIFY(PYQUOKKA_SPACEDIM)
    ",\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
    "\",\"manifest_schema\":1,\"plugin_id\":\"org.pyquokka.advection\","
    "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":\"26.08\","
    "\"real_precision\":\"double\",\"sdk_build_id\":\"" PYQUOKKA_SDK_BUILD_ID
    "\"}")

namespace {

pyquokka_runtime_parameter_value_v3 const *
parameter(pyquokka_runtime_parameters_v3 parameters, char const *name) {
  for (std::size_t index = 0; index < parameters.size; ++index) {
    if (parameters.data[index].name != nullptr &&
        std::strcmp(parameters.data[index].name, name) == 0) {
      return &parameters.data[index];
    }
  }
  return nullptr;
}

bool advection_parameters(pyquokka_runtime_parameters_v3 parameters,
                          amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> &velocity,
                          amrex::Real &cfl) {
  auto const *velocity_value = parameter(parameters, "velocity");
  auto const *cfl_value = parameter(parameters, "cfl");
  if (velocity_value == nullptr || cfl_value == nullptr ||
      velocity_value->kind != PYQUOKKA_PARAMETER_REAL_VECTOR_V3 ||
      velocity_value->real_vector.size != AMREX_SPACEDIM ||
      velocity_value->real_vector.data == nullptr ||
      cfl_value->kind != PYQUOKKA_PARAMETER_REAL_V3) {
    return false;
  }
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    velocity[direction] = velocity_value->real_vector.data[direction];
  }
  cfl = cfl_value->real;
  return true;
}

amrex::Real dt_constraint(pyquokka_cell_read_span_v3,
                          pyquokka_task_context_v3 context,
                          pyquokka_runtime_parameters_v3 parameters) {
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> velocity{};
  amrex::Real cfl = 0.0;
  if (!advection_parameters(parameters, velocity, cfl)) {
    return -1.0;
  }
  if (cfl <= 0.0 || cfl > 1.0) {
    return -1.0;
  }
  amrex::Real constraint = std::numeric_limits<amrex::Real>::infinity();
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    if (context.dx[direction] <= 0.0) {
      return -1.0;
    }
    if (velocity[direction] != 0.0) {
      constraint = amrex::min(
          constraint,
          cfl * context.dx[direction] / std::abs(velocity[direction]));
    }
  }
  return constraint;
}

int advance(pyquokka_cell_read_span_v3 reads,
            pyquokka_cell_write_span_v3 creates,
            pyquokka_face_flux_span_v3 contributes,
            pyquokka_task_context_v3 context,
            pyquokka_runtime_parameters_v3 parameters) {
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> velocity{};
  amrex::Real cfl = 0.0;
  if (reads.size != 1 || creates.size != 1 ||
      contributes.size != AMREX_SPACEDIM ||
      !advection_parameters(parameters, velocity, cfl)) {
    return 1;
  }
  auto const &old_state = reads.data[0].view;
  auto const &next_state = creates.data[0].view;
  auto const &valid_box = next_state.region();
  if (!old_state.ok() || !next_state.ok() ||
      !old_state.region().contains(amrex::grow(valid_box, 1)) ||
      context.dt < 0.0) {
    return 1;
  }

  auto const old = old_state.array();
  auto const next = next_state.array();
  amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM> flux{};
  for (std::size_t index = 0; index < contributes.size; ++index) {
    auto const &view = contributes.data[index].view;
    int const direction = view.direction();
    if (!view.ok() || direction < 0 || direction >= AMREX_SPACEDIM ||
        view.region() != amrex::surroundingNodes(valid_box, direction) ||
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

  amrex::ParallelFor(valid_box, [=] AMREX_GPU_DEVICE(int i, int j,
                                                     int k) noexcept {
        amrex::Real divergence =
            (flux[0](i + 1, j, k) - flux[0](i, j, k)) / context.dx[0];
#if (AMREX_SPACEDIM == 2)
    divergence +=
        (flux[1](i, j + 1, k) - flux[1](i, j, k)) / context.dx[1];
#endif
        next(i, j, k) = old(i, j, k) - context.dt * divergence;
      });
  amrex::Gpu::streamSynchronize();
  return 0;
}

constexpr const char *scalar =
    "org.pyquokka.test.advected_scalar.cell_average@1";
constexpr const char *flux = "org.pyquokka.test.advected_scalar.face_flux@1";
constexpr const char *velocity_semantic =
    "org.pyquokka.test.constant_advection_velocity@1";
pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  constexpr char const *next_scalar =
      "next:org.pyquokka.test.advected_scalar.cell_average@1";
  constexpr char const *scalar_flux =
      "flux:org.pyquokka.test.advected_scalar.cell_average@1";

  Plugin plugin;
  auto &component = plugin.add(Component::operator_component(
      "org.pyquokka.advection:upwind", {dt_constraint, advance}));
  component
      .semantic(Semantic(scalar)
                    .dimensions("dimensionless")
                    .centering(Centering::cell, "cell_average")
                    .persistence(Persistence::checkpointed)
                    .conservation_role("conserved"))
      .semantic(Semantic(flux)
                    .dimensions("scalar_per_time")
                    .centering(Centering::face, "face_average")
                    .persistence(Persistence::transient)
                    .conservation_role("flux"))
      .semantic(Semantic(velocity_semantic)
                    .shape({AMREX_SPACEDIM})
                    .dimensions("length_per_time")
                    .centering(Centering::cell, "constant")
                    .persistence(Persistence::transient))
      .field(Field(scalar))
      .owns({scalar})
      .provides(
          {"field:org.pyquokka.test.advected_scalar.cell_average@1",
           "service:org.pyquokka.test.constant_advection_velocity@1",
           "effect:explicit_advance:org.pyquokka.test.advected_scalar.cell_"
           "average@1",
           "dt_constraint:org.pyquokka.test.advected_scalar.cell_average@1",
           scalar_flux})
      .task(Task("UpwindAdvance")
                .reads({scalar})
                .creates({next_scalar})
                .contributes({scalar_flux})
                .footprint(-1, 1)
                .scope(Scope::level))
      .parameter(Parameter::real("cfl", 0.8).mutable_at("AFTER_COARSE_STEP"))
#if (AMREX_SPACEDIM == 1)
      .parameter(Parameter::real_vector("velocity", {1.0}))
#else
      .parameter(Parameter::real_vector("velocity", {1.0, 0.0}))
#endif
      .expose_field("scalar", scalar);
  return plugin;
}

} // namespace

PYQUOKKA_PLUGIN(plugin_definition)
