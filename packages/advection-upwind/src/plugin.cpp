#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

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

const pyquokka_operator_api_v3 api = {sizeof(pyquokka_operator_api_v3), 3,
                                      dt_constraint, advance};

constexpr const char *scalar =
    "org.pyquokka.test.advected_scalar.cell_average@1";
constexpr const char *flux = "org.pyquokka.test.advected_scalar.face_flux@1";
constexpr const char *velocity_semantic =
    "org.pyquokka.test.constant_advection_velocity@1";
constexpr int vector_shape[] = {AMREX_SPACEDIM};
constexpr pyquokka_semantic_descriptor_v3 semantics[] = {
    {scalar,
     "float64",
     {0, nullptr},
     "dimensionless",
     PYQUOKKA_CENTERING_CELL_V3,
     "cell_average",
     PYQUOKKA_PERSISTENCE_CHECKPOINTED_V3,
     "conserved"},
    {flux,
     "float64",
     {0, nullptr},
     "scalar_per_time",
     PYQUOKKA_CENTERING_FACE_V3,
     "face_average",
     PYQUOKKA_PERSISTENCE_TRANSIENT_V3,
     "flux"},
    {velocity_semantic,
     "float64",
     {1, vector_shape},
     "length_per_time",
     PYQUOKKA_CENTERING_CELL_V3,
     "constant",
     PYQUOKKA_PERSISTENCE_TRANSIENT_V3,
     "none"}};
constexpr pyquokka_field_schema_v3 fields[] = {
    {scalar, PYQUOKKA_CENTERING_CELL_V3, 1, "float64",
     PYQUOKKA_PERSISTENCE_CHECKPOINTED_V3, "always",
     "conservative_cell_average"}};
constexpr const char *owns[] = {scalar};
constexpr const char *provides[] = {
    "field:org.pyquokka.test.advected_scalar.cell_average@1",
    "service:org.pyquokka.test.constant_advection_velocity@1",
    "effect:explicit_advance:org.pyquokka.test.advected_scalar.cell_average@1",
    "dt_constraint:org.pyquokka.test.advected_scalar.cell_average@1",
    "flux:org.pyquokka.test.advected_scalar.cell_average@1"};
constexpr const char *create_authority[] = {
    "next:org.pyquokka.test.advected_scalar.cell_average@1"};
constexpr const char *contribute_authority[] = {
    "flux:org.pyquokka.test.advected_scalar.cell_average@1"};
constexpr const char *task_reads[] = {scalar};
constexpr pyquokka_task_contract_v3 tasks[] = {{"UpwindAdvance",
                                                {1, task_reads},
                                                {1, create_authority},
                                                {1, contribute_authority},
                                                -1,
                                                1,
                                                "level",
                                                0}};
constexpr amrex::Real default_velocity[AMREX_SPACEDIM] = {1.0};
constexpr pyquokka_parameter_v3 parameters[] = {
    {"cfl",
     PYQUOKKA_PARAMETER_REAL_V3,
     0,
     0.8,
     {0, nullptr},
     nullptr,
     "AFTER_COARSE_STEP"},
    {"velocity",
     PYQUOKKA_PARAMETER_REAL_VECTOR_V3,
     0,
     0.0,
     {AMREX_SPACEDIM, default_velocity},
     nullptr,
     nullptr}};
constexpr pyquokka_exposed_field_v3 exposed_fields[] = {{"scalar", scalar}};
constexpr pyquokka_component_contract_v3 contract = {
    sizeof(pyquokka_component_contract_v3),
    3,
    semantics,
    3,
    fields,
    1,
    {1, owns},
    {5, provides},
    {0, nullptr},
    {1, create_authority},
    {1, contribute_authority},
    tasks,
    1,
    parameters,
    2,
    exposed_fields,
    1};

} // namespace

extern "C" PYQUOKKA_EXPORT int
pyquokka_register_plugin_v3(pyquokka_plugin_registry_v3 *registry) {
  if (registry == nullptr || registry->api_version != 3 ||
      registry->struct_size < sizeof(pyquokka_plugin_registry_v3) ||
      registry->register_component == nullptr) {
    return 1;
  }
  if (std::strcmp(pyquokka_runtime_sdk_build_id_v1(), PYQUOKKA_SDK_BUILD_ID) !=
      0) {
    return 2;
  }
  const pyquokka_component_v3 component = {sizeof(pyquokka_component_v3),
                                           3,
                                           PYQUOKKA_COMPONENT_OPERATOR_V3,
                                           "org.pyquokka.advection:upwind",
                                           &contract,
                                           &api};
  return registry->register_component(registry->context, &component);
}
