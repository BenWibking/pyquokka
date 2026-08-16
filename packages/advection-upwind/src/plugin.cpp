#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include <cmath>
#include <cstring>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":1,\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
    "\",\"manifest_schema\":1,\"plugin_id\":\"org.pyquokka.advection\","
    "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":\"26.08\","
    "\"real_precision\":\"double\",\"sdk_build_id\":\"" PYQUOKKA_SDK_BUILD_ID
    "\"}")

namespace {

pyquokka_runtime_parameter_value_v2 const *
parameter(pyquokka_runtime_parameters_v2 parameters, char const *name) {
  for (std::size_t index = 0; index < parameters.size; ++index) {
    if (parameters.data[index].name != nullptr &&
        std::strcmp(parameters.data[index].name, name) == 0) {
      return &parameters.data[index];
    }
  }
  return nullptr;
}

bool advection_parameters(pyquokka_runtime_parameters_v2 parameters,
                          amrex::Real &velocity, amrex::Real &cfl) {
  auto const *velocity_value = parameter(parameters, "velocity");
  auto const *cfl_value = parameter(parameters, "cfl");
  if (velocity_value == nullptr || cfl_value == nullptr ||
      velocity_value->kind != PYQUOKKA_PARAMETER_REAL_VECTOR_V2 ||
      velocity_value->real_vector.size == 0 ||
      velocity_value->real_vector.data == nullptr ||
      cfl_value->kind != PYQUOKKA_PARAMETER_REAL_V2) {
    return false;
  }
  velocity = velocity_value->real_vector.data[0];
  cfl = cfl_value->real;
  return true;
}

amrex::Real dt_constraint(pyquokka_cell_read_span_1d_v2,
                          pyquokka_task_context_1d_v2 context,
                          pyquokka_runtime_parameters_v2 parameters) {
  amrex::Real velocity = 0.0;
  amrex::Real cfl = 0.0;
  if (!advection_parameters(parameters, velocity, cfl)) {
    return -1.0;
  }
  if (context.dx <= 0.0 || cfl <= 0.0 || cfl > 1.0 || velocity == 0.0) {
    return -1.0;
  }
  return cfl * context.dx / std::abs(velocity);
}

int advance(pyquokka_cell_read_span_1d_v2 reads,
            pyquokka_cell_write_span_1d_v2 creates,
            pyquokka_face_flux_span_1d_v2 contributes,
            pyquokka_task_context_1d_v2 context,
            pyquokka_runtime_parameters_v2 parameters) {
  amrex::Real velocity = 0.0;
  amrex::Real cfl = 0.0;
  if (reads.size != 1 || creates.size != 1 || contributes.size != 1 ||
      !advection_parameters(parameters, velocity, cfl)) {
    return 1;
  }
  auto const &old_state = reads.data[0].view;
  auto const &next_state = creates.data[0].view;
  auto const &face_flux = contributes.data[0].view;
  auto const &valid_box = next_state.region();
  auto const expected_flux_box = amrex::surroundingNodes(valid_box, 0);
  if (!old_state.ok() || !next_state.ok() || !face_flux.ok() ||
      !old_state.region().contains(amrex::grow(valid_box, 1)) ||
      face_flux.region() != expected_flux_box || context.dx <= 0.0 ||
      context.dt < 0.0) {
    return 1;
  }

  auto const old = old_state.array();
  auto const next = next_state.array();
  auto const flux = face_flux.array();
  amrex::ParallelFor(expected_flux_box,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       int const source = velocity >= 0.0 ? i - 1 : i;
                       flux(i, j, k) = velocity * old(source, j, k);
                     });

  amrex::Real const scale = context.dt / context.dx;
  amrex::ParallelFor(valid_box, [=] AMREX_GPU_DEVICE(int i, int j,
                                                     int k) noexcept {
    next(i, j, k) = old(i, j, k) - scale * (flux(i + 1, j, k) - flux(i, j, k));
  });
  amrex::Gpu::streamSynchronize();
  return 0;
}

const pyquokka_operator_api_v2 api = {sizeof(pyquokka_operator_api_v2), 2,
                                      dt_constraint, advance};

constexpr const char *scalar =
    "org.pyquokka.test.advected_scalar.cell_average@1";
constexpr const char *flux = "org.pyquokka.test.advected_scalar.face_flux@1";
constexpr const char *velocity_semantic =
    "org.pyquokka.test.constant_advection_velocity@1";
constexpr int vector_shape[] = {1};
constexpr pyquokka_semantic_descriptor_v2 semantics[] = {
    {scalar,
     "float64",
     {0, nullptr},
     "dimensionless",
     PYQUOKKA_CENTERING_CELL_V2,
     "cell_average",
     PYQUOKKA_PERSISTENCE_CHECKPOINTED_V2,
     "conserved"},
    {flux,
     "float64",
     {0, nullptr},
     "scalar_per_time",
     PYQUOKKA_CENTERING_FACE_V2,
     "face_average",
     PYQUOKKA_PERSISTENCE_TRANSIENT_V2,
     "flux"},
    {velocity_semantic,
     "float64",
     {1, vector_shape},
     "length_per_time",
     PYQUOKKA_CENTERING_CELL_V2,
     "constant",
     PYQUOKKA_PERSISTENCE_TRANSIENT_V2,
     "none"}};
constexpr pyquokka_field_schema_v2 fields[] = {
    {scalar, PYQUOKKA_CENTERING_CELL_V2, 1, "float64",
     PYQUOKKA_PERSISTENCE_CHECKPOINTED_V2, "always",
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
constexpr pyquokka_task_contract_v2 tasks[] = {{"UpwindAdvance",
                                                {1, task_reads},
                                                {1, create_authority},
                                                {1, contribute_authority},
                                                -1,
                                                1,
                                                "level",
                                                0}};
constexpr amrex::Real default_velocity[] = {1.0};
constexpr pyquokka_parameter_v2 parameters[] = {
    {"cfl",
     PYQUOKKA_PARAMETER_REAL_V2,
     0,
     0.8,
     {0, nullptr},
     nullptr,
     "AFTER_COARSE_STEP"},
    {"velocity",
     PYQUOKKA_PARAMETER_REAL_VECTOR_V2,
     0,
     0.0,
     {1, default_velocity},
     nullptr,
     nullptr}};
constexpr pyquokka_exposed_field_v2 exposed_fields[] = {{"scalar", scalar}};
constexpr pyquokka_component_contract_v2 contract = {
    sizeof(pyquokka_component_contract_v2),
    2,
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
pyquokka_register_plugin_v2(pyquokka_plugin_registry_v2 *registry) {
  if (registry == nullptr || registry->api_version != 2 ||
      registry->struct_size < sizeof(pyquokka_plugin_registry_v2) ||
      registry->register_component == nullptr) {
    return 1;
  }
  if (std::strcmp(pyquokka_runtime_sdk_build_id_v1(), PYQUOKKA_SDK_BUILD_ID) !=
      0) {
    return 2;
  }
  const pyquokka_component_v2 component = {sizeof(pyquokka_component_v2),
                                           2,
                                           PYQUOKKA_COMPONENT_OPERATOR_V2,
                                           "org.pyquokka.advection:upwind",
                                           &contract,
                                           &api};
  return registry->register_component(registry->context, &component);
}
