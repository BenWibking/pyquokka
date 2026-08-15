#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include <cstring>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":1,\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
    "\",\"manifest_schema\":1,\"plugin_id\":\"org.pyquokka.integrator\","
    "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":\"26.08\","
    "\"real_precision\":\"double\",\"sdk_build_id\":\""
    PYQUOKKA_SDK_BUILD_ID "\"}")

namespace {

int emit(pyquokka_graph_builder_v2* builder,
         pyquokka_graph_node_v2 const* nodes, std::size_t count) {
  if (builder == nullptr || builder->api_version != 2 ||
      builder->struct_size < sizeof(pyquokka_graph_builder_v2) ||
      builder->append == nullptr) {
    return 1;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (builder->append(builder->context, &nodes[index]) != 0) return 2;
  }
  return 0;
}

int expand(int max_level, int refinement_ratio, int subcycling,
           pyquokka_graph_builder_v2* builder) {
  constexpr int no_level = -1;
  constexpr pyquokka_graph_node_v2 single_level[] = {
      {PYQUOKKA_NODE_BEGIN_COARSE_STEP_V2, no_level, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_FILL_GHOSTS_V2, 0, PYQUOKKA_TIME_T_V2, 0, 0},
      {PYQUOKKA_NODE_ADVANCE_V2, 0, PYQUOKKA_TIME_NONE_V2, 1, 0},
      {PYQUOKKA_NODE_DIAGNOSTICS_V2, no_level, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_STEERING_SAFE_POINT_V2, no_level, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_OPTIONAL_CHECKPOINT_V2, no_level, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_COMMIT_COARSE_STEP_V2, 0, PYQUOKKA_TIME_NONE_V2, 0, 0}};
  constexpr pyquokka_graph_node_v2 two_level[] = {
      {PYQUOKKA_NODE_BEGIN_COARSE_STEP_V2, no_level, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_ZERO_FLUX_REGISTER_V2, 0, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_FILL_GHOSTS_V2, 0, PYQUOKKA_TIME_T_V2, 0, 0},
      {PYQUOKKA_NODE_ADVANCE_V2, 0, PYQUOKKA_TIME_NONE_V2, 1, 0},
      {PYQUOKKA_NODE_FILL_PATCH_V2, 1, PYQUOKKA_TIME_T_V2, 0, 0},
      {PYQUOKKA_NODE_ADVANCE_V2, 1, PYQUOKKA_TIME_NONE_V2, 2, 0},
      {PYQUOKKA_NODE_COMMIT_FINE_SUBSTEP_V2, 1, PYQUOKKA_TIME_HALF_V2, 0, 0},
      {PYQUOKKA_NODE_FILL_PATCH_V2, 1, PYQUOKKA_TIME_HALF_V2, 0, 1},
      {PYQUOKKA_NODE_ADVANCE_V2, 1, PYQUOKKA_TIME_NONE_V2, 2, 0},
      {PYQUOKKA_NODE_COMMIT_FINE_SUBSTEP_V2, 1, PYQUOKKA_TIME_FULL_V2, 0, 0},
      {PYQUOKKA_NODE_REFLUX_V2, 0, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_AVERAGE_DOWN_V2, 0, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_DIAGNOSTICS_V2, no_level, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_STEERING_SAFE_POINT_V2, no_level, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_OPTIONAL_CHECKPOINT_V2, no_level, PYQUOKKA_TIME_NONE_V2, 0, 0},
      {PYQUOKKA_NODE_COMMIT_COARSE_STEP_V2, 0, PYQUOKKA_TIME_NONE_V2, 0, 0}};
  if (max_level == 0) {
    return emit(builder, single_level,
                sizeof(single_level) / sizeof(single_level[0]));
  }
  if (max_level != 1 || refinement_ratio != 2 || subcycling != 1) return 3;
  return emit(builder, two_level, sizeof(two_level) / sizeof(two_level[0]));
}

const pyquokka_integrator_api_v2 api = {
    sizeof(pyquokka_integrator_api_v2), 2, expand};

constexpr const char* provides[] = {"service:SynchronizedAMRHierarchy"};
constexpr const char* requirements[] = {
    "effect:explicit_advance:org.pyquokka.test.advected_scalar.cell_average@1",
    "dt_constraint:org.pyquokka.test.advected_scalar.cell_average@1"};
constexpr pyquokka_component_contract_v2 contract = {
    sizeof(pyquokka_component_contract_v2), 2, nullptr, 0, nullptr, 0,
    {0, nullptr}, {1, provides}, {2, requirements}, {0, nullptr},
    {0, nullptr}, nullptr, 0, nullptr, 0, nullptr, 0};

} // namespace

extern "C" PYQUOKKA_EXPORT int
pyquokka_register_plugin_v2(pyquokka_plugin_registry_v2* registry) {
  if (registry == nullptr || registry->api_version != 2 ||
      registry->struct_size < sizeof(pyquokka_plugin_registry_v2) ||
      registry->register_component == nullptr) {
    return 1;
  }
  if (std::strcmp(pyquokka_runtime_sdk_build_id_v1(),
                  PYQUOKKA_SDK_BUILD_ID) != 0) {
    return 2;
  }
  const pyquokka_component_v2 component = {
      sizeof(pyquokka_component_v2), 2, PYQUOKKA_COMPONENT_INTEGRATOR_V1,
      "org.pyquokka.integrator:subcycled_forward_euler", &contract, &api};
  return registry->register_component(registry->context, &component);
}
