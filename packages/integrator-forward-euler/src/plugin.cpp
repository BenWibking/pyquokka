#include <pyquokka/plugin.hpp>

#include <vector>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":" PYQUOKKA_STRINGIFY(PYQUOKKA_SPACEDIM)
    ",\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
    "\",\"manifest_schema\":1,\"plugin_id\":\"org.pyquokka.integrator\","
    "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":\"26.08\","
    "\"real_precision\":\"double\",\"sdk_build_id\":\"" PYQUOKKA_SDK_BUILD_ID
    "\"}")

namespace {

int emit(pyquokka_graph_builder_v3 *builder,
         pyquokka_graph_node_v3 const *nodes, std::size_t count) {
  if (builder == nullptr || builder->api_version != 3 ||
      builder->struct_size < sizeof(pyquokka_graph_builder_v3) ||
      builder->append == nullptr) {
    return 1;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (builder->append(builder->context, &nodes[index]) != 0)
      return 2;
  }
  return 0;
}

int expand(int max_level, int refinement_ratio, int subcycling,
           pyquokka_graph_builder_v3 *builder) {
  constexpr int no_level = -1;
  if (max_level < 0 || max_level > 2 || refinement_ratio != 2 ||
      subcycling != 1) {
    return 3;
  }
  std::vector<pyquokka_graph_node_v3> nodes;
  nodes.push_back({PYQUOKKA_NODE_BEGIN_COARSE_STEP_V3, no_level,
                   PYQUOKKA_TIME_NONE_V3, 0, 0});
  auto append_level = [&](auto const &self, int level, int dt_divisor) -> void {
    if (level < max_level) {
      nodes.push_back({PYQUOKKA_NODE_MAYBE_REGRID_V3, level,
                       PYQUOKKA_TIME_NONE_V3, 0, 0});
    }
    if (level < max_level) {
      nodes.push_back({PYQUOKKA_NODE_ZERO_FLUX_REGISTER_V3, level,
                       PYQUOKKA_TIME_NONE_V3, 0, 0});
    }
    nodes.push_back({level == 0 ? PYQUOKKA_NODE_FILL_GHOSTS_V3
                                : PYQUOKKA_NODE_FILL_PATCH_V3,
                     level, PYQUOKKA_TIME_NONE_V3, 0, 0});
    nodes.push_back({PYQUOKKA_NODE_ADVANCE_V3, level,
                     PYQUOKKA_TIME_NONE_V3, dt_divisor, 0});
    if (level < max_level) {
      for (int substep = 0; substep < refinement_ratio; ++substep) {
        self(self, level + 1, dt_divisor * refinement_ratio);
      }
      nodes.push_back({PYQUOKKA_NODE_REFLUX_V3, level,
                       PYQUOKKA_TIME_NONE_V3, 0, 0});
      nodes.push_back({PYQUOKKA_NODE_AVERAGE_DOWN_V3, level,
                       PYQUOKKA_TIME_NONE_V3, 0, 0});
    }
    if (level > 0) {
      nodes.push_back({PYQUOKKA_NODE_COMMIT_FINE_SUBSTEP_V3, level,
                       PYQUOKKA_TIME_NONE_V3, 0, 0});
    }
  };
  append_level(append_level, 0, 1);
  nodes.push_back({PYQUOKKA_NODE_DIAGNOSTICS_V3, no_level,
                   PYQUOKKA_TIME_NONE_V3, 0, 0});
  nodes.push_back({PYQUOKKA_NODE_STEERING_SAFE_POINT_V3, no_level,
                   PYQUOKKA_TIME_NONE_V3, 0, 0});
  nodes.push_back({PYQUOKKA_NODE_OPTIONAL_CHECKPOINT_V3, no_level,
                   PYQUOKKA_TIME_NONE_V3, 0, 0});
  nodes.push_back({PYQUOKKA_NODE_COMMIT_COARSE_STEP_V3, 0,
                   PYQUOKKA_TIME_NONE_V3, 0, 0});
  return emit(builder, nodes.data(), nodes.size());
}

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Plugin plugin;
  auto &component = plugin.add(Component::integrator_component(
      "org.pyquokka.integrator:subcycled_forward_euler", {expand}));
  component.provides({"service:SynchronizedAMRHierarchy"});
  return plugin;
}

} // namespace

PYQUOKKA_PLUGIN(plugin_definition)
