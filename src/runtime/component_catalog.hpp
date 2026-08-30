#pragma once

#include "graph.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace pyquokka::plugin {
class Plugin;
}

namespace pyquokka::runtime {

struct LoadedComponent {
  compiler::ComponentContract contract;
  std::uintptr_t api_pointer = 0;
};

struct CompiledPluginRecord {
  std::string id;
  std::string version;
  std::vector<std::string> components;
};

void register_compiled_plugin(plugin::Plugin const &plugin) noexcept;
std::map<std::string, LoadedComponent> const &compiled_components();
std::vector<CompiledPluginRecord> const &compiled_plugin_records();
std::vector<compiler::Node> expand_integrator(std::uintptr_t api_pointer,
                                              int max_level,
                                              int refinement_ratio,
                                              bool subcycling);

} // namespace pyquokka::runtime
