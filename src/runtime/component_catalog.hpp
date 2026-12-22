// ABOUTME: Declares the immutable native compiled-component catalog.
// ABOUTME: Owns registered source plugins directly without a C-ABI layer.
#pragma once

#include "graph.hpp"

#include <map>
#include <string>
#include <vector>

namespace pyquokka::plugin {
class Component;
class Plugin;
} // namespace pyquokka::plugin

namespace pyquokka::runtime {

struct LoadedComponent {
  compiler::ComponentContract contract;
  plugin::Component const *component = nullptr;
};

struct CompiledPluginRecord {
  std::string id;
  std::string version;
  std::vector<std::string> components;
};

void register_compiled_plugin(plugin::Plugin (*factory)()) noexcept;
std::map<std::string, LoadedComponent> const &compiled_components();
std::vector<CompiledPluginRecord> const &compiled_plugin_records();
std::vector<compiler::ResolvedNode>
expand_integrator(plugin::Component const *component, int max_level,
                  int refinement_ratio, bool subcycling, bool split_sources);

} // namespace pyquokka::runtime
