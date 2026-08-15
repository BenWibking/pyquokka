#pragma once

#include "graph.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace pyquokka::runtime {

struct LoadedComponent {
  compiler::ComponentContract contract;
  std::uintptr_t api_pointer = 0;
};

class LoadedPlugin {
public:
  LoadedPlugin(std::string distribution, std::string path,
               std::string manifest_json, std::string dso_sha256,
               std::map<std::string, LoadedComponent> components, void *handle);
  ~LoadedPlugin();

  LoadedPlugin(LoadedPlugin const &) = delete;
  LoadedPlugin &operator=(LoadedPlugin const &) = delete;

  std::string distribution;
  std::string path;
  std::string manifest_json;
  std::string dso_sha256;
  std::map<std::string, LoadedComponent> components;

private:
  void *handle_ = nullptr;
};

std::shared_ptr<LoadedPlugin> load_plugin(std::string const &distribution,
                                          std::string const &path);
std::vector<compiler::Node> expand_integrator(std::uintptr_t api_pointer,
                                              int max_level,
                                              int refinement_ratio,
                                              bool subcycling);

} // namespace pyquokka::runtime
