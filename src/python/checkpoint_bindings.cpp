// ABOUTME: Adapts Python checkpoint values to the native typed checkpoint
// module. ABOUTME: Collective AMReX I/O and schema validation remain entirely
// in C++.
#include "checkpoint_bindings.hpp"

#include "checkpoint.hpp"
#include "value_conversion.hpp"

#include <nanobind/stl/string.h>

#include <filesystem>
#include <string>
#include <utility>

namespace nb = nanobind;

namespace {

using pyquokka::compiler::Value;
using pyquokka::native::value_to_python;

Value::Object object_from_python(nb::handle value, std::string_view name) {
  return pyquokka::native::object_from_python(value, name, "checkpoint");
}

Value::Array array_from_python(nb::handle value, std::string_view name) {
  return pyquokka::native::array_from_python(value, name, "checkpoint");
}

nb::dict restart_record(pyquokka::runtime::RestartRecord const &record) {
  nb::dict result;
  result["header"] = value_to_python(record.header.canonical());
  result["software_manifest"] = value_to_python(record.software_manifest);
  result["simulation_plan"] = value_to_python(record.simulation_plan);
  result["diagnostics"] = value_to_python(record.diagnostics);
  Value::Object states;
  for (auto const &[instance_id, encoded] : record.diagnostic_state)
    states.emplace(instance_id, encoded);
  result["diagnostic_state"] = value_to_python(states);
  result["steering_log"] = value_to_python(record.steering_log);
  result["boundary_outflow"] = value_to_python(Value::Array(
      record.boundary_outflow.begin(), record.boundary_outflow.end()));
  nb::list levels;
  for (auto const &level : record.levels)
    levels.append(value_to_python(level.metadata.canonical()));
  result["levels"] = std::move(levels);
  return result;
}

} // namespace

void bind_native_checkpoint(nb::module_ &module) {
  nb::exception<pyquokka::runtime::CheckpointMismatch>(
      module, "NativeCheckpointMismatchError", PyExc_RuntimeError);
  module.def(
      "inspect_checkpoint",
      [](std::string const &path, nb::dict software_manifest,
         nb::dict simulation_plan) {
        return restart_record(pyquokka::runtime::CheckpointManager::inspect(
            std::filesystem::path(path),
            object_from_python(software_manifest, "software manifest"),
            object_from_python(simulation_plan, "simulation plan")));
      },
      nb::arg("path"), nb::arg("software_manifest"),
      nb::arg("simulation_plan"));
  module.def(
      "verify_checkpoint_identity",
      [](std::string const &path, std::string const &build_id,
         std::string const &native_extension_sha256,
         nb::sequence compiled_components) {
        return value_to_python(
            pyquokka::runtime::CheckpointManager::verify_identity(
                std::filesystem::path(path),
                {build_id, native_extension_sha256,
                 array_from_python(compiled_components,
                                   "compiled components")}));
      },
      nb::arg("path"), nb::arg("build_id"), nb::arg("native_extension_sha256"),
      nb::arg("compiled_components"));
}
