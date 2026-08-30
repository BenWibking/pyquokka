// ABOUTME: Adapts paths and opaque JSON payloads to the native checkpoint
// module. ABOUTME: Collective AMReX I/O and validation remain entirely in C++
// runtime code.
#include "checkpoint_bindings.hpp"

#include "amr_hierarchy.hpp"
#include "checkpoint.hpp"

#include <pybind11/stl.h>

#include <filesystem>
#include <string>

namespace py = pybind11;

namespace {

py::dict restart_record(pyquokka::runtime::RestartRecord const &record) {
  py::dict result;
  result["header_json"] = record.header_json;
  result["diagnostics_json"] = record.diagnostics_json;
  result["diagnostic_state_json"] = record.diagnostic_state_json;
  result["steering_log_jsonl"] = record.steering_log_jsonl;
  return result;
}

} // namespace

void bind_native_checkpoint(py::module_ &module) {
  py::register_exception<pyquokka::runtime::CheckpointExists>(
      module, "NativeCheckpointExistsError", PyExc_FileExistsError);
  py::register_exception<pyquokka::runtime::CheckpointMismatch>(
      module, "NativeCheckpointMismatchError", PyExc_RuntimeError);
  module.def(
      "inspect_checkpoint",
      [](std::string const &path, std::string const &software_manifest_json,
         std::string const &simulation_plan_json) {
        return restart_record(pyquokka::runtime::CheckpointManager::inspect(
            std::filesystem::path(path), software_manifest_json,
            simulation_plan_json));
      },
      py::arg("path"), py::arg("software_manifest_json"),
      py::arg("simulation_plan_json"));
  module.def(
      "verify_checkpoint_identity",
      [](std::string const &path, std::string const &build_id,
         std::string const &native_extension_sha256,
         std::string const &compiled_components_json) {
        pyquokka::runtime::CheckpointManager::verify_identity(
            std::filesystem::path(path),
            {build_id, native_extension_sha256, compiled_components_json});
      },
      py::arg("path"), py::arg("build_id"),
      py::arg("native_extension_sha256"),
      py::arg("compiled_components_json"));
}
