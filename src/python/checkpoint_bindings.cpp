// ABOUTME: Adapts Python checkpoint values to the native typed checkpoint
// module. ABOUTME: Collective AMReX I/O and schema validation remain entirely
// in C++.
#include "checkpoint_bindings.hpp"

#include "checkpoint.hpp"

#include <pybind11/stl.h>

#include <filesystem>
#include <string>
#include <utility>

namespace py = pybind11;

namespace {

using pyquokka::compiler::Value;

Value value_from_python(py::handle value) {
  if (value.is_none())
    return nullptr;
  if (py::isinstance<py::bool_>(value))
    return py::cast<bool>(value);
  if (py::isinstance<py::int_>(value))
    return py::cast<std::int64_t>(value);
  if (py::isinstance<py::float_>(value))
    return py::cast<double>(value);
  if (py::isinstance<py::str>(value))
    return py::cast<std::string>(value);
  if (py::isinstance<py::dict>(value)) {
    Value::Object result;
    for (auto const &[key, child] : py::reinterpret_borrow<py::dict>(value)) {
      result.emplace(py::cast<std::string>(key), value_from_python(child));
    }
    return result;
  }
  if (py::isinstance<py::sequence>(value)) {
    Value::Array result;
    for (auto const &child : py::reinterpret_borrow<py::sequence>(value)) {
      result.push_back(value_from_python(child));
    }
    return result;
  }
  throw py::type_error("checkpoint values must be JSON-compatible");
}

Value::Object object_from_python(py::handle value, std::string_view name) {
  auto converted = value_from_python(value);
  auto *object = std::get_if<Value::Object>(&converted.storage);
  if (object == nullptr)
    throw py::type_error(std::string(name) + " must be a mapping");
  return std::move(*object);
}

Value::Array array_from_python(py::handle value, std::string_view name) {
  auto converted = value_from_python(value);
  auto *array = std::get_if<Value::Array>(&converted.storage);
  if (array == nullptr)
    throw py::type_error(std::string(name) + " must be a sequence");
  return std::move(*array);
}

py::object value_to_python(Value const &value) {
  return std::visit(
      [](auto const &item) -> py::object {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) {
          return py::none();
        } else if constexpr (std::is_same_v<T, Value::Array>) {
          py::list result;
          for (auto const &child : item)
            result.append(value_to_python(child));
          return std::move(result);
        } else if constexpr (std::is_same_v<T, Value::Object>) {
          py::dict result;
          for (auto const &[key, child] : item)
            result[py::str(key)] = value_to_python(child);
          return std::move(result);
        } else {
          return py::cast(item);
        }
      },
      value.storage);
}

py::dict restart_record(pyquokka::runtime::RestartRecord const &record) {
  py::dict result;
  result["header"] = value_to_python(record.header.canonical());
  result["software_manifest"] = value_to_python(record.software_manifest);
  result["simulation_plan"] = value_to_python(record.simulation_plan);
  result["diagnostics"] = value_to_python(record.diagnostics);
  Value::Object states;
  for (auto const &[instance_id, encoded] : record.diagnostic_state)
    states.emplace(instance_id, encoded);
  result["diagnostic_state"] = value_to_python(states);
  result["steering_log"] = value_to_python(record.steering_log);
  py::list levels;
  for (auto const &level : record.levels)
    levels.append(value_to_python(level.metadata.canonical()));
  result["levels"] = std::move(levels);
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
      [](std::string const &path, py::dict software_manifest,
         py::dict simulation_plan) {
        return restart_record(pyquokka::runtime::CheckpointManager::inspect(
            std::filesystem::path(path),
            object_from_python(software_manifest, "software manifest"),
            object_from_python(simulation_plan, "simulation plan")));
      },
      py::arg("path"), py::arg("software_manifest"),
      py::arg("simulation_plan"));
  module.def(
      "verify_checkpoint_identity",
      [](std::string const &path, std::string const &build_id,
         std::string const &native_extension_sha256,
         py::sequence compiled_components) {
        return value_to_python(
            pyquokka::runtime::CheckpointManager::verify_identity(
                std::filesystem::path(path),
                {build_id, native_extension_sha256,
                 array_from_python(compiled_components,
                                   "compiled components")}));
      },
      py::arg("path"), py::arg("build_id"), py::arg("native_extension_sha256"),
      py::arg("compiled_components"));
}
