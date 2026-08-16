// ABOUTME: Adapts Python case objects and leaf callbacks to native RunSession.
// ABOUTME: Runtime policy, histories, MPI collectives, and results remain
// native.
#include "execution_bindings.hpp"

#include "amr_hierarchy.hpp"
#include "execution_runtime.hpp"

#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace pyquokka::native {

namespace {

compiler::Value value_from_python(py::handle value) {
  if (value.is_none()) {
    return nullptr;
  }
  if (py::isinstance<py::bool_>(value)) {
    return py::cast<bool>(value);
  }
  if (py::isinstance<py::int_>(value)) {
    return py::cast<std::int64_t>(value);
  }
  if (py::isinstance<py::float_>(value)) {
    return py::cast<double>(value);
  }
  if (py::isinstance<py::str>(value)) {
    return py::cast<std::string>(value);
  }
  if (py::isinstance<py::dict>(value)) {
    compiler::Value::Object result;
    for (auto const &[key, child] : py::reinterpret_borrow<py::dict>(value)) {
      result.emplace(py::cast<std::string>(key), value_from_python(child));
    }
    return result;
  }
  if (py::isinstance<py::sequence>(value)) {
    compiler::Value::Array result;
    for (auto const &child : py::reinterpret_borrow<py::sequence>(value)) {
      result.push_back(value_from_python(child));
    }
    return result;
  }
  throw py::type_error("runtime values must be JSON-compatible");
}

py::object value_to_python(compiler::Value const &value) {
  return std::visit(
      [](auto const &item) -> py::object {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) {
          return py::none();
        } else if constexpr (std::is_same_v<T, compiler::Value::Array>) {
          py::list result;
          for (auto const &child : item) {
            result.append(value_to_python(child));
          }
          return std::move(result);
        } else if constexpr (std::is_same_v<T, compiler::Value::Object>) {
          py::dict result;
          for (auto const &[key, child] : item) {
            result[py::str(key)] = value_to_python(child);
          }
          return std::move(result);
        } else {
          return py::cast(item);
        }
      },
      value.storage);
}

std::vector<runtime::ParameterBinding>
parameter_bindings(py::dict const &components) {
  std::vector<runtime::ParameterBinding> result;
  for (auto const &[instance_key, instance_handle] : components) {
    std::string const instance_id = py::cast<std::string>(instance_key);
    py::object instance = py::reinterpret_borrow<py::object>(instance_handle);
    py::dict values = py::cast<py::dict>(instance.attr("parameters"));
    py::dict policies =
        py::cast<py::dict>(instance.attr("contract").attr("parameters"));
    for (auto const &[name_handle, value_handle] : values) {
      std::string const name = py::cast<std::string>(name_handle);
      py::object policy =
          py::reinterpret_borrow<py::object>(policies[py::str(name)]);
      py::object mutable_at = policy.attr("mutable_at");
      compiler::Value native_value;
      try {
        native_value = value_from_python(value_handle);
      } catch (py::type_error const &) {
        if (mutable_at.is_none()) {
          continue;
        }
        throw;
      }
      result.push_back(runtime::ParameterBinding{
          instance_id,
          name,
          std::move(native_value),
          mutable_at.is_none()
              ? std::nullopt
              : std::optional(py::cast<std::string>(mutable_at)),
      });
    }
  }
  return result;
}

py::dict diagnostic_to_python(runtime::DiagnosticRecord const &record) {
  py::dict result;
  result["coarse_step"] = record.coarse_step;
  result["time"] = record.time;
  result["mass"] = record.mass;
  result["relative_mass_error"] = record.relative_mass_error;
  return result;
}

py::dict steering_to_python(runtime::SteeringEvent const &event) {
  py::dict result;
  result["coarse_step"] = event.coarse_step;
  result["time"] = event.time;
  result["safe_point"] = event.safe_point;
  switch (event.kind) {
  case runtime::SteeringCommandKind::SetParameter:
    result["command"] = "SetParameter";
    result["component"] = event.component_id;
    result["parameter"] = event.parameter;
    result["old"] = value_to_python(event.old_value);
    result["new"] = value_to_python(event.new_value);
    break;
  case runtime::SteeringCommandKind::SetDiagnosticInterval:
    result["command"] = "SetDiagnosticInterval";
    result["component"] = event.component_id;
    result["old"] = value_to_python(event.old_value);
    result["new"] = value_to_python(event.new_value);
    break;
  case runtime::SteeringCommandKind::RequestCheckpoint:
    result["command"] = "RequestCheckpoint";
    break;
  case runtime::SteeringCommandKind::RequestStop:
    result["command"] = "RequestStop";
    break;
  }
  return result;
}

runtime::DiagnosticRecord diagnostic_from_python(py::handle value) {
  py::dict record = py::cast<py::dict>(value);
  return {
      py::cast<int>(record["coarse_step"]),
      py::cast<double>(record["time"]),
      py::cast<double>(record["mass"]),
      py::cast<double>(record["relative_mass_error"]),
  };
}

runtime::SteeringEvent steering_from_python(py::handle value) {
  py::dict event = py::cast<py::dict>(value);
  std::string const command = py::cast<std::string>(event["command"]);
  runtime::SteeringEvent result;
  result.coarse_step = py::cast<int>(event["coarse_step"]);
  result.time = py::cast<double>(event["time"]);
  result.safe_point = py::cast<std::string>(event["safe_point"]);
  if (command == "SetParameter") {
    result.kind = runtime::SteeringCommandKind::SetParameter;
    result.component_id = py::cast<std::string>(event["component"]);
    result.parameter = py::cast<std::string>(event["parameter"]);
    result.old_value = value_from_python(event["old"]);
    result.new_value = value_from_python(event["new"]);
  } else if (command == "SetDiagnosticInterval") {
    result.kind = runtime::SteeringCommandKind::SetDiagnosticInterval;
    result.component_id = py::cast<std::string>(event["component"]);
    result.parameter = "every";
    result.old_value = value_from_python(event["old"]);
    result.new_value = value_from_python(event["new"]);
  } else if (command == "RequestCheckpoint") {
    result.kind = runtime::SteeringCommandKind::RequestCheckpoint;
  } else if (command == "RequestStop") {
    result.kind = runtime::SteeringCommandKind::RequestStop;
  } else {
    throw py::value_error("checkpoint contains an unknown steering command");
  }
  return result;
}

py::dict level_summary_to_python(runtime::LevelStateSummary const &summary) {
  py::dict result;
  result["cells"] = summary.cells;
  result["local_cells"] = summary.local_cells;
  result["fingerprint"] = summary.fingerprint;
  return result;
}

} // namespace

class PythonRunSession {
public:
  PythonRunSession(compiler::ExecutionPlan const &plan, py::object amr_core,
                   std::uintptr_t operator_api, std::uintptr_t diagnostic_api,
                   py::object operator_instance, py::object diagnostic_instance,
                   py::dict components, py::tuple steering_handlers,
                   std::string output_directory,
                   std::string software_manifest_json,
                   std::string simulation_plan_json, std::string plan_hash)
      : amr_core_(std::move(amr_core)), components_(std::move(components)),
        steering_handlers_(std::move(steering_handlers)),
        operator_instance_id_(
            py::cast<std::string>(operator_instance.attr("instance_id"))),
        diagnostic_instance_id_(
            py::cast<std::string>(diagnostic_instance.attr("instance_id"))) {
    auto steering = py::module_::import("pyquokka.steering");
    safe_point_type_ = steering.attr("SafePoint");
    status_type_ = steering.attr("Status");
    set_parameter_type_ = steering.attr("SetParameter");
    set_diagnostic_interval_type_ = steering.attr("SetDiagnosticInterval");
    request_checkpoint_type_ = steering.attr("RequestCheckpoint");
    request_stop_type_ = steering.attr("RequestStop");

    runtime::RunCallbacks callbacks;
    callbacks.steering_commands = [this](int step, double time,
                                         std::string_view safe_point) {
      return steering_commands(step, time, safe_point);
    };
    session_ = std::make_unique<runtime::RunSession>(
        plan,
        py::cast<runtime::AmrHierarchy &>(amr_core_.attr("_native_hierarchy")),
        operator_api, diagnostic_api, operator_instance_id_,
        diagnostic_instance_id_, parameter_bindings(components_),
        std::move(output_directory), std::move(software_manifest_json),
        std::move(simulation_plan_json), std::move(plan_hash),
        std::move(callbacks));
  }

  double initialize() { return session_->initialize(); }

  py::tuple restore(std::string const &path) {
    runtime::RestartRecord const record = session_->restore_fields(path);
    py::object json = py::module_::import("json");
    py::dict header =
        py::cast<py::dict>(json.attr("loads")(record.header_json));
    py::list diagnostics =
        py::cast<py::list>(json.attr("loads")(record.diagnostics_json));
    std::vector<runtime::DiagnosticRecord> native_diagnostics;
    native_diagnostics.reserve(diagnostics.size());
    for (py::handle item : diagnostics) {
      native_diagnostics.push_back(diagnostic_from_python(item));
    }
    std::vector<runtime::SteeringEvent> native_steering;
    for (std::string const &line : split_lines(record.steering_log_jsonl)) {
      if (!line.empty()) {
        native_steering.push_back(
            steering_from_python(json.attr("loads")(line)));
      }
    }
    session_->load_restart_history(std::move(native_diagnostics),
                                   std::move(native_steering));
    sync_parameters();
    return py::make_tuple(py::cast<int>(header["coarse_step"]),
                          py::cast<double>(header["time"]),
                          py::cast<double>(header["initial_mass"]));
  }

  py::dict run(double stop_time, int start_step, double start_time,
               double initial_mass) {
    auto const outcome =
        session_->run(stop_time, start_step, start_time, initial_mass);
    sync_parameters();
    return outcome_to_python(outcome);
  }

  bool checkpoint_requested() const { return session_->checkpoint_requested(); }
  void set_checkpoint_requested(bool value) {
    session_->set_checkpoint_requested(value);
  }
  bool stop_requested() const { return session_->stop_requested(); }
  void set_stop_requested(bool value) { session_->set_stop_requested(value); }

private:
  static std::vector<std::string> split_lines(std::string const &value) {
    std::vector<std::string> result;
    std::size_t start = 0;
    while (start <= value.size()) {
      auto const end = value.find('\n', start);
      result.push_back(value.substr(start, end - start));
      if (end == std::string::npos) {
        break;
      }
      start = end + 1;
    }
    return result;
  }

  std::vector<runtime::SteeringCommand>
  steering_commands(int step, double time, std::string_view safe_point_name) {
    py::object safe_point = safe_point_type_(std::string(safe_point_name));
    py::object status = status_type_(step, time, safe_point);
    std::vector<runtime::SteeringCommand> result;
    for (py::handle registration_handle : steering_handlers_) {
      py::object registration =
          py::reinterpret_borrow<py::object>(registration_handle);
      py::object registered_safe_point = registration.attr("safe_point");
      if (!registered_safe_point.equal(safe_point)) {
        continue;
      }
      py::object returned = registration.attr("callback")(status);
      if (returned.is_none()) {
        continue;
      }
      for (py::handle command :
           py::reinterpret_borrow<py::sequence>(returned)) {
        result.push_back(command_from_python(command));
      }
    }
    return result;
  }

  runtime::SteeringCommand command_from_python(py::handle handle) const {
    py::object command = py::reinterpret_borrow<py::object>(handle);
    if (py::isinstance(command, set_parameter_type_)) {
      return {
          runtime::SteeringCommandKind::SetParameter,
          py::cast<std::string>(command.attr("component").attr("instance_id")),
          py::cast<std::string>(command.attr("name")),
          value_from_python(command.attr("value"))};
    }
    if (py::isinstance(command, set_diagnostic_interval_type_)) {
      return {
          runtime::SteeringCommandKind::SetDiagnosticInterval,
          py::cast<std::string>(command.attr("diagnostic").attr("instance_id")),
          "every", value_from_python(command.attr("every"))};
    }
    if (py::isinstance(command, request_checkpoint_type_)) {
      return {runtime::SteeringCommandKind::RequestCheckpoint};
    }
    if (py::isinstance(command, request_stop_type_)) {
      return {runtime::SteeringCommandKind::RequestStop};
    }
    throw py::type_error("unsupported steering command");
  }

  void sync_parameters() {
    for (auto const &[instance_key, instance_handle] : components_) {
      std::string const instance_id = py::cast<std::string>(instance_key);
      py::object instance = py::reinterpret_borrow<py::object>(instance_handle);
      py::dict values = py::cast<py::dict>(instance.attr("parameters"));
      for (auto const &[name_handle, ignored] : values) {
        (void)ignored;
        std::string const name = py::cast<std::string>(name_handle);
        try {
          values[py::str(name)] =
              value_to_python(session_->parameter(instance_id, name));
        } catch (std::out_of_range const &) {
        }
      }
    }
  }

  static py::dict outcome_to_python(runtime::RunOutcome const &outcome) {
    py::dict result;
    result["final_time"] = outcome.final_time;
    result["coarse_steps"] = outcome.coarse_steps;
    py::dict state;
    state["coarse"] = level_summary_to_python(outcome.state.coarse);
    state["fine"] =
        outcome.state.fine
            ? py::object(level_summary_to_python(*outcome.state.fine))
            : py::none();
    state["fine_coarse_bounds"] =
        outcome.state.fine_coarse_bounds
            ? py::object(
                  py::make_tuple(outcome.state.fine_coarse_bounds->first,
                                 outcome.state.fine_coarse_bounds->second))
            : py::none();
    result["state"] = std::move(state);
    py::list diagnostics;
    for (auto const &record : outcome.diagnostics) {
      diagnostics.append(diagnostic_to_python(record));
    }
    result["diagnostics"] = std::move(diagnostics);
    result["dt_history"] = outcome.dt_history;
    py::list steering;
    for (auto const &event : outcome.steering_log) {
      steering.append(steering_to_python(event));
    }
    result["steering_log"] = std::move(steering);
    py::list checkpoints;
    for (auto const &path : outcome.checkpoints) {
      checkpoints.append(path.string());
    }
    result["checkpoints"] = std::move(checkpoints);
    result["reference_l1_error"] = outcome.reference_l1_error;
    return result;
  }

  py::object amr_core_;
  py::dict components_;
  py::tuple steering_handlers_;
  std::string operator_instance_id_;
  std::string diagnostic_instance_id_;
  py::object safe_point_type_;
  py::object status_type_;
  py::object set_parameter_type_;
  py::object set_diagnostic_interval_type_;
  py::object request_checkpoint_type_;
  py::object request_stop_type_;
  std::unique_ptr<runtime::RunSession> session_;
};

void bind_native_execution(py::module_ &module) {
  py::class_<PythonRunSession>(module, "RunSession")
      .def(py::init<compiler::ExecutionPlan const &, py::object, std::uintptr_t,
                    std::uintptr_t, py::object, py::object, py::dict, py::tuple,
                    std::string, std::string, std::string, std::string>(),
           py::arg("plan"), py::arg("amr_core"), py::arg("operator_api"),
           py::arg("diagnostic_api"), py::arg("operator_instance"),
           py::arg("diagnostic_instance"), py::arg("components"),
           py::arg("steering_handlers"), py::arg("output_directory"),
           py::arg("software_manifest_json"), py::arg("simulation_plan_json"),
           py::arg("plan_hash"))
      .def("initialize", &PythonRunSession::initialize)
      .def("restore", &PythonRunSession::restore, py::arg("path"))
      .def("run", &PythonRunSession::run, py::arg("stop_time"),
           py::arg("start_step"), py::arg("start_time"),
           py::arg("initial_mass"))
      .def_property("checkpoint_requested",
                    &PythonRunSession::checkpoint_requested,
                    &PythonRunSession::set_checkpoint_requested)
      .def_property("stop_requested", &PythonRunSession::stop_requested,
                    &PythonRunSession::set_stop_requested);
}

} // namespace pyquokka::native
