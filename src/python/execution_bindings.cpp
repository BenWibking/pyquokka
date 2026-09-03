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

compiler::Value::Object object_from_python(py::handle value,
                                           std::string_view name) {
  auto converted = value_from_python(value);
  auto *object = std::get_if<compiler::Value::Object>(&converted.storage);
  if (object == nullptr) {
    throw py::type_error(std::string(name) + " must be a mapping");
  }
  return std::move(*object);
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

py::dict diagnostic_to_python(runtime::DiagnosticRecord const &record) {
  py::dict result;
  result["coarse_step"] = record.coarse_step;
  result["time"] = record.time;
  result["instance_id"] = record.instance_id;
  py::dict values;
  for (auto const &[name, value] : record.values) {
    values[py::str(name)] = value;
  }
  result["values"] = std::move(values);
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
                   py::dict components, py::tuple steering_handlers,
                   std::string output_directory, py::dict software_manifest,
                   py::dict simulation_plan, std::string plan_hash,
                   int plot_interval)
      : amr_core_(std::move(amr_core)), components_(std::move(components)),
        steering_handlers_(std::move(steering_handlers)) {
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
        std::move(output_directory),
        object_from_python(software_manifest, "software manifest"),
        object_from_python(simulation_plan, "simulation plan"),
        std::move(plan_hash), std::move(callbacks), plot_interval);
  }

  void initialize() { session_->initialize(); }

  py::tuple restore(std::string const &path) {
    auto const [step, time] = session_->restore(path);
    sync_parameters();
    return py::make_tuple(step, time);
  }

  py::dict run(double stop_time, int start_step, double start_time) {
    auto const outcome = session_->run(stop_time, start_step, start_time);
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
    result["is_io_processor"] = outcome.is_io_processor;
    py::dict state;
    py::list levels;
    for (auto const &level : outcome.state.levels) {
      levels.append(level_summary_to_python(level));
    }
    state["levels"] = levels;
    state["coarse"] = level_summary_to_python(outcome.state.levels.front());
    state["fine"] =
        outcome.state.levels.size() > 1
            ? py::object(level_summary_to_python(outcome.state.levels[1]))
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
    py::list plotfiles;
    for (auto const &path : outcome.plotfiles) {
      plotfiles.append(path.string());
    }
    result["plotfiles"] = std::move(plotfiles);
    return result;
  }

  py::object amr_core_;
  py::dict components_;
  py::tuple steering_handlers_;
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
      .def(py::init<compiler::ExecutionPlan const &, py::object, py::dict,
                    py::tuple, std::string, py::dict, py::dict, std::string,
                    int>(),
           py::arg("plan"), py::arg("amr_core"), py::arg("components"),
           py::arg("steering_handlers"), py::arg("output_directory"),
           py::arg("software_manifest"), py::arg("simulation_plan"),
           py::arg("plan_hash"), py::arg("plot_interval") = -1,
           // pybind11 3.x counts self as constructor argument 1, so the plan
           // is argument 2; the session pins it for its lifetime.
           py::keep_alive<1, 2>())
      .def("initialize", &PythonRunSession::initialize)
      .def("restore", &PythonRunSession::restore, py::arg("path"))
      .def("run", &PythonRunSession::run, py::arg("stop_time"),
           py::arg("start_step"), py::arg("start_time"))
      .def_property("checkpoint_requested",
                    &PythonRunSession::checkpoint_requested,
                    &PythonRunSession::set_checkpoint_requested)
      .def_property("stop_requested", &PythonRunSession::stop_requested,
                    &PythonRunSession::set_stop_requested);
}

} // namespace pyquokka::native
