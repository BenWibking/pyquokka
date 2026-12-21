// ABOUTME: Adapts Python case objects and leaf callbacks to native RunSession.
// ABOUTME: Runtime policy, histories, MPI collectives, and results remain
// native.
#include "execution_bindings.hpp"

#include "amr_hierarchy.hpp"
#include "execution_runtime.hpp"
#include "fatal_error_bindings.hpp"
#include "value_conversion.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace pyquokka::native {

namespace {

nb::dict level_summary_to_python(runtime::LevelStateSummary const &summary) {
  nb::dict result;
  result["cells"] = summary.cells;
  result["local_cells"] = summary.local_cells;
  result["fingerprint"] = summary.fingerprint;
  return result;
}

} // namespace

class PythonRunSession {
public:
  PythonRunSession(compiler::ExecutionPlan const &plan, nb::object amr_core,
                   nb::dict components, nb::tuple steering_handlers,
                   std::string output_directory, nb::dict software_manifest,
                   nb::dict simulation_plan, std::string plan_hash,
                   int plot_interval, std::string log_level, int log_interval,
                   std::string case_label, std::string integrator_id,
                   bool enable_profile)
      : amr_core_(std::move(amr_core)), components_(std::move(components)),
        steering_handlers_(std::move(steering_handlers)) {
    auto steering = nb::module_::import_("pyquokka.steering");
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
    runtime::RunLogConfig log_config;
    log_config.level = runtime::parse_log_level(log_level);
    log_config.step_interval = log_interval;
    log_config.case_label = std::move(case_label);
    log_config.integrator_id = std::move(integrator_id);
    log_config.enable_profile = enable_profile;
    session_ = std::make_unique<runtime::RunSession>(
        plan,
        nb::cast<runtime::AmrHierarchy &>(amr_core_.attr("_native_hierarchy")),
        std::move(output_directory),
        object_from_python(software_manifest, "software manifest", "runtime"),
        object_from_python(simulation_plan, "simulation plan", "runtime"),
        std::move(plan_hash), std::move(callbacks), plot_interval,
        std::move(log_config));
  }

  void initialize() { session_->initialize(); }

  nb::tuple restore(std::string const &path) {
    auto const [step, time] = session_->restore(path);
    sync_parameters();
    return nb::make_tuple(step, time);
  }

  nb::dict run(double stop_time, int start_step, double start_time) {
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
    try {
      return collect_steering_commands(step, time, safe_point_name);
    } catch (nb::python_error &error) {
      fail_from_python_callback(error, "steering callback failed: ");
    }
  }

  std::vector<runtime::SteeringCommand>
  collect_steering_commands(int step, double time,
                            std::string_view safe_point_name) {
    nb::object safe_point = safe_point_type_(std::string(safe_point_name));
    nb::object status = status_type_(step, time, safe_point);
    std::vector<runtime::SteeringCommand> result;
    for (nb::handle registration_handle : steering_handlers_) {
      nb::object registration = nb::borrow<nb::object>(registration_handle);
      nb::object registered_safe_point = registration.attr("safe_point");
      if (!registered_safe_point.equal(safe_point)) {
        continue;
      }
      nb::object returned = registration.attr("callback")(status);
      if (returned.is_none()) {
        continue;
      }
      for (nb::handle command : nb::borrow<nb::sequence>(returned)) {
        result.push_back(command_from_python(command));
      }
    }
    return result;
  }

  runtime::SteeringCommand command_from_python(nb::handle handle) const {
    nb::object command = nb::borrow<nb::object>(handle);
    if (nb::isinstance(command, set_parameter_type_)) {
      return {
          runtime::SteeringCommandKind::SetParameter,
          nb::cast<std::string>(command.attr("component").attr("instance_id")),
          nb::cast<std::string>(command.attr("name")),
          value_from_python(command.attr("value"), "runtime")};
    }
    if (nb::isinstance(command, set_diagnostic_interval_type_)) {
      return {
          runtime::SteeringCommandKind::SetDiagnosticInterval,
          nb::cast<std::string>(command.attr("diagnostic").attr("instance_id")),
          "every", value_from_python(command.attr("every"), "runtime")};
    }
    if (nb::isinstance(command, request_checkpoint_type_)) {
      return {runtime::SteeringCommandKind::RequestCheckpoint};
    }
    if (nb::isinstance(command, request_stop_type_)) {
      return {runtime::SteeringCommandKind::RequestStop};
    }
    amrex::Abort("unsupported steering command");
    return {};
  }

  void sync_parameters() {
    for (auto [instance_key, instance_handle] : components_) {
      std::string const instance_id = nb::cast<std::string>(instance_key);
      nb::object instance = nb::borrow<nb::object>(instance_handle);
      nb::dict values = nb::cast<nb::dict>(instance.attr("parameters"));
      for (auto [name_handle, ignored] : values) {
        (void)ignored;
        std::string const name = nb::cast<std::string>(name_handle);
        auto const &binding = session_->parameter_binding(instance_id, name);
        if (binding.kind == "family_real") {
          nb::dict mapped;
          if (auto const *entries =
                  std::get_if<common::Value::Array>(&binding.value.storage)) {
            for (auto const &entry : *entries) {
              if (auto const *pair =
                      std::get_if<common::Value::Array>(&entry.storage);
                  pair != nullptr && pair->size() == 2) {
                auto const *key = std::get_if<std::string>(&(*pair)[0].storage);
                if (key != nullptr) {
                  mapped[nb::str(key->data(), key->size())] =
                      value_to_python((*pair)[1]);
                }
              }
            }
          }
          values[nb::str(name.data(), name.size())] = std::move(mapped);
        } else {
          values[nb::str(name.data(), name.size())] =
              value_to_python(binding.value);
        }
      }
    }
  }

  static nb::dict outcome_to_python(runtime::RunOutcome const &outcome) {
    nb::dict result;
    result["final_time"] = outcome.final_time;
    result["coarse_steps"] = outcome.coarse_steps;
    result["is_io_processor"] = outcome.is_io_processor;
    nb::dict state;
    nb::list levels;
    for (auto const &level : outcome.state.levels) {
      levels.append(level_summary_to_python(level));
    }
    state["levels"] = levels;
    state["fine_coarse_bounds"] =
        outcome.state.fine_coarse_bounds
            ? nb::object(
                  nb::make_tuple(outcome.state.fine_coarse_bounds->first,
                                 outcome.state.fine_coarse_bounds->second))
            : nb::none();
    result["state"] = std::move(state);
    nb::list diagnostics;
    for (auto const &record : outcome.diagnostics) {
      diagnostics.append(value_to_python(runtime::diagnostic_value(record)));
    }
    result["diagnostics"] = std::move(diagnostics);
    result["dt_history"] = outcome.dt_history;
    nb::list steering;
    for (auto const &event : outcome.steering_log) {
      steering.append(value_to_python(runtime::steering_value(event)));
    }
    result["steering_log"] = std::move(steering);
    nb::list checkpoints;
    for (auto const &path : outcome.checkpoints) {
      checkpoints.append(path.string());
    }
    result["checkpoints"] = std::move(checkpoints);
    nb::list plotfiles;
    for (auto const &path : outcome.plotfiles) {
      plotfiles.append(path.string());
    }
    result["plotfiles"] = std::move(plotfiles);
    result["wall_time_seconds"] = outcome.wall_time_seconds;
    result["cell_updates"] = outcome.cell_updates;
    result["stopped_by_steering"] = outcome.stopped_by_steering;
    result["boundary_outflow"] = outcome.boundary_outflow;
    return result;
  }

  nb::object amr_core_;
  nb::dict components_;
  nb::tuple steering_handlers_;
  nb::object safe_point_type_;
  nb::object status_type_;
  nb::object set_parameter_type_;
  nb::object set_diagnostic_interval_type_;
  nb::object request_checkpoint_type_;
  nb::object request_stop_type_;
  std::unique_ptr<runtime::RunSession> session_;
};

void bind_native_execution(nb::module_ &module) {
  nb::class_<PythonRunSession>(module, "RunSession")
      .def(nb::init<compiler::ExecutionPlan const &, nb::object, nb::dict,
                    nb::tuple, std::string, nb::dict, nb::dict, std::string,
                    int, std::string, int, std::string, std::string, bool>(),
           nb::arg("plan"), nb::arg("amr_core"), nb::arg("components"),
           nb::arg("steering_handlers"), nb::arg("output_directory"),
           nb::arg("software_manifest"), nb::arg("simulation_plan"),
           nb::arg("plan_hash"), nb::arg("plot_interval") = -1,
           nb::arg("log_level") = "normal", nb::arg("log_interval") = 0,
           nb::arg("case_label") = "", nb::arg("integrator_id") = "",
           nb::arg("enable_profile") = false,
           // nanobind counts self as constructor argument 1, so the plan
           // is argument 2; the session pins it for its lifetime.
           nb::keep_alive<1, 2>())
      .def("initialize", &PythonRunSession::initialize)
      .def("restore", &PythonRunSession::restore, nb::arg("path"))
      .def("run", &PythonRunSession::run, nb::arg("stop_time"),
           nb::arg("start_step"), nb::arg("start_time"))
      .def_prop_rw("checkpoint_requested",
                   &PythonRunSession::checkpoint_requested,
                   &PythonRunSession::set_checkpoint_requested)
      .def_prop_rw("stop_requested", &PythonRunSession::stop_requested,
                   &PythonRunSession::set_stop_requested);
}

} // namespace pyquokka::native
