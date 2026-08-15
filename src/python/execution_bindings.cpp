#include "execution_bindings.hpp"

#include "graph.hpp"

#include <pyquokka/plugin_abi.hpp>

#include <pybind11/stl.h>

#include <cmath>
#include <limits>
#include <string>

namespace py = pybind11;

namespace {

double tuple_item(py::handle object, char const *attribute, int index) {
  return py::cast<double>(py::cast<py::tuple>(object.attr(attribute))[index]);
}

py::object execute_coarse_step(py::object runtime, double dt) {
  auto simulation = runtime.attr("simulation");
  auto domain = simulation.attr("domain");
  auto amr = simulation.attr("amr");
  auto const cell_counts = py::cast<py::tuple>(domain.attr("cells_tuple")(1));
  int const cells = py::cast<int>(cell_counts[0]);
  double const length =
      tuple_item(domain, "upper", 0) - tuple_item(domain, "lower", 0);
  double const coarse_dx = length / static_cast<double>(cells);
  auto operator_parameters =
      py::cast<py::dict>(runtime.attr("operator").attr("parameters"));
  double const velocity = py::cast<double>(
      py::cast<py::sequence>(operator_parameters["velocity"])[0]);
  auto core = runtime.attr("_amr_core");
  auto state_old = py::cast<py::dict>(core.attr("state_old"));
  auto state_new = py::cast<py::dict>(core.attr("state_new"));
  py::object coarse_old = state_old[py::int_(0)];
  py::object coarse_new = state_new[py::int_(0)];
  int const ratio = py::cast<int>(amr.attr("refinement_ratio"));
  double const fine_dx = coarse_dx / static_cast<double>(ratio);
  double fine_time = 0.0;
  auto face_flux = py::cast<py::dict>(runtime.attr("_face_flux"));
  py::object flux_register = runtime.attr("_flux_register");
  py::object native = py::module_::import("pyquokka._native");
  auto const &plan = py::cast<pyquokka::compiler::ExecutionPlan const &>(
      runtime.attr("compiled").attr("execution_plan"));

  for (auto const &node : plan.nodes) {
    if (node.kind == "ZeroFluxRegister") {
      flux_register.attr("reset")();
    } else if (node.kind == "FillGhosts" && node.level == 0) {
      coarse_old.attr("fill_boundary")(
          core.attr("geom")(0).attr("periodicity")());
    } else if (node.kind == "Advance" && node.level == 0) {
      runtime.attr("operator")
          .attr("native")
          .attr("advance_multifab")(coarse_old, coarse_new,
                                    face_flux[py::int_(0)], coarse_dx, dt,
                                    velocity);
      if (!flux_register.is_none()) {
        flux_register.attr("add_coarse")(face_flux[py::int_(0)], dt);
      }
    } else if (node.kind == "FillPatch" && node.level == 1) {
      py::object fine_old = state_old[py::int_(1)];
      double const fill_time =
          node.time == std::optional<std::string>("t+dt/2") ? 0.5 * dt : 0.0;
      native.attr("fill_patch_two_levels_1d")(
          fine_old, fill_time, coarse_old, 0.0, coarse_new, dt, fine_time,
          core.attr("geom")(0), core.attr("geom")(1), ratio);
    } else if (node.kind == "Advance" && node.level == 1) {
      py::object fine_old = state_old[py::int_(1)];
      py::object fine_new = state_new[py::int_(1)];
      double const fine_dt =
          node.dt == std::optional<std::string>("dt/2") ? dt / ratio : dt;
      runtime.attr("operator")
          .attr("native")
          .attr("advance_multifab")(fine_old, fine_new, face_flux[py::int_(1)],
                                    fine_dx, fine_dt, velocity);
      flux_register.attr("add_fine")(face_flux[py::int_(1)], fine_dt);
    } else if (node.kind == "CommitFineSubstep") {
      py::object previous_old = state_old[py::int_(1)];
      state_old[py::int_(1)] = state_new[py::int_(1)];
      state_new[py::int_(1)] = previous_old;
      fine_time =
          node.time == std::optional<std::string>("t+dt/2") ? 0.5 * dt : dt;
    } else if (node.kind == "Reflux") {
      flux_register.attr("reflux")(coarse_new, core.attr("geom")(0));
    } else if (node.kind == "AverageDown") {
      native.attr("average_down_1d")(state_old[py::int_(1)], coarse_new,
                                     core.attr("geom")(1), core.attr("geom")(0),
                                     ratio);
    }
  }
  return coarse_new;
}

py::object run_execution(py::object runtime, double stop_time,
                         py::object restart) {
  if (stop_time <= 0.0)
    throw py::value_error("stop_time must be positive");

  auto checkpoint = py::module_::import("pyquokka.checkpoint");
  auto steering = py::module_::import("pyquokka.steering");
  auto runtime_module = py::module_::import("pyquokka.runtime");
  auto pathlib = py::module_::import("pathlib");
  py::object simulation = runtime.attr("simulation");
  py::object compiled = runtime.attr("compiled");
  py::object operator_instance = runtime.attr("operator");
  py::object diagnostic = runtime.attr("diagnostic");
  py::dict components = py::cast<py::dict>(runtime.attr("components"));

  int step = 0;
  double time = 0.0;
  double initial_mass = 0.0;
  if (restart.is_none()) {
    runtime.attr("_initialize_state")();
    initial_mass = py::cast<double>(runtime.attr("_mass")());
    runtime.attr("_record_diagnostic")(py::arg("step") = step,
                                       py::arg("time") = time,
                                       py::arg("initial_mass") = initial_mass);
  } else {
    py::dict restored = py::cast<py::dict>(checkpoint.attr("load_checkpoint")(
        restart, py::arg("simulation") = simulation,
        py::arg("compiled") = compiled));
    py::dict header = py::cast<py::dict>(restored["header"]);
    step = py::cast<int>(header["coarse_step"]);
    time = py::cast<double>(header["time"]);
    initial_mass = py::cast<double>(header["initial_mass"]);
    runtime.attr("steering_log") = py::list(restored["steering_log"]);
    runtime.attr("diagnostics") = py::list(restored["diagnostics"]);
    runtime.attr("_replay_steering")();
    runtime.attr("_create_amrex_hierarchy")();
    py::object restored_bounds =
        py::reinterpret_borrow<py::object>(restored["fine_bounds"]);
    py::object current_bounds = runtime.attr("_fine_coarse_bounds");
    if (!restored_bounds.equal(current_bounds)) {
      throw std::runtime_error(
          "checkpoint fine hierarchy does not match the compiled hierarchy");
    }
    py::dict states =
        py::cast<py::dict>(runtime.attr("_amr_core").attr("state_old"));
    for (auto item : states) {
      py::object level = py::reinterpret_borrow<py::object>(item.first);
      py::object path = pathlib.attr("Path")(restart).attr("__truediv__")(
          "Level_" + std::to_string(py::cast<int>(level)));
      path = path.attr("__truediv__")("CellState_old");
      runtime.attr("_amr_module")
          .attr("VisMF")
          .attr("Read")(py::str(path), item.second);
      runtime.attr("_amr_core").attr("state_new")[level] =
          py::reinterpret_borrow<py::object>(item.second).attr("copy")();
    }
  }

  auto domain = simulation.attr("domain");
  auto cells_tuple = py::cast<py::tuple>(domain.attr("cells_tuple")(1));
  int const cells = py::cast<int>(cells_tuple[0]);
  double const lower = tuple_item(domain, "lower", 0);
  double const length = tuple_item(domain, "upper", 0) - lower;
  double const dx = length / static_cast<double>(cells);
  double const epsilon =
      16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, stop_time);
  auto const &plan = py::cast<pyquokka::compiler::ExecutionPlan const &>(
      compiled.attr("execution_plan"));
  auto api_pointer = py::cast<std::uintptr_t>(
      operator_instance.attr("native").attr("api_pointer"));
  auto const &operator_api =
      *reinterpret_cast<pyquokka_advection_api_v1 const *>(api_pointer);
  if (operator_api.api_version != 1 || operator_api.dt_constraint == nullptr) {
    throw std::runtime_error(
        "operator registered an incompatible timestep API");
  }

  while (time < stop_time - epsilon &&
         !py::cast<bool>(runtime.attr("_stop_requested"))) {
    py::dict parameters =
        py::cast<py::dict>(operator_instance.attr("parameters"));
    double const velocity =
        py::cast<double>(py::cast<py::sequence>(parameters["velocity"])[0]);
    double const cfl = py::cast<double>(parameters["cfl"]);
    double dt = operator_api.dt_constraint(dx, velocity, cfl);
    if (!std::isfinite(dt) || dt <= 0.0) {
      throw py::value_error("operator produced an invalid timestep");
    }
    dt = std::min(dt, stop_time - time);
    runtime.attr("dt_history").attr("append")(dt);
    py::object coarse_pending = execute_coarse_step(runtime, dt);
    time += dt;
    ++step;

    for (auto const &node : plan.nodes) {
      if (node.kind == "Diagnostics") {
        int const interval = py::cast<int>(
            py::cast<py::dict>(diagnostic.attr("parameters"))["every"]);
        if (step % interval == 0) {
          runtime.attr("_record_diagnostic")(
              py::arg("step") = step, py::arg("time") = time,
              py::arg("initial_mass") = initial_mass,
              py::arg("coarse_state") = coarse_pending);
        }
      } else if (node.kind == "SteeringSafePoint") {
        auto metadata = node.metadata.find("safe_point");
        if (metadata == node.metadata.end()) {
          throw std::runtime_error("steering node has no safe point");
        }
        auto const *safe_point_name =
            std::get_if<std::string>(&metadata->second.storage);
        if (safe_point_name == nullptr) {
          throw std::runtime_error("steering safe point is not a string");
        }
        py::object safe_point = steering.attr("SafePoint")(*safe_point_name);
        py::object status = steering.attr("Status")(step, time, safe_point);
        for (py::handle command : runtime.attr("_commands")(status)) {
          runtime.attr("_apply_command")(command, status);
        }
      } else if (node.kind == "OptionalCheckpoint" &&
                 py::cast<bool>(runtime.attr("_checkpoint_requested"))) {
        runtime.attr("_checkpoint")(step, time, initial_mass,
                                    py::arg("coarse_state") = coarse_pending);
      } else if (node.kind == "CommitCoarseStep") {
        py::dict old_states =
            py::cast<py::dict>(runtime.attr("_amr_core").attr("state_old"));
        py::dict new_states =
            py::cast<py::dict>(runtime.attr("_amr_core").attr("state_new"));
        py::object previous_old = old_states[py::int_(0)];
        old_states[py::int_(0)] = new_states[py::int_(0)];
        new_states[py::int_(0)] = previous_old;
      }
    }
  }

  py::object state = runtime.attr("_state_summary")();
  py::dict parameters =
      py::cast<py::dict>(operator_instance.attr("parameters"));
  double const velocity =
      py::cast<double>(py::cast<py::sequence>(parameters["velocity"])[0]);
  py::object native = py::module_::import("pyquokka._native");
  double const reference_l1_error =
      py::cast<double>(native.attr("periodic_sine_l1_error_1d")(
          runtime.attr("_amr_core").attr("state_old")[py::int_(0)], lower, dx,
          time, velocity));
  return runtime_module.attr("RunResult")(
      py::arg("final_time") = time, py::arg("coarse_steps") = step,
      py::arg("state") = state,
      py::arg("diagnostics") = runtime.attr("diagnostics"),
      py::arg("dt_history") = runtime.attr("dt_history"),
      py::arg("steering_log") = runtime.attr("steering_log"),
      py::arg("checkpoints") = runtime.attr("checkpoints"),
      py::arg("reference_l1_error") = reference_l1_error);
}

} // namespace

void bind_native_execution(py::module_ &module) {
  module.def("run_execution", &run_execution, py::arg("runtime"),
             py::arg("stop_time"), py::arg("restart") = py::none());
}
