// ABOUTME: Binds the compiled execution plan to live runtime state once per run.
// ABOUTME: Traverses only typed bound nodes; no per-step Python attribute chains or symbol parsing.

#include "execution_bindings.hpp"

#include "graph.hpp"

#include <pyquokka/plugin_abi.hpp>

#include <pybind11/stl.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {

double tuple_item(py::handle object, char const *attribute, int index) {
  return py::cast<double>(py::cast<py::tuple>(object.attr(attribute))[index]);
}

// Everything the plan interpreter needs, resolved once after state allocation.
// Python objects are bound handles (dicts mutate in place under steering), and
// numeric bindings come from the compiler-emitted bound nodes.
struct PlanBinding {
  pyquokka::compiler::ExecutionPlan const *plan = nullptr;
  py::object state_old;
  py::object state_new;
  py::object face_flux;
  py::object flux_register;
  py::object geometry[2];
  py::object periodicity[2];
  py::object advance;
  py::object fill_patch;
  py::object average_down;
  py::object operator_parameters;
  py::object diagnostic_parameters;
  py::object record_diagnostic;
  py::object commands;
  py::object apply_command;
  py::object checkpoint;
  py::object state_summary;
  py::object runtime;
  int ratio = 1;
  double coarse_dx = 0.0;
  pyquokka_advection_api_v1 const *operator_api = nullptr;

  bool has_fine_level() const {
    return !flux_register.is_none();
  }

  py::object level_key(int level) const { return py::int_(level); }

  double level_dx(int level) const {
    return level == 0 ? coarse_dx
                      : coarse_dx / static_cast<double>(ratio);
  }
};

double bound_velocity(py::object const &parameters) {
  return py::cast<double>(
      py::cast<py::sequence>(parameters["velocity"])[0]);
}

PlanBinding bind_plan(py::object runtime) {
  PlanBinding binding;
  binding.runtime = runtime;
  auto simulation = runtime.attr("simulation");
  auto domain = simulation.attr("domain");
  auto const cell_counts = py::cast<py::tuple>(domain.attr("cells_tuple")(1));
  int const cells = py::cast<int>(cell_counts[0]);
  double const length =
      tuple_item(domain, "upper", 0) - tuple_item(domain, "lower", 0);
  binding.coarse_dx = length / static_cast<double>(cells);
  binding.ratio = py::cast<int>(simulation.attr("amr").attr("refinement_ratio"));

  auto core = runtime.attr("_amr_core");
  binding.state_old = py::reinterpret_borrow<py::object>(
      core.attr("state_old"));
  binding.state_new =
      py::reinterpret_borrow<py::object>(core.attr("state_new"));
  binding.face_flux =
      py::reinterpret_borrow<py::object>(runtime.attr("_face_flux"));
  binding.flux_register =
      py::reinterpret_borrow<py::object>(runtime.attr("_flux_register"));

  binding.geometry[0] = core.attr("geom")(0);
  binding.periodicity[0] = binding.geometry[0].attr("periodicity")();
  if (binding.has_fine_level()) {
    binding.geometry[1] = core.attr("geom")(1);
    binding.periodicity[1] = binding.geometry[1].attr("periodicity")();
  }

  auto native = py::module_::import("pyquokka._native");
  binding.advance =
      runtime.attr("operator").attr("native").attr("advance_multifab");
  binding.fill_patch = native.attr("fill_patch_two_levels_1d");
  binding.average_down = native.attr("average_down_1d");

  binding.operator_parameters = py::reinterpret_borrow<py::object>(
      runtime.attr("operator").attr("parameters"));
  binding.diagnostic_parameters = py::reinterpret_borrow<py::object>(
      runtime.attr("diagnostic").attr("parameters"));

  binding.record_diagnostic = runtime.attr("_record_diagnostic");
  binding.commands = runtime.attr("_commands");
  binding.apply_command = runtime.attr("_apply_command");
  binding.checkpoint = runtime.attr("_checkpoint");
  binding.state_summary = runtime.attr("_state_summary");

  auto const &plan = py::cast<pyquokka::compiler::ExecutionPlan const &>(
      runtime.attr("compiled").attr("execution_plan"));
  binding.plan = &plan;
  if (plan.bound_nodes.empty()) {
    throw std::runtime_error("execution plan carries no bound nodes");
  }

  auto api_pointer = py::cast<std::uintptr_t>(
      runtime.attr("operator").attr("native").attr("api_pointer"));
  binding.operator_api =
      reinterpret_cast<pyquokka_advection_api_v1 const *>(api_pointer);
  if (binding.operator_api->api_version != 1 ||
      binding.operator_api->dt_constraint == nullptr) {
    throw std::runtime_error(
        "operator registered an incompatible timestep API");
  }
  return binding;
}

// One full traversal of the bound plan: data motion and kernels for the coarse
// step, then diagnostics, steering, checkpoint, and the state commit.
void traverse_coarse_step(PlanBinding const &binding, double dt, int next_step,
                          double next_time, double initial_mass) {
  using pyquokka::compiler::NodeOp;
  py::object const coarse_old = binding.state_old[binding.level_key(0)];
  py::object coarse_new = binding.state_new[binding.level_key(0)];
  double const velocity = bound_velocity(binding.operator_parameters);

  for (auto const &node : binding.plan->bound_nodes) {
    switch (node.op) {
    case NodeOp::BeginCoarseStep:
      break;
    case NodeOp::ZeroFluxRegister:
      if (!binding.flux_register.is_none()) {
        binding.flux_register.attr("reset")();
      }
      break;
    case NodeOp::FillGhosts:
      binding.state_old[binding.level_key(node.level)].attr("fill_boundary")(
          binding.periodicity[node.level]);
      break;
    case NodeOp::Advance: {
      if (!node.dt_scale) {
        throw std::runtime_error("advance node has no bound timestep");
      }
      py::object old_state =
          binding.state_old[binding.level_key(node.level)];
      py::object next_state =
          binding.state_new[binding.level_key(node.level)];
      py::object flux = binding.face_flux[binding.level_key(node.level)];
      double const level_dt = dt * *node.dt_scale;
      binding.advance(old_state, next_state, flux,
                      binding.level_dx(node.level), level_dt, velocity);
      if (node.level == 0) {
        if (!binding.flux_register.is_none()) {
          binding.flux_register.attr("add_coarse")(flux, dt);
        }
      } else {
        binding.flux_register.attr("add_fine")(flux, level_dt);
      }
      break;
    }
    case NodeOp::FillPatch: {
      if (node.level != 1 || !binding.has_fine_level()) {
        throw std::runtime_error(
            "fill patch requires the fine level of a two-level plan");
      }
      py::object fine_old = binding.state_old[binding.level_key(node.level)];
      double const fill_time =
          (node.time_offset ? *node.time_offset : 0.0) * dt;
      binding.fill_patch(fine_old, fill_time, coarse_old, 0.0, coarse_new, dt,
                         fill_time, binding.geometry[0],
                         binding.geometry[node.level], binding.ratio);
      break;
    }
    case NodeOp::CommitFineSubstep: {
      py::object previous_old =
          binding.state_old[binding.level_key(node.level)];
      binding.state_old[binding.level_key(node.level)] =
          binding.state_new[binding.level_key(node.level)];
      binding.state_new[binding.level_key(node.level)] = previous_old;
      break;
    }
    case NodeOp::Reflux:
      binding.flux_register.attr("reflux")(coarse_new, binding.geometry[0]);
      break;
    case NodeOp::AverageDown:
      if (!binding.has_fine_level()) {
        throw std::runtime_error("average down requires a fine level");
      }
      binding.average_down(binding.state_old[binding.level_key(1)], coarse_new,
                           binding.geometry[1], binding.geometry[0],
                           binding.ratio);
      break;
    case NodeOp::Diagnostics: {
      int const interval =
          py::cast<int>(binding.diagnostic_parameters["every"]);
      if (next_step % interval == 0) {
        binding.record_diagnostic(py::arg("step") = next_step,
                                  py::arg("time") = next_time,
                                  py::arg("initial_mass") = initial_mass,
                                  py::arg("coarse_state") = coarse_new);
      }
      break;
    }
    case NodeOp::SteeringSafePoint: {
      if (!node.safe_point) {
        throw std::runtime_error("steering node has no safe point");
      }
      auto steering = py::module_::import("pyquokka.steering");
      py::object safe_point = steering.attr("SafePoint")(*node.safe_point);
      py::object status =
          steering.attr("Status")(next_step, next_time, safe_point);
      for (py::handle command : binding.commands(status)) {
        binding.apply_command(command, status);
      }
      break;
    }
    case NodeOp::OptionalCheckpoint:
      if (py::cast<bool>(binding.runtime.attr("_checkpoint_requested"))) {
        binding.checkpoint(next_step, next_time, initial_mass,
                           py::arg("coarse_state") = coarse_new);
      }
      break;
    case NodeOp::CommitCoarseStep: {
      py::object previous_old =
          binding.state_old[binding.level_key(node.level)];
      binding.state_old[binding.level_key(node.level)] =
          binding.state_new[binding.level_key(node.level)];
      binding.state_new[binding.level_key(node.level)] = previous_old;
      break;
    }
    }
  }
}

py::dict run_execution(py::object runtime, double stop_time,
                       py::object restart) {
  if (stop_time <= 0.0)
    throw py::value_error("stop_time must be positive");

  auto checkpoint = py::module_::import("pyquokka.checkpoint");
  auto pathlib = py::module_::import("pathlib");
  py::object simulation = runtime.attr("simulation");
  py::object compiled = runtime.attr("compiled");

  int step = 0;
  double time = 0.0;
  double initial_mass = 0.0;
  if (restart.is_none()) {
    runtime.attr("_initialize_state")();
    initial_mass = py::cast<double>(runtime.attr("_mass")());
    runtime.attr("_record_diagnostic")(py::arg("step") = step,
                                       py::arg("time") = time,
                                       py::arg("initial_mass") =
                                           initial_mass);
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

  PlanBinding const binding = bind_plan(runtime);
  double const epsilon =
      16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, stop_time);

  while (time < stop_time - epsilon &&
         !py::cast<bool>(runtime.attr("_stop_requested"))) {
    double const velocity = bound_velocity(binding.operator_parameters);
    double const cfl = py::cast<double>(binding.operator_parameters["cfl"]);
    double dt = binding.operator_api->dt_constraint(binding.coarse_dx,
                                                    velocity, cfl);
    if (!std::isfinite(dt) || dt <= 0.0) {
      throw py::value_error("operator produced an invalid timestep");
    }
    dt = std::min(dt, stop_time - time);
    runtime.attr("dt_history").attr("append")(dt);
    traverse_coarse_step(binding, dt, step + 1, time + dt, initial_mass);
    time += dt;
    ++step;
  }

  py::dict outcome;
  outcome["final_time"] = time;
  outcome["coarse_steps"] = step;
  outcome["state"] = binding.state_summary();
  outcome["diagnostics"] = runtime.attr("diagnostics");
  outcome["dt_history"] = runtime.attr("dt_history");
  outcome["steering_log"] = runtime.attr("steering_log");
  outcome["checkpoints"] = runtime.attr("checkpoints");
  return outcome;
}

} // namespace

void bind_native_execution(py::module_ &module) {
  module.def("run_execution", &run_execution, py::arg("runtime"),
             py::arg("stop_time"), py::arg("restart") = py::none());
}
