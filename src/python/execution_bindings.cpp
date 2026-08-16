// ABOUTME: Defines the typed host interface between Python and the native executor.
// ABOUTME: The executor traverses bound plan nodes over host state, calling only
// ABOUTME: documented Python leaf callbacks through the host protocol.
#include "execution_bindings.hpp"

#include "graph.hpp"
#include "native_kernels.hpp"

#include <pyquokka/plugin_abi.hpp>

#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace pyquokka::native {

namespace {

double bound_velocity(py::dict const &parameters) {
  return py::cast<double>(py::cast<py::sequence>(parameters["velocity"])[0]);
}

} // namespace

// The complete, typed protocol between the Python runtime and the native
// executor. Python constructs the host once per run with named arguments;
// the executor reads state slots and geometry directly as AMReX C++ types,
// mutates the steering flags in place, and invokes the registered leaf
// callbacks for diagnostics, steering, checkpoints, and summaries.
class ExecutionHost {
public:
  ExecutionHost(pyquokka::compiler::ExecutionPlan const &plan,
                py::dict state_old, py::dict state_new, py::dict face_flux,
                py::object flux_register, py::list geometries,
                py::list periodicities, double coarse_dx, int ratio,
                std::uintptr_t operator_api,
                py::dict operator_parameters, py::dict diagnostic_parameters,
                py::list dt_history, py::object record_diagnostic,
                py::object steering_commands, py::object apply_command,
                py::object checkpoint, py::object state_summary)
      : plan_(plan), state_old_(std::move(state_old)),
        state_new_(std::move(state_new)), face_flux_(std::move(face_flux)),
        flux_register_(std::move(flux_register)),
        geometries_(std::move(geometries)),
        periodicities_(std::move(periodicities)), coarse_dx_(coarse_dx),
        ratio_(ratio), operator_api_(operator_api),
        operator_parameters_(std::move(operator_parameters)),
        diagnostic_parameters_(std::move(diagnostic_parameters)),
        dt_history_(std::move(dt_history)),
        record_diagnostic_(std::move(record_diagnostic)),
        steering_commands_(std::move(steering_commands)),
        apply_command_(std::move(apply_command)),
        checkpoint_(std::move(checkpoint)),
        state_summary_(std::move(state_summary)) {
    if (plan.bound_nodes.empty()) {
      throw py::value_error("execution plan carries no bound nodes");
    }
    if (!(coarse_dx > 0.0)) {
      throw py::value_error("coarse cell width must be positive");
    }
    if (ratio < 1) {
      throw py::value_error("refinement ratio must be positive");
    }
    if (operator_api == 0) {
      throw py::value_error("operator registered a null component API");
    }
    int levels = 0;
    for (auto const &node : plan.bound_nodes) {
      levels = std::max(levels, node.level + 1);
    }
    if (geometries_.size() != levels || periodicities_.size() != levels) {
      throw py::value_error("host must carry one geometry per plan level");
    }
    auto steering = py::module_::import("pyquokka.steering");
    safe_point_ = steering.attr("SafePoint");
    status_ = steering.attr("Status");
  }

  bool checkpoint_requested = false;
  bool stop_requested = false;

  // Executor state. Public to this translation unit's traversal helpers;
  // pybind exposes only the steering flags above.
  pyquokka::compiler::ExecutionPlan const &plan_;
  py::dict state_old_;
  py::dict state_new_;
  py::dict face_flux_;
  py::object flux_register_;
  py::list geometries_;
  py::list periodicities_;
  double coarse_dx_;
  int ratio_;
  std::uintptr_t operator_api_;
  py::dict operator_parameters_;
  py::dict diagnostic_parameters_;
  py::list dt_history_;
  py::object record_diagnostic_;
  py::object steering_commands_;
  py::object apply_command_;
  py::object checkpoint_;
  py::object state_summary_;
  py::object safe_point_;
  py::object status_;
};

namespace {

bool has_fine_level(ExecutionHost const &host) {
  return !host.flux_register_.is_none();
}

amrex::MultiFab &level_state(py::dict const &states, py::object const &key) {
  return py::cast<amrex::MultiFab &>(states[key]);
}

amrex::Geometry &level_geometry(ExecutionHost const &host, int level) {
  return py::cast<amrex::Geometry &>(host.geometries_[level]);
}

// One full traversal of the bound plan: data motion and kernels for the coarse
// step, then diagnostics, steering, checkpoint, and the state commit. All AMReX
// operations run as direct C++ calls over host state.
void traverse_coarse_step(ExecutionHost &host, double dt, int next_step,
                          double next_time, double initial_mass) {
  using pyquokka::compiler::NodeOp;
  auto const level_key = [](int level) { return py::int_(level); };
  amrex::MultiFab &coarse_old =
      level_state(host.state_old_, level_key(0));
  amrex::MultiFab &coarse_new =
      level_state(host.state_new_, level_key(0));
  double const velocity = bound_velocity(host.operator_parameters_);

  for (auto const &node : host.plan_.bound_nodes) {
    switch (node.op) {
    case NodeOp::BeginCoarseStep:
      break;
    case NodeOp::ZeroFluxRegister:
      if (has_fine_level(host)) {
        py::cast<FluxRegister1D &>(host.flux_register_).reset();
      }
      break;
    case NodeOp::FillGhosts: {
      amrex::MultiFab &state =
          level_state(host.state_old_, level_key(node.level));
      state.FillBoundary(
          level_geometry(host, node.level).periodicity());
      break;
    }
    case NodeOp::Advance: {
      if (!node.dt_scale) {
        throw std::runtime_error("advance node has no bound timestep");
      }
      amrex::MultiFab &old_state =
          level_state(host.state_old_, level_key(node.level));
      amrex::MultiFab &next_state =
          level_state(host.state_new_, level_key(node.level));
      amrex::MultiFab &flux =
          level_state(host.face_flux_, level_key(node.level));
      double const level_dt = dt * *node.dt_scale;
      advance_multifab_1d(host.operator_api_, old_state, next_state, flux,
                          node.level == 0
                              ? host.coarse_dx_
                              : host.coarse_dx_ / host.ratio_,
                          level_dt, velocity);
      if (node.level == 0) {
        if (has_fine_level(host)) {
          py::cast<FluxRegister1D &>(host.flux_register_)
              .add_coarse(flux, dt);
        }
      } else {
        py::cast<FluxRegister1D &>(host.flux_register_).add_fine(flux,
                                                                 level_dt);
      }
      break;
    }
    case NodeOp::FillPatch: {
      if (node.level != 1 || !has_fine_level(host)) {
        throw std::runtime_error(
            "fill patch requires the fine level of a two-level plan");
      }
      amrex::MultiFab &fine_old =
          level_state(host.state_old_, level_key(node.level));
      double const fill_time =
          (node.time_offset ? *node.time_offset : 0.0) * dt;
      fill_patch_two_levels_1d(fine_old, fill_time, coarse_old, 0.0,
                               coarse_new, dt, fill_time,
                               level_geometry(host, 0),
                               level_geometry(host, node.level),
                               host.ratio_);
      break;
    }
    case NodeOp::CommitFineSubstep: {
      py::object const key = level_key(node.level);
      py::object previous_old = host.state_old_[key];
      host.state_old_[key] = host.state_new_[key];
      host.state_new_[key] = previous_old;
      break;
    }
    case NodeOp::Reflux:
      py::cast<FluxRegister1D &>(host.flux_register_)
          .reflux(coarse_new, level_geometry(host, 0));
      break;
    case NodeOp::AverageDown:
      if (!has_fine_level(host)) {
        throw std::runtime_error("average down requires a fine level");
      }
      average_down_1d(level_state(host.state_old_, level_key(1)), coarse_new,
                      level_geometry(host, 1), level_geometry(host, 0),
                      host.ratio_);
      break;
    case NodeOp::Diagnostics: {
      int const interval =
          py::cast<int>(host.diagnostic_parameters_["every"]);
      if (next_step % interval == 0) {
        host.record_diagnostic_(py::arg("step") = next_step,
                                py::arg("time") = next_time,
                                py::arg("initial_mass") = initial_mass,
                                py::arg("coarse_state") =
                                    host.state_new_[level_key(0)]);
      }
      break;
    }
    case NodeOp::SteeringSafePoint: {
      if (!node.safe_point) {
        throw std::runtime_error("steering node has no safe point");
      }
      py::object safe_point = host.safe_point_(*node.safe_point);
      py::object status =
          host.status_(next_step, next_time, safe_point);
      for (py::handle command : host.steering_commands_(status)) {
        host.apply_command_(command, status);
      }
      break;
    }
    case NodeOp::OptionalCheckpoint:
      if (host.checkpoint_requested) {
        host.checkpoint_(next_step, next_time, initial_mass,
                         py::arg("coarse_state") =
                             host.state_new_[level_key(0)]);
      }
      break;
    case NodeOp::CommitCoarseStep: {
      py::object const key = level_key(node.level);
      py::object previous_old = host.state_old_[key];
      host.state_old_[key] = host.state_new_[key];
      host.state_new_[key] = previous_old;
      break;
    }
    }
  }
}

} // namespace

py::dict run_execution(ExecutionHost &host, double stop_time, int start_step,
                       double start_time, double initial_mass) {
  if (stop_time <= 0.0)
    throw py::value_error("stop_time must be positive");

  auto const &api = *reinterpret_cast<pyquokka_advection_api_v1 const *>(
      host.operator_api_);
  if (api.api_version != 1 || api.dt_constraint == nullptr) {
    throw py::value_error("operator registered an incompatible component API");
  }

  int step = start_step;
  double time = start_time;
  double const epsilon =
      16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, stop_time);

  while (time < stop_time - epsilon && !host.stop_requested) {
    double const velocity = bound_velocity(host.operator_parameters_);
    double const cfl = py::cast<double>(host.operator_parameters_["cfl"]);
    double dt = api.dt_constraint(host.coarse_dx_, velocity, cfl);
    if (!std::isfinite(dt) || dt <= 0.0) {
      throw py::value_error("operator produced an invalid timestep");
    }
    dt = std::min(dt, stop_time - time);
    host.dt_history_.append(dt);
    traverse_coarse_step(host, dt, step + 1, time + dt, initial_mass);
    time += dt;
    ++step;
  }

  py::dict outcome;
  outcome["final_time"] = time;
  outcome["coarse_steps"] = step;
  outcome["state"] = host.state_summary_();
  return outcome;
}

void bind_native_execution(py::module_ &module) {
  py::class_<ExecutionHost>(module, "ExecutionHost")
      .def(py::init<pyquokka::compiler::ExecutionPlan const &, py::dict,
                    py::dict, py::dict, py::object, py::list, py::list, double,
                    int, std::uintptr_t, py::dict, py::dict, py::list,
                    py::object, py::object, py::object, py::object,
                    py::object>(),
           py::arg("plan"), py::arg("state_old"), py::arg("state_new"),
           py::arg("face_flux"), py::arg("flux_register"),
           py::arg("geometries"), py::arg("periodicities"),
           py::arg("coarse_dx"), py::arg("ratio"), py::arg("operator_api"),
           py::arg("operator_parameters"), py::arg("diagnostic_parameters"),
           py::arg("dt_history"), py::arg("record_diagnostic"),
           py::arg("steering_commands"), py::arg("apply_command"),
           py::arg("checkpoint"), py::arg("state_summary"))
      .def_readwrite("checkpoint_requested",
                     &ExecutionHost::checkpoint_requested)
      .def_readwrite("stop_requested", &ExecutionHost::stop_requested);
  module.def("run_execution",
             [](ExecutionHost &host, double stop_time, int start_step,
                double start_time, double initial_mass) {
               return run_execution(host, stop_time, start_step, start_time,
                                    initial_mass);
             },
             py::arg("host"), py::arg("stop_time"), py::arg("start_step"),
             py::arg("start_time"), py::arg("initial_mass"));
}

} // namespace pyquokka::native
