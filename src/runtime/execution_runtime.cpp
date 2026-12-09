// ABOUTME: Implements the native RunSession coordinator over modular runtime subsystems.
// ABOUTME: Owns plan validation, restart orchestration, plotfiles, and run outcomes.
#include "execution_runtime.hpp"

#include "amr_execution.hpp"
#include "mpi_codec.hpp"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>

#include <algorithm>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace pyquokka::runtime {
namespace {

struct ScratchCleanupGuard {
  StepExecutor &executor;
  ~ScratchCleanupGuard() { executor.clear_scratch(); }
};

} // namespace

RunSession::RunSession(compiler::ExecutionPlan const &plan,
                       AmrHierarchy &hierarchy,
                       std::filesystem::path output_directory,
                       compiler::Value::Object software_manifest,
                       compiler::Value::Object simulation_plan,
                       std::string plan_hash, RunCallbacks callbacks,
                       int plot_interval)
    : plan_(plan), hierarchy_(hierarchy),
      output_directory_(std::move(output_directory)), parameters_(plan_),
      diagnostics_(plan_, output_directory_),
      checkpoint_manager_(output_directory_, std::move(software_manifest),
                          std::move(simulation_plan)),
      plan_hash_(std::move(plan_hash)), callbacks_(std::move(callbacks)),
      level_steps_(static_cast<std::size_t>(hierarchy.maximum_level() + 1), 0),
      last_regrid_steps_(
          static_cast<std::size_t>(hierarchy.maximum_level() + 1), 0),
      mesh_epoch_(plan_.mesh_epoch), plot_interval_(plot_interval) {
  if (plot_interval_ == 0 || plot_interval_ < -1) {
    amrex::Abort("plot interval must be positive or disabled");
  }
  validate();
  verify_plan_consensus();
}

void RunSession::initialize() try {
  if (hierarchy_.level_count() <= 0) {
    amrex::Abort("session hierarchy must be initialized before run");
  }
  parameters_.reset();
  step_executor_.clear_scratch();
  dt_history_.clear();
  plotfiles_.clear();
  checkpoint_manager_.clear_written_paths();
  mesh_epoch_ = plan_.mesh_epoch;
  std::fill(level_steps_.begin(), level_steps_.end(), 0);
  std::fill(last_regrid_steps_.begin(), last_regrid_steps_.end(), 0);
  diagnostics_.initialize(parameters_);
  SynchronizedHierarchyView const view(hierarchy_, 0, 0.0, level_steps_, false);
  for (auto const &node : plan_.bound_nodes) {
    if (node.op == compiler::NodeOp::Diagnostics) {
      diagnostics_.record(node.invocations, view, parameters_);
    }
  }
} catch (std::exception const &error) {
  amrex::Abort(std::string("PyQuokka initialization failed: ") + error.what());
} catch (...) {
  amrex::Abort("PyQuokka initialization failed with an unknown exception");
}

std::pair<int, double>
RunSession::restore(std::filesystem::path const &checkpoint) try {
  RestartRecord const record = checkpoint_manager_.inspect(checkpoint);

  StagedDiagnosticRestore staged_diagnostics;
  std::vector<SteeringEvent> steering;
  try {
    staged_diagnostics = diagnostics_.stage_restore(record);
    steering.reserve(record.steering_log.size());
    for (auto const &event : record.steering_log) {
      steering.push_back(decode_steering_event(event));
    }
  } catch (std::exception const &error) {
    amrex::Abort(std::string(error.what()) + "; field data were not read");
  }

  // Validate all transitions against the original plan before hierarchy
  // mutation or VisMF reads. Only publish the staged state after field restore.
  auto restored_parameters = parameters_.replay_history(steering, record.header);
  CheckpointManager::restore_fields(checkpoint, hierarchy_, record);

  parameters_.publish_restored(std::move(restored_parameters),
                               std::move(steering));
  diagnostics_.publish_restored(std::move(staged_diagnostics));
  step_executor_.clear_scratch();
  dt_history_.clear();
  plotfiles_.clear();
  checkpoint_manager_.clear_written_paths();
  mesh_epoch_ = record.header.mesh_epoch;
  int multiplier = 1;
  for (std::size_t level = 0; level < level_steps_.size(); ++level) {
    level_steps_[level] = record.header.coarse_step * multiplier;
    last_regrid_steps_[level] = 0;
    multiplier *= hierarchy_.refinement_ratio();
  }
  return {record.header.coarse_step, record.header.time};
} catch (std::exception const &error) {
  amrex::Abort(std::string("PyQuokka restart failed: ") + error.what());
  return {};
} catch (...) {
  amrex::Abort("PyQuokka restart failed with an unknown exception");
  return {};
}

bool RunSession::checkpoint_requested() const noexcept {
  return parameters_.checkpoint_requested();
}

bool RunSession::stop_requested() const noexcept {
  return parameters_.stop_requested();
}

void RunSession::set_checkpoint_requested(bool value) noexcept {
  parameters_.set_checkpoint_requested(value);
}

void RunSession::set_stop_requested(bool value) noexcept {
  parameters_.set_stop_requested(value);
}

compiler::Value const &RunSession::parameter(std::string const &component,
                                             std::string const &name) const {
  return parameters_.parameter(component, name);
}

void RunSession::validate() const {
  if (plan_.bound_nodes.empty()) {
    amrex::Abort("execution plan carries no bound nodes");
  }
  int required_levels = 0;
  for (auto const &node : plan_.bound_nodes) {
    required_levels = std::max(required_levels, node.level + 1);
    for (auto const &invocation : node.invocations) {
      if (node.op == compiler::NodeOp::Advance) {
        auto const &api =
            component_api<pyquokka_operator_api_v1>(invocation.api_address);
        if (api.dt_constraint == nullptr || api.evaluate_rhs == nullptr) {
          amrex::Abort("operator registered an incomplete API");
        }
      } else if (node.op == compiler::NodeOp::Diagnostics) {
        validate_diagnostic_api(invocation.api_address);
        if (parameters_.diagnostic_interval(invocation.instance_id) <= 0) {
          amrex::Abort("diagnostic interval must be positive");
        }
      }
    }
  }
  if (hierarchy_.maximum_level() + 1 < required_levels) {
    amrex::Abort("session must carry one state per plan level");
  }
  if (!callbacks_.steering_commands) {
    amrex::Abort("steering callback adapter is required");
  }
}

void RunSession::verify_plan_consensus() const {
  std::string root_hash =
      amrex::ParallelDescriptor::IOProcessor() ? plan_hash_ : std::string{};
  broadcast_string(root_hash);
  int mismatch = root_hash == plan_hash_ ? 0 : 1;
  amrex::ParallelDescriptor::ReduceIntMax(mismatch);
  if (mismatch != 0) {
    amrex::Abort("MPI ranks constructed different plan hashes");
  }
}

void RunSession::handle_safe_point(int step, double time,
                                   std::string const &safe_point) {
  std::vector<SteeringCommand> commands;
  if (amrex::ParallelDescriptor::IOProcessor()) {
    try {
      commands = callbacks_.steering_commands(step, time, safe_point);
    } catch (std::exception const &error) {
      amrex::Abort(std::string("steering callback failed: ") + error.what());
    } catch (...) {
      amrex::Abort("steering callback failed with an unknown exception");
    }
  }
  parameters_.apply_live_commands(commands, step, time, safe_point);
}

CheckpointPayload RunSession::checkpoint_payload() const {
  return {diagnostics_.checkpoint_records(), diagnostics_.checkpoint_states(),
          parameters_.steering_log_values(), mesh_epoch_};
}

void RunSession::write_plotfile(SynchronizedHierarchyView const &view) {
  int const step = view.coarse_step();
  double const time = view.time();
  std::ostringstream name;
  name << "plt" << std::setw(5) << std::setfill('0') << step;
  auto const path = output_directory_ / name.str();
  amrex::Vector<amrex::MultiFab const *> states;
  amrex::Vector<amrex::Geometry> geometries;
  for (int level = 0; level < view.level_count(); ++level) {
    states.push_back(&view.state(level));
    geometries.push_back(view.geometry(level));
  }
  int const components = view.state(0).nComp();
  amrex::Vector<std::string> names(static_cast<std::size_t>(components));
  for (int component = 0; component < components; ++component) {
    names[static_cast<std::size_t>(component)] =
        "state_" + std::to_string(component);
  }
  for (auto const &binding : plan_.storage) {
    if (binding.bundle != "cell_state") {
      continue;
    }
    for (int component = 0; component < binding.components; ++component) {
      auto const index = binding.component_offset + component;
      names[static_cast<std::size_t>(index)] =
          binding.semantic_type_id +
          (binding.components == 1 ? "" : "_" + std::to_string(component));
    }
  }
  amrex::Vector<int> steps;
  for (int level = 0; level < view.level_count(); ++level) {
    steps.push_back(view.level_step(level));
  }
  amrex::Vector<amrex::IntVect> ratios(
      static_cast<std::size_t>(std::max(0, view.level_count() - 1)),
      amrex::IntVect(view.refinement_ratio()));
  amrex::WriteMultiLevelPlotfile(path.string(), view.level_count(), states,
                                 names, geometries, time, steps, ratios);
  plotfiles_.push_back(path);
}

RunOutcome RunSession::run(double stop_time, int start_step,
                           double start_time) try {
  if (hierarchy_.level_count() <= 0) {
    amrex::Abort("session hierarchy must be initialized before run");
  }
  validate();
  if (stop_time <= 0.0) {
    amrex::Abort("stop_time must be positive");
  }
  bool const has_operator = std::any_of(
      plan_.bound_nodes.begin(), plan_.bound_nodes.end(), [](auto const &node) {
        return node.op == compiler::NodeOp::Advance && node.stage_index == 0 &&
               !node.invocations.empty();
      });
  if (!has_operator) {
    amrex::Abort("execution plan carries no operator invocation");
  }

  ScratchCleanupGuard const scratch_guard{step_executor_};
  int step = start_step;
  double time = start_time;
  double const epsilon =
      16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, stop_time);
  StepCallbacks const step_callbacks{
      [this](std::vector<compiler::InvocationBinding> const &invocations,
             SynchronizedHierarchyView const &view) {
        diagnostics_.record(invocations, view, parameters_);
        if (plot_interval_ > 0 && view.coarse_step() % plot_interval_ == 0) {
          write_plotfile(view);
        }
      },
      [this](int current_step, double current_time,
             std::string const &safe_point) {
        handle_safe_point(current_step, current_time, safe_point);
      },
      [this](SynchronizedHierarchyView const &view) {
        if (parameters_.checkpoint_requested()) {
          checkpoint_manager_.write(view, checkpoint_payload());
          parameters_.set_checkpoint_requested(false);
        }
      },
      [this]() { ++mesh_epoch_; },
  };
  while (time < stop_time - epsilon && !parameters_.stop_requested()) {
    double const dt = step_executor_.select_timestep(plan_, hierarchy_,
                                                     parameters_, time,
                                                     stop_time);
    dt_history_.push_back(dt);
    step_executor_.execute_coarse_step(plan_, hierarchy_, parameters_,
                                       level_steps_, last_regrid_steps_, dt,
                                       step + 1, time + dt, step_callbacks);
    time += dt;
    ++step;
  }

  SynchronizedHierarchyView const view(hierarchy_, step, time, level_steps_,
                                       false);
  return RunOutcome{
      time,
      step,
      amrex::ParallelDescriptor::IOProcessor(),
      summarize_hierarchy(view),
      diagnostics_.records(),
      dt_history_,
      parameters_.steering_log(),
      checkpoint_manager_.written_paths(),
      plotfiles_,
  };
} catch (std::exception const &error) {
  amrex::Abort(std::string("PyQuokka execution failed: ") + error.what());
  return {};
} catch (...) {
  amrex::Abort("PyQuokka execution failed with an unknown exception");
  return {};
}

} // namespace pyquokka::runtime
