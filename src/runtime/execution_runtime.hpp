// ABOUTME: Declares the Python-agnostic RunSession coordinator and RunOutcome.
// ABOUTME: Delegates parameters, diagnostics, summaries, and stepping to focused modules.
#pragma once

#include "amr_hierarchy.hpp"
#include "checkpoint.hpp"
#include "diagnostic_runner.hpp"
#include "graph.hpp"
#include "hierarchy_summary.hpp"
#include "parameter_store.hpp"
#include "run_logger.hpp"
#include "step_executor.hpp"
#include "synchronized_hierarchy.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pyquokka::runtime {

struct RunCallbacks {
  std::function<std::vector<SteeringCommand>(int, double, std::string_view)>
      steering_commands;
};

struct RunOutcome {
  double final_time = 0.0;
  int coarse_steps = 0;
  bool is_io_processor = false;
  HierarchyStateSummary state;
  std::vector<DiagnosticRecord> diagnostics;
  std::vector<double> dt_history;
  std::vector<SteeringEvent> steering_log;
  std::vector<std::filesystem::path> checkpoints;
  std::vector<std::filesystem::path> plotfiles;
  double wall_time_seconds = 0.0;
  std::uint64_t cell_updates = 0;
  bool stopped_by_steering = false;
  // BoundaryLedger::totals() at the end of the run.
  std::vector<amrex::Real> boundary_outflow;
};

class RunSession {
public:
  RunSession(compiler::ExecutionPlan const &plan, AmrHierarchy &hierarchy,
             std::filesystem::path output_directory,
             compiler::Value::Object software_manifest,
             compiler::Value::Object simulation_plan, std::string plan_hash,
             RunCallbacks callbacks, int plot_interval = -1,
             RunLogConfig log_config = {});

  void initialize();
  std::pair<int, double> restore(std::filesystem::path const &checkpoint);
  RunOutcome run(double stop_time, int start_step = 0,
                 double start_time = 0.0);

  [[nodiscard]] bool checkpoint_requested() const noexcept;
  [[nodiscard]] bool stop_requested() const noexcept;
  void set_checkpoint_requested(bool value) noexcept;
  void set_stop_requested(bool value) noexcept;
  [[nodiscard]] compiler::Value const &
  parameter(std::string const &component, std::string const &name) const;
  [[nodiscard]] compiler::RuntimeParameterBinding const &
  parameter_binding(std::string const &component,
                    std::string const &name) const;

private:
  void validate() const;
  void verify_plan_consensus() const;
  void handle_safe_point(int step, double time, std::string const &safe_point);
  [[nodiscard]] CheckpointPayload checkpoint_payload() const;
  void write_plotfile(SynchronizedHierarchyView const &view);

  compiler::ExecutionPlan plan_;
  AmrHierarchy &hierarchy_;
  std::filesystem::path output_directory_;
  ParameterStore parameters_;
  DiagnosticRunner diagnostics_;
  StepExecutor step_executor_;
  CheckpointManager checkpoint_manager_;
  std::string plan_hash_;
  RunCallbacks callbacks_;
  std::vector<double> dt_history_;
  std::vector<std::filesystem::path> plotfiles_;
  std::vector<std::int64_t> level_steps_;
  std::vector<std::int64_t> last_regrid_steps_;
  int mesh_epoch_ = 0;
  int plot_interval_ = -1;
  bool pending_initial_plotfile_log_ = false;
  RunLogger logger_;
};

} // namespace pyquokka::runtime
