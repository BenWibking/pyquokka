// ABOUTME: Formats and emits I/O-rank human-readable runtime progress and lifecycle logs.
// ABOUTME: Keeps MPI gating, throttling, and formatting isolated from simulation control flow.
#pragma once

#include "amr_hierarchy.hpp"
#include "diagnostic_runner.hpp"
#include "graph.hpp"
#include "hierarchy_summary.hpp"
#include "parameter_store.hpp"
#include "step_executor.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace pyquokka::runtime {

enum class LogLevel {
  Quiet,
  Normal,
  Verbose,
};

struct RunLogConfig {
  LogLevel level = LogLevel::Normal;
  int step_interval = 0;
  double min_wall_interval = 1.0;
  std::string case_label;
  std::string integrator_id;
  bool enable_profile = false;
};

struct StepLogSample {
  int step = 0;
  int steps_taken = 0;
  double time = 0.0;
  double start_time = 0.0;
  double stop_time = 0.0;
  double dt = 0.0;
  std::string limiting_instance;
  int limiting_level = 0;
  bool hit_stop_time = false;
  double elapsed_seconds = 0.0;
  std::uint64_t step_cell_updates = 0;
  bool is_final_step = false;
};

[[nodiscard]] LogLevel parse_log_level(std::string_view name);

class RunLogger {
public:
  explicit RunLogger(RunLogConfig config = {});

  [[nodiscard]] bool enabled() const noexcept;
  [[nodiscard]] bool verbose() const noexcept;
  [[nodiscard]] RunLogConfig const &config() const noexcept;

  void reset_progress() noexcept;

  void log_restore(std::filesystem::path const &checkpoint, int step,
                   double time, int mesh_epoch,
                   AmrHierarchy const &hierarchy) const;

  void log_run_start(compiler::ExecutionPlan const &plan,
                     AmrHierarchy const &hierarchy,
                     std::filesystem::path const &output_directory,
                     std::string const &plan_hash, int plot_interval,
                     int start_step, double start_time, double stop_time) const;

  void log_step(StepLogSample const &sample, AmrHierarchy const &hierarchy);

  void log_plotfile(std::filesystem::path const &path, int step,
                    double time) const;

  void log_checkpoint(std::filesystem::path const &path, int step,
                      double time) const;

  void log_regrid(int base_level, int mesh_epoch,
                  AmrHierarchy const &hierarchy) const;

  void log_steering_event(SteeringEvent const &event) const;

  void log_diagnostic_record(DiagnosticRecord const &record) const;

  void log_run_complete(std::string const &plan_hash,
                        std::filesystem::path const &output_directory,
                        int start_step, double start_time, int final_step,
                        double final_time, bool stopped_by_steering,
                        double wall_time_seconds,
                        std::uint64_t total_cell_updates,
                        std::vector<double> const &dt_history,
                        std::vector<std::filesystem::path> const &plotfiles,
                        std::vector<std::filesystem::path> const &checkpoints,
                        HierarchyStateSummary const &state,
                        AmrHierarchy const &hierarchy) const;

  void log_profile(RunProfile const &profile, double wall_time_seconds) const;

private:
  void emit(std::string const &text) const;

  RunLogConfig config_;
  double last_log_wall_seconds_ = 0.0;
  int last_log_steps_taken_ = 0;
  std::uint64_t window_cell_updates_ = 0;
  bool has_logged_step_ = false;
};

} // namespace pyquokka::runtime
