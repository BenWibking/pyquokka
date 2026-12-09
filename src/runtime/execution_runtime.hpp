// ABOUTME: Declares the Python-agnostic RunSession and its typed result model.
// ABOUTME: Bindings adapt user callbacks; C++ owns all run-scoped policy and
// state.
#pragma once

#include "synchronized_hierarchy.hpp"

#include "amr_hierarchy.hpp"
#include "checkpoint.hpp"
#include "graph.hpp"

#include <AMReX_REAL.H>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace pyquokka::runtime {

enum class SteeringCommandKind {
  SetParameter,
  SetDiagnosticInterval,
  RequestCheckpoint,
  RequestStop,
};

struct SteeringCommand {
  SteeringCommandKind kind = SteeringCommandKind::RequestStop;
  std::string component_id;
  std::string parameter;
  compiler::Value value;
};

struct SteeringEvent {
  SteeringCommandKind kind = SteeringCommandKind::RequestStop;
  int coarse_step = 0;
  double time = 0.0;
  std::string safe_point;
  std::string component_id;
  std::string parameter;
  compiler::Value old_value;
  compiler::Value new_value;
};

struct DiagnosticRecord {
  int coarse_step = 0;
  double time = 0.0;
  std::string instance_id;
  std::map<std::string, double> values;
};

[[nodiscard]] common::Value diagnostic_value(DiagnosticRecord const &record);
[[nodiscard]] common::Value steering_value(SteeringEvent const &event);

struct LevelStateSummary {
  std::uint64_t cells = 0;
  std::uint64_t local_cells = 0;
  std::string fingerprint;
};

struct HierarchyStateSummary {
  std::vector<LevelStateSummary> levels;
  std::optional<std::pair<int, int>> fine_coarse_bounds;
};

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
};

class RunSession {
public:
  RunSession(compiler::ExecutionPlan const &plan, AmrHierarchy &hierarchy,
             std::filesystem::path output_directory,
             compiler::Value::Object software_manifest,
             compiler::Value::Object simulation_plan, std::string plan_hash,
             RunCallbacks callbacks, int plot_interval = -1);

  void initialize();
  std::pair<int, double> restore(std::filesystem::path const &checkpoint);
  RunOutcome run(double stop_time, int start_step, double start_time);

  [[nodiscard]] bool checkpoint_requested() const noexcept;
  [[nodiscard]] bool stop_requested() const noexcept;
  void set_checkpoint_requested(bool value) noexcept;
  void set_stop_requested(bool value) noexcept;
  [[nodiscard]] compiler::Value const &parameter(std::string const &component,
                                                 std::string const &name) const;

private:
  using ParameterKey = std::pair<std::string, std::string>;
  using ParameterState =
      std::map<ParameterKey, compiler::RuntimeParameterBinding>;

  [[nodiscard]] ParameterState initial_parameters() const;
  [[nodiscard]] ParameterState
  replay_steering(std::vector<SteeringEvent> const &events,
                  CheckpointHeader const &checkpoint) const;
  SteeringEvent transition_parameters(ParameterState &parameters,
                                      SteeringCommand const &command, int step,
                                      double time,
                                      std::string const &safe_point) const;
  void validate() const;
  void verify_plan_consensus() const;
  void traverse_coarse_step(double dt, int next_step, double next_time);
  void handle_safe_point(int step, double time, std::string const &safe_point);
  void apply_command(SteeringCommand const &command, int step, double time,
                     std::string const &safe_point);
  void record_diagnostics(
      std::vector<compiler::InvocationBinding> const &invocations,
      SynchronizedHierarchyView const &view);
  [[nodiscard]] int diagnostic_interval(std::string const &instance_id) const;
  [[nodiscard]] std::map<std::string, std::size_t>
  diagnostic_state_sizes() const;
  void initialize_diagnostic_states();
  CheckpointPayload checkpoint_payload() const;
  HierarchyStateSummary
  state_summary(SynchronizedHierarchyView const &view) const;
  void write_plotfile(SynchronizedHierarchyView const &view);

  compiler::ExecutionPlan const &plan_;
  AmrHierarchy &hierarchy_;
  ParameterState parameters_;
  std::filesystem::path output_directory_;
  CheckpointManager checkpoint_manager_;
  std::string plan_hash_;
  RunCallbacks callbacks_;
  std::vector<DiagnosticRecord> diagnostics_;
  std::map<std::string, std::vector<std::byte>> diagnostic_states_;
  std::vector<double> dt_history_;
  std::vector<SteeringEvent> steering_log_;
  std::vector<int> level_steps_;
  std::vector<int> last_regrid_steps_;
  int plot_interval_ = -1;
  std::vector<std::filesystem::path> plotfiles_;
  bool checkpoint_requested_ = false;
  bool stop_requested_ = false;
};

} // namespace pyquokka::runtime
