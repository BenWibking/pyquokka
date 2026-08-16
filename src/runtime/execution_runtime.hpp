// ABOUTME: Declares the Python-agnostic RunSession and its typed result model.
// ABOUTME: Bindings adapt user callbacks; C++ owns all run-scoped policy and
// state.
#pragma once

#include "amr_hierarchy.hpp"
#include "checkpoint.hpp"
#include "graph.hpp"

#include <AMReX_REAL.H>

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

struct ParameterBinding {
  std::string component_id;
  std::string name;
  compiler::Value value;
  std::optional<std::string> mutable_at;
};

struct DiagnosticRecord {
  int coarse_step = 0;
  double time = 0.0;
  std::string instance_id;
  std::map<std::string, double> values;
};

struct LevelStateSummary {
  std::uint64_t cells = 0;
  std::uint64_t local_cells = 0;
  std::string fingerprint;
};

struct HierarchyStateSummary {
  LevelStateSummary coarse;
  std::optional<LevelStateSummary> fine;
  std::optional<std::pair<int, int>> fine_coarse_bounds;
};

struct RunCallbacks {
  std::function<std::vector<SteeringCommand>(int, double, std::string_view)>
      steering_commands;
};

struct RunOutcome {
  double final_time = 0.0;
  int coarse_steps = 0;
  HierarchyStateSummary state;
  std::vector<DiagnosticRecord> diagnostics;
  std::vector<double> dt_history;
  std::vector<SteeringEvent> steering_log;
  std::vector<std::filesystem::path> checkpoints;
};

class RunSession {
public:
  RunSession(compiler::ExecutionPlan const &plan, AmrHierarchy &hierarchy,
             std::vector<ParameterBinding> parameters,
             std::filesystem::path output_directory,
             std::string software_manifest_json,
             std::string simulation_plan_json, std::string plan_hash,
             RunCallbacks callbacks);

  void initialize();
  RestartRecord restore_fields(std::filesystem::path const &checkpoint);
  void load_restart_history(std::vector<DiagnosticRecord> diagnostics,
                            std::vector<SteeringEvent> steering_log);
  RunOutcome run(double stop_time, int start_step, double start_time);

  [[nodiscard]] bool checkpoint_requested() const noexcept;
  [[nodiscard]] bool stop_requested() const noexcept;
  void set_checkpoint_requested(bool value) noexcept;
  void set_stop_requested(bool value) noexcept;
  [[nodiscard]] compiler::Value const &parameter(std::string const &component,
                                                 std::string const &name) const;

private:
  using ParameterKey = std::pair<std::string, std::string>;

  void validate() const;
  void verify_plan_consensus() const;
  void traverse_coarse_step(double dt, int next_step, double next_time);
  void handle_safe_point(int step, double time, std::string const &safe_point);
  void apply_command(SteeringCommand const &command, int step, double time,
                     std::string const &safe_point, bool record);
  void record_diagnostics(
      std::vector<compiler::InvocationBinding> const &invocations, int step,
      double time, amrex::MultiFab const *coarse_override = nullptr);
  [[nodiscard]] int diagnostic_interval(std::string const &instance_id) const;
  CheckpointPayload checkpoint_payload() const;
  HierarchyStateSummary state_summary() const;

  compiler::ExecutionPlan const &plan_;
  AmrHierarchy &hierarchy_;
  std::map<ParameterKey, ParameterBinding> parameters_;
  std::filesystem::path output_directory_;
  CheckpointManager checkpoint_manager_;
  std::string plan_hash_;
  RunCallbacks callbacks_;
  std::vector<DiagnosticRecord> diagnostics_;
  std::vector<double> dt_history_;
  std::vector<SteeringEvent> steering_log_;
  bool checkpoint_requested_ = false;
  bool stop_requested_ = false;
};

} // namespace pyquokka::runtime
