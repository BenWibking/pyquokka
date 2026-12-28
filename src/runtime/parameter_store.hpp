// ABOUTME: Owns runtime parameters, cached v1 parameter views, and steering replay.
// ABOUTME: Enforces identical validation rules for live steering and checkpoint replay.
#pragma once

#include "checkpoint.hpp"
#include "graph.hpp"
#include "value.hpp"

#include <pyquokka/source/v1/contracts.hpp>

#include <map>
#include <set>
#include <string>
#include <utility>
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
  common::Value value;
};

struct SteeringEvent {
  SteeringCommandKind kind = SteeringCommandKind::RequestStop;
  int coarse_step = 0;
  double time = 0.0;
  std::string safe_point;
  std::string component_id;
  std::string parameter;
  common::Value old_value;
  common::Value new_value;
};

[[nodiscard]] common::Value steering_value(SteeringEvent const &event);
[[nodiscard]] SteeringEvent decode_steering_event(common::Value const &value);

class ParameterStore {
public:
  using ParameterKey = std::pair<std::string, std::string>;
  using ParameterState =
      std::map<ParameterKey, compiler::RuntimeParameterBinding>;

  explicit ParameterStore(compiler::ExecutionPlan const &plan);

  void reset();

  [[nodiscard]] common::Value const &parameter(std::string const &component,
                                               std::string const &name) const;
  [[nodiscard]] compiler::RuntimeParameterBinding const &
  parameter_binding(std::string const &component,
                    std::string const &name) const;
  [[nodiscard]] int diagnostic_interval(std::string const &instance_id) const;
  [[nodiscard]] plugin::RuntimeParameterSpan
  view(std::string const &instance_id) const;

  void apply_live_commands(std::vector<SteeringCommand> &commands, int step,
                           double time, std::string const &safe_point);

  [[nodiscard]] ParameterState
  replay_history(std::vector<SteeringEvent> const &events,
                 CheckpointHeader const &checkpoint) const;
  void publish_restored(ParameterState restored,
                        std::vector<SteeringEvent> steering_log);

  [[nodiscard]] std::vector<SteeringEvent> const &steering_log() const noexcept;
  [[nodiscard]] common::Value::Array steering_log_values() const;

  [[nodiscard]] bool checkpoint_requested() const noexcept;
  [[nodiscard]] bool stop_requested() const noexcept;
  void set_checkpoint_requested(bool value) noexcept;
  void set_stop_requested(bool value) noexcept;

private:
  struct CachedParameters {
    std::vector<std::string> names;
    std::vector<std::string> strings;
    std::vector<std::string> families;
    std::vector<std::vector<amrex::Real>> vectors;
    std::vector<plugin::RuntimeParameterValue> values;

    [[nodiscard]] plugin::RuntimeParameterSpan view() const noexcept {
      return values;
    }
  };

  [[nodiscard]] ParameterState initial_parameters() const;
  [[nodiscard]] SteeringEvent
  transition_parameters(ParameterState &parameters,
                        SteeringCommand const &command, int step, double time,
                        std::string const &safe_point) const;

  std::vector<compiler::RuntimeParameterBinding> compiled_parameters_;
  std::set<std::string> scheduled_safe_points_;
  std::set<std::string> diagnostic_instances_;
  ParameterState parameters_;
  std::vector<SteeringEvent> steering_log_;
  mutable std::map<std::string, CachedParameters> cached_views_;
  bool checkpoint_requested_ = false;
  bool stop_requested_ = false;
};

} // namespace pyquokka::runtime
