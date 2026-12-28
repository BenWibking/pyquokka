// ABOUTME: Implements runtime parameter storage, cached v1 views, and steering.
// ABOUTME: Shares transition validation between live steering and restart replay.
#include "parameter_store.hpp"

#include "mpi_codec.hpp"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <utility>

namespace pyquokka::runtime {
namespace {

[[noreturn]] void abort_value(std::string const &message) {
  amrex::Abort(message);
  std::abort();
}

[[noreturn]] void fail_decode(std::string const &message) {
  throw common::ValueError(message);
}

std::string command_name(SteeringCommandKind kind) {
  switch (kind) {
  case SteeringCommandKind::SetParameter:
    return "SetParameter";
  case SteeringCommandKind::SetDiagnosticInterval:
    return "SetDiagnosticInterval";
  case SteeringCommandKind::RequestCheckpoint:
    return "RequestCheckpoint";
  case SteeringCommandKind::RequestStop:
    return "RequestStop";
  }
  amrex::Abort("unknown steering command kind");
  std::abort();
}

void broadcast_commands(std::vector<SteeringCommand> &commands) {
  std::uint64_t count = static_cast<std::uint64_t>(commands.size());
  int const root = amrex::ParallelDescriptor::IOProcessorNumber();
  amrex::ParallelDescriptor::Bcast(&count, 1, root);
  if (!amrex::ParallelDescriptor::IOProcessor()) {
    commands.resize(static_cast<std::size_t>(count));
  }
  for (auto &command : commands) {
    int kind = static_cast<int>(command.kind);
    amrex::ParallelDescriptor::Bcast(&kind, 1, root);
    command.kind = static_cast<SteeringCommandKind>(kind);
    broadcast_string(command.component_id);
    broadcast_string(command.parameter);
    broadcast_value(command.value);
  }
}

} // namespace

common::Value steering_value(SteeringEvent const &event) {
  common::Value::Object result{
      {"coarse_step", event.coarse_step},
      {"command", command_name(event.kind)},
      {"safe_point", event.safe_point},
      {"time", event.time},
  };
  if (!event.component_id.empty()) {
    result.emplace("component", event.component_id);
  }
  if (event.kind == SteeringCommandKind::SetParameter &&
      !event.parameter.empty()) {
    result.emplace("parameter", event.parameter);
  }
  if (event.kind == SteeringCommandKind::SetParameter ||
      event.kind == SteeringCommandKind::SetDiagnosticInterval) {
    result.emplace("old", event.old_value);
    result.emplace("new", event.new_value);
  }
  return result;
}

SteeringEvent decode_steering_event(common::Value const &value) {
  auto const &object =
      common::require_object(value, "checkpoint steering event", fail_decode);
  auto field = [&](std::string const &name) -> common::Value const & {
    return common::require_member(object, name, "checkpoint value",
                                  fail_decode);
  };
  SteeringEvent result;
  result.coarse_step =
      common::require_int(field("coarse_step"), "steering coarse step",
                          fail_decode);
  result.time =
      common::require_real(field("time"), "steering time", fail_decode);
  result.safe_point = common::require_string(field("safe_point"),
                                             "steering safe point",
                                             fail_decode);
  auto const command =
      common::require_string(field("command"), "steering command", fail_decode);
  if (command == "SetParameter") {
    result.kind = SteeringCommandKind::SetParameter;
    result.component_id =
        common::require_string(field("component"), "component", fail_decode);
    result.parameter =
        common::require_string(field("parameter"), "parameter", fail_decode);
    result.old_value = field("old");
    result.new_value = field("new");
  } else if (command == "SetDiagnosticInterval") {
    result.kind = SteeringCommandKind::SetDiagnosticInterval;
    result.component_id =
        common::require_string(field("component"), "component", fail_decode);
    result.parameter = "every";
    result.old_value = field("old");
    result.new_value = field("new");
  } else if (command == "RequestCheckpoint") {
    result.kind = SteeringCommandKind::RequestCheckpoint;
  } else if (command == "RequestStop") {
    result.kind = SteeringCommandKind::RequestStop;
  } else {
    fail_decode("checkpoint contains unknown steering command");
  }
  return result;
}

ParameterStore::ParameterStore(compiler::ExecutionPlan const &plan)
    : compiled_parameters_(plan.parameters) {
  for (auto const &node : plan.bound_nodes) {
    if (node.op == compiler::NodeOp::SteeringSafePoint && node.safe_point) {
      scheduled_safe_points_.insert(compiler::safe_point_name(*node.safe_point));
    } else if (node.op == compiler::NodeOp::Diagnostics) {
      for (auto const &invocation : node.invocations) {
        diagnostic_instances_.insert(invocation.instance_id);
      }
    }
  }
  parameters_ = initial_parameters();
}

void ParameterStore::reset() {
  parameters_ = initial_parameters();
  steering_log_.clear();
  cached_views_.clear();
  checkpoint_requested_ = false;
  stop_requested_ = false;
}

ParameterStore::ParameterState ParameterStore::initial_parameters() const {
  ParameterState parameters;
  for (auto const &parameter : compiled_parameters_) {
    if (!parameters
             .emplace(ParameterKey{parameter.instance_id, parameter.name},
                      parameter)
             .second) {
      amrex::Abort("duplicate runtime parameter binding");
    }
  }
  return parameters;
}

common::Value const &
ParameterStore::parameter(std::string const &component,
                          std::string const &name) const {
  return parameter_binding(component, name).value;
}

compiler::RuntimeParameterBinding const &
ParameterStore::parameter_binding(std::string const &component,
                                  std::string const &name) const {
  auto const found = parameters_.find({component, name});
  if (found == parameters_.end()) {
    amrex::Abort("runtime parameter is not configured");
  }
  return found->second;
}

int ParameterStore::diagnostic_interval(std::string const &instance_id) const {
  auto const found = parameters_.find({instance_id, "every"});
  return found == parameters_.end()
             ? 1
             : common::require_int(found->second.value, "diagnostic interval",
                                   abort_value);
}

plugin::RuntimeParameterSpan
ParameterStore::view(std::string const &instance_id) const {
  if (auto const cached = cached_views_.find(instance_id);
      cached != cached_views_.end()) {
    return cached->second.view();
  }
  CachedParameters built;
  auto const begin = parameters_.lower_bound({instance_id, ""});
  std::size_t count = 0;
  std::size_t vector_count = 0;
  std::size_t string_count = 0;
  for (auto it = begin;
       it != parameters_.end() && it->first.first == instance_id; ++it) {
    ++count;
    if (std::holds_alternative<common::Value::Array>(
            it->second.value.storage)) {
      ++vector_count;
    } else if (std::holds_alternative<std::string>(it->second.value.storage)) {
      ++string_count;
    }
  }
  built.names.reserve(count);
  built.vectors.reserve(vector_count);
  built.strings.reserve(string_count);
  built.families.reserve(count);
  built.values.reserve(count);
  for (auto it = begin;
       it != parameters_.end() && it->first.first == instance_id; ++it) {
    auto const &entry = it->second;
    built.names.push_back(it->first.second);
    plugin::RuntimeParameterValue encoded{};
    encoded.name = built.names.back();
    if (entry.kind == "family_real") {
      auto const *entries =
          std::get_if<common::Value::Array>(&entry.value.storage);
      if (entries == nullptr || entries->empty()) {
        amrex::Abort("invalid family_real runtime parameter");
      }
      std::vector<amrex::Real> values;
      values.reserve(entries->size());
      for (auto const &item : *entries) {
        auto const *pair = std::get_if<common::Value::Array>(&item.storage);
        if (pair == nullptr || pair->size() != 2) {
          amrex::Abort("invalid family_real runtime parameter entry");
        }
        values.push_back(static_cast<amrex::Real>(
            common::require_real((*pair)[1], entry.name, abort_value)));
      }
      built.vectors.push_back(std::move(values));
      built.families.push_back(entry.family);
      encoded.kind = plugin::ParameterKind::family_real;
      encoded.real_vector = built.vectors.back();
      encoded.family = built.families.back();
    } else if (auto const *integer =
                   std::get_if<std::int64_t>(&entry.value.storage)) {
      encoded.kind = plugin::ParameterKind::integer;
      encoded.integer = *integer;
      encoded.real = static_cast<amrex::Real>(*integer);
    } else if (auto const *real = std::get_if<double>(&entry.value.storage)) {
      encoded.kind = plugin::ParameterKind::real;
      encoded.real = static_cast<amrex::Real>(*real);
    } else if (auto const *items =
                   std::get_if<common::Value::Array>(&entry.value.storage)) {
      std::vector<amrex::Real> values;
      values.reserve(items->size());
      for (auto const &item : *items) {
        values.push_back(static_cast<amrex::Real>(
            common::require_real(item, entry.name, abort_value)));
      }
      built.vectors.push_back(std::move(values));
      encoded.kind = plugin::ParameterKind::real_vector;
      encoded.real_vector = built.vectors.back();
    } else if (auto const *semantic_type =
                   std::get_if<std::string>(&entry.value.storage)) {
      built.strings.push_back(*semantic_type);
      encoded.kind = plugin::ParameterKind::semantic_type;
      encoded.semantic_type = built.strings.back();
    } else {
      continue;
    }
    built.values.push_back(encoded);
  }
  auto [inserted, _] = cached_views_.emplace(instance_id, std::move(built));
  return inserted->second.view();
}

SteeringEvent ParameterStore::transition_parameters(
    ParameterState &parameters, SteeringCommand const &command, int step,
    double time, std::string const &safe_point) const {
  if (step <= 0 || !std::isfinite(time) || time < 0.0) {
    amrex::Abort(
        "steering requires a positive coarse step and finite nonnegative time");
  }
  if (!scheduled_safe_points_.contains(safe_point)) {
    amrex::Abort("steering safe point is not scheduled: " + safe_point);
  }
  SteeringEvent event{
      command.kind,     step, time, safe_point, command.component_id,
      command.parameter};
  switch (command.kind) {
  case SteeringCommandKind::SetParameter: {
    auto found = parameters.find({command.component_id, command.parameter});
    if (found == parameters.end()) {
      amrex::Abort("steering target is not in this simulation");
    }
    if (!found->second.mutable_at || *found->second.mutable_at != safe_point) {
      amrex::Abort(command.component_id + "." + command.parameter +
                   " is immutable at " + safe_point);
    }
    if (!common::value_matches_kind(command.value, found->second.kind)) {
      amrex::Abort(command.component_id + "." + command.parameter +
                   " does not match declared kind " + found->second.kind);
    }
    if (command.parameter == "every" &&
        diagnostic_instances_.contains(command.component_id) &&
        common::require_int(command.value, "diagnostic interval",
                            abort_value) <= 0) {
      amrex::Abort("diagnostic interval must be positive");
    }
    event.old_value = found->second.value;
    event.new_value = command.value;
    found->second.value = command.value;
    break;
  }
  case SteeringCommandKind::SetDiagnosticInterval: {
    if (!diagnostic_instances_.contains(command.component_id)) {
      amrex::Abort(command.component_id + " is not a configured diagnostic");
    }
    int const every = common::require_int(command.value, "diagnostic interval",
                                          abort_value);
    if (every <= 0) {
      amrex::Abort("diagnostic interval must be positive");
    }
    auto found = parameters.find({command.component_id, "every"});
    if (found == parameters.end()) {
      amrex::Abort("diagnostic interval is not configured");
    }
    if (!common::value_matches_kind(command.value, found->second.kind)) {
      amrex::Abort("diagnostic interval does not match declared kind " +
                   found->second.kind);
    }
    event.parameter = "every";
    event.old_value = found->second.value;
    event.new_value = command.value;
    found->second.value = command.value;
    break;
  }
  case SteeringCommandKind::RequestCheckpoint:
  case SteeringCommandKind::RequestStop:
    break;
  default:
    amrex::Abort("unknown steering command kind");
  }
  return event;
}

void ParameterStore::apply_live_commands(std::vector<SteeringCommand> &commands,
                                         int step, double time,
                                         std::string const &safe_point) {
  broadcast_commands(commands);
  for (auto const &command : commands) {
    auto event =
        transition_parameters(parameters_, command, step, time, safe_point);
    if (command.kind == SteeringCommandKind::SetParameter ||
        command.kind == SteeringCommandKind::SetDiagnosticInterval) {
      cached_views_.erase(command.component_id);
    } else if (command.kind == SteeringCommandKind::RequestCheckpoint) {
      checkpoint_requested_ = true;
    } else if (command.kind == SteeringCommandKind::RequestStop) {
      stop_requested_ = true;
    }
    steering_log_.push_back(std::move(event));
  }
}

ParameterStore::ParameterState
ParameterStore::replay_history(std::vector<SteeringEvent> const &events,
                               CheckpointHeader const &checkpoint) const {
  auto parameters = initial_parameters();
  int previous_step = 0;
  double previous_time = 0.0;
  for (auto const &event : events) {
    if (event.coarse_step > checkpoint.coarse_step ||
        event.time > checkpoint.time) {
      amrex::Abort("checkpoint steering event is after the checkpoint");
    }
    if (event.coarse_step < previous_step || event.time < previous_time ||
        (event.coarse_step == previous_step && event.time != previous_time) ||
        (event.coarse_step == checkpoint.coarse_step &&
         event.time != checkpoint.time)) {
      amrex::Abort(
          "checkpoint steering history has inconsistent step/time ordering");
    }
    SteeringCommand const command{event.kind, event.component_id,
                                  event.parameter, event.new_value};
    auto const replayed = transition_parameters(
        parameters, command, event.coarse_step, event.time, event.safe_point);
    if (replayed.old_value != event.old_value) {
      amrex::Abort(
          "checkpoint steering old value does not match replayed state for " +
          event.component_id + "." + event.parameter);
    }
    previous_step = event.coarse_step;
    previous_time = event.time;
  }
  return parameters;
}

void ParameterStore::publish_restored(ParameterState restored,
                                      std::vector<SteeringEvent> steering_log) {
  parameters_ = std::move(restored);
  steering_log_ = std::move(steering_log);
  cached_views_.clear();
  checkpoint_requested_ = false;
  stop_requested_ = false;
}

std::vector<SteeringEvent> const &
ParameterStore::steering_log() const noexcept {
  return steering_log_;
}

common::Value::Array ParameterStore::steering_log_values() const {
  common::Value::Array values;
  values.reserve(steering_log_.size());
  for (auto const &event : steering_log_) {
    values.push_back(steering_value(event));
  }
  return values;
}

bool ParameterStore::checkpoint_requested() const noexcept {
  return checkpoint_requested_;
}

bool ParameterStore::stop_requested() const noexcept { return stop_requested_; }

void ParameterStore::set_checkpoint_requested(bool value) noexcept {
  checkpoint_requested_ = value;
}

void ParameterStore::set_stop_requested(bool value) noexcept {
  stop_requested_ = value;
}

} // namespace pyquokka::runtime
