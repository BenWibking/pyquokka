// ABOUTME: Implements the native RunSession, including steering and
// diagnostics. ABOUTME: This file intentionally has no dependency on Python or
// pybind11.
#include "execution_runtime.hpp"

#include <AMReX.H>

#include "amr_execution.hpp"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#ifdef AMREX_USE_MPI
#include <AMReX_ccse-mpi.H>
#endif

namespace pyquokka::runtime {

namespace {

void broadcast_string(std::string &value) {
  std::uint64_t size = value.size();
  amrex::ParallelDescriptor::Bcast(&size, 1);
  value.resize(static_cast<std::size_t>(size));
  if (size != 0) {
    amrex::ParallelDescriptor::Bcast(value.data(), value.size());
  }
}

void broadcast_value(compiler::Value &value) {
  int kind = static_cast<int>(value.storage.index());
  amrex::ParallelDescriptor::Bcast(&kind, 1);
  if (!amrex::ParallelDescriptor::IOProcessor()) {
    switch (kind) {
    case 0:
      value = nullptr;
      break;
    case 1:
      value = false;
      break;
    case 2:
      value = std::int64_t{0};
      break;
    case 3:
      value = 0.0;
      break;
    case 4:
      value = std::string{};
      break;
    case 5:
      value = compiler::Value::Array{};
      break;
    case 6:
      value = compiler::Value::Object{};
      break;
    default:
      amrex::Abort("invalid broadcast runtime value kind");
    }
  }
  switch (kind) {
  case 0:
    break;
  case 1: {
    int item = std::get<bool>(value.storage) ? 1 : 0;
    amrex::ParallelDescriptor::Bcast(&item, 1);
    value = item != 0;
    break;
  }
  case 2: {
    auto item = std::get<std::int64_t>(value.storage);
    amrex::ParallelDescriptor::Bcast(&item, 1);
    value = item;
    break;
  }
  case 3: {
    auto item = std::get<double>(value.storage);
    amrex::ParallelDescriptor::Bcast(&item, 1);
    value = item;
    break;
  }
  case 4: {
    auto item = std::get<std::string>(value.storage);
    broadcast_string(item);
    value = std::move(item);
    break;
  }
  case 5: {
    auto items = std::get<compiler::Value::Array>(value.storage);
    std::uint64_t count = items.size();
    amrex::ParallelDescriptor::Bcast(&count, 1);
    items.resize(static_cast<std::size_t>(count));
    for (auto &item : items) {
      broadcast_value(item);
    }
    value = std::move(items);
    break;
  }
  case 6: {
    auto items = std::get<compiler::Value::Object>(value.storage);
    std::uint64_t count = items.size();
    amrex::ParallelDescriptor::Bcast(&count, 1);
    compiler::Value::Object received;
    auto iterator = items.begin();
    for (std::uint64_t index = 0; index < count; ++index) {
      std::string key;
      compiler::Value child;
      if (amrex::ParallelDescriptor::IOProcessor()) {
        key = iterator->first;
        child = iterator->second;
        ++iterator;
      }
      broadcast_string(key);
      broadcast_value(child);
      received.emplace(std::move(key), std::move(child));
    }
    value = std::move(received);
    break;
  }
  default:
    amrex::Abort("invalid broadcast runtime value kind");
  }
}

void broadcast_commands(std::vector<SteeringCommand> &commands) {
  std::uint64_t count = commands.size();
  amrex::ParallelDescriptor::Bcast(&count, 1);
  commands.resize(static_cast<std::size_t>(count));
  for (auto &command : commands) {
    int kind = static_cast<int>(command.kind);
    amrex::ParallelDescriptor::Bcast(&kind, 1);
    command.kind = static_cast<SteeringCommandKind>(kind);
    broadcast_string(command.component_id);
    broadcast_string(command.parameter);
    broadcast_value(command.value);
  }
}

double real_value(compiler::Value const &value, std::string_view name) {
  if (auto const *real = std::get_if<double>(&value.storage)) {
    return *real;
  }
  if (auto const *integer = std::get_if<std::int64_t>(&value.storage)) {
    return static_cast<double>(*integer);
  }
  amrex::Abort(std::string(name) + " must be numeric");
  return 0.0;
}

int integer_value(compiler::Value const &value, std::string_view name) {
  auto const *integer = std::get_if<std::int64_t>(&value.storage);
  if (integer == nullptr || *integer < std::numeric_limits<int>::min() ||
      *integer > std::numeric_limits<int>::max()) {
    amrex::Abort(std::string(name) + " must be an integer");
  }
  return static_cast<int>(*integer);
}

pyquokka_task_context_v1 task_context(char const *task_id, int level,
                                      amrex::Real time, amrex::Real dt,
                                      amrex::Geometry const &geometry) {
  amrex::GpuArray<int, AMREX_SPACEDIM> periodic{};
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    periodic[axis] = geometry.isPeriodic(axis) ? 1 : 0;
  }
  return {task_id,
          level,
          time,
          dt,
          geometry.CellSizeArray(),
          geometry.ProbLoArray(),
          geometry.ProbHiArray(),
          periodic};
}

amrex::Real face_area(amrex::Geometry const &geometry, int direction) {
  auto const spacing = geometry.CellSizeArray();
  amrex::Real result = 1.0;
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    if (axis != direction) {
      result *= spacing[axis];
    }
  }
  return result;
}

bool value_matches_kind(compiler::Value const &value, std::string const &kind) {
  if (kind == "int") {
    return std::holds_alternative<std::int64_t>(value.storage);
  }
  if (kind == "real") {
    return std::holds_alternative<double>(value.storage) ||
           std::holds_alternative<std::int64_t>(value.storage);
  }
  if (kind == "real_vector") {
    auto const *items = std::get_if<compiler::Value::Array>(&value.storage);
    return items != nullptr &&
           std::all_of(items->begin(), items->end(), [](auto const &item) {
             return std::holds_alternative<double>(item.storage) ||
                    std::holds_alternative<std::int64_t>(item.storage);
           });
  }
  return false;
}

struct RuntimeParameters {
  std::vector<std::string> names;
  std::vector<std::vector<amrex::Real>> vectors;
  std::vector<pyquokka_runtime_parameter_value_v1> values;

  [[nodiscard]] pyquokka_runtime_parameters_v1 view() const {
    return {values.size(), values.data()};
  }
};

template <typename ParameterMap>
RuntimeParameters runtime_parameters(ParameterMap const &parameters,
                                     std::string const &instance_id) {
  RuntimeParameters result;
  std::size_t count = 0;
  for (auto const &[key, binding] : parameters) {
    if (key.first == instance_id) {
      ++count;
    }
  }
  result.names.reserve(count);
  result.vectors.reserve(count);
  result.values.reserve(count);
  for (auto const &[key, binding] : parameters) {
    if (key.first != instance_id) {
      continue;
    }
    result.names.push_back(binding.name);
    pyquokka_runtime_parameter_value_v1 value{};
    value.name = result.names.back().c_str();
    if (auto const *integer =
            std::get_if<std::int64_t>(&binding.value.storage)) {
      value.kind = PYQUOKKA_PARAMETER_INT_V1;
      value.integer = *integer;
    } else if (auto const *real = std::get_if<double>(&binding.value.storage)) {
      value.kind = PYQUOKKA_PARAMETER_REAL_V1;
      value.real = *real;
    } else if (auto const *items = std::get_if<compiler::Value::Array>(
                   &binding.value.storage)) {
      auto &vector = result.vectors.emplace_back();
      vector.reserve(items->size());
      for (auto const &item : *items) {
        vector.push_back(real_value(item, binding.name));
      }
      value.kind = PYQUOKKA_PARAMETER_REAL_VECTOR_V1;
      value.real_vector = {vector.size(), vector.data()};
    } else if (auto const *semantic_type =
                   std::get_if<std::string>(&binding.value.storage)) {
      value.kind = PYQUOKKA_PARAMETER_SEMANTIC_TYPE_V1;
      value.semantic_type = semantic_type->c_str();
    } else {
      continue;
    }
    result.values.push_back(value);
  }
  return result;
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
}

compiler::Value diagnostic_value(DiagnosticRecord const &record) {
  compiler::Value::Object values;
  for (auto const &[name, value] : record.values) {
    values.emplace(name, value);
  }
  return compiler::Value::Object{
      {"coarse_step", record.coarse_step},
      {"instance_id", record.instance_id},
      {"time", record.time},
      {"values", std::move(values)},
  };
}

compiler::Value steering_value(SteeringEvent const &event) {
  compiler::Value::Object result{
      {"coarse_step", event.coarse_step},
      {"command", command_name(event.kind)},
      {"safe_point", event.safe_point},
      {"time", event.time},
  };
  if (!event.component_id.empty()) {
    result.emplace("component", event.component_id);
  }
  if (!event.parameter.empty()) {
    result.emplace("parameter", event.parameter);
  }
  if (event.kind == SteeringCommandKind::SetParameter ||
      event.kind == SteeringCommandKind::SetDiagnosticInterval) {
    result.emplace("old", event.old_value);
    result.emplace("new", event.new_value);
  }
  return result;
}

std::string fingerprint(std::uint64_t sum, std::uint64_t xor_value) {
  std::ostringstream stream;
  stream << std::hex << std::setfill('0') << std::setw(16) << sum
         << std::setw(16) << xor_value;
  return stream.str();
}

std::string hex_bytes(std::vector<std::byte> const &bytes) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string result(bytes.size() * 2, '0');
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    auto const value = std::to_integer<unsigned int>(bytes[index]);
    result[2 * index] = digits[value >> 4U];
    result[2 * index + 1] = digits[value & 0x0fU];
  }
  return result;
}

compiler::Value const &member(compiler::Value const &value,
                              std::string const &name) {
  auto const *object = std::get_if<compiler::Value::Object>(&value.storage);
  if (object == nullptr || !object->contains(name)) {
    amrex::Abort("checkpoint value has no " + name);
  }
  return object->at(name);
}

std::string string_value(compiler::Value const &value, std::string_view name) {
  auto const *text = std::get_if<std::string>(&value.storage);
  if (text == nullptr) {
    amrex::Abort(std::string(name) + " must be a string");
  }
  return *text;
}

std::vector<std::byte> bytes_from_hex(std::string const &hex) {
  if (hex.size() % 2 != 0) {
    amrex::Abort("checkpoint diagnostic state has invalid hex");
  }
  auto digit = [](char value) -> unsigned int {
    if (value >= '0' && value <= '9')
      return static_cast<unsigned int>(value - '0');
    if (value >= 'a' && value <= 'f')
      return static_cast<unsigned int>(value - 'a' + 10);
    amrex::Abort("checkpoint diagnostic state has invalid hex");
    return 0;
  };
  std::vector<std::byte> result(hex.size() / 2);
  for (std::size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<std::byte>((digit(hex[2 * index]) << 4U) |
                                           digit(hex[2 * index + 1]));
  }
  return result;
}

DiagnosticRecord diagnostic_record(compiler::Value const &value) {
  DiagnosticRecord result;
  result.coarse_step =
      integer_value(member(value, "coarse_step"), "diagnostic coarse step");
  result.time = real_value(member(value, "time"), "diagnostic time");
  result.instance_id =
      string_value(member(value, "instance_id"), "diagnostic instance ID");
  auto const *values =
      std::get_if<compiler::Value::Object>(&member(value, "values").storage);
  if (values == nullptr) {
    amrex::Abort("diagnostic values must be an object");
  }
  for (auto const &[name, item] : *values) {
    result.values.emplace(name, real_value(item, "diagnostic result"));
  }
  return result;
}

SteeringEvent steering_event(compiler::Value const &value) {
  SteeringEvent result;
  result.coarse_step =
      integer_value(member(value, "coarse_step"), "steering coarse step");
  result.time = real_value(member(value, "time"), "steering time");
  result.safe_point =
      string_value(member(value, "safe_point"), "steering safe point");
  auto const command =
      string_value(member(value, "command"), "steering command");
  if (command == "SetParameter") {
    result.kind = SteeringCommandKind::SetParameter;
    result.component_id = string_value(member(value, "component"), "component");
    result.parameter = string_value(member(value, "parameter"), "parameter");
    result.old_value = member(value, "old");
    result.new_value = member(value, "new");
  } else if (command == "SetDiagnosticInterval") {
    result.kind = SteeringCommandKind::SetDiagnosticInterval;
    result.component_id = string_value(member(value, "component"), "component");
    result.parameter = "every";
    result.old_value = member(value, "old");
    result.new_value = member(value, "new");
  } else if (command == "RequestCheckpoint") {
    result.kind = SteeringCommandKind::RequestCheckpoint;
  } else if (command == "RequestStop") {
    result.kind = SteeringCommandKind::RequestStop;
  } else {
    amrex::Abort("checkpoint contains unknown steering command");
  }
  return result;
}

LevelStateSummary global_summary(SynchronizedHierarchyView const &view,
                                 int level) {
  auto const local = local_summary(view.state(level), level);
  std::uint64_t sum = local.checksum_sum;
  std::uint64_t xor_value = local.checksum_xor;
  std::uint64_t cells = local.cells;
#ifdef AMREX_USE_MPI
  if (amrex::ParallelDescriptor::NProcs() > 1) {
    std::uint64_t reduced_sum = 0;
    std::uint64_t reduced_xor = 0;
    std::uint64_t reduced_cells = 0;
    MPI_Allreduce(&sum, &reduced_sum, 1, MPI_UINT64_T, MPI_SUM,
                  amrex::ParallelDescriptor::Communicator());
    MPI_Allreduce(&xor_value, &reduced_xor, 1, MPI_UINT64_T, MPI_BXOR,
                  amrex::ParallelDescriptor::Communicator());
    MPI_Allreduce(&cells, &reduced_cells, 1, MPI_UINT64_T, MPI_SUM,
                  amrex::ParallelDescriptor::Communicator());
    sum = reduced_sum;
    xor_value = reduced_xor;
    cells = reduced_cells;
  }
#endif
  return LevelStateSummary{cells, local.cells, fingerprint(sum, xor_value)};
}

} // namespace

RunSession::RunSession(compiler::ExecutionPlan const &plan,
                       AmrHierarchy &hierarchy,
                       std::filesystem::path output_directory,
                       compiler::Value::Object software_manifest,
                       compiler::Value::Object simulation_plan,
                       std::string plan_hash, RunCallbacks callbacks,
                       int plot_interval)
    : plan_(plan), hierarchy_(hierarchy),
      output_directory_(std::move(output_directory)),
      checkpoint_manager_(output_directory_, std::move(software_manifest),
                          std::move(simulation_plan)),
      plan_hash_(std::move(plan_hash)), callbacks_(std::move(callbacks)),
      level_steps_(static_cast<std::size_t>(hierarchy.maximum_level() + 1), 0),
      last_regrid_steps_(
          static_cast<std::size_t>(hierarchy.maximum_level() + 1), 0),
      plot_interval_(plot_interval) {
  if (plot_interval_ == 0 || plot_interval_ < -1) {
    amrex::Abort("plot interval must be positive or disabled");
  }
  parameters_ = initial_parameters();
  validate();
  verify_plan_consensus();
}

void RunSession::initialize() try {
  parameters_ = initial_parameters();
  diagnostics_.clear();
  dt_history_.clear();
  steering_log_.clear();
  plotfiles_.clear();
  checkpoint_requested_ = false;
  stop_requested_ = false;
  std::fill(level_steps_.begin(), level_steps_.end(), 0);
  std::fill(last_regrid_steps_.begin(), last_regrid_steps_.end(), 0);
  initialize_diagnostic_states();
  SynchronizedHierarchyView const view(hierarchy_, 0, 0.0, level_steps_, false);
  for (auto const &node : plan_.bound_nodes) {
    if (node.op == compiler::NodeOp::Diagnostics) {
      record_diagnostics(node.invocations, view);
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

  std::vector<DiagnosticRecord> diagnostics;
  std::vector<SteeringEvent> steering;
  std::map<std::string, std::vector<std::byte>> restored_states;
  try {
    for (auto const &item : record.diagnostics) {
      diagnostics.push_back(diagnostic_record(item));
    }
    for (auto const &event : record.steering_log) {
      steering.push_back(steering_event(event));
    }

    auto const state_sizes = diagnostic_state_sizes();
    for (auto const &diagnostic : diagnostics) {
      if (!state_sizes.contains(diagnostic.instance_id)) {
        amrex::Abort("checkpoint contains an unknown diagnostic record");
      }
    }
    for (auto const &[instance_id, encoded] : record.diagnostic_state) {
      auto const found = state_sizes.find(instance_id);
      if (found == state_sizes.end()) {
        amrex::Abort("checkpoint contains unknown diagnostic state");
      }
      auto bytes = bytes_from_hex(encoded);
      if (bytes.size() != found->second) {
        amrex::Abort("checkpoint diagnostic state size mismatch");
      }
      restored_states.emplace(instance_id, std::move(bytes));
    }
    for (auto const &[instance_id, size] : state_sizes) {
      if (!restored_states.contains(instance_id)) {
        if (size != 0) {
          amrex::Abort("checkpoint omits diagnostic state");
        }
        restored_states.emplace(instance_id, std::vector<std::byte>{});
      }
    }
  } catch (std::exception const &error) {
    amrex::Abort(std::string(error.what()) + "; field data were not read");
  }

  // Validate all transitions against the original plan before hierarchy
  // mutation or VisMF reads. Only publish the staged parameter state after
  // field restore.
  auto restored_parameters = replay_steering(steering, record.header);
  CheckpointManager::restore_fields(checkpoint, hierarchy_, record);
  parameters_ = std::move(restored_parameters);
  diagnostics_ = std::move(diagnostics);
  steering_log_ = std::move(steering);
  checkpoint_requested_ = false;
  stop_requested_ = false;
  diagnostic_states_ = std::move(restored_states);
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

RunSession::ParameterState RunSession::initial_parameters() const {
  ParameterState parameters;
  for (auto const &parameter : plan_.parameters) {
    if (!parameters
             .emplace(ParameterKey{parameter.instance_id, parameter.name},
                      parameter)
             .second) {
      amrex::Abort("duplicate runtime parameter binding");
    }
  }
  return parameters;
}

RunSession::ParameterState
RunSession::replay_steering(std::vector<SteeringEvent> const &events,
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

bool RunSession::checkpoint_requested() const noexcept {
  return checkpoint_requested_;
}

bool RunSession::stop_requested() const noexcept { return stop_requested_; }

void RunSession::set_checkpoint_requested(bool value) noexcept {
  checkpoint_requested_ = value;
}

void RunSession::set_stop_requested(bool value) noexcept {
  stop_requested_ = value;
}

compiler::Value const &RunSession::parameter(std::string const &component,
                                             std::string const &name) const {
  auto const found = parameters_.find({component, name});
  if (found == parameters_.end()) {
    amrex::Abort("runtime parameter is not configured");
  }
  return found->second.value;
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
        if (diagnostic_interval(invocation.instance_id) <= 0) {
          amrex::Abort("diagnostic interval must be positive");
        }
      }
    }
  }
  if (hierarchy_.level_count() != required_levels) {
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
  broadcast_commands(commands);
  for (auto const &command : commands) {
    apply_command(command, step, time, safe_point);
  }
}

SteeringEvent RunSession::transition_parameters(
    ParameterState &parameters, SteeringCommand const &command, int step,
    double time, std::string const &safe_point) const {
  if (step <= 0 || !std::isfinite(time) || time < 0.0) {
    amrex::Abort(
        "steering requires a positive coarse step and finite nonnegative time");
  }
  bool const scheduled_safe_point = std::any_of(
      plan_.bound_nodes.begin(), plan_.bound_nodes.end(),
      [&](auto const &node) {
        return node.op == compiler::NodeOp::SteeringSafePoint &&
               node.safe_point &&
               safe_point == compiler::safe_point_name(*node.safe_point);
      });
  if (!scheduled_safe_point) {
    amrex::Abort("steering safe point is not scheduled: " + safe_point);
  }
  auto is_diagnostic = [&](std::string const &instance) {
    return std::any_of(
        plan_.bound_nodes.begin(), plan_.bound_nodes.end(),
        [&](auto const &node) {
          return node.op == compiler::NodeOp::Diagnostics &&
                 std::any_of(node.invocations.begin(), node.invocations.end(),
                             [&](auto const &invocation) {
                               return invocation.instance_id == instance;
                             });
        });
  };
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
    if (!value_matches_kind(command.value, found->second.kind)) {
      amrex::Abort(command.component_id + "." + command.parameter +
                   " does not match declared kind " + found->second.kind);
    }
    if (command.parameter == "every" && is_diagnostic(command.component_id) &&
        integer_value(command.value, "diagnostic interval") <= 0) {
      amrex::Abort("diagnostic interval must be positive");
    }
    event.old_value = found->second.value;
    event.new_value = command.value;
    found->second.value = command.value;
    break;
  }
  case SteeringCommandKind::SetDiagnosticInterval: {
    if (!is_diagnostic(command.component_id)) {
      amrex::Abort(command.component_id + " is not a configured diagnostic");
    }
    int const every = integer_value(command.value, "diagnostic interval");
    if (every <= 0) {
      amrex::Abort("diagnostic interval must be positive");
    }
    auto found = parameters.find({command.component_id, "every"});
    if (found == parameters.end()) {
      amrex::Abort("diagnostic interval is not configured");
    }
    if (!value_matches_kind(command.value, found->second.kind)) {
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

void RunSession::apply_command(SteeringCommand const &command, int step,
                               double time, std::string const &safe_point) {
  auto event =
      transition_parameters(parameters_, command, step, time, safe_point);
  if (command.kind == SteeringCommandKind::RequestCheckpoint) {
    checkpoint_requested_ = true;
  } else if (command.kind == SteeringCommandKind::RequestStop) {
    stop_requested_ = true;
  }
  steering_log_.push_back(std::move(event));
}

int RunSession::diagnostic_interval(std::string const &instance_id) const {
  auto const found = parameters_.find({instance_id, "every"});
  return found == parameters_.end()
             ? 1
             : integer_value(found->second.value, "diagnostic interval");
}

void RunSession::initialize_diagnostic_states() {
  diagnostic_states_.clear();
  for (auto const &node : plan_.bound_nodes) {
    if (node.op != compiler::NodeOp::Diagnostics) {
      continue;
    }
    for (auto const &invocation : node.invocations) {
      if (diagnostic_states_.contains(invocation.instance_id)) {
        continue;
      }
      auto [found, inserted] = diagnostic_states_.try_emplace(
          invocation.instance_id,
          diagnostic_state_size(invocation.api_address));
      (void)inserted;
      auto const parameters =
          runtime_parameters(parameters_, invocation.instance_id);
      initialize_diagnostic_state(invocation.api_address, parameters.view(),
                                  found->second);
    }
  }
}

std::map<std::string, std::size_t> RunSession::diagnostic_state_sizes() const {
  std::map<std::string, std::size_t> result;
  for (auto const &node : plan_.bound_nodes) {
    if (node.op != compiler::NodeOp::Diagnostics) {
      continue;
    }
    for (auto const &invocation : node.invocations) {
      result.try_emplace(invocation.instance_id,
                         diagnostic_state_size(invocation.api_address));
    }
  }
  return result;
}

void RunSession::record_diagnostics(
    std::vector<compiler::InvocationBinding> const &invocations,
    SynchronizedHierarchyView const &view) {
  int const step = view.coarse_step();
  double const time = view.time();
  std::optional<DiagnosticBatch> batch;
  for (auto const &invocation : invocations) {
    if (step != 0 && step % diagnostic_interval(invocation.instance_id) != 0) {
      continue;
    }
    auto const parameters =
        runtime_parameters(parameters_, invocation.instance_id);
    auto state = diagnostic_states_.find(invocation.instance_id);
    if (state == diagnostic_states_.end()) {
      amrex::Abort("diagnostic state is not initialized");
    }
    if (!batch) {
      batch.emplace(view);
    }
    auto values = evaluate_diagnostic(invocation, *batch, parameters.view(),
                                      state->second);
    DiagnosticRecord record{step, time, invocation.instance_id,
                            std::move(values)};
    diagnostics_.push_back(record);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      std::error_code error;
      std::filesystem::create_directories(output_directory_, error);
      if (error) {
        amrex::Abort("could not create diagnostic output directory: " +
                     error.message());
      }
      auto const mode =
          diagnostics_.size() == 1 ? std::ios::trunc : std::ios::app;
      std::ofstream stream(output_directory_ / "diagnostics.jsonl", mode);
      if (!stream) {
        amrex::Abort("could not write diagnostic output");
      }
      stream << compiler::canonical_json(diagnostic_value(record)) << '\n';
      stream.close();
      if (!stream) {
        amrex::Abort("could not write diagnostic output");
      }
    }
  }
}

CheckpointPayload RunSession::checkpoint_payload() const {
  compiler::Value::Array diagnostic_values;
  diagnostic_values.reserve(diagnostics_.size());
  for (auto const &record : diagnostics_) {
    diagnostic_values.push_back(diagnostic_value(record));
  }
  DiagnosticState diagnostic_states;
  for (auto const &[instance_id, state] : diagnostic_states_) {
    diagnostic_states.emplace(instance_id, hex_bytes(state));
  }
  compiler::Value::Array steering_values;
  steering_values.reserve(steering_log_.size());
  for (auto const &event : steering_log_) {
    steering_values.push_back(steering_value(event));
  }
  return {std::move(diagnostic_values), std::move(diagnostic_states),
          std::move(steering_values)};
}

HierarchyStateSummary
RunSession::state_summary(SynchronizedHierarchyView const &view) const {
  HierarchyStateSummary result;
  result.levels.reserve(static_cast<std::size_t>(view.level_count()));
  for (int level = 0; level < view.level_count(); ++level) {
    result.levels.push_back(global_summary(view, level));
  }
  result.fine_coarse_bounds = view.fine_coarse_bounds();
  return result;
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
  int components = view.state(0).nComp();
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

void RunSession::traverse_coarse_step(double dt, int next_step,
                                      double next_time) {
  using compiler::NodeOp;
  std::vector<double> level_time(
      static_cast<std::size_t>(hierarchy_.maximum_level() + 1), next_time - dt);
  std::vector<double> pending_dt(level_time.size(), 0.0);
  std::vector<bool> needs_average_down(level_time.size(), false);
  auto synchronized_view = [&]() {
    if (pending_dt[0] <= 0.0) {
      amrex::Abort("hierarchy read precedes completed coarse advance");
    }
    for (int level = 0; level < hierarchy_.level_count(); ++level) {
      if (needs_average_down[level] ||
          (level > 0 &&
           (pending_dt[level] != 0.0 ||
            std::abs(level_time[level] - next_time) >
                32 * std::numeric_limits<double>::epsilon() *
                    std::max({1.0, std::abs(next_time), std::abs(dt)})))) {
        amrex::Abort("hierarchy read precedes AMR synchronization");
      }
    }
    return SynchronizedHierarchyView(hierarchy_, next_step, next_time,
                                     level_steps_, true);
  };

  for (auto const &node : plan_.bound_nodes) {
    switch (node.op) {
    case NodeOp::BeginCoarseStep:
      break;
    case NodeOp::MaybeRegrid: {
      if (node.level < 0 || node.level >= hierarchy_.level_count()) {
        break;
      }
      int const interval = plan_.mesh.regrid_interval;
      auto const index = static_cast<std::size_t>(node.level);
      if (interval > 0 && node.level < hierarchy_.maximum_level() &&
          level_steps_[index] > last_regrid_steps_[index] &&
          level_steps_[index] % interval == 0) {
        hierarchy_.regrid_level(node.level, level_time[index]);
        for (int level = node.level; level < hierarchy_.level_count();
             ++level) {
          auto const affected = static_cast<std::size_t>(level);
          last_regrid_steps_[affected] = level_steps_[affected];
          level_time[affected] = level_time[index];
        }
      }
      break;
    }
    case NodeOp::ZeroFluxRegister:
      if (node.level < 0 || node.level >= hierarchy_.level_count()) {
        break;
      }
      if (auto *register_ = hierarchy_.flux_register(node.level + 1)) {
        register_->reset();
      }
      break;
    case NodeOp::FillGhosts:
      if (node.level < 0 || node.level >= hierarchy_.level_count()) {
        break;
      }
      hierarchy_.old_state(node.level)
          .FillBoundary(hierarchy_.geometry(node.level).periodicity());
      break;
    case NodeOp::Advance: {
      if (node.level < 0 || node.level >= hierarchy_.level_count()) {
        break;
      }
      if (!node.dt_scale) {
        amrex::Abort("advance node has no bound timestep");
      }
      double const level_dt = dt * *node.dt_scale;
      bool const first_stage = node.stage_index == 0;
      bool const final_stage = node.stage_index + 1 == node.stage_count;
      if (node.level > 0) {
        needs_average_down[node.level - 1] = true;
      }
      pending_dt[node.level] = -1.0;
      needs_average_down[node.level] =
          node.level + 1 < hierarchy_.level_count();
      auto const &step_start = hierarchy_.old_state(node.level);
      auto &working_state = hierarchy_.new_state(node.level);
      auto &stage_input =
          first_stage ? hierarchy_.old_state(node.level) : working_state;
      double const stage_time =
          level_time.at(static_cast<std::size_t>(node.level)) +
          node.time_offset.value_or(0.0) * level_dt;
      if (node.level == 0) {
        stage_input.FillBoundary(hierarchy_.geometry(node.level).periodicity());
      } else {
        int const coarse_level = node.level - 1;
        double const coarse_time =
            level_time.at(static_cast<std::size_t>(coarse_level));
        fill_patch_two_levels(
            stage_input, stage_time, hierarchy_.old_state(coarse_level),
            coarse_time, hierarchy_.new_state(coarse_level),
            coarse_time + pending_dt.at(static_cast<std::size_t>(coarse_level)),
            stage_time, hierarchy_.geometry(coarse_level),
            hierarchy_.geometry(node.level), hierarchy_.refinement_ratio());
      }
      amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> stage_flux{};
      amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM>
          stage_flux_storage{};
      amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM>
          flux_scratch{};
      for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
        if (first_stage) {
          hierarchy_.face_flux(node.level, direction).setVal(0.0);
        }
        stage_flux_storage[direction] = std::make_unique<amrex::MultiFab>(
            hierarchy_.face_flux(node.level, direction).boxArray(),
            hierarchy_.face_flux(node.level, direction).DistributionMap(),
            step_start.nComp(), 0);
        stage_flux[direction] = stage_flux_storage[direction].get();
        stage_flux[direction]->setVal(0.0);
        flux_scratch[direction] = std::make_unique<amrex::MultiFab>(
            stage_flux[direction]->boxArray(),
            stage_flux[direction]->DistributionMap(), step_start.nComp(), 0);
      }
      amrex::MultiFab source(step_start.boxArray(),
                             step_start.DistributionMap(), step_start.nComp(),
                             0);
      amrex::MultiFab source_scratch(step_start.boxArray(),
                                     step_start.DistributionMap(),
                                     step_start.nComp(), 0);
      source.setVal(0.0);
      for (auto const &invocation : node.invocations) {
        source_scratch.setVal(0.0);
        amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> scratch_flux{};
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
          flux_scratch[direction]->setVal(0.0);
          scratch_flux[direction] = flux_scratch[direction].get();
        }
        auto const parameters =
            runtime_parameters(parameters_, invocation.instance_id);
        auto const &geometry = hierarchy_.geometry(node.level);
        auto const context =
            task_context(invocation.task_id.c_str(), node.level, stage_time,
                         level_dt, geometry);
        invoke_operator(invocation, stage_input, scratch_flux, source_scratch,
                        context, parameters.view());
        amrex::MultiFab::Add(source, source_scratch, 0, 0, step_start.nComp(),
                             0);
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
          amrex::MultiFab::Add(*stage_flux[direction], *scratch_flux[direction],
                               0, 0, step_start.nComp(), 0);
        }
      }
      amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> applied_flux{};
      for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
        applied_flux[direction] = stage_flux[direction];
        amrex::MultiFab::Saxpy(hierarchy_.face_flux(node.level, direction),
                               node.flux_weight, *stage_flux[direction], 0, 0,
                               step_start.nComp(), 0);
      }
      apply_stage_update(step_start, stage_input, working_state, applied_flux,
                         source, hierarchy_.geometry(node.level), level_dt,
                         node.start_weight, node.input_weight, node.rhs_weight);
      if (final_stage) {
        pending_dt.at(static_cast<std::size_t>(node.level)) = level_dt;
      }
      if (auto *child_register = final_stage
                                     ? hierarchy_.flux_register(node.level + 1)
                                     : nullptr) {
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
          child_register->add_coarse(
              hierarchy_.face_flux(node.level, direction), direction,
              level_dt * face_area(hierarchy_.geometry(node.level), direction));
        }
      }
      if (final_stage && node.level > 0) {
        auto *parent_register = hierarchy_.flux_register(node.level);
        if (parent_register == nullptr) {
          amrex::Abort("fine advance has no flux register");
        }
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
          parent_register->add_fine(
              hierarchy_.face_flux(node.level, direction), direction,
              level_dt * face_area(hierarchy_.geometry(node.level), direction));
        }
      }
      break;
    }
    case NodeOp::FillPatch: {
      if (node.level <= 0 || node.level >= hierarchy_.level_count()) {
        break;
      }
      double const fill_time =
          level_time.at(static_cast<std::size_t>(node.level));
      int const coarse_level = node.level - 1;
      double const coarse_time =
          level_time.at(static_cast<std::size_t>(coarse_level));
      fill_patch_two_levels(
          hierarchy_.old_state(node.level), fill_time,
          hierarchy_.old_state(coarse_level), coarse_time,
          hierarchy_.new_state(coarse_level),
          coarse_time + pending_dt.at(static_cast<std::size_t>(coarse_level)),
          fill_time, hierarchy_.geometry(coarse_level),
          hierarchy_.geometry(node.level), hierarchy_.refinement_ratio());
      break;
    }
    case NodeOp::CommitFineSubstep:
      if (node.level <= 0 || node.level >= hierarchy_.level_count()) {
        break;
      }
      if (pending_dt[node.level] <= 0.0 || needs_average_down[node.level]) {
        amrex::Abort("fine commit precedes completed advance");
      }
      hierarchy_.swap_time_slots(node.level);
      level_time.at(static_cast<std::size_t>(node.level)) +=
          pending_dt.at(static_cast<std::size_t>(node.level));
      pending_dt[node.level] = 0.0;
      ++level_steps_.at(static_cast<std::size_t>(node.level));
      break;
    case NodeOp::Reflux:
      if (auto *register_ = hierarchy_.flux_register(node.level + 1)) {
        register_->reflux(hierarchy_.new_state(node.level),
                          hierarchy_.geometry(node.level));
      }
      break;
    case NodeOp::AverageDown:
      if (node.level + 1 >= hierarchy_.level_count()) {
        break;
      }
      average_down(
          hierarchy_.old_state(node.level + 1),
          hierarchy_.new_state(node.level), hierarchy_.geometry(node.level + 1),
          hierarchy_.geometry(node.level), hierarchy_.refinement_ratio());
      needs_average_down[node.level] = false;
      break;
    case NodeOp::Diagnostics: {
      auto const view = synchronized_view();
      record_diagnostics(node.invocations, view);
      if (plot_interval_ > 0 && next_step % plot_interval_ == 0) {
        write_plotfile(view);
      }
      break;
    }
    case NodeOp::SteeringSafePoint:
      if (!node.safe_point) {
        amrex::Abort("steering node has no safe point");
      }
      handle_safe_point(next_step, next_time,
                        compiler::safe_point_name(*node.safe_point));
      break;
    case NodeOp::OptionalCheckpoint:
      if (checkpoint_requested_) {
        auto const view = synchronized_view();
        checkpoint_manager_.write(view, checkpoint_payload());
        checkpoint_requested_ = false;
      }
      break;
    case NodeOp::CommitCoarseStep:
      if (node.level < 0 || node.level >= hierarchy_.level_count()) {
        break;
      }
      hierarchy_.swap_time_slots(node.level);
      ++level_steps_.at(static_cast<std::size_t>(node.level));
      break;
    }
  }
}

RunOutcome RunSession::run(double stop_time, int start_step,
                           double start_time) try {
  validate();
  if (stop_time <= 0.0) {
    amrex::Abort("stop_time must be positive");
  }
  std::map<std::string, compiler::InvocationBinding const *> operators;
  for (auto const &node : plan_.bound_nodes) {
    if (node.op == compiler::NodeOp::Advance && node.stage_index == 0) {
      for (auto const &invocation : node.invocations) {
        operators.emplace(invocation.instance_id, &invocation);
      }
    }
  }
  if (operators.empty()) {
    amrex::Abort("execution plan carries no operator invocation");
  }

  int step = start_step;
  double time = start_time;
  double const epsilon =
      16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, stop_time);
  while (time < stop_time - epsilon && !stop_requested_) {
    double dt = std::numeric_limits<double>::infinity();
    for (int level = 0; level < hierarchy_.level_count(); ++level) {
      hierarchy_.old_state(level).FillBoundary(
          hierarchy_.geometry(level).periodicity());
    }
    for (auto const &node : plan_.bound_nodes) {
      if (node.op != compiler::NodeOp::Advance || node.stage_index != 0 ||
          !node.dt_scale) {
        continue;
      }
      if (node.level < 0 || node.level >= hierarchy_.level_count()) {
        continue;
      }
      auto const &geometry = hierarchy_.geometry(node.level);
      for (auto const &invocation : node.invocations) {
        auto const parameters =
            runtime_parameters(parameters_, invocation.instance_id);
        auto const context = task_context(invocation.task_id.c_str(),
                                          node.level, time, 0.0, geometry);
        double const level_constraint =
            operator_timestep(invocation, hierarchy_.old_state(node.level),
                              context, parameters.view());
        dt = std::min(dt, level_constraint / *node.dt_scale);
      }
    }
    if (!std::isfinite(dt) || dt <= 0.0) {
      amrex::Abort("operator produced an invalid timestep");
    }
    dt = std::min(dt, stop_time - time);
    dt_history_.push_back(dt);
    traverse_coarse_step(dt, step + 1, time + dt);
    time += dt;
    ++step;
  }

  SynchronizedHierarchyView const view(hierarchy_, step, time, level_steps_,
                                       false);
  return RunOutcome{
      time,
      step,
      amrex::ParallelDescriptor::IOProcessor(),
      state_summary(view),
      diagnostics_,
      dt_history_,
      steering_log_,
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
