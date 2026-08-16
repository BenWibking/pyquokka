// ABOUTME: Implements the native RunSession, including steering and
// diagnostics. ABOUTME: This file intentionally has no dependency on Python or
// pybind11.
#include "execution_runtime.hpp"

#include "amr_execution.hpp"

#include <AMReX_ParallelDescriptor.H>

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
      throw std::runtime_error("invalid broadcast runtime value kind");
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
    throw std::runtime_error("invalid broadcast runtime value kind");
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
  throw std::invalid_argument(std::string(name) + " must be numeric");
}

int integer_value(compiler::Value const &value, std::string_view name) {
  auto const *integer = std::get_if<std::int64_t>(&value.storage);
  if (integer == nullptr || *integer < std::numeric_limits<int>::min() ||
      *integer > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(std::string(name) + " must be an integer");
  }
  return static_cast<int>(*integer);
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
  std::vector<pyquokka_runtime_parameter_value_v2> values;

  [[nodiscard]] pyquokka_runtime_parameters_v2 view() const {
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
    pyquokka_runtime_parameter_value_v2 value{};
    value.name = result.names.back().c_str();
    if (auto const *integer =
            std::get_if<std::int64_t>(&binding.value.storage)) {
      value.kind = PYQUOKKA_PARAMETER_INT_V2;
      value.integer = *integer;
    } else if (auto const *real = std::get_if<double>(&binding.value.storage)) {
      value.kind = PYQUOKKA_PARAMETER_REAL_V2;
      value.real = *real;
    } else if (auto const *items = std::get_if<compiler::Value::Array>(
                   &binding.value.storage)) {
      auto &vector = result.vectors.emplace_back();
      vector.reserve(items->size());
      for (auto const &item : *items) {
        vector.push_back(real_value(item, binding.name));
      }
      value.kind = PYQUOKKA_PARAMETER_REAL_VECTOR_V2;
      value.real_vector = {vector.size(), vector.data()};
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
  throw std::runtime_error("unknown steering command kind");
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
    throw std::runtime_error("checkpoint value has no " + name);
  }
  return object->at(name);
}

std::string string_value(compiler::Value const &value, std::string_view name) {
  auto const *text = std::get_if<std::string>(&value.storage);
  if (text == nullptr) {
    throw std::runtime_error(std::string(name) + " must be a string");
  }
  return *text;
}

std::vector<std::byte> bytes_from_hex(std::string const &hex) {
  if (hex.size() % 2 != 0) {
    throw std::runtime_error("checkpoint diagnostic state has invalid hex");
  }
  auto digit = [](char value) -> unsigned int {
    if (value >= '0' && value <= '9')
      return static_cast<unsigned int>(value - '0');
    if (value >= 'a' && value <= 'f')
      return static_cast<unsigned int>(value - 'a' + 10);
    throw std::runtime_error("checkpoint diagnostic state has invalid hex");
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
    throw std::runtime_error("diagnostic values must be an object");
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
    throw std::runtime_error("checkpoint contains unknown steering command");
  }
  return result;
}

LevelStateSummary global_summary(AmrHierarchy const &hierarchy, int level) {
  auto const local = hierarchy.local_summary(level);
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
                       std::string software_manifest_json,
                       std::string simulation_plan_json, std::string plan_hash,
                       RunCallbacks callbacks)
    : plan_(plan), hierarchy_(hierarchy),
      output_directory_(std::move(output_directory)),
      checkpoint_manager_(output_directory_, std::move(software_manifest_json),
                          std::move(simulation_plan_json)),
      plan_hash_(std::move(plan_hash)), callbacks_(std::move(callbacks)) {
  for (auto const &parameter : plan_.parameters) {
    auto key = ParameterKey{parameter.instance_id, parameter.name};
    if (!parameters_.emplace(std::move(key), parameter).second) {
      throw std::invalid_argument("duplicate runtime parameter binding");
    }
  }
  validate();
  verify_plan_consensus();
}

void RunSession::initialize() {
  diagnostics_.clear();
  dt_history_.clear();
  steering_log_.clear();
  checkpoint_requested_ = false;
  stop_requested_ = false;
  initialize_diagnostic_states();
  for (auto const &node : plan_.bound_nodes) {
    if (node.op == compiler::NodeOp::Diagnostics) {
      record_diagnostics(node.invocations, 0, 0.0);
    }
  }
}

std::pair<int, double>
RunSession::restore(std::filesystem::path const &checkpoint) {
  RestartRecord const record =
      checkpoint_manager_.restore(checkpoint, hierarchy_);
  auto const header = compiler::parse_json(record.header_json);
  int const schema =
      integer_value(member(header, "schema"), "checkpoint schema");
  if (schema != 3) {
    throw std::runtime_error("unsupported checkpoint schema");
  }

  std::vector<DiagnosticRecord> diagnostics;
  auto const diagnostics_value = compiler::parse_json(record.diagnostics_json);
  auto const *diagnostic_items =
      std::get_if<compiler::Value::Array>(&diagnostics_value.storage);
  if (diagnostic_items == nullptr) {
    throw std::runtime_error("checkpoint diagnostics must be an array");
  }
  for (auto const &item : *diagnostic_items) {
    diagnostics.push_back(diagnostic_record(item));
  }

  std::vector<SteeringEvent> steering;
  std::istringstream lines(record.steering_log_jsonl);
  for (std::string line; std::getline(lines, line);) {
    if (!line.empty()) {
      steering.push_back(steering_event(compiler::parse_json(line)));
    }
  }
  load_restart_history(std::move(diagnostics), std::move(steering));
  initialize_diagnostic_states();

  auto const state_value = compiler::parse_json(record.diagnostic_state_json);
  auto const *states =
      std::get_if<compiler::Value::Object>(&state_value.storage);
  if (states == nullptr) {
    throw std::runtime_error("checkpoint diagnostic state must be an object");
  }
  for (auto const &[instance_id, encoded] : *states) {
    auto found = diagnostic_states_.find(instance_id);
    if (found == diagnostic_states_.end()) {
      throw std::runtime_error("checkpoint contains unknown diagnostic state");
    }
    auto bytes =
        bytes_from_hex(string_value(encoded, "checkpoint diagnostic state"));
    if (bytes.size() != found->second.size()) {
      throw std::runtime_error("checkpoint diagnostic state size mismatch");
    }
    found->second = std::move(bytes);
  }
  for (auto const &[instance_id, state] : diagnostic_states_) {
    if (!state.empty() && !states->contains(instance_id)) {
      throw std::runtime_error("checkpoint omits diagnostic state");
    }
  }

  return {integer_value(member(header, "coarse_step"), "checkpoint step"),
          real_value(member(header, "time"), "checkpoint time")};
}

void RunSession::load_restart_history(std::vector<DiagnosticRecord> diagnostics,
                                      std::vector<SteeringEvent> steering_log) {
  diagnostics_ = std::move(diagnostics);
  steering_log_ = std::move(steering_log);
  for (auto const &event : steering_log_) {
    if (event.kind == SteeringCommandKind::SetParameter) {
      auto found = parameters_.find({event.component_id, event.parameter});
      if (found == parameters_.end()) {
        throw std::runtime_error(
            "checkpoint steering target is not configured");
      }
      found->second.value = event.new_value;
    } else if (event.kind == SteeringCommandKind::SetDiagnosticInterval) {
      auto found = parameters_.find({event.component_id, "every"});
      if (found == parameters_.end()) {
        throw std::runtime_error(
            "checkpoint diagnostic target is not configured");
      }
      found->second.value = event.new_value;
    }
  }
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
    throw std::out_of_range("runtime parameter is not configured");
  }
  return found->second.value;
}

void RunSession::validate() const {
  if (plan_.bound_nodes.empty()) {
    throw std::invalid_argument("execution plan carries no bound nodes");
  }
  int required_levels = 0;
  for (auto const &node : plan_.bound_nodes) {
    required_levels = std::max(required_levels, node.level + 1);
    for (auto const &invocation : node.invocations) {
      if (node.op == compiler::NodeOp::Advance) {
        auto const &api =
            component_api<pyquokka_operator_api_v2>(invocation.api_address);
        if (api.dt_constraint == nullptr || api.advance == nullptr) {
          throw std::invalid_argument("operator registered an incomplete API");
        }
      } else if (node.op == compiler::NodeOp::Diagnostics) {
        auto const &api =
            component_api<pyquokka_diagnostic_api_v2>(invocation.api_address);
        if (api.accumulator_size == 0 ||
            api.initialize_accumulator == nullptr ||
            api.accumulate == nullptr || api.combine == nullptr ||
            api.finalize == nullptr || api.result_names.size == 0 ||
            api.result_names.data == nullptr ||
            (api.state_size != 0 && api.initialize_state == nullptr)) {
          throw std::invalid_argument(
              "diagnostic registered an incomplete API");
        }
        if (diagnostic_interval(invocation.instance_id) <= 0) {
          throw std::invalid_argument("diagnostic interval must be positive");
        }
      }
    }
  }
  if (hierarchy_.level_count() != required_levels) {
    throw std::invalid_argument("session must carry one state per plan level");
  }
  if (!callbacks_.steering_commands) {
    throw std::invalid_argument("steering callback adapter is required");
  }
}

void RunSession::verify_plan_consensus() const {
  std::string root_hash =
      amrex::ParallelDescriptor::IOProcessor() ? plan_hash_ : std::string{};
  broadcast_string(root_hash);
  int mismatch = root_hash == plan_hash_ ? 0 : 1;
  amrex::ParallelDescriptor::ReduceIntMax(mismatch);
  if (mismatch != 0) {
    throw std::runtime_error("MPI ranks constructed different plan hashes");
  }
}

void RunSession::handle_safe_point(int step, double time,
                                   std::string const &safe_point) {
  std::vector<SteeringCommand> commands;
  std::string callback_error;
  if (amrex::ParallelDescriptor::IOProcessor()) {
    try {
      commands = callbacks_.steering_commands(step, time, safe_point);
    } catch (std::exception const &error) {
      callback_error = error.what();
    }
  }
  broadcast_string(callback_error);
  if (!callback_error.empty()) {
    throw std::runtime_error("steering callback failed: " + callback_error);
  }
  broadcast_commands(commands);
  for (auto const &command : commands) {
    apply_command(command, step, time, safe_point, true);
  }
}

void RunSession::apply_command(SteeringCommand const &command, int step,
                               double time, std::string const &safe_point,
                               bool record) {
  SteeringEvent event{
      command.kind,     step, time, safe_point, command.component_id,
      command.parameter};
  switch (command.kind) {
  case SteeringCommandKind::SetParameter: {
    auto found = parameters_.find({command.component_id, command.parameter});
    if (found == parameters_.end()) {
      throw compiler::ContractFailure(
          "steering target is not in this simulation");
    }
    if (!found->second.mutable_at || *found->second.mutable_at != safe_point) {
      throw compiler::ContractFailure(command.component_id + "." +
                                      command.parameter + " is immutable at " +
                                      safe_point);
    }
    if (!value_matches_kind(command.value, found->second.kind)) {
      throw compiler::ContractFailure(
          command.component_id + "." + command.parameter +
          " does not match declared kind " + found->second.kind);
    }
    event.old_value = found->second.value;
    event.new_value = command.value;
    found->second.value = command.value;
    break;
  }
  case SteeringCommandKind::SetDiagnosticInterval: {
    bool is_diagnostic = false;
    for (auto const &node : plan_.bound_nodes) {
      if (node.op != compiler::NodeOp::Diagnostics) {
        continue;
      }
      is_diagnostic =
          is_diagnostic ||
          std::any_of(node.invocations.begin(), node.invocations.end(),
                      [&](auto const &invocation) {
                        return invocation.instance_id == command.component_id;
                      });
    }
    if (!is_diagnostic) {
      throw compiler::ContractFailure(command.component_id +
                                      " is not a configured diagnostic");
    }
    int const every = integer_value(command.value, "diagnostic interval");
    if (every <= 0) {
      throw compiler::ContractFailure("diagnostic interval must be positive");
    }
    auto found = parameters_.find({command.component_id, "every"});
    if (found == parameters_.end()) {
      throw compiler::ContractFailure("diagnostic interval is not configured");
    }
    event.parameter = "every";
    event.old_value = found->second.value;
    event.new_value = command.value;
    found->second.value = command.value;
    break;
  }
  case SteeringCommandKind::RequestCheckpoint:
    checkpoint_requested_ = true;
    break;
  case SteeringCommandKind::RequestStop:
    stop_requested_ = true;
    break;
  }
  if (record) {
    steering_log_.push_back(std::move(event));
  }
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
      auto const &api =
          component_api<pyquokka_diagnostic_api_v2>(invocation.api_address);
      auto [found, inserted] = diagnostic_states_.try_emplace(
          invocation.instance_id, api.state_size);
      (void)inserted;
      if (api.state_size != 0) {
        auto const parameters =
            runtime_parameters(parameters_, invocation.instance_id);
        if (api.initialize_state(parameters.view(), found->second.data(),
                                 found->second.size()) != 0) {
          throw std::runtime_error("diagnostic state initialization failed");
        }
      }
    }
  }
}

void RunSession::record_diagnostics(
    std::vector<compiler::InvocationBinding> const &invocations, int step,
    double time, amrex::MultiFab const *coarse_override) {
  auto const &coarse =
      coarse_override == nullptr ? hierarchy_.old_state(0) : *coarse_override;
  amrex::MultiFab const *fine =
      hierarchy_.level_count() > 1 ? &hierarchy_.old_state(1) : nullptr;
  for (auto const &invocation : invocations) {
    if (step != 0 && step % diagnostic_interval(invocation.instance_id) != 0) {
      continue;
    }
    auto const parameters =
        runtime_parameters(parameters_, invocation.instance_id);
    auto state = diagnostic_states_.find(invocation.instance_id);
    if (state == diagnostic_states_.end()) {
      throw std::runtime_error("diagnostic state is not initialized");
    }
    auto values = evaluate_diagnostic_1d(
        invocation, coarse, fine, hierarchy_.geometry(0),
        hierarchy_.refinement_ratio(), hierarchy_.coarse_dx(),
        parameters.view(), state->second);
    DiagnosticRecord record{step, time, invocation.instance_id,
                            std::move(values)};
    diagnostics_.push_back(record);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      std::filesystem::create_directories(output_directory_);
      auto const mode =
          diagnostics_.size() == 1 ? std::ios::trunc : std::ios::app;
      std::ofstream stream(output_directory_ / "diagnostics.jsonl", mode);
      if (!stream) {
        throw std::runtime_error("could not write diagnostic output");
      }
      stream << compiler::canonical_json(diagnostic_value(record)) << '\n';
    }
  }
}

CheckpointPayload RunSession::checkpoint_payload() const {
  compiler::Value::Array diagnostic_values;
  diagnostic_values.reserve(diagnostics_.size());
  for (auto const &record : diagnostics_) {
    diagnostic_values.push_back(diagnostic_value(record));
  }
  compiler::Value::Object diagnostic_states;
  for (auto const &[instance_id, state] : diagnostic_states_) {
    diagnostic_states.emplace(instance_id, hex_bytes(state));
  }
  std::string steering_jsonl;
  for (std::size_t index = 0; index < steering_log_.size(); ++index) {
    if (index != 0) {
      steering_jsonl += '\n';
    }
    steering_jsonl +=
        compiler::canonical_json(steering_value(steering_log_[index]));
  }
  return {compiler::canonical_json(diagnostic_values),
          compiler::canonical_json(diagnostic_states),
          std::move(steering_jsonl)};
}

HierarchyStateSummary RunSession::state_summary() const {
  HierarchyStateSummary result;
  result.coarse = global_summary(hierarchy_, 0);
  if (hierarchy_.level_count() > 1) {
    result.fine = global_summary(hierarchy_, 1);
  }
  result.fine_coarse_bounds = hierarchy_.fine_coarse_bounds();
  return result;
}

void RunSession::traverse_coarse_step(double dt, int next_step,
                                      double next_time) {
  using compiler::NodeOp;
  amrex::MultiFab &coarse_old = hierarchy_.old_state(0);
  amrex::MultiFab &coarse_new = hierarchy_.new_state(0);
  bool const has_fine = hierarchy_.flux_register() != nullptr;

  for (auto const &node : plan_.bound_nodes) {
    switch (node.op) {
    case NodeOp::BeginCoarseStep:
      break;
    case NodeOp::ZeroFluxRegister:
      if (has_fine) {
        hierarchy_.flux_register()->reset();
      }
      break;
    case NodeOp::FillGhosts:
      hierarchy_.old_state(node.level)
          .FillBoundary(hierarchy_.geometry(node.level).periodicity());
      break;
    case NodeOp::Advance: {
      if (!node.dt_scale) {
        throw std::runtime_error("advance node has no bound timestep");
      }
      double const level_dt = dt * *node.dt_scale;
      auto const &old_state = hierarchy_.old_state(node.level);
      auto &new_state = hierarchy_.new_state(node.level);
      auto &face_flux = hierarchy_.face_flux(node.level);
      amrex::MultiFab::Copy(new_state, old_state, 0, 0, old_state.nComp(), 0);
      face_flux.setVal(0.0);
      double const dx = node.level == 0 ? hierarchy_.coarse_dx()
                                        : hierarchy_.coarse_dx() /
                                              hierarchy_.refinement_ratio();
      for (auto const &invocation : node.invocations) {
        auto const parameters =
            runtime_parameters(parameters_, invocation.instance_id);
        auto const &geometry = hierarchy_.geometry(node.level);
        pyquokka_task_context_1d_v2 const context{
            invocation.task_id.c_str(),
            node.level,
            next_time - dt + (node.time_offset ? *node.time_offset * dt : 0.0),
            level_dt,
            dx,
            geometry.ProbLo(0),
            geometry.ProbHi(0),
            geometry.isPeriodic(0) ? 1 : 0};
        invoke_operator_1d(invocation, old_state, new_state, face_flux, context,
                           parameters.view());
      }
      if (node.level == 0) {
        if (has_fine) {
          hierarchy_.flux_register()->add_coarse(hierarchy_.face_flux(0), dt);
        }
      } else {
        hierarchy_.flux_register()->add_fine(hierarchy_.face_flux(node.level),
                                             level_dt);
      }
      break;
    }
    case NodeOp::FillPatch: {
      if (node.level != 1 || !has_fine) {
        throw std::runtime_error(
            "fill patch requires the fine level of a two-level plan");
      }
      double const fill_time =
          (node.time_offset ? *node.time_offset : 0.0) * dt;
      fill_patch_two_levels_1d(hierarchy_.old_state(1), fill_time, coarse_old,
                               0.0, coarse_new, dt, fill_time,
                               hierarchy_.geometry(0), hierarchy_.geometry(1),
                               hierarchy_.refinement_ratio());
      break;
    }
    case NodeOp::CommitFineSubstep:
      hierarchy_.swap_time_slots(node.level);
      break;
    case NodeOp::Reflux:
      if (!has_fine) {
        throw std::runtime_error("reflux requires a fine level");
      }
      hierarchy_.flux_register()->reflux(coarse_new, hierarchy_.geometry(0));
      break;
    case NodeOp::AverageDown:
      if (!has_fine) {
        throw std::runtime_error("average down requires a fine level");
      }
      average_down_1d(hierarchy_.old_state(1), coarse_new,
                      hierarchy_.geometry(1), hierarchy_.geometry(0),
                      hierarchy_.refinement_ratio());
      break;
    case NodeOp::Diagnostics:
      record_diagnostics(node.invocations, next_step, next_time, &coarse_new);
      break;
    case NodeOp::SteeringSafePoint:
      if (!node.safe_point) {
        throw std::runtime_error("steering node has no safe point");
      }
      handle_safe_point(next_step, next_time, *node.safe_point);
      break;
    case NodeOp::OptionalCheckpoint:
      if (checkpoint_requested_) {
        checkpoint_manager_.write(next_step, next_time, hierarchy_, coarse_new,
                                  checkpoint_payload());
        checkpoint_requested_ = false;
      }
      break;
    case NodeOp::CommitCoarseStep:
      hierarchy_.swap_time_slots(node.level);
      break;
    }
  }
}

RunOutcome RunSession::run(double stop_time, int start_step,
                           double start_time) {
  validate();
  if (stop_time <= 0.0) {
    throw std::invalid_argument("stop_time must be positive");
  }
  std::map<std::string, compiler::InvocationBinding const *> operators;
  for (auto const &node : plan_.bound_nodes) {
    if (node.op == compiler::NodeOp::Advance) {
      for (auto const &invocation : node.invocations) {
        operators.emplace(invocation.instance_id, &invocation);
      }
    }
  }
  if (operators.empty()) {
    throw std::invalid_argument(
        "execution plan carries no operator invocation");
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
      if (node.op != compiler::NodeOp::Advance || !node.dt_scale) {
        continue;
      }
      auto const &geometry = hierarchy_.geometry(node.level);
      double const dx = hierarchy_.coarse_dx() /
                        (node.level == 0 ? 1.0 : hierarchy_.refinement_ratio());
      for (auto const &invocation : node.invocations) {
        auto const parameters =
            runtime_parameters(parameters_, invocation.instance_id);
        pyquokka_task_context_1d_v2 const context{invocation.task_id.c_str(),
                                                  node.level,
                                                  time,
                                                  0.0,
                                                  dx,
                                                  geometry.ProbLo(0),
                                                  geometry.ProbHi(0),
                                                  geometry.isPeriodic(0) ? 1
                                                                         : 0};
        double const level_constraint =
            operator_timestep_1d(invocation, hierarchy_.old_state(node.level),
                                 context, parameters.view());
        dt = std::min(dt, level_constraint / *node.dt_scale);
      }
    }
    if (!std::isfinite(dt) || dt <= 0.0) {
      throw std::runtime_error("operator produced an invalid timestep");
    }
    dt = std::min(dt, stop_time - time);
    dt_history_.push_back(dt);
    traverse_coarse_step(dt, step + 1, time + dt);
    time += dt;
    ++step;
  }

  return RunOutcome{
      time,
      step,
      state_summary(),
      diagnostics_,
      dt_history_,
      steering_log_,
      checkpoint_manager_.written_paths(),
  };
}

} // namespace pyquokka::runtime
