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
                       std::vector<ParameterBinding> parameters,
                       std::filesystem::path output_directory,
                       std::string software_manifest_json,
                       std::string simulation_plan_json, std::string plan_hash,
                       RunCallbacks callbacks)
    : plan_(plan), hierarchy_(hierarchy),
      output_directory_(std::move(output_directory)),
      checkpoint_manager_(output_directory_, std::move(software_manifest_json),
                          std::move(simulation_plan_json)),
      plan_hash_(std::move(plan_hash)), callbacks_(std::move(callbacks)) {
  for (auto &parameter : parameters) {
    auto key = ParameterKey{parameter.component_id, parameter.name};
    if (!parameters_.emplace(std::move(key), std::move(parameter)).second) {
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
  for (auto const &node : plan_.bound_nodes) {
    if (node.op == compiler::NodeOp::Diagnostics) {
      record_diagnostics(node.invocations, 0, 0.0);
    }
  }
}

RestartRecord
RunSession::restore_fields(std::filesystem::path const &checkpoint) {
  return checkpoint_manager_.restore(checkpoint, hierarchy_);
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
        if (api.reduce == nullptr || api.result_names.size == 0 ||
            api.result_names.data == nullptr) {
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
    auto values =
        evaluate_diagnostic_1d(invocation, coarse, fine, hierarchy_.geometry(0),
                               hierarchy_.refinement_ratio(),
                               hierarchy_.coarse_dx(), parameters.view());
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
  std::string steering_jsonl;
  for (std::size_t index = 0; index < steering_log_.size(); ++index) {
    if (index != 0) {
      steering_jsonl += '\n';
    }
    steering_jsonl +=
        compiler::canonical_json(steering_value(steering_log_[index]));
  }
  return {compiler::canonical_json(diagnostic_values),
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
        invoke_operator_1d(invocation, old_state, new_state, face_flux, dx,
                           level_dt, parameters.view());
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
    for (auto const &[instance_id, invocation] : operators) {
      auto const &api =
          component_api<pyquokka_operator_api_v2>(invocation->api_address);
      auto const parameters = runtime_parameters(parameters_, instance_id);
      dt = std::min(dt, static_cast<double>(api.dt_constraint(
                            hierarchy_.coarse_dx(), parameters.view())));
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
