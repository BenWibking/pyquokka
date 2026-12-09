// ABOUTME: Implements diagnostic state initialization, evaluation, hex encoding, and JSONL logs.
// ABOUTME: Rewrites diagnostics.jsonl cleanly after restart instead of appending to stale files.
#include "diagnostic_runner.hpp"

#include "amr_execution.hpp"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <fstream>
#include <optional>
#include <utility>

namespace pyquokka::runtime {
namespace {

[[noreturn]] void fail_decode(std::string const &message) {
  throw common::ValueError(message);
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

std::vector<std::byte> bytes_from_hex(std::string const &hex) {
  if (hex.size() % 2 != 0) {
    fail_decode("checkpoint diagnostic state has invalid hex");
  }
  auto digit = [](char value) -> unsigned int {
    if (value >= '0' && value <= '9') {
      return static_cast<unsigned int>(value - '0');
    }
    if (value >= 'a' && value <= 'f') {
      return static_cast<unsigned int>(value - 'a' + 10);
    }
    if (value >= 'A' && value <= 'F') {
      return static_cast<unsigned int>(value - 'A' + 10);
    }
    fail_decode("checkpoint diagnostic state has invalid hex");
  };
  std::vector<std::byte> result;
  result.reserve(hex.size() / 2);
  for (std::size_t index = 0; index < hex.size(); index += 2) {
    result.push_back(static_cast<std::byte>((digit(hex[index]) << 4U) |
                                            digit(hex[index + 1])));
  }
  return result;
}

} // namespace

common::Value diagnostic_value(DiagnosticRecord const &record) {
  common::Value::Object values;
  for (auto const &[name, value] : record.values) {
    values.emplace(name, value);
  }
  return common::Value::Object{
      {"coarse_step", record.coarse_step},
      {"instance_id", record.instance_id},
      {"time", record.time},
      {"values", std::move(values)},
  };
}

DiagnosticRecord decode_diagnostic_record(common::Value const &value) {
  auto const &object =
      common::require_object(value, "checkpoint diagnostic record",
                             fail_decode);
  auto field = [&](std::string const &name) -> common::Value const & {
    return common::require_member(object, name, "checkpoint value",
                                  fail_decode);
  };
  auto const &raw_values =
      common::require_object(field("values"), "diagnostic values", fail_decode);
  DiagnosticRecord result;
  result.coarse_step =
      common::require_int(field("coarse_step"), "diagnostic coarse step",
                          fail_decode);
  result.time =
      common::require_real(field("time"), "diagnostic time", fail_decode);
  result.instance_id = common::require_string(field("instance_id"),
                                              "diagnostic instance",
                                              fail_decode);
  for (auto const &[name, item] : raw_values) {
    result.values.emplace(
        name, common::require_real(item, "diagnostic value", fail_decode));
  }
  return result;
}

DiagnosticRunner::DiagnosticRunner(compiler::ExecutionPlan const &plan,
                                   std::filesystem::path output_directory)
    : output_directory_(std::move(output_directory)) {
  std::map<std::string, bool> seen;
  for (auto const &node : plan.bound_nodes) {
    if (node.op != compiler::NodeOp::Diagnostics) {
      continue;
    }
    for (auto const &invocation : node.invocations) {
      if (seen.emplace(invocation.instance_id, true).second) {
        diagnostic_invocations_.push_back(invocation);
      }
    }
  }
}

void DiagnosticRunner::initialize(ParameterStore const &parameters) {
  records_.clear();
  states_.clear();
  log_initialized_ = false;
  for (auto const &invocation : diagnostic_invocations_) {
    auto [found, inserted] = states_.try_emplace(
        invocation.instance_id, diagnostic_state_size(invocation.api_address));
    (void)inserted;
    initialize_diagnostic_state(invocation.api_address,
                                parameters.view(invocation.instance_id),
                                found->second);
  }
}

StagedDiagnosticRestore
DiagnosticRunner::stage_restore(RestartRecord const &record) const {
  StagedDiagnosticRestore staged;
  staged.records.reserve(record.diagnostics.size());
  for (auto const &item : record.diagnostics) {
    staged.records.push_back(decode_diagnostic_record(item));
  }
  std::map<std::string, std::size_t> state_sizes;
  for (auto const &invocation : diagnostic_invocations_) {
    state_sizes.try_emplace(invocation.instance_id,
                            diagnostic_state_size(invocation.api_address));
  }
  for (auto const &diagnostic : staged.records) {
    if (!state_sizes.contains(diagnostic.instance_id)) {
      fail_decode("checkpoint contains an unknown diagnostic record");
    }
  }
  for (auto const &[instance_id, encoded] : record.diagnostic_state) {
    auto const found = state_sizes.find(instance_id);
    if (found == state_sizes.end()) {
      fail_decode("checkpoint contains unknown diagnostic state");
    }
    auto bytes = bytes_from_hex(encoded);
    if (bytes.size() != found->second) {
      fail_decode("checkpoint diagnostic state size mismatch");
    }
    staged.states.emplace(instance_id, std::move(bytes));
  }
  for (auto const &[instance_id, size] : state_sizes) {
    if (!staged.states.contains(instance_id)) {
      if (size != 0) {
        fail_decode("checkpoint omits diagnostic state");
      }
      staged.states.emplace(instance_id, std::vector<std::byte>{});
    }
  }
  return staged;
}

void DiagnosticRunner::publish_restored(StagedDiagnosticRestore staged) {
  records_ = std::move(staged.records);
  states_ = std::move(staged.states);
  log_initialized_ = false;
}

void DiagnosticRunner::record(
    std::vector<compiler::InvocationBinding> const &invocations,
    SynchronizedHierarchyView const &view, ParameterStore const &parameters) {
  int const step = view.coarse_step();
  double const time = view.time();
  std::optional<DiagnosticBatch> batch;
  for (auto const &invocation : invocations) {
    if (step != 0 &&
        step % parameters.diagnostic_interval(invocation.instance_id) != 0) {
      continue;
    }
    auto state = states_.find(invocation.instance_id);
    if (state == states_.end()) {
      amrex::Abort("diagnostic state is not initialized");
    }
    if (!batch) {
      batch.emplace(view);
    }
    auto values = evaluate_diagnostic(invocation, *batch,
                                      parameters.view(invocation.instance_id),
                                      state->second);
    DiagnosticRecord record{step, time, invocation.instance_id,
                            std::move(values)};
    records_.push_back(record);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      std::error_code error;
      std::filesystem::create_directories(output_directory_, error);
      if (error) {
        amrex::Abort("could not create diagnostic output directory: " +
                     error.message());
      }
      auto const mode = log_initialized_ ? std::ios::app : std::ios::trunc;
      std::ofstream stream(output_directory_ / "diagnostics.jsonl", mode);
      if (!stream) {
        amrex::Abort("could not write diagnostic output");
      }
      if (!log_initialized_) {
        for (auto const &existing : records_) {
          stream << common::canonical_json(diagnostic_value(existing)) << '\n';
        }
        log_initialized_ = true;
      } else {
        stream << common::canonical_json(diagnostic_value(record)) << '\n';
      }
      stream.close();
      if (!stream) {
        amrex::Abort("could not write diagnostic output");
      }
    }
  }
}

std::vector<DiagnosticRecord> const &
DiagnosticRunner::records() const noexcept {
  return records_;
}

common::Value::Array DiagnosticRunner::checkpoint_records() const {
  common::Value::Array values;
  values.reserve(records_.size());
  for (auto const &record : records_) {
    values.push_back(diagnostic_value(record));
  }
  return values;
}

DiagnosticState DiagnosticRunner::checkpoint_states() const {
  DiagnosticState states;
  for (auto const &[instance_id, state] : states_) {
    states.emplace(instance_id, hex_bytes(state));
  }
  return states;
}

} // namespace pyquokka::runtime
