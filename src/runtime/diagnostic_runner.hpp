// ABOUTME: Manages diagnostic state lifecycle, evaluation, hex persistence, and JSONL output.
// ABOUTME: Stages and validates restart metadata before publishing restored state.
#pragma once

#include "checkpoint.hpp"
#include "graph.hpp"
#include "parameter_store.hpp"
#include "synchronized_hierarchy.hpp"
#include "value.hpp"

#include <cstddef>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace pyquokka::runtime {

struct DiagnosticRecord {
  int coarse_step = 0;
  double time = 0.0;
  std::string instance_id;
  std::map<std::string, double> values;
};

struct StagedDiagnosticRestore {
  std::vector<DiagnosticRecord> records;
  std::map<std::string, std::vector<std::byte>> states;
};

[[nodiscard]] common::Value diagnostic_value(DiagnosticRecord const &record);
[[nodiscard]] DiagnosticRecord
decode_diagnostic_record(common::Value const &value);

class DiagnosticRunner {
public:
  DiagnosticRunner(compiler::ExecutionPlan const &plan,
                   std::filesystem::path output_directory);

  void initialize(ParameterStore const &parameters);
  [[nodiscard]] StagedDiagnosticRestore
  stage_restore(RestartRecord const &record) const;
  void publish_restored(StagedDiagnosticRestore staged);

  void record(std::vector<compiler::InvocationBinding> const &invocations,
              SynchronizedHierarchyView const &view,
              ParameterStore const &parameters);

  [[nodiscard]] std::vector<DiagnosticRecord> const &records() const noexcept;
  [[nodiscard]] common::Value::Array checkpoint_records() const;
  [[nodiscard]] DiagnosticState checkpoint_states() const;

private:
  std::vector<compiler::InvocationBinding> diagnostic_invocations_;
  std::filesystem::path output_directory_;
  std::vector<DiagnosticRecord> records_;
  std::map<std::string, std::vector<std::byte>> states_;
  bool log_initialized_ = false;
};

} // namespace pyquokka::runtime
