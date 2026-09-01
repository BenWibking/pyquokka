// ABOUTME: Declares native checkpoint/restart ownership for an AMR hierarchy.
// ABOUTME: Metadata payloads are opaque adapter values; ordering and field I/O
// are native.
#pragma once

#include "amr_hierarchy.hpp"
#include "graph.hpp"

#include <AMReX_MultiFab.H>

#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pyquokka::runtime {

#if defined(_WIN32)
#define PYQUOKKA_CHECKPOINT_EXPORT __declspec(dllexport)
#else
#define PYQUOKKA_CHECKPOINT_EXPORT __attribute__((visibility("default")))
#endif

struct PYQUOKKA_CHECKPOINT_EXPORT CheckpointExists : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct PYQUOKKA_CHECKPOINT_EXPORT CheckpointMismatch : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline constexpr int checkpoint_schema_version = 5;
inline constexpr int maximum_checkpoint_finest_level = 2;

struct CheckpointHeader {
  int coarse_step = 0;
  int finest_level = 0;
  int mesh_epoch = 0;
  double time = 0.0;

  [[nodiscard]] compiler::Value canonical() const;
};

struct LevelMetadata {
  int ghost_cells = 0;
  std::optional<std::pair<int, int>> coarse_bounds;

  [[nodiscard]] compiler::Value canonical() const;
};

using DiagnosticState = std::map<std::string, std::string>;

struct CheckpointPayload {
  compiler::Value::Array diagnostics;
  DiagnosticState diagnostic_state;
  compiler::Value::Array steering_log;
};

struct CheckpointLevel {
  LevelMetadata metadata;
  amrex::BoxArray layout;
};

struct RestartRecord {
  CheckpointHeader header;
  compiler::Value::Object software_manifest;
  compiler::Value::Object simulation_plan;
  compiler::Value::Array diagnostics;
  DiagnosticState diagnostic_state;
  compiler::Value::Array steering_log;
  std::vector<CheckpointLevel> levels;
};

struct CheckpointIdentity {
  std::string build_id;
  std::string native_extension_sha256;
  compiler::Value::Array compiled_components;
};

class PYQUOKKA_CHECKPOINT_EXPORT CheckpointManager {
public:
  CheckpointManager(std::filesystem::path output_directory,
                    compiler::Value::Object software_manifest,
                    compiler::Value::Object simulation_plan);

  std::filesystem::path write(int coarse_step, double time,
                              AmrHierarchy &hierarchy,
                              amrex::MultiFab const &coarse_state,
                              CheckpointPayload const &payload);

  [[nodiscard]] std::vector<std::filesystem::path> const &
  written_paths() const noexcept;

  [[nodiscard]] RestartRecord
  inspect(std::filesystem::path const &checkpoint) const;

  static RestartRecord
  inspect(std::filesystem::path const &checkpoint,
          compiler::Value::Object const &expected_software_manifest,
          compiler::Value::Object const &expected_simulation_plan);

  static compiler::Value::Object
  verify_identity(std::filesystem::path const &checkpoint,
                  CheckpointIdentity const &expected);

  static void restore_fields(std::filesystem::path const &checkpoint,
                             AmrHierarchy &hierarchy,
                             RestartRecord const &record);

private:
  std::filesystem::path output_directory_;
  compiler::Value::Object software_manifest_;
  compiler::Value::Object simulation_plan_;
  std::vector<std::filesystem::path> written_paths_;
};

} // namespace pyquokka::runtime
