// ABOUTME: Declares native checkpoint/restart ownership for an AMR hierarchy.
// ABOUTME: Metadata payloads are opaque adapter values; ordering and field I/O
// are native.
#pragma once

#include "amr_hierarchy.hpp"

#include <AMReX_MultiFab.H>

#include <filesystem>
#include <stdexcept>
#include <string>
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

struct CheckpointPayload {
  std::string diagnostics_json;
  std::string diagnostic_state_json;
  std::string steering_log_jsonl;
};

struct RestartRecord {
  std::string header_json;
  std::string diagnostics_json;
  std::string diagnostic_state_json;
  std::string steering_log_jsonl;
};

struct CheckpointIdentity {
  std::string sdk_build_id;
  std::string sdk_header_sha256;
  std::string runtime_dso_sha256;
  std::string plugins_json;
};

class PYQUOKKA_CHECKPOINT_EXPORT CheckpointManager {
public:
  CheckpointManager(std::filesystem::path output_directory,
                    std::string software_manifest_json,
                    std::string simulation_plan_json);

  std::filesystem::path write(int coarse_step, double time,
                              AmrHierarchy &hierarchy,
                              amrex::MultiFab const &coarse_state,
                              CheckpointPayload const &payload);

  [[nodiscard]] std::vector<std::filesystem::path> const &
  written_paths() const noexcept;

  RestartRecord restore(std::filesystem::path const &checkpoint,
                        AmrHierarchy &hierarchy) const;

  static RestartRecord
  inspect(std::filesystem::path const &checkpoint,
          std::string const &expected_software_manifest_json,
          std::string const &expected_simulation_plan_json);

  static void verify_identity(std::filesystem::path const &checkpoint,
                              CheckpointIdentity const &expected);

  static RestartRecord
  restore(std::filesystem::path const &checkpoint, AmrHierarchy &hierarchy,
          std::string const &expected_software_manifest_json,
          std::string const &expected_simulation_plan_json);

private:
  std::filesystem::path output_directory_;
  std::string software_manifest_json_;
  std::string simulation_plan_json_;
  std::vector<std::filesystem::path> written_paths_;
};

} // namespace pyquokka::runtime
