// ABOUTME: Computes deterministic per-level and MPI-reduced hierarchy summaries.
// ABOUTME: Fingerprints synchronized valid-cell state independently of AmrHierarchy.
#pragma once

#include "synchronized_hierarchy.hpp"

#include <AMReX_MultiFab.H>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace pyquokka::runtime {

struct LocalLevelSummary {
  std::uint64_t checksum_sum = 0;
  std::uint64_t checksum_xor = 0;
  std::uint64_t cells = 0;
};

struct LevelStateSummary {
  std::uint64_t cells = 0;
  std::uint64_t local_cells = 0;
  std::string fingerprint;
};

struct HierarchyStateSummary {
  std::vector<LevelStateSummary> levels;
  std::optional<std::pair<int, int>> fine_coarse_bounds;
};

[[nodiscard]] LocalLevelSummary local_summary(amrex::MultiFab const &state,
                                              int level);

[[nodiscard]] HierarchyStateSummary
summarize_hierarchy(SynchronizedHierarchyView const &view);

} // namespace pyquokka::runtime
