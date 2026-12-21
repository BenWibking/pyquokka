// Borrowed valid-cell state at a synchronized point in the execution plan.
#pragma once

#include <cstdint>

#include "amr_hierarchy.hpp"

#include <cmath>

namespace pyquokka::runtime {

class RunSession;
class StepExecutor;

// RunSession scopes each view to read operations before any hierarchy mutation.
// This view does not fill ghosts or perform AMR synchronization.
class SynchronizedHierarchyView {
public:
  SynchronizedHierarchyView(SynchronizedHierarchyView const &) = delete;
  SynchronizedHierarchyView &
  operator=(SynchronizedHierarchyView const &) = delete;

  int level_count() const {
    check_epoch();
    return static_cast<int>(states_.size());
  }
  double time() const { return time_; }
  int coarse_step() const { return coarse_step_; }
  int refinement_ratio() const { return refinement_ratio_; }
  pyquokka::HierarchyEpoch hierarchy_epoch() const noexcept { return epoch_; }
  amrex::MultiFab const &state(int level) const {
    check_level(level);
    return *states_[level];
  }
  amrex::Geometry const &geometry(int level) const {
    check_level(level);
    return *geometries_[level];
  }
  std::int64_t level_step(int level) const {
    check_level(level);
    return level_steps_[level];
  }
  BoundaryLedger const &boundary_ledger() const {
    check_epoch();
    return hierarchy_->boundary_ledger();
  }
  std::optional<std::pair<int, int>> fine_coarse_bounds() const {
    return fine_coarse_bounds_;
  }

private:
  friend class RunSession;
  friend class StepExecutor;
  SynchronizedHierarchyView(AmrHierarchy const &hierarchy, int step,
                            double time, std::vector<std::int64_t> const &level_steps,
                            bool before_coarse_commit)
      : hierarchy_(&hierarchy), epoch_(hierarchy.epoch()), time_(time),
        coarse_step_(step), refinement_ratio_(hierarchy.refinement_ratio()),
        fine_coarse_bounds_(hierarchy.fine_coarse_bounds()) {
    if (hierarchy.level_count() == 0 || step < 0 || !std::isfinite(time) ||
        time < 0 ||
        level_steps.size() <
            static_cast<std::size_t>(hierarchy.level_count())) {
      amrex::Abort("invalid synchronized hierarchy view");
    }
    for (int level = 0; level < hierarchy.level_count(); ++level) {
      states_.push_back(level == 0 && before_coarse_commit
                            ? &hierarchy.new_state(level)
                            : &hierarchy.old_state(level));
      geometries_.push_back(&hierarchy.geometry(level));
      level_steps_.push_back(level_steps[level] +
                             (level == 0 && before_coarse_commit ? 1 : 0));
    }
    if (level_steps_[0] != step) {
      amrex::Abort("synchronized hierarchy coarse step is inconsistent");
    }
  }
  void check_epoch() const {
    if (hierarchy_ == nullptr || hierarchy_->epoch() != epoch_) {
      amrex::Abort("synchronized hierarchy view epoch is stale");
    }
  }
  void check_level(int level) const {
    check_epoch();
    if (level < 0 || level >= static_cast<int>(states_.size())) {
      amrex::Abort("synchronized hierarchy level is out of range");
    }
  }

  AmrHierarchy const *hierarchy_;
  pyquokka::HierarchyEpoch epoch_;
  double time_;
  int coarse_step_;
  int refinement_ratio_;
  std::optional<std::pair<int, int>> fine_coarse_bounds_;
  std::vector<amrex::MultiFab const *> states_;
  std::vector<amrex::Geometry const *> geometries_;
  std::vector<std::int64_t> level_steps_;
};

} // namespace pyquokka::runtime
