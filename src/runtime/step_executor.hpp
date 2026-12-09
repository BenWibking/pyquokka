// ABOUTME: Executes timestep selection and bound AMR schedule traversal.
// ABOUTME: Reuses per-level RK stage scratch MultiFabs and avoids redundant ghost fills.
#pragma once

#include "amr_hierarchy.hpp"
#include "graph.hpp"
#include "parameter_store.hpp"
#include "synchronized_hierarchy.hpp"

#include <AMReX_Array.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_MultiFab.H>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace pyquokka::runtime {

struct StepCallbacks {
  std::function<void(std::vector<compiler::InvocationBinding> const &,
                     SynchronizedHierarchyView const &)>
      on_diagnostics;
  std::function<void(int, double, std::string const &)> on_steering;
  std::function<void(SynchronizedHierarchyView const &)> on_checkpoint;
  std::function<void()> on_regrid;
};

class StepExecutor {
public:
  void clear_scratch() noexcept;

  [[nodiscard]] double select_timestep(compiler::ExecutionPlan const &plan,
                                       AmrHierarchy &hierarchy,
                                       ParameterStore const &parameters,
                                       double time, double stop_time) const;

  void execute_coarse_step(compiler::ExecutionPlan const &plan,
                           AmrHierarchy &hierarchy,
                           ParameterStore const &parameters,
                           std::vector<int> &level_steps,
                           std::vector<int> &last_regrid_steps, double dt,
                           int next_step, double next_time,
                           StepCallbacks const &callbacks);

private:
  struct LevelScratch {
    amrex::BoxArray boxes;
    amrex::DistributionMapping dmap;
    int components = 0;
    amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM> stage_flux{};
    amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM>
        flux_scratch{};
    std::unique_ptr<amrex::MultiFab> source;
    std::unique_ptr<amrex::MultiFab> source_scratch;
  };

  LevelScratch &scratch_for_level(int level, AmrHierarchy const &hierarchy);

  std::vector<LevelScratch> scratch_;
};

} // namespace pyquokka::runtime
