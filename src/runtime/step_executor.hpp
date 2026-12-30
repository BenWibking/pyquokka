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

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace pyquokka::runtime {

struct PhaseTiming {
  std::uint64_t calls = 0;
  double seconds = 0.0;
};

struct RunProfile {
  bool enabled = false;
  PhaseTiming select_timestep;
  PhaseTiming regrid;
  PhaseTiming fill_ghosts;
  PhaseTiming advance;
  PhaseTiming reflux_and_average_down;
  PhaseTiming diagnostics_and_io;
  PhaseTiming steering;
  PhaseTiming checkpoint;
  PhaseTiming commit;
};

struct TimestepSelection {
  double dt = 0.0;
  std::string limiting_instance;
  int limiting_level = 0;
  bool hit_stop_time = false;
};

struct StepCallbacks {
  std::function<void(std::vector<compiler::InvocationBinding> const &,
                     SynchronizedHierarchyView const &)>
      on_diagnostics;
  std::function<void(int, double, std::string const &)> on_steering;
  std::function<void(SynchronizedHierarchyView const &)> on_checkpoint;
  std::function<void(int)> on_regrid;
};

class StepExecutor {
public:
  void clear_scratch() noexcept;

  [[nodiscard]] TimestepSelection
  select_timestep(compiler::ExecutionPlan const &plan, AmrHierarchy &hierarchy,
                  ParameterStore const &parameters, double time,
                  double stop_time) const;

  // Runs what the plan puts before SelectTimestep: regridding, in lockstep.
  // Does nothing for a plan whose timestep is chosen before the step.
  void prepare_step(compiler::ExecutionPlan const &plan,
                    AmrHierarchy &hierarchy,
                    std::vector<std::int64_t> &level_steps,
                    std::vector<std::int64_t> &last_regrid_steps, double time,
                    StepCallbacks const &callbacks,
                    RunProfile *profile = nullptr) const;

  std::uint64_t execute_coarse_step(compiler::ExecutionPlan const &plan,
                                    AmrHierarchy &hierarchy,
                                    ParameterStore const &parameters,
                                    std::vector<std::int64_t> &level_steps,
                                    std::vector<std::int64_t> &last_regrid_steps,
                                    double dt, int next_step, double next_time,
                                    StepCallbacks const &callbacks,
                                    RunProfile *profile = nullptr);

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
    // The step's start state before split sources changed it.
    std::unique_ptr<amrex::MultiFab> unsplit_start;
    // Time-interpolated coarse state shifted to match a fine level's split phase.
    std::unique_ptr<amrex::MultiFab> shifted_coarse;
  };

  LevelScratch &scratch_for_level(int level, AmrHierarchy const &hierarchy);

  std::vector<LevelScratch> scratch_;
};

} // namespace pyquokka::runtime
