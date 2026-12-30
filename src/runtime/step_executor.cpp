// ABOUTME: Implements AMR coarse-step traversal, RK stage updates, and timestep selection.
// ABOUTME: Reuses per-level flux/source scratch and tracks ghost validity across nodes.
#include "step_executor.hpp"

#include "amr_execution.hpp"

#include <AMReX.H>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>

namespace pyquokka::runtime {
namespace {

struct ScopedPhaseTimer {
  PhaseTiming *target = nullptr;
  std::chrono::steady_clock::time_point start{};

  ScopedPhaseTimer(RunProfile *profile, PhaseTiming RunProfile::*member) {
    if (profile != nullptr && profile->enabled) {
      target = &(profile->*member);
      start = std::chrono::steady_clock::now();
    }
  }
  ~ScopedPhaseTimer() {
    if (target != nullptr) {
      target->seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        start)
              .count();
      ++target->calls;
    }
  }
};

plugin::TaskContext task_context(std::string_view task_id, int level,
                                 amrex::Real time, amrex::Real dt,
                                 amrex::Geometry const &geometry,
                                 pyquokka::HierarchyEpoch epoch,
                                 pyquokka::StageTimeId stage_time) {
  amrex::GpuArray<int, AMREX_SPACEDIM> periodic{};
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    periodic[axis] = geometry.isPeriodic(axis) ? 1 : 0;
  }
  return {task_id,
          level,
          time,
          dt,
          geometry.CellSizeArray(),
          geometry.ProbLoArray(),
          geometry.ProbHiArray(),
          periodic,
          epoch,
          stage_time};
}

amrex::Real face_area(amrex::Geometry const &geometry, int direction) {
  auto const spacing = geometry.CellSizeArray();
  amrex::Real result = 1.0;
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    if (axis != direction) {
      result *= spacing[axis];
    }
  }
  return result;
}

using Invocations = std::vector<compiler::InvocationBinding>;

// Adds dt * rate to `state` for each split source, one after another so that
// each acts on the state it changes.
struct SplitSourceStep {
  int level;
  amrex::Real time;
  amrex::Real dt; // negative to undo a step
  bool reversed;
};

void apply_split_sources(
    Invocations const &invocations, SplitSourceStep const &step,
    amrex::MultiFab &state, amrex::MultiFab &rate,
    amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM> const
        &unused_flux,
    AmrHierarchy const &hierarchy, std::int64_t level_step,
    ParameterStore const &parameters) {
  amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> no_flux{};
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    no_flux[direction] = unused_flux[direction].get();
  }
  auto const count = invocations.size();
  auto const stage_epoch = hierarchy.epoch();
  for (std::size_t index = 0; index < count; ++index) {
    auto const &invocation =
        invocations[step.reversed ? count - 1 - index : index];
    rate.setVal(0.0);
    auto const context = task_context(
        invocation.task_id, step.level, step.time, step.dt,
        hierarchy.geometry(step.level), stage_epoch,
        pyquokka::StageTimeId{step.level, level_step, 0});
    invoke_operator(invocation, state, no_flux, rate, context,
                    parameters.view(invocation.instance_id));
    if (hierarchy.epoch() != stage_epoch) {
      amrex::Abort("hierarchy epoch changed during split source");
    }
    amrex::MultiFab::Saxpy(state, step.dt, rate, 0, 0, state.nComp(), 0);
  }
}

// Between the two halves of its split sources a level is not at a physical
// state: at fraction c of a step dt it is (1/2 - c) dt of source ahead of one.
struct SplitProgress {
  Invocations const *invocations = nullptr; // null outside a level's step
  double half_dt = 0.0;
};

// Rebuilds the levels above `level` if its regrid interval has passed.
bool regrid_if_due(int level, double time, int interval,
                   AmrHierarchy &hierarchy,
                   std::vector<std::int64_t> const &level_steps,
                   std::vector<std::int64_t> &last_regrid_steps,
                   StepCallbacks const &callbacks, RunProfile *profile) {
  if (level < 0 || level >= hierarchy.level_count() ||
      level >= hierarchy.maximum_level() || interval <= 0) {
    return false;
  }
  auto const index = static_cast<std::size_t>(level);
  if (level_steps[index] <= last_regrid_steps[index] ||
      level_steps[index] % interval != 0) {
    return false;
  }
  ScopedPhaseTimer const timer(profile, &RunProfile::regrid);
  hierarchy.regrid_level(level, time);
  if (callbacks.on_regrid) {
    callbacks.on_regrid(level);
  }
  for (int finer = level; finer < hierarchy.level_count(); ++finer) {
    auto const affected = static_cast<std::size_t>(finer);
    last_regrid_steps[affected] = level_steps[affected];
  }
  return true;
}

// Where execution continues once the timestep is known.
std::size_t first_node_after_selection(compiler::ExecutionPlan const &plan) {
  auto const &nodes = plan.bound_nodes;
  auto const found =
      std::find_if(nodes.begin(), nodes.end(), [](auto const &node) {
        return node.op == compiler::NodeOp::SelectTimestep;
      });
  return found == nodes.end()
             ? 0
             : static_cast<std::size_t>(found - nodes.begin()) + 1;
}

} // namespace

void StepExecutor::clear_scratch() noexcept { scratch_.clear(); }

StepExecutor::LevelScratch &
StepExecutor::scratch_for_level(int level, AmrHierarchy const &hierarchy) {
  auto const index = static_cast<std::size_t>(level);
  if (scratch_.size() <= index) {
    scratch_.resize(index + 1);
  }
  auto &entry = scratch_[index];
  auto const &state = hierarchy.old_state(level);
  int const components = state.nComp();
  if (entry.components == components && entry.boxes == state.boxArray() &&
      entry.dmap == state.DistributionMap() && entry.source != nullptr) {
    return entry;
  }
  entry.boxes = state.boxArray();
  entry.dmap = state.DistributionMap();
  entry.components = components;
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    auto const face_boxes = amrex::convert(
        entry.boxes, amrex::IntVect::TheDimensionVector(direction));
    entry.stage_flux[direction] =
        std::make_unique<amrex::MultiFab>(face_boxes, entry.dmap, components, 0);
    entry.flux_scratch[direction] =
        std::make_unique<amrex::MultiFab>(face_boxes, entry.dmap, components, 0);
  }
  entry.unsplit_start.reset();
  entry.shifted_coarse.reset();
  entry.source =
      std::make_unique<amrex::MultiFab>(entry.boxes, entry.dmap, components, 0);
  entry.source_scratch =
      std::make_unique<amrex::MultiFab>(entry.boxes, entry.dmap, components, 0);
  return entry;
}

TimestepSelection StepExecutor::select_timestep(
    compiler::ExecutionPlan const &plan, AmrHierarchy &hierarchy,
    ParameterStore const &parameters, double time, double stop_time) const {
  double dt = std::numeric_limits<double>::infinity();
  std::string limiting_instance;
  int limiting_level = 0;
  for (int level = 0; level < hierarchy.level_count(); ++level) {
    hierarchy.fill_same_level(hierarchy.old_state(level), level, time);
  }
  // Selection samples synchronized input once per static level step. Repeating
  // a loop here would only reevaluate identical constraints before evolution.
  for (auto const &node : plan.bound_nodes) {
    bool const split = node.op == compiler::NodeOp::ApplySplitSources;
    if (split ? node.time_offset != 0.0
              : node.op != compiler::NodeOp::Advance || node.stage_index != 0) {
      continue;
    }
    if (!node.dt_scale) {
      continue;
    }
    // Constraints apply to the whole level step; a split node acts for half.
    double const step_scale = *node.dt_scale * (split ? 2.0 : 1.0);
    if (node.level < 0 || node.level >= hierarchy.level_count()) {
      continue;
    }
    auto const &geometry = hierarchy.geometry(node.level);
    for (auto const &invocation : node.invocations) {
      auto const context = task_context(
          invocation.task_id, node.level, time, 0.0, geometry,
          hierarchy.epoch(), pyquokka::StageTimeId{node.level, 0, 0});
      double const level_constraint =
          operator_timestep(invocation, hierarchy.old_state(node.level),
                            context, parameters.view(invocation.instance_id));
      double const candidate = level_constraint / step_scale;
      if (candidate < dt) {
        dt = candidate;
        limiting_instance = invocation.instance_id;
        limiting_level = node.level;
      }
    }
  }
  if (!std::isfinite(dt) || dt <= 0.0) {
    amrex::Abort("operator produced an invalid timestep");
  }
  double const remaining = stop_time - time;
  if (remaining < dt) {
    return {remaining, std::move(limiting_instance), limiting_level, true};
  }
  return {dt, std::move(limiting_instance), limiting_level, false};
}

void StepExecutor::prepare_step(compiler::ExecutionPlan const &plan,
                                AmrHierarchy &hierarchy,
                                std::vector<std::int64_t> &level_steps,
                                std::vector<std::int64_t> &last_regrid_steps,
                                double time, StepCallbacks const &callbacks,
                                RunProfile *profile) const {
  auto const end = first_node_after_selection(plan);
  if (end == 0) {
    return;
  }
  // All levels share one count, including levels that do not exist yet.
  std::fill(level_steps.begin(), level_steps.end(), level_steps.at(0));
  for (std::size_t pc = 0; pc + 1 < end; ++pc) {
    auto const &node = plan.bound_nodes[pc];
    if (node.op == compiler::NodeOp::MaybeRegrid) {
      regrid_if_due(node.level, time, plan.mesh.regrid_interval, hierarchy,
                    level_steps, last_regrid_steps, callbacks, profile);
    } else if (node.op != compiler::NodeOp::BeginCoarseStep) {
      amrex::Abort("operation cannot run before the timestep is selected");
    }
  }
}

std::uint64_t StepExecutor::execute_coarse_step(
    compiler::ExecutionPlan const &plan, AmrHierarchy &hierarchy,
    ParameterStore const &parameters, std::vector<std::int64_t> &level_steps,
    std::vector<std::int64_t> &last_regrid_steps, double dt, int next_step,
    double next_time, StepCallbacks const &callbacks, RunProfile *profile) {
  using compiler::NodeOp;
  std::uint64_t cell_updates = 0;
  std::vector<double> level_time(
      static_cast<std::size_t>(hierarchy.maximum_level() + 1), next_time - dt);
  std::vector<double> pending_dt(level_time.size(), 0.0);
  std::vector<bool> needs_average_down(level_time.size(), false);
  std::vector<bool> ghosts_valid(level_time.size(), false);
  std::vector<SplitProgress> split_progress(level_time.size());
  bool const lockstep = !plan.mesh.subcycling;

  // Fills a fine level's ghosts, interpolating the coarse level in time.
  auto fill_fine_state = [&](amrex::MultiFab &fine_state, int fine_level,
                             double fill_time, double stage_elapsed) {
    int const coarse_level = fine_level - 1;
    auto const coarse_index = static_cast<std::size_t>(coarse_level);
    double const coarse_dt = pending_dt.at(coarse_index);
    if (!(coarse_dt > 0.0)) {
      amrex::Abort("fine fill patch precedes completed coarse advance");
    }
    double const coarse_time = level_time.at(coarse_index);
    double const coarse_end = coarse_time + coarse_dt;
    double const interval = coarse_end - coarse_time;
    if (!(interval > 0.0)) {
      amrex::Abort("fine fill patch coarse time interval is not positive");
    }
    // Clamp to [coarse_time, coarse_end] so floating-point rounding such as
    // (t + dt/2) + dt/2 > t + dt never produces negative temporal weights.
    double const interp_time = std::clamp(fill_time, coarse_time, coarse_end);
    auto fill = [&](amrex::MultiFab &old_state, double old_time,
                    amrex::MultiFab &new_state, double new_time) {
      fill_patch_two_levels(
          fine_state, interp_time, old_state, old_time, new_state, new_time,
          interp_time, hierarchy.geometry(coarse_level),
          hierarchy.geometry(fine_level), hierarchy.refinement_ratio(),
          hierarchy.interpolater(), hierarchy.boundary_rules());
    };
    auto const fine_index = static_cast<std::size_t>(fine_level);
    auto const &split = split_progress.at(fine_index);
    double const ahead = split.half_dt - stage_elapsed;
    // In lockstep the coarse level is between the same two halves.
    if (lockstep || split.invocations == nullptr || ahead == 0.0) {
      fill(hierarchy.old_state(coarse_level), coarse_time,
           hierarchy.new_state(coarse_level), coarse_end);
      return;
    }
    // The coarse level is at physical states, but the fine one is `ahead` of
    // them. Bring the coarse data there first; otherwise ghosts differ from the
    // cells beside them by that much source, an error of first order.
    auto &scratch = scratch_for_level(coarse_level, hierarchy);
    if (scratch.shifted_coarse == nullptr) {
      scratch.shifted_coarse = std::make_unique<amrex::MultiFab>(
          scratch.boxes, scratch.dmap, scratch.components, 0);
    }
    auto &coarse = *scratch.shifted_coarse;
    // Written as AMReX's own interpolation is, so that a source of zero leaves
    // every bit of the result alone.
    if (interp_time == coarse_time) {
      amrex::MultiFab::Copy(coarse, hierarchy.old_state(coarse_level), 0, 0,
                            scratch.components, 0);
    } else if (interp_time == coarse_end) {
      amrex::MultiFab::Copy(coarse, hierarchy.new_state(coarse_level), 0, 0,
                            scratch.components, 0);
    } else {
      amrex::MultiFab::LinComb(coarse, (coarse_end - interp_time) / interval,
                               hierarchy.old_state(coarse_level), 0,
                               (interp_time - coarse_time) / interval,
                               hierarchy.new_state(coarse_level), 0, 0,
                               scratch.components, 0);
    }
    // Both forward shifts (ahead > 0, matching Start = S_1(+h) o S_0(+h)) and
    // backward shifts (ahead < 0, inverting End = S_0(+h) o S_1(+h) via
    // (S_0 o S_1)^{-1} = S_1(-h) o S_0(-h)) apply sources in forward order.
    apply_split_sources(*split.invocations,
                        {coarse_level, interp_time, ahead, false}, coarse,
                        *scratch.source_scratch, scratch.flux_scratch, hierarchy,
                        level_steps.at(coarse_index), parameters);
    fill(coarse, interp_time, coarse, interp_time);
  };

  auto synchronized_view = [&]() {
    hierarchy.boundary_ledger().commit();
    if (pending_dt[0] <= 0.0) {
      amrex::Abort("hierarchy read precedes completed coarse advance");
    }
    for (int level = 0; level < hierarchy.level_count(); ++level) {
      if (needs_average_down[level] ||
          (level > 0 &&
           (pending_dt[level] != 0.0 ||
            std::abs(level_time[level] - next_time) >
                32 * std::numeric_limits<double>::epsilon() *
                    std::max({1.0, std::abs(next_time), std::abs(dt)})))) {
        amrex::Abort("hierarchy read precedes AMR synchronization");
      }
    }
    return SynchronizedHierarchyView(hierarchy, next_step, next_time,
                                     level_steps, true);
  };

  struct Subcycle {
    std::size_t begin;
    int remaining;
  };
  std::vector<Subcycle> loops;
  loops.reserve(hierarchy.maximum_level());
  auto const &nodes = plan.bound_nodes;
  for (std::size_t pc = first_node_after_selection(plan); pc < nodes.size();
       ++pc) {
    auto const &node = nodes[pc];
    switch (node.op) {
    case NodeOp::BeginSubcycle: {
      if (node.level != static_cast<int>(loops.size()) + 1 ||
          node.level > hierarchy.maximum_level() || node.repeat_count != 2) {
        amrex::Abort("invalid subcycle level or repeat count");
      }
      // Regridding may have changed the active depth since the last iteration.
      // Bypass the whole inactive subtree, not just its individual operations.
      if (node.level >= hierarchy.level_count()) {
        while (++pc < nodes.size() && !(nodes[pc].op == NodeOp::EndSubcycle &&
                                        nodes[pc].level == node.level)) {
        }
        if (pc == nodes.size()) {
          amrex::Abort("missing end of inactive subcycle");
        }
        break;
      }
      // Start each pair on its parent's clock rather than accumulating up to
      // 2^20 floating-point additions across the entire coarse step.
      level_time[node.level] = level_time[node.level - 1];
      loops.push_back({pc, node.repeat_count});
      break;
    }
    case NodeOp::EndSubcycle:
      if (loops.empty() || nodes[loops.back().begin].level != node.level) {
        amrex::Abort("unmatched end of subcycle");
      }
      if (--loops.back().remaining > 0) {
        pc = loops.back().begin; // The for-loop increment enters the body.
      } else {
        loops.pop_back();
      }
      break;
    case NodeOp::BeginCoarseStep:
      break;
    case NodeOp::SelectTimestep:
      amrex::Abort("plan selects the timestep more than once");
      break;
    case NodeOp::MaybeRegrid: {
      if (node.level < 0 || node.level >= hierarchy.level_count()) {
        break;
      }
      auto const index = static_cast<std::size_t>(node.level);
      if (regrid_if_due(node.level, level_time[index],
                        plan.mesh.regrid_interval, hierarchy, level_steps,
                        last_regrid_steps, callbacks, profile)) {
        for (int level = node.level; level < hierarchy.level_count(); ++level) {
          auto const affected = static_cast<std::size_t>(level);
          level_time[affected] = level_time[index];
          ghosts_valid[affected] = false;
        }
      }
      break;
    }
    case NodeOp::ZeroFluxRegister:
      if (node.level < 0 || node.level >= hierarchy.level_count()) {
        break;
      }
      if (auto *register_ = hierarchy.flux_register(node.level + 1)) {
        register_->reset();
      }
      break;
    case NodeOp::FillGhosts: {
      if (node.level < 0 || node.level >= hierarchy.level_count()) {
        break;
      }
      ScopedPhaseTimer const timer(profile, &RunProfile::fill_ghosts);
      hierarchy.fill_same_level(
          hierarchy.old_state(node.level), node.level,
          level_time.at(static_cast<std::size_t>(node.level)));
      ghosts_valid[static_cast<std::size_t>(node.level)] = true;
      break;
    }
    case NodeOp::Advance: {
      if (node.level < 0 || node.level >= hierarchy.level_count()) {
        break;
      }
      ScopedPhaseTimer const timer(profile, &RunProfile::advance);
      if (!node.dt_scale) {
        amrex::Abort("advance node has no bound timestep");
      }
      auto const level_index = static_cast<std::size_t>(node.level);
      double const level_dt = dt * *node.dt_scale;
      bool const first_stage = node.stage_index == 0;
      bool const final_stage = node.stage_index + 1 == node.stage_count;
      if (node.level > 0) {
        needs_average_down[level_index - 1] = true;
      }
      pending_dt[level_index] = -1.0;
      needs_average_down[level_index] =
          node.level + 1 < hierarchy.level_count();
      auto const &step_start = hierarchy.old_state(node.level);
      auto &working_state = hierarchy.new_state(node.level);
      auto &stage_input =
          first_stage ? hierarchy.old_state(node.level) : working_state;
      double const stage_elapsed = node.time_offset.value_or(0.0) * level_dt;
      double const stage_time = level_time.at(level_index) + stage_elapsed;
      if (!first_stage || !ghosts_valid[level_index]) {
        if (node.level == 0) {
          hierarchy.fill_same_level(stage_input, node.level, stage_time);
        } else {
          fill_fine_state(stage_input, node.level, stage_time, stage_elapsed);
        }
      }
      auto &scratch = scratch_for_level(node.level, hierarchy);
      amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> stage_flux{};
      for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
        if (first_stage) {
          hierarchy.face_flux(node.level, direction).setVal(0.0);
        }
        stage_flux[direction] = scratch.stage_flux[direction].get();
        stage_flux[direction]->setVal(0.0);
      }
      scratch.source->setVal(0.0);
      auto const stage_epoch = hierarchy.epoch();
      pyquokka::StageTimeId const stage_time_id{
          node.level, level_steps.at(level_index), node.stage_index};
      for (auto const &invocation : node.invocations) {
        scratch.source_scratch->setVal(0.0);
        amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> scratch_flux{};
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
          scratch.flux_scratch[direction]->setVal(0.0);
          scratch_flux[direction] = scratch.flux_scratch[direction].get();
        }
        auto const &geometry = hierarchy.geometry(node.level);
        auto const context =
            task_context(invocation.task_id, node.level, stage_time, level_dt,
                         geometry, stage_epoch, stage_time_id);
        invoke_operator(invocation, stage_input, scratch_flux,
                        *scratch.source_scratch, context,
                        parameters.view(invocation.instance_id));
        if (hierarchy.epoch() != stage_epoch) {
          amrex::Abort("hierarchy epoch changed during operator stage");
        }
        amrex::MultiFab::Add(*scratch.source, *scratch.source_scratch, 0, 0,
                             step_start.nComp(), 0);
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
          amrex::MultiFab::Add(*stage_flux[direction], *scratch_flux[direction],
                               0, 0, step_start.nComp(), 0);
        }
      }
      // Before anything uses the fluxes, including the flux registers.
      PhysicalBoundary(hierarchy.geometry(node.level),
                       hierarchy.boundary_rules())
          .limit_fluxes(stage_input, stage_flux);
      amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> applied_flux{};
      for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
        applied_flux[direction] = stage_flux[direction];
        amrex::MultiFab::Saxpy(hierarchy.face_flux(node.level, direction),
                               node.flux_weight, *stage_flux[direction], 0, 0,
                               step_start.nComp(), 0);
      }
      apply_stage_update(step_start, stage_input, working_state, applied_flux,
                         *scratch.source, hierarchy.geometry(node.level),
                         level_dt, node.start_weight, node.input_weight,
                         node.rhs_weight);
      ghosts_valid[level_index] = false;
      if (final_stage) {
        amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> level_flux{};
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
          level_flux[direction] = &hierarchy.face_flux(node.level, direction);
        }
        // The finer level's boxes cannot change before it catches up.
        hierarchy.boundary_ledger().accumulate(
            level_flux, step_start, hierarchy.geometry(node.level),
            node.level + 1 < hierarchy.level_count()
                ? &hierarchy.box_array(node.level + 1)
                : nullptr,
            hierarchy.refinement_ratio(), level_dt);
        pending_dt.at(level_index) = level_dt;
        cell_updates +=
            static_cast<std::uint64_t>(hierarchy.box_array(node.level).numPts());
      }
      if (auto *child_register = final_stage
                                     ? hierarchy.flux_register(node.level + 1)
                                     : nullptr) {
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
          child_register->add_coarse(
              hierarchy.face_flux(node.level, direction), direction,
              level_dt * face_area(hierarchy.geometry(node.level), direction));
        }
      }
      if (final_stage && node.level > 0) {
        auto *parent_register = hierarchy.flux_register(node.level);
        if (parent_register == nullptr) {
          amrex::Abort("fine advance has no flux register");
        }
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
          parent_register->add_fine(
              hierarchy.face_flux(node.level, direction), direction,
              level_dt * face_area(hierarchy.geometry(node.level), direction));
        }
      }
      break;
    }
    case NodeOp::ApplySplitSources: {
      if (node.level < 0 || node.level >= hierarchy.level_count()) {
        break;
      }
      ScopedPhaseTimer const timer(profile, &RunProfile::advance);
      if (!node.dt_scale || !node.time_offset) {
        amrex::Abort("split-source node has no bound time or timestep");
      }
      if (*node.time_offset != 0.0 && *node.time_offset != 1.0) {
        amrex::Abort(
            "split-source node must occur at the start or end of a step");
      }
      auto const level_index = static_cast<std::size_t>(node.level);
      bool const at_end = *node.time_offset == 1.0;
      if (at_end && split_progress[level_index].invocations == nullptr) {
        amrex::Abort("final split sources have no matching start split sources");
      }
      // In lockstep the second half follows the commit of a fine level's step.
      bool const committed = at_end && lockstep && node.level > 0;
      if (at_end && !committed && pending_dt[level_index] <= 0.0) {
        amrex::Abort("final split sources precede completed advance");
      }
      if (committed && pending_dt[level_index] != 0.0) {
        amrex::Abort("final split sources precede the fine commit");
      }
      double const half_dt = dt * *node.dt_scale;
      auto &scratch = scratch_for_level(node.level, hierarchy);
      auto &start = hierarchy.old_state(node.level);
      auto &state =
          at_end && !committed ? hierarchy.new_state(node.level) : start;
      // A finer level interpolates its ghosts between this level's states at
      // the start and end of the step. Both must be physical: before the first
      // half step and after the second. In lockstep the finer level is between
      // the same two halves and needs the states as they are.
      bool const interpolated =
          !lockstep && node.level + 1 < hierarchy.level_count();
      if (interpolated && !at_end) {
        if (scratch.unsplit_start == nullptr) {
          scratch.unsplit_start = std::make_unique<amrex::MultiFab>(
              scratch.boxes, scratch.dmap, scratch.components, 0);
        }
        amrex::MultiFab::Copy(*scratch.unsplit_start, start, 0, 0,
                              scratch.components, 0);
      }
      // In reverse at the end, so that the whole step is symmetric in time.
      apply_split_sources(
          node.invocations,
          {node.level,
           level_time.at(level_index) +
               (at_end ? pending_dt.at(level_index) : 0.0),
           half_dt, at_end},
          state, *scratch.source_scratch, scratch.flux_scratch, hierarchy,
          level_steps.at(level_index), parameters);
      split_progress[level_index] =
          at_end ? SplitProgress{} : SplitProgress{&node.invocations, half_dt};
      if (interpolated && at_end) {
        if (scratch.unsplit_start == nullptr) {
          amrex::Abort("final split sources have no saved unsplit start state");
        }
        amrex::MultiFab::Copy(start, *scratch.unsplit_start, 0, 0,
                              scratch.components, 0);
      }
      if (lockstep && at_end && node.level > 0) {
        needs_average_down[level_index - 1] = true;
      }
      ghosts_valid[level_index] = false;
      break;
    }
    case NodeOp::FillPatch: {
      if (node.level <= 0 || node.level >= hierarchy.level_count()) {
        break;
      }
      ScopedPhaseTimer const timer(profile, &RunProfile::fill_ghosts);
      auto const level_index = static_cast<std::size_t>(node.level);
      double const fill_time = level_time.at(level_index);
      fill_fine_state(hierarchy.old_state(node.level), node.level, fill_time,
                      0.0);
      ghosts_valid[level_index] = true;
      break;
    }
    case NodeOp::CommitFineSubstep: {
      if (node.level <= 0 || node.level >= hierarchy.level_count()) {
        break;
      }
      ScopedPhaseTimer const timer(profile, &RunProfile::commit);
      auto const level_index = static_cast<std::size_t>(node.level);
      if (pending_dt[level_index] <= 0.0 || needs_average_down[level_index]) {
        amrex::Abort("fine commit precedes completed advance");
      }
      hierarchy.swap_time_slots(node.level);
      level_time.at(level_index) += pending_dt.at(level_index);
      pending_dt[level_index] = 0.0;
      ghosts_valid[level_index] = false;
      ++level_steps.at(level_index);
      break;
    }
    case NodeOp::Reflux: {
      if (node.level < 0 || node.level + 1 >= hierarchy.level_count()) {
        break;
      }
      ScopedPhaseTimer const timer(profile,
                                   &RunProfile::reflux_and_average_down);
      if (auto *register_ = hierarchy.flux_register(node.level + 1)) {
        register_->reflux(hierarchy.new_state(node.level),
                          hierarchy.geometry(node.level));
      }
      break;
    }
    case NodeOp::AverageDown: {
      if (node.level < 0 || node.level + 1 >= hierarchy.level_count()) {
        break;
      }
      ScopedPhaseTimer const timer(profile,
                                   &RunProfile::reflux_and_average_down);
      average_down(hierarchy.old_state(node.level + 1),
                   hierarchy.new_state(node.level),
                   hierarchy.geometry(node.level + 1),
                   hierarchy.geometry(node.level),
                   hierarchy.refinement_ratio());
      needs_average_down[static_cast<std::size_t>(node.level)] = false;
      ghosts_valid[static_cast<std::size_t>(node.level)] = false;
      break;
    }
    case NodeOp::Diagnostics: {
      ScopedPhaseTimer const timer(profile, &RunProfile::diagnostics_and_io);
      auto const view = synchronized_view();
      if (callbacks.on_diagnostics) {
        callbacks.on_diagnostics(node.invocations, view);
      }
      break;
    }
    case NodeOp::SteeringSafePoint: {
      if (!node.safe_point) {
        amrex::Abort("steering node has no safe point");
      }
      ScopedPhaseTimer const timer(profile, &RunProfile::steering);
      if (callbacks.on_steering) {
        callbacks.on_steering(next_step, next_time,
                              compiler::safe_point_name(*node.safe_point));
      }
      break;
    }
    case NodeOp::OptionalCheckpoint: {
      if (parameters.checkpoint_requested() && callbacks.on_checkpoint) {
        ScopedPhaseTimer const timer(profile, &RunProfile::checkpoint);
        callbacks.on_checkpoint(synchronized_view());
      }
      break;
    }
    case NodeOp::CommitCoarseStep: {
      if (node.level < 0 || node.level >= hierarchy.level_count()) {
        break;
      }
      ScopedPhaseTimer const timer(profile, &RunProfile::commit);
      hierarchy.boundary_ledger().commit();
      hierarchy.swap_time_slots(node.level);
      ghosts_valid[static_cast<std::size_t>(node.level)] = false;
      ++level_steps.at(static_cast<std::size_t>(node.level));
      break;
    }
    }
  }
  if (!loops.empty()) {
    amrex::Abort("unterminated subcycle");
  }
  return cell_updates;
}

} // namespace pyquokka::runtime
