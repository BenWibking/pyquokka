// ABOUTME: Declares source-plugin v1 integrator schedule builders and RK methods.
// ABOUTME: Appends typed C++ ScheduleNode values directly without C callbacks.
#pragma once

#include <AMReX_REAL.H>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace pyquokka::plugin {

enum class ScheduleNodeKind : std::uint8_t {
  begin_coarse_step,
  maybe_regrid,
  zero_flux_register,
  fill_ghosts,
  advance,
  fill_patch,
  commit_fine_substep,
  reflux,
  average_down,
  diagnostics,
  steering_safe_point,
  optional_checkpoint,
  commit_coarse_step,
  begin_subcycle,
  end_subcycle,
  apply_split_sources,
  select_timestep,
};

enum class TimePoint : std::uint8_t { none, start, midpoint, end };

struct ScheduleNode {
  ScheduleNodeKind kind = ScheduleNodeKind::begin_coarse_step;
  int level = -1;
  TimePoint time = TimePoint::none;
  int dt_divisor = 0;
  bool coarse_temporal_interpolation = false;
  int stage_index = -1;
  int stage_count = 0;
  amrex::Real stage_time = 0.0;
  amrex::Real start_weight = 0.0;
  amrex::Real input_weight = 1.0;
  amrex::Real rhs_weight = 1.0;
  amrex::Real flux_weight = 1.0;
  int repeat_count = 0;
};

class Timestep {
public:
  [[nodiscard]] static Timestep coarse() { return Timestep(1); }
  [[nodiscard]] Timestep refined_by(int refinement_ratio) const {
    if (refinement_ratio <= 0 ||
        divisor_ > std::numeric_limits<int>::max() / refinement_ratio) {
      throw std::invalid_argument("invalid timestep refinement ratio");
    }
    return Timestep(divisor_ * refinement_ratio);
  }

private:
  friend class ScheduleBuilder;
  explicit Timestep(int divisor) : divisor_(divisor) {}
  int divisor_;
};

class IntegratorContext {
public:
  IntegratorContext(int max_level, int refinement_ratio, bool subcycling,
                    bool split_sources = false)
      : max_level_(max_level), refinement_ratio_(refinement_ratio),
        subcycling_(subcycling), split_sources_(split_sources) {}

  [[nodiscard]] int max_level() const noexcept { return max_level_; }
  [[nodiscard]] int refinement_ratio() const noexcept {
    return refinement_ratio_;
  }
  [[nodiscard]] bool subcycling() const noexcept { return subcycling_; }
  // Some operator Task is a split source, so the schedule must apply them.
  [[nodiscard]] bool split_sources() const noexcept { return split_sources_; }

private:
  int max_level_;
  int refinement_ratio_;
  bool subcycling_;
  bool split_sources_;
};

struct ExplicitStage {
  amrex::Real evaluation_time = 0.0;
  amrex::Real start_weight = 0.0;
  amrex::Real input_weight = 1.0;
  amrex::Real rhs_weight = 1.0;
};

class ExplicitMethod {
public:
  ExplicitMethod &stage(ExplicitStage value) {
    stages_.push_back(value);
    return *this;
  }

  [[nodiscard]] static ExplicitMethod forward_euler() {
    return ExplicitMethod{}.stage({0.0, 0.0, 1.0, 1.0});
  }

  [[nodiscard]] static ExplicitMethod ssprk2() {
    return ExplicitMethod{}
        .stage({0.0, 0.0, 1.0, 1.0})
        .stage({1.0, 0.5, 0.5, 0.5});
  }

private:
  friend class ScheduleBuilder;
  std::vector<ExplicitStage> stages_;
};

class ScheduleBuilder {
public:
  ScheduleBuilder(ScheduleBuilder const &) = delete;
  ScheduleBuilder &operator=(ScheduleBuilder const &) = delete;

  // Describe one synchronized, ratio-two AMR coarse step. The method supplies
  // only level-local stage algebra; this builder owns the AMR lifecycle.
  ScheduleBuilder &subcycled_amr(ExplicitMethod const &method) {
    if (context_.max_level() < 0 || context_.max_level() > 20 ||
        context_.refinement_ratio() != 2 || !context_.subcycling()) {
      throw std::invalid_argument("unsupported AMR hierarchy");
    }
    begin_coarse_step();
    auto append_level = [&](auto const &self, int level,
                            Timestep timestep) -> void {
      if (level < context_.max_level()) {
        maybe_regrid(level).zero_flux_register(level);
      }
      if (context_.split_sources()) {
        apply_split_sources(level, timestep, TimePoint::start);
      }
      if (level == 0) {
        fill_ghosts(level);
      } else {
        fill_patch(level);
      }
      integrate(level, timestep, method);
      if (context_.split_sources()) {
        apply_split_sources(level, timestep, TimePoint::end);
      }
      if (level < context_.max_level()) {
        // Store one child step, not one copy per dynamic invocation.
        append(ScheduleNodeKind::begin_subcycle, level + 1);
        nodes_.back().repeat_count = context_.refinement_ratio();
        self(self, level + 1, timestep.refined_by(context_.refinement_ratio()));
        append(ScheduleNodeKind::end_subcycle, level + 1);
        reflux(level).average_down(level);
      }
      if (level > 0) {
        commit_fine_substep(level);
      }
    };
    append_level(append_level, 0, Timestep::coarse());
    return end_coarse_step();
  }

  // Describe one ratio-two AMR step in which every level takes the same
  // timestep, chosen after regridding. Levels advance one after another, coarse
  // first. Split sources act on all levels together, so the levels stay
  // comparable between their two halves.
  ScheduleBuilder &lockstep_amr(ExplicitMethod const &method) {
    int const finest = context_.max_level();
    if (finest < 0 || finest > 20 || context_.refinement_ratio() != 2 ||
        context_.subcycling()) {
      throw std::invalid_argument("unsupported AMR hierarchy");
    }
    auto const timestep = Timestep::coarse();
    auto split_sources = [&](TimePoint time) {
      for (int level = 0; context_.split_sources() && level <= finest;
           ++level) {
        apply_split_sources(level, timestep, time);
      }
    };
    begin_coarse_step();
    if (finest > 0) {
      maybe_regrid(0); // Rebuilds every finer level too.
    }
    select_timestep();
    split_sources(TimePoint::start);
    for (int level = 0; level <= finest; ++level) {
      if (level < finest) {
        zero_flux_register(level);
      }
      if (level == 0) {
        fill_ghosts(level);
      } else {
        fill_patch(level);
      }
      integrate(level, timestep, method);
    }
    for (int level = finest - 1; level >= 0; --level) {
      commit_fine_substep(level + 1).reflux(level).average_down(level);
    }
    split_sources(TimePoint::end);
    if (context_.split_sources()) {
      // A source need not commute with averaging.
      for (int level = finest - 1; level >= 0; --level) {
        average_down(level);
      }
    }
    return end_coarse_step();
  }

  // The schedule that matches the case's `subcycling` setting.
  ScheduleBuilder &amr(ExplicitMethod const &method) {
    return context_.subcycling() ? subcycled_amr(method) : lockstep_amr(method);
  }

  ScheduleBuilder &begin_coarse_step() {
    return append(ScheduleNodeKind::begin_coarse_step);
  }
  // Everything before this runs before the timestep is known. A schedule without
  // it uses a timestep chosen before the step.
  ScheduleBuilder &select_timestep() {
    return append(ScheduleNodeKind::select_timestep);
  }
  ScheduleBuilder &maybe_regrid(int level) {
    return append_interface(ScheduleNodeKind::maybe_regrid, level);
  }
  ScheduleBuilder &zero_flux_register(int level) {
    return append_interface(ScheduleNodeKind::zero_flux_register, level);
  }
  ScheduleBuilder &fill_ghosts(int level, TimePoint time = TimePoint::none) {
    return append_level(ScheduleNodeKind::fill_ghosts, level, time);
  }
  ScheduleBuilder &fill_patch(int level, TimePoint time = TimePoint::none,
                              bool coarse_temporal_interpolation = false) {
    require_fine_level(level);
    return append(ScheduleNodeKind::fill_patch, level, time, 0,
                  coarse_temporal_interpolation);
  }
  ScheduleBuilder &integrate(int level, Timestep timestep,
                             ExplicitMethod const &method) {
    require_level(level);
    if (method.stages_.empty()) {
      throw std::invalid_argument("explicit method has no stages");
    }
    std::vector<amrex::Real> flux_weights;
    flux_weights.reserve(method.stages_.size());
    for (auto const &stage : method.stages_) {
      if (!std::isfinite(stage.evaluation_time) ||
          !std::isfinite(stage.start_weight) ||
          !std::isfinite(stage.input_weight) ||
          !std::isfinite(stage.rhs_weight) || stage.evaluation_time < 0.0 ||
          stage.evaluation_time > 1.0 || stage.start_weight < 0.0 ||
          stage.input_weight < 0.0 || stage.rhs_weight < 0.0 ||
          std::abs(stage.start_weight + stage.input_weight - 1.0) > 1.0e-12) {
        throw std::invalid_argument("invalid explicit method stage");
      }
      for (auto &weight : flux_weights) {
        weight *= stage.input_weight;
      }
      flux_weights.push_back(stage.rhs_weight);
    }
    amrex::Real weight_sum = 0.0;
    amrex::Real time_moment = 0.0;
    for (std::size_t index = 0; index < flux_weights.size(); ++index) {
      weight_sum += flux_weights[index];
      time_moment +=
          flux_weights[index] * method.stages_[index].evaluation_time;
    }
    if (std::abs(weight_sum - 1.0) > 1.0e-12 ||
        (method.stages_.size() > 1 && std::abs(time_moment - 0.5) > 1.0e-12)) {
      throw std::invalid_argument("explicit method has inconsistent weights");
    }
    for (std::size_t index = 0; index < method.stages_.size(); ++index) {
      nodes_.push_back(ScheduleNode{ScheduleNodeKind::advance, level,
                                    TimePoint::none, timestep.divisor_, false,
                                    static_cast<int>(index),
                                    static_cast<int>(method.stages_.size()),
                                    method.stages_[index].evaluation_time,
                                    method.stages_[index].start_weight,
                                    method.stages_[index].input_weight,
                                    method.stages_[index].rhs_weight,
                                    flux_weights[index]});
    }
    return *this;
  }
  // Applies every split source for half of `timestep`: at the start, to the
  // state the first stage reads; at the end, to the last stage's result.
  ScheduleBuilder &apply_split_sources(int level, Timestep timestep,
                                       TimePoint time) {
    if (time != TimePoint::start && time != TimePoint::end) {
      throw std::invalid_argument(
          "split sources act at the start or end of a step");
    }
    return append_level(ScheduleNodeKind::apply_split_sources, level, time,
                        timestep.refined_by(2).divisor_);
  }
  ScheduleBuilder &commit_fine_substep(int level) {
    require_fine_level(level);
    return append(ScheduleNodeKind::commit_fine_substep, level);
  }
  ScheduleBuilder &reflux(int level) {
    return append_interface(ScheduleNodeKind::reflux, level);
  }
  ScheduleBuilder &average_down(int level) {
    return append_interface(ScheduleNodeKind::average_down, level);
  }
  ScheduleBuilder &diagnostics() {
    return append(ScheduleNodeKind::diagnostics);
  }
  ScheduleBuilder &steering_safe_point() {
    return append(ScheduleNodeKind::steering_safe_point);
  }
  ScheduleBuilder &optional_checkpoint() {
    return append(ScheduleNodeKind::optional_checkpoint);
  }
  ScheduleBuilder &commit_coarse_step() {
    return append_level(ScheduleNodeKind::commit_coarse_step, 0);
  }

private:
  friend class Component;
  ScheduleBuilder(std::vector<ScheduleNode> &nodes,
                  IntegratorContext const &context)
      : nodes_(nodes), context_(context) {}

  ScheduleBuilder &end_coarse_step() {
    return diagnostics()
        .steering_safe_point()
        .optional_checkpoint()
        .commit_coarse_step();
  }
  ScheduleBuilder &append_level(ScheduleNodeKind kind, int level,
                                TimePoint time = TimePoint::none,
                                int dt_divisor = 0,
                                bool coarse_interpolation = false) {
    require_level(level);
    return append(kind, level, time, dt_divisor, coarse_interpolation);
  }
  ScheduleBuilder &append_interface(ScheduleNodeKind kind, int level) {
    require_level(level);
    if (level >= context_.max_level()) {
      throw std::invalid_argument("schedule interface has no finer level");
    }
    return append(kind, level);
  }
  void require_level(int level) const {
    if (level < 0 || level > context_.max_level()) {
      throw std::invalid_argument("schedule level is outside the hierarchy");
    }
  }
  void require_fine_level(int level) const {
    require_level(level);
    if (level == 0) {
      throw std::invalid_argument("schedule operation requires a fine level");
    }
  }
  ScheduleBuilder &append(ScheduleNodeKind kind, int level = -1,
                          TimePoint time = TimePoint::none, int dt_divisor = 0,
                          bool coarse_interpolation = false) {
    nodes_.push_back(ScheduleNode{kind, level, time, dt_divisor,
                                  coarse_interpolation, -1, 0, 0.0, 0.0, 1.0,
                                  1.0, 1.0});
    return *this;
  }

  std::vector<ScheduleNode> &nodes_;
  IntegratorContext context_;
};

} // namespace pyquokka::plugin
