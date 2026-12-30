// ABOUTME: Validates integrator schedule structure and Runge-Kutta stage algebra.
// ABOUTME: Before-and-after lifecycle facts are delegated to the rule table.
#include "compiler_internal.hpp"
#include "lifecycle_rules.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace pyquokka::compiler::detail {
namespace {

void validate_stage_sequences(std::vector<ResolvedNode> const &nodes) {
  for (std::size_t begin = 0; begin < nodes.size();) {
    if (nodes[begin].op != NodeOp::Advance) {
      ++begin;
      continue;
    }
    auto const &first = nodes[begin];
    if (!first.level || !first.dt_divisor || first.stage_index != 0 ||
        first.stage_count <= 0) {
      throw GraphFailure(
          "integration stage is missing level, timestep, or stage metadata");
    }
    auto const stage_count = static_cast<std::size_t>(first.stage_count);
    if (begin + stage_count > nodes.size()) {
      throw GraphFailure("integration method has an incomplete stage sequence");
    }
    std::vector<double> derived_flux_weights;
    derived_flux_weights.reserve(stage_count);
    double weight_sum = 0.0;
    double time_moment = 0.0;
    for (std::size_t stage_index = 0; stage_index < stage_count;
         ++stage_index) {
      auto const &stage = nodes[begin + stage_index];
      if (stage.op != NodeOp::Advance || stage.level != first.level ||
          stage.dt_divisor != first.dt_divisor ||
          stage.stage_count != first.stage_count ||
          stage.stage_index != static_cast<int>(stage_index)) {
        throw GraphFailure("integration stages are not contiguous and ordered");
      }
      if (!std::isfinite(stage.stage_time) || stage.stage_time < 0.0 ||
          stage.stage_time > 1.0 || !std::isfinite(stage.start_weight) ||
          !std::isfinite(stage.input_weight) ||
          !std::isfinite(stage.rhs_weight) ||
          !std::isfinite(stage.flux_weight) || stage.start_weight < 0.0 ||
          stage.input_weight < 0.0 || stage.rhs_weight < 0.0 ||
          std::abs(stage.start_weight + stage.input_weight - 1.0) > 1.0e-12) {
        throw GraphFailure("integration stage has invalid coefficients");
      }
      for (auto &weight : derived_flux_weights) {
        weight *= stage.input_weight;
      }
      derived_flux_weights.push_back(stage.rhs_weight);
    }
    for (std::size_t stage_index = 0; stage_index < stage_count;
         ++stage_index) {
      auto const &stage = nodes[begin + stage_index];
      if (std::abs(stage.flux_weight - derived_flux_weights[stage_index]) >
          1.0e-12) {
        throw GraphFailure(
            "integration stage flux weight disagrees with state algebra");
      }
      weight_sum += stage.flux_weight;
      time_moment += stage.flux_weight * stage.stage_time;
    }
    if (std::abs(weight_sum - 1.0) > 1.0e-12 ||
        (stage_count > 1 && std::abs(time_moment - 0.5) > 1.0e-12)) {
      throw GraphFailure("integration method has inconsistent order weights");
    }
    begin += stage_count;
  }
}

// Reads a schedule that must have one exact shape.
struct ShapeReader {
  std::vector<ResolvedNode> const &nodes;
  char const *name;
  std::size_t pos = 0;

  ResolvedNode const &expect(NodeOp op, int level) {
    if (pos == nodes.size() || nodes[pos].op != op ||
        nodes[pos].level.value_or(0) != level) {
      throw GraphFailure(std::string("invalid ") + name +
                         " structure: expected " + node_op_name(op) +
                         " at level " + std::to_string(level));
    }
    return nodes[pos++];
  }
  // Stage contiguity and count have already been validated.
  void stages(int level, int divisor) {
    auto const &first = expect(NodeOp::Advance, level);
    if (first.dt_divisor != divisor) {
      throw GraphFailure(std::string("advance timestep does not match ") +
                         name + " depth");
    }
    pos += static_cast<std::size_t>(first.stage_count - 1);
  }
  void end_coarse_step() {
    expect(NodeOp::Diagnostics, 0);
    expect(NodeOp::SteeringSafePoint, 0);
    expect(NodeOp::OptionalCheckpoint, 0);
    expect(NodeOp::CommitCoarseStep, 0);
    if (pos != nodes.size()) {
      throw GraphFailure("unexpected operation after structured coarse step");
    }
  }
};

// Every level takes the same step. Split sources act on all levels together,
// before any stage and after reflux and averaging. Regridding comes before the
// timestep, which must respect the limits of a level created there.
void validate_lockstep(std::vector<ResolvedNode> const &nodes,
                       MeshConfiguration const &mesh, bool split_sources) {
  if (mesh.refinement_ratio != 2 && mesh.max_level > 0) {
    throw GraphFailure("lockstep AMR requires refinement ratio two");
  }
  int const finest = mesh.max_level;
  ShapeReader shape{nodes, "lockstep"};
  auto half_step = [&](TimePoint time) {
    for (int level = 0; split_sources && level <= finest; ++level) {
      auto const &node = shape.expect(NodeOp::ApplySplitSources, level);
      if (node.time != time || node.dt_divisor != 2) {
        throw GraphFailure("split sources must act for half a step at the start "
                           "and end of a lockstep step");
      }
    }
  };
  shape.expect(NodeOp::BeginCoarseStep, 0);
  if (finest > 0) {
    shape.expect(NodeOp::MaybeRegrid, 0);
  }
  shape.expect(NodeOp::SelectTimestep, 0);
  half_step(TimePoint::Start);
  for (int level = 0; level <= finest; ++level) {
    if (level < finest) {
      shape.expect(NodeOp::ZeroFluxRegister, level);
    }
    shape.expect(level == 0 ? NodeOp::FillGhosts : NodeOp::FillPatch, level);
    shape.stages(level, 1);
  }
  for (int level = finest - 1; level >= 0; --level) {
    shape.expect(NodeOp::CommitFineSubstep, level + 1);
    shape.expect(NodeOp::Reflux, level);
    shape.expect(NodeOp::AverageDown, level);
  }
  half_step(TimePoint::End);
  for (int level = finest - 1; split_sources && level >= 0; --level) {
    shape.expect(NodeOp::AverageDown, level);
  }
  shape.end_coarse_step();
}

void validate_repeat_counts(std::vector<ResolvedNode> const &nodes) {
  for (auto const &node : nodes) {
    if (node.op != NodeOp::BeginSubcycle && node.repeat_count != 0) {
      throw GraphFailure("only BeginSubcycle can carry a repeat count");
    }
  }
}

// A loop repeats a complete child step, never a stage fragment or a control
// operation. Each iteration settles its own interfaces and only accumulates
// debt on the parent. Thus the lifecycle rules need just one lexical visit.
void validate_subcycles(std::vector<ResolvedNode> const &nodes,
                        MeshConfiguration const &mesh) {
  bool structured = false;
  for (auto const &node : nodes) {
    if (node.op == NodeOp::SelectTimestep) {
      throw GraphFailure("only a lockstep schedule can select the timestep "
                         "inside a step");
    }
    structured |= node.op == NodeOp::BeginSubcycle ||
                  node.op == NodeOp::EndSubcycle;
  }
  if (!structured) {
    return; // Lower-level integrators can still provide explicit flat steps.
  }
  if (!mesh.subcycling || mesh.refinement_ratio != 2) {
    throw GraphFailure("structured subcycles require ratio-two subcycling");
  }
  ShapeReader shape{nodes, "subcycle"};
  auto expect = [&](NodeOp op, int level) -> ResolvedNode const & {
    return shape.expect(op, level);
  };
  // validate_split_sources has checked which of these must be present.
  auto split_sources = [&](int level) {
    if (shape.pos < nodes.size() &&
        nodes[shape.pos].op == NodeOp::ApplySplitSources) {
      expect(NodeOp::ApplySplitSources, level);
    }
  };
  auto step = [&](auto const &self, int level, int divisor) -> void {
    if (level < mesh.max_level) {
      expect(NodeOp::MaybeRegrid, level);
      expect(NodeOp::ZeroFluxRegister, level);
    }
    split_sources(level);
    expect(level == 0 ? NodeOp::FillGhosts : NodeOp::FillPatch, level);
    shape.stages(level, divisor);
    split_sources(level);
    if (level < mesh.max_level) {
      auto const &loop = expect(NodeOp::BeginSubcycle, level + 1);
      if (loop.repeat_count != mesh.refinement_ratio) {
        throw GraphFailure("subcycle repeat count must match refinement ratio");
      }
      self(self, level + 1, divisor * loop.repeat_count);
      expect(NodeOp::EndSubcycle, level + 1);
      expect(NodeOp::Reflux, level);
      expect(NodeOp::AverageDown, level);
    }
    if (level > 0) {
      expect(NodeOp::CommitFineSubstep, level);
    }
  };
  expect(NodeOp::BeginCoarseStep, 0);
  step(step, 0, 1);
  shape.end_coarse_step();
}

// With a split source, every stage sequence has one half step before it and one
// directly after it, on its level and with half its timestep. Without one, the
// schedule may not carry these nodes.
void validate_split_sources(std::vector<ResolvedNode> const &nodes,
                            bool present) {
  // Active (level, half_divisor) between Start and End ApplySplitSources.
  std::optional<std::pair<int, int>> active;
  constexpr char const *kBarrierError =
      "the integrator must apply split sources for half a step directly around "
      "each level's stages without intervening regrids or cross-level "
      "operations";
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    auto const &node = nodes[index];
    if (node.op == NodeOp::ApplySplitSources) {
      if (!present || !node.level || !node.dt_divisor || *node.dt_divisor <= 0 ||
          node.time != TimePoint::Start ||
          (active && active->first == *node.level)) {
        throw GraphFailure("split sources are applied outside a level's step");
      }
      if (active) {
        throw GraphFailure(kBarrierError);
      }
      active = {*node.level, *node.dt_divisor};
    } else if (present && node.op == NodeOp::Advance) {
      // Stage sequences have already been validated.
      if (!node.dt_divisor || *node.dt_divisor <= 0 ||
          *node.dt_divisor > std::numeric_limits<int>::max() / 2) {
        throw GraphFailure("advance timestep divisor is invalid");
      }
      int const half = 2 * *node.dt_divisor;
      index += static_cast<std::size_t>(node.stage_count);
      if (!active || active->first != *node.level || active->second != half ||
          index >= nodes.size() ||
          nodes[index].op != NodeOp::ApplySplitSources ||
          nodes[index].level != node.level ||
          nodes[index].time != TimePoint::End ||
          nodes[index].dt_divisor != half) {
        throw GraphFailure("the integrator must apply split sources for half a "
                           "step before and after its stages");
      }
      active.reset();
    } else if (present && active) {
      bool const allowed_between =
          node.level && *node.level == active->first &&
          (node.op == NodeOp::FillGhosts || node.op == NodeOp::FillPatch ||
           node.op == NodeOp::ZeroFluxRegister);
      if (!allowed_between) {
        bool const has_following_advance = std::any_of(
            nodes.begin() + static_cast<std::ptrdiff_t>(index + 1), nodes.end(),
            [&](ResolvedNode const &later) {
              return later.op == NodeOp::Advance && later.level &&
                     *later.level == active->first;
            });
        if (!has_following_advance) {
          throw GraphFailure(
              "split sources are applied without a following advance");
        }
        throw GraphFailure(kBarrierError);
      }
    }
  }
  if (active) {
    throw GraphFailure("split sources are applied without a following advance");
  }
}

} // namespace

bool operator_contributes_flux(
    std::vector<ComponentInstance> const &instances) {
  return std::any_of(
      instances.begin(), instances.end(), [](auto const &instance) {
        return instance.contract.kind == "operator" &&
               std::any_of(instance.contract.tasks.begin(),
                           instance.contract.tasks.end(), [](auto const &task) {
                             return !task.flux_contributions.empty();
                           });
      });
}

void record_lifecycle_facts(std::vector<ResolvedNode> &nodes,
                            std::vector<ComponentInstance> const &instances,
                            MeshConfiguration const &mesh) {
  bool const flux = operator_contributes_flux(instances);
  for (auto &node : nodes) {
    auto record =
        record_lifecycle(lifecycle_rules(), node, mesh.max_level, flux,
                         !mesh.subcycling);
    node.requires_predicates = std::move(record.requires_facts);
    node.forbids_predicates = std::move(record.forbids_facts);
    node.establishes_predicates = std::move(record.establishes_facts);
    node.invalidates_predicates = std::move(record.invalidates_facts);
  }
}

void validate_schedule(std::vector<ResolvedNode> const &nodes,
                       std::vector<ComponentInstance> const &instances,
                       MeshConfiguration const &mesh) {
  int const max_level = mesh.max_level;
  std::vector<NodeOp> operations;
  operations.reserve(nodes.size());
  bool const has_fine_level = max_level > 0;
  int finest_advanced_level = -1;
  for (auto const &node : nodes) {
    operations.push_back(node.op);
    if (node.level) {
      if (*node.level < 0 || *node.level > max_level) {
        throw GraphFailure(
            "integrator node references a level outside the configured mesh");
      }
      if (node.op == NodeOp::Advance) {
        finest_advanced_level = std::max(finest_advanced_level, *node.level);
      }
    }
  }
  bool const operator_contributes_flux =
      detail::operator_contributes_flux(instances);

  validate_stage_sequences(nodes);
  validate_repeat_counts(nodes);
  if (mesh.subcycling) {
    validate_split_sources(nodes, has_split_sources(instances));
    validate_subcycles(nodes, mesh);
  } else {
    validate_lockstep(nodes, mesh, has_split_sources(instances));
  }

  std::vector<NodeOp> required{NodeOp::Advance, NodeOp::Diagnostics,
                               NodeOp::SteeringSafePoint,
                               NodeOp::CommitCoarseStep};
  if (has_fine_level) {
    required.push_back(NodeOp::AverageDown);
    if (operator_contributes_flux) {
      required.push_back(NodeOp::ZeroFluxRegister);
      required.push_back(NodeOp::Reflux);
    }
  }
  for (auto const operation : required) {
    if (std::find(operations.begin(), operations.end(), operation) ==
        operations.end()) {
      throw GraphFailure("integrator graph omits required node " +
                         std::string(node_op_name(operation)));
    }
  }
  if (finest_advanced_level != max_level) {
    throw GraphFailure(
        "integrator graph does not match configured mesh max_level");
  }
  auto positions = [&](NodeOp operation) {
    std::vector<std::size_t> result;
    for (std::size_t index = 0; index < operations.size(); ++index) {
      if (operations[index] == operation) {
        result.push_back(index);
      }
    }
    return result;
  };
  auto const diagnostic_positions = positions(NodeOp::Diagnostics);
  auto const steering_positions = positions(NodeOp::SteeringSafePoint);
  auto const checkpoint_positions = positions(NodeOp::OptionalCheckpoint);
  auto const commit_positions = positions(NodeOp::CommitCoarseStep);
  if (diagnostic_positions.size() != 1 || steering_positions.size() != 1 ||
      checkpoint_positions.size() != 1 || commit_positions.size() != 1 ||
      !(diagnostic_positions[0] < steering_positions[0] &&
        steering_positions[0] < checkpoint_positions[0] &&
        checkpoint_positions[0] < commit_positions[0]) ||
      commit_positions[0] + 1 != operations.size()) {
    throw GraphFailure("control nodes must order diagnostics, steering, "
                       "checkpoint, then commit");
  }
  auto const diagnostics = diagnostic_positions[0];
  auto const checkpoint = checkpoint_positions[0];
  for (std::size_t index = diagnostics + 1; index < operations.size();
       ++index) {
    if (operations[index] == NodeOp::Advance) {
      throw GraphFailure(
          "advance nodes cannot be scheduled after synchronized diagnostics");
    }
  }

  // Ghost validity, candidate validation, flux debt and pending average-down
  // are before-and-after facts; lifecycle_rules.cpp states them as a table.
  apply_lifecycle_rules(lifecycle_rules(), nodes, max_level,
                        operator_contributes_flux, !mesh.subcycling);

  if (has_fine_level) {
    auto const average_down_positions = positions(NodeOp::AverageDown);
    if (average_down_positions.empty() ||
        average_down_positions.back() >= diagnostics ||
        average_down_positions.back() >= checkpoint) {
      throw GraphFailure(
          "synchronized diagnostics must run after flux correction and "
          "average-down");
    }
  }
}

} // namespace pyquokka::compiler::detail

bool pyquokka::compiler::has_split_sources(
    std::vector<ComponentInstance> const &instances) {
  return std::any_of(
      instances.begin(), instances.end(), [](auto const &instance) {
        return std::any_of(instance.contract.tasks.begin(),
                           instance.contract.tasks.end(), is_split_source);
      });
}
