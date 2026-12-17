// ABOUTME: Validates integrator schedules, Runge-Kutta stage algebra, and AMR sync.
// ABOUTME: Enforces flux-register and average-down debt invariants before reads.
#include "compiler_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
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

// A loop repeats a complete child step, never a stage fragment or a control
// operation. Each iteration settles its own interfaces and only accumulates
// debt on the parent. Thus the debt pass below needs just one lexical visit.
void validate_subcycles(std::vector<ResolvedNode> const &nodes,
                        MeshConfiguration const &mesh) {
  bool structured = false;
  for (auto const &node : nodes) {
    if (node.op != NodeOp::BeginSubcycle && node.repeat_count != 0) {
      throw GraphFailure("only BeginSubcycle can carry a repeat count");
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
  std::size_t pos = 0;
  auto expect = [&](NodeOp op, int level) -> ResolvedNode const & {
    if (pos == nodes.size() || nodes[pos].op != op ||
        nodes[pos].level.value_or(0) != level) {
      throw GraphFailure(std::string("invalid subcycle structure: expected ") +
                         node_op_name(op) + " at level " + std::to_string(level));
    }
    return nodes[pos++];
  };
  auto step = [&](auto const &self, int level, int divisor) -> void {
    if (level < mesh.max_level) {
      expect(NodeOp::MaybeRegrid, level);
      expect(NodeOp::ZeroFluxRegister, level);
    }
    expect(level == 0 ? NodeOp::FillGhosts : NodeOp::FillPatch, level);
    // Stage contiguity and count have already been validated.
    auto const &first = expect(NodeOp::Advance, level);
    if (first.dt_divisor != divisor) {
      throw GraphFailure("advance timestep does not match subcycle depth");
    }
    pos += static_cast<std::size_t>(first.stage_count - 1);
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
  expect(NodeOp::Diagnostics, 0);
  expect(NodeOp::SteeringSafePoint, 0);
  expect(NodeOp::OptionalCheckpoint, 0);
  expect(NodeOp::CommitCoarseStep, 0);
  if (pos != nodes.size()) {
    throw GraphFailure("unexpected operation after structured coarse step");
  }
}

void validate_synchronization_debt(std::vector<ResolvedNode> const &nodes,
                                   int max_level, bool has_fine_level,
                                   bool operator_contributes_flux) {
  std::vector<int> flux_debt(static_cast<std::size_t>(max_level), 0);
  std::vector<bool> average_down_debt(static_cast<std::size_t>(max_level),
                                      false);
  for (auto const &node : nodes) {
    if (node.op == NodeOp::ZeroFluxRegister) {
      if (!node.level || *node.level < 0 || *node.level >= max_level) {
        throw GraphFailure("flux-register reset has an invalid interface");
      }
      flux_debt[static_cast<std::size_t>(*node.level)] = 0;
    } else if (node.op == NodeOp::Advance) {
      if (!node.level) {
        throw GraphFailure("advance node has no level");
      }
      if (has_fine_level && operator_contributes_flux) {
        if (*node.level < max_level) {
          ++flux_debt[static_cast<std::size_t>(*node.level)];
        }
        if (*node.level > 0) {
          ++flux_debt[static_cast<std::size_t>(*node.level - 1)];
        }
      }
      if (*node.level > 0) {
        average_down_debt[static_cast<std::size_t>(*node.level - 1)] = true;
      }
    } else if (node.op == NodeOp::Reflux && operator_contributes_flux) {
      if (!node.level || *node.level < 0 || *node.level >= max_level ||
          flux_debt[static_cast<std::size_t>(*node.level)] == 0) {
        throw GraphFailure("reflux has no accumulated flux contributions");
      }
      flux_debt[static_cast<std::size_t>(*node.level)] = 0;
      average_down_debt[static_cast<std::size_t>(*node.level)] = true;
    } else if (node.op == NodeOp::AverageDown) {
      if (!node.level || *node.level < 0 || *node.level >= max_level) {
        throw GraphFailure("average-down has an invalid interface");
      }
      if (operator_contributes_flux &&
          flux_debt[static_cast<std::size_t>(*node.level)] != 0) {
        throw GraphFailure(
            "synchronized diagnostics must run after flux correction and "
            "average-down");
      }
      average_down_debt[static_cast<std::size_t>(*node.level)] = false;
    } else if (node.op == NodeOp::Diagnostics ||
               node.op == NodeOp::OptionalCheckpoint) {
      if (std::any_of(flux_debt.begin(), flux_debt.end(),
                      [](int debt) { return debt != 0; })) {
        throw GraphFailure(std::string(node_op_name(node.op)) +
                           " is scheduled while flux-register debt is live");
      }
      if (std::any_of(average_down_debt.begin(), average_down_debt.end(),
                      [](bool pending) { return pending; })) {
        if (node.op == NodeOp::OptionalCheckpoint) {
          throw GraphFailure(
              "checkpoints are only legal at synchronized coarse-step "
              "boundaries");
        }
        throw GraphFailure(
            "synchronized diagnostics must run after flux correction and "
            "average-down");
      }
    }
  }
}

void validate_lifecycle_predicates(std::vector<ResolvedNode> const &nodes,
                                   int max_level) {
  std::vector<bool> ghosts_valid(static_cast<std::size_t>(max_level + 1),
                                 false);
  std::vector<bool> candidate_validated(static_cast<std::size_t>(max_level + 1),
                                        false);
  for (auto const &node : nodes) {
    int const level = node.level.value_or(0);
    auto const idx = static_cast<std::size_t>(level);
    switch (node.op) {
    case NodeOp::BeginCoarseStep:
      std::fill(ghosts_valid.begin(), ghosts_valid.end(), false);
      std::fill(candidate_validated.begin(), candidate_validated.end(), false);
      break;
    case NodeOp::MaybeRegrid:
      for (std::size_t l = idx; l < ghosts_valid.size(); ++l) {
        ghosts_valid[l] = false;
      }
      break;
    case NodeOp::FillGhosts:
      if (level != 0) {
        throw GraphFailure("FillGhosts is only valid on coarse level 0");
      }
      ghosts_valid[0] = true;
      break;
    case NodeOp::FillPatch:
      if (level <= 0) {
        throw GraphFailure("FillPatch requires a fine level (> 0)");
      }
      if (!candidate_validated[idx - 1]) {
        throw GraphFailure("FillPatch on level " + std::to_string(level) +
                           " requires CandidateValidated on parent level " +
                           std::to_string(level - 1));
      }
      ghosts_valid[idx] = true;
      break;
    case NodeOp::Advance:
      if (node.stage_index == 0) {
        if (!ghosts_valid[idx]) {
          throw GraphFailure("Advance on level " + std::to_string(level) +
                             " requires GhostsValid before stage 0");
        }
        ghosts_valid[idx] = false;
      }
      if (node.stage_index < 0 || node.stage_count <= 1 ||
          node.stage_index + 1 >= node.stage_count) {
        candidate_validated[idx] = true;
      }
      break;
    case NodeOp::CommitFineSubstep:
      if (level <= 0) {
        throw GraphFailure("CommitFineSubstep requires a fine level (> 0)");
      }
      if (!candidate_validated[idx]) {
        throw GraphFailure("CommitFineSubstep on level " +
                           std::to_string(level) +
                           " requires CandidateValidated");
      }
      candidate_validated[idx] = false;
      ghosts_valid[idx] = false;
      break;
    case NodeOp::AverageDown:
      ghosts_valid[idx] = false;
      break;
    case NodeOp::Diagnostics:
    case NodeOp::OptionalCheckpoint:
    case NodeOp::CommitCoarseStep:
      if (!candidate_validated[0]) {
        throw GraphFailure(std::string(node_op_name(node.op)) +
                           " requires CandidateValidated on level 0");
      }
      for (std::size_t l = 1; l < candidate_validated.size(); ++l) {
        if (candidate_validated[l]) {
          throw GraphFailure(std::string(node_op_name(node.op)) +
                             " precedes CommitFineSubstep on level " +
                             std::to_string(l));
        }
      }
      break;
    case NodeOp::ZeroFluxRegister:
    case NodeOp::Reflux:
    case NodeOp::SteeringSafePoint:
    case NodeOp::BeginSubcycle:
    case NodeOp::EndSubcycle:
      break;
    }
  }
}

} // namespace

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
      std::any_of(instances.begin(), instances.end(), [](auto const &instance) {
        return instance.contract.kind == "operator" &&
               std::any_of(instance.contract.tasks.begin(),
                           instance.contract.tasks.end(), [](auto const &task) {
                             return !task.flux_contributions.empty();
                           });
      });

  validate_stage_sequences(nodes);
  validate_subcycles(nodes, mesh);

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

  validate_synchronization_debt(nodes, max_level, has_fine_level,
                                operator_contributes_flux);
  validate_lifecycle_predicates(nodes, max_level);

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
