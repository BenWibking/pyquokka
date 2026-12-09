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

} // namespace

void validate_schedule(std::vector<ResolvedNode> const &nodes,
                       std::vector<ComponentInstance> const &instances,
                       int max_level) {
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
