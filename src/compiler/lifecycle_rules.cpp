// ABOUTME: The lifecycle rule table and the generic loop that interprets it.
// ABOUTME: Also generates the lifecycle facts each plan node records.
#include "lifecycle_rules.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace pyquokka::compiler::detail {
namespace {

// One row per operation and stage position. To add a lifecycle rule, add a
// row (and a Fact if it tracks new state). Every term is both enforced and
// recorded, so any edit here changes the canonical Execution Plan and
// therefore restart identity.
constexpr Rule rules[] = {
    {.op = NodeOp::BeginCoarseStep,
     .clears = {{Fact::GhostsValid, At::every_level},
                {Fact::CandidateValidated, At::every_level}}},

    {.op = NodeOp::MaybeRegrid,
     .clears = {{Fact::GhostsValid, At::self_and_finer}}},

    {.op = NodeOp::ZeroFluxRegister,
     .levels = Levels::interface,
     .clears = {{Fact::FluxDebtLive, At::self}}},

    {.op = NodeOp::FillGhosts,
     .levels = Levels::base_only,
     .sets = {{Fact::GhostsValid, At::self}}},

    {.op = NodeOp::FillPatch,
     .levels = Levels::fine_only,
     .needs = {{Fact::CandidateValidated, At::parent}},
     .sets = {{Fact::GhostsValid, At::self}}},

    // Changes valid cells, so ghosts filled before it are stale. Its place
    // around the stages is a structural check in schedule_validation.cpp.
    {.op = NodeOp::ApplySplitSources,
     .levels = Levels::leveled,
     .clears = {{Fact::GhostsValid, At::self}}},
    // In lockstep the second half follows averaging and need not commute with
    // it. With subcycling a level's stages already leave this debt.
    {.op = NodeOp::ApplySplitSources,
     .when = When::end_half,
     .levels = Levels::leveled,
     .guard = Guard::lockstep,
     .sets = {{Fact::AverageDownPending, At::parent}}},

    // The first stage consumes the ghost fill. The runtime refills ghosts
    // between stages itself; no rule covers that.
    {.op = NodeOp::Advance,
     .when = When::first_stage,
     .levels = Levels::leveled,
     .needs = {{Fact::GhostsValid, At::self}},
     .clears = {{Fact::GhostsValid, At::self}}},
    // Every stage adds flux to the interfaces above and below its level, and
    // leaves the parent's covered cells stale until the next average-down.
    {.op = NodeOp::Advance,
     .levels = Levels::leveled,
     .guard = Guard::flux_contributed,
     .sets = {{Fact::FluxDebtLive, At::self},
              {Fact::FluxDebtLive, At::parent}}},
    {.op = NodeOp::Advance,
     .levels = Levels::leveled,
     .sets = {{Fact::AverageDownPending, At::parent}}},
    {.op = NodeOp::Advance,
     .when = When::last_stage,
     .levels = Levels::leveled,
     .sets = {{Fact::CandidateValidated, At::self}}},

    {.op = NodeOp::CommitFineSubstep,
     .levels = Levels::fine_only,
     .needs = {{Fact::CandidateValidated, At::self}},
     .clears = {{Fact::CandidateValidated, At::self},
                {Fact::GhostsValid, At::self}}},

    {.op = NodeOp::Reflux,
     .levels = Levels::interface,
     .guard = Guard::flux_contributed,
     .needs = {{Fact::FluxDebtLive, At::self}},
     .sets = {{Fact::AverageDownPending, At::self}},
     .clears = {{Fact::FluxDebtLive, At::self}}},

    {.op = NodeOp::AverageDown,
     .levels = Levels::interface,
     .guard = Guard::flux_contributed,
     .forbids = {{Fact::FluxDebtLive, At::self}}},
    {.op = NodeOp::AverageDown,
     .levels = Levels::interface,
     .clears = {{Fact::AverageDownPending, At::self},
                {Fact::GhostsValid, At::self}}},

    // A synchronized hierarchy is one where these forbids hold.
    {.op = NodeOp::Diagnostics,
     .needs = {{Fact::CandidateValidated, At::base}},
     .forbids = {{Fact::CandidateValidated, At::every_fine_level},
                 {Fact::FluxDebtLive, At::every_level},
                 {Fact::AverageDownPending, At::every_level}}},
    {.op = NodeOp::OptionalCheckpoint,
     .needs = {{Fact::CandidateValidated, At::base}},
     .forbids = {{Fact::CandidateValidated, At::every_fine_level},
                 {Fact::FluxDebtLive, At::every_level},
                 {Fact::AverageDownPending, At::every_level}}},
    {.op = NodeOp::CommitCoarseStep,
     .needs = {{Fact::CandidateValidated, At::base}},
     .forbids = {{Fact::CandidateValidated, At::every_fine_level}}},

    // SteeringSafePoint, BeginSubcycle, EndSubcycle and SelectTimestep have no
    // lifecycle rows.
    // Their position is a structural check in schedule_validation.cpp.
};

constexpr std::size_t fact_count = 4;

bool is_interface_fact(Fact fact) {
  return fact == Fact::FluxDebtLive || fact == Fact::AverageDownPending;
}

bool is_last_stage(ResolvedNode const &node) {
  return node.stage_index < 0 || node.stage_count <= 1 ||
         node.stage_index + 1 >= node.stage_count;
}

bool matches(Rule const &rule, ResolvedNode const &node) {
  if (rule.op != node.op) {
    return false;
  }
  switch (rule.when) {
  case When::always:
    return true;
  case When::first_stage:
    return node.stage_index <= 0;
  case When::last_stage:
    return is_last_stage(node);
  case When::end_half:
    return node.time == TimePoint::End;
  }
  return false;
}

bool in_domain(Levels levels, ResolvedNode const &node, int max_level) {
  int const level = node.level.value_or(0);
  switch (levels) {
  case Levels::any:
    return true;
  case Levels::leveled:
    return node.level.has_value();
  case Levels::base_only:
    return level == 0;
  case Levels::fine_only:
    return level > 0;
  case Levels::interface:
    return node.level.has_value() && level >= 0 && level < max_level;
  }
  return false;
}

const char *domain_requirement(Levels levels) {
  switch (levels) {
  case Levels::any:
    return "accepts any level";
  case Levels::leveled:
    return "requires an explicit level";
  case Levels::base_only:
    return "is only valid on level 0";
  case Levels::fine_only:
    return "requires a fine level (> 0)";
  case Levels::interface:
    return "requires a coarse-fine interface level";
  }
  return "";
}

std::string describe(ResolvedNode const &node) {
  std::string result = node_op_name(node.op);
  if (node.level) {
    result += " on level " + std::to_string(*node.level);
  }
  return result;
}

std::string level_text(Fact fact, int level) {
  return std::string(fact_name(fact)) + "(level=" + std::to_string(level) + ")";
}

// Inclusive level range a term addresses; empty when first > second.
std::pair<int, int> targets(Term const &term, int level, int max_level) {
  int const top = is_interface_fact(term.fact) ? max_level - 1 : max_level;
  int lower = 0;
  int upper = top;
  switch (term.at) {
  case At::self:
    lower = upper = level;
    break;
  case At::parent:
    lower = upper = level - 1;
    break;
  case At::base:
    lower = upper = 0;
    break;
  case At::self_and_finer:
    lower = level;
    break;
  case At::every_fine_level:
    lower = 1;
    break;
  case At::every_level:
    break;
  }
  return {std::max(lower, 0), std::min(upper, top)};
}

bool is_point(At at) {
  return at == At::self || at == At::parent || at == At::base;
}

class FactSet {
public:
  explicit FactSet(int max_level)
      : width_(static_cast<std::size_t>(std::max(max_level, 0) + 1)),
        bits_(fact_count * width_, false) {}

  [[nodiscard]] bool holds(Fact fact, int level) const {
    return bits_[index(fact, level)];
  }
  void assign(Fact fact, int level, bool value) {
    bits_[index(fact, level)] = value;
  }

private:
  [[nodiscard]] std::size_t index(Fact fact, int level) const {
    return static_cast<std::size_t>(fact) * width_ +
           static_cast<std::size_t>(level);
  }
  std::size_t width_;
  std::vector<bool> bits_;
};

std::string range_text(Fact fact, int lower, int upper) {
  if (lower == upper) {
    return level_text(fact, lower);
  }
  return std::string(fact_name(fact)) + "(level=" + std::to_string(lower) +
         ".." + std::to_string(upper) + ")";
}

bool applies(Rule const &rule, ResolvedNode const &node,
             bool operator_contributes_flux, bool lockstep) {
  return matches(rule, node) &&
         (rule.guard != Guard::flux_contributed || operator_contributes_flux) &&
         (rule.guard != Guard::lockstep || lockstep);
}

} // namespace

std::span<Rule const> lifecycle_rules() { return rules; }

const char *fact_name(Fact fact) {
  switch (fact) {
  case Fact::GhostsValid:
    return "GhostsValid";
  case Fact::CandidateValidated:
    return "CandidateValidated";
  case Fact::FluxDebtLive:
    return "FluxDebtLive";
  case Fact::AverageDownPending:
    return "AverageDownPending";
  }
  return "";
}

void apply_lifecycle_rules(std::span<Rule const> table,
                           std::vector<ResolvedNode> const &nodes,
                           int max_level, bool operator_contributes_flux,
                           bool lockstep) {
  FactSet state(max_level);
  for (auto const &node : nodes) {
    int const level = node.level.value_or(0);
    for (auto const &rule : table) {
      if (!applies(rule, node, operator_contributes_flux, lockstep)) {
        continue;
      }
      if (!in_domain(rule.levels, node, max_level)) {
        throw GraphFailure(describe(node) + " " +
                           domain_requirement(rule.levels));
      }
      for (auto const &term : rule.needs) {
        auto const [lower, upper] = targets(term, level, max_level);
        if (is_point(term.at) && lower > upper) {
          throw GraphFailure(describe(node) + " requires " +
                             fact_name(term.fact) +
                             " on a level that does not exist");
        }
        for (int target = lower; target <= upper; ++target) {
          if (!state.holds(term.fact, target)) {
            throw GraphFailure(describe(node) + " requires " +
                               level_text(term.fact, target));
          }
        }
      }
      for (auto const &term : rule.forbids) {
        auto const [lower, upper] = targets(term, level, max_level);
        for (int target = lower; target <= upper; ++target) {
          if (state.holds(term.fact, target)) {
            throw GraphFailure(describe(node) + " forbids " +
                               level_text(term.fact, target));
          }
        }
      }
      for (auto const *column : {&rule.clears, &rule.sets}) {
        for (auto const &term : *column) {
          auto const [lower, upper] = targets(term, level, max_level);
          for (int target = lower; target <= upper; ++target) {
            state.assign(term.fact, target, column == &rule.sets);
          }
        }
      }
    }
  }
}

LifecycleRecord record_lifecycle(std::span<Rule const> table,
                                 ResolvedNode const &node, int max_level,
                                 bool operator_contributes_flux,
                                 bool lockstep) {
  LifecycleRecord record;
  int const level = node.level.value_or(0);
  auto append = [&](std::vector<std::string> &out, Terms const &terms) {
    for (auto const &term : terms) {
      auto const [lower, upper] = targets(term, level, max_level);
      if (lower <= upper) {
        out.push_back(range_text(term.fact, lower, upper));
      }
    }
  };
  for (auto const &rule : table) {
    if (!applies(rule, node, operator_contributes_flux, lockstep)) {
      continue;
    }
    append(record.requires_facts, rule.needs);
    append(record.forbids_facts, rule.forbids);
    append(record.establishes_facts, rule.sets);
    append(record.invalidates_facts, rule.clears);
  }
  return record;
}

} // namespace pyquokka::compiler::detail
