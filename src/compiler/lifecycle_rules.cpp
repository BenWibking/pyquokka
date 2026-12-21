// ABOUTME: The lifecycle rule table and the generic loop that interprets it.
// ABOUTME: Also generates each node's plan-visible requires/establishes text.
#include "lifecycle_rules.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace pyquokka::compiler::detail {
namespace {

constexpr Term unrecorded(Fact fact, At at) {
  return {fact, at, Record::unrecorded};
}

// One row per operation and stage position. To add a lifecycle rule, add a
// row (and a Fact if it tracks new state). Changing a recorded term changes
// the canonical Execution Plan and therefore restart identity.
constexpr Rule rules[] = {
    {.op = NodeOp::BeginCoarseStep,
     .sets = {{Fact::CommittedStepStart, At::base}},
     .clears = {{Fact::GhostsValid, At::every_level},
                {Fact::CandidateValidated, At::every_level}}},

    {.op = NodeOp::MaybeRegrid,
     .sets = {{Fact::HierarchyEpochCurrent, At::self}},
     .clears = {{Fact::GhostsValid, At::self_and_finer}}},

    {.op = NodeOp::ZeroFluxRegister,
     .levels = Levels::interface,
     .sets = {{Fact::FluxRegisterZeroed, At::self}},
     .clears = {{Fact::FluxDebtLive, At::self}}},

    {.op = NodeOp::FillGhosts,
     .levels = Levels::base_only,
     .sets = {{Fact::GhostsValid, At::self}}},

    {.op = NodeOp::FillPatch,
     .levels = Levels::fine_only,
     .needs = {{Fact::CandidateValidated, At::parent}},
     .sets = {{Fact::GhostsValid, At::self}}},

    // The first stage consumes the ghost fill; later stages are filled by the
    // runtime between stages, which the plan records as StageReady.
    {.op = NodeOp::Advance,
     .when = When::first_stage,
     .levels = Levels::leveled,
     .needs = {{Fact::GhostsValid, At::self}},
     .clears = {{Fact::GhostsValid, At::self}}},
    {.op = NodeOp::Advance,
     .when = When::later_stage,
     .levels = Levels::leveled,
     .needs = {{Fact::StageReady, At::self}}},
    // Every stage adds flux to the interfaces above and below its level, and
    // leaves the parent's covered cells stale until the next average-down.
    {.op = NodeOp::Advance,
     .levels = Levels::leveled,
     .guard = Guard::flux_contributed,
     .sets = {unrecorded(Fact::FluxDebtLive, At::self),
              unrecorded(Fact::FluxDebtLive, At::parent)}},
    {.op = NodeOp::Advance,
     .levels = Levels::leveled,
     .sets = {unrecorded(Fact::AverageDownPending, At::parent)}},
    {.op = NodeOp::Advance,
     .when = When::last_stage,
     .levels = Levels::leveled,
     .sets = {{Fact::CandidateValidated, At::self}}},
    {.op = NodeOp::Advance,
     .when = When::before_last_stage,
     .levels = Levels::leveled,
     .sets = {{Fact::StageReady, At::self}}},

    {.op = NodeOp::CommitFineSubstep,
     .levels = Levels::fine_only,
     .needs = {{Fact::CandidateValidated, At::self}},
     .sets = {{Fact::CommittedSubstep, At::self}},
     .clears = {{Fact::CandidateValidated, At::self},
                {Fact::GhostsValid, At::self}}},

    {.op = NodeOp::Reflux,
     .levels = Levels::interface,
     .guard = Guard::flux_contributed,
     .needs = {{Fact::FluxDebtLive, At::self}},
     .sets = {{Fact::FluxCorrected, At::self},
              unrecorded(Fact::AverageDownPending, At::self)},
     .clears = {{Fact::FluxDebtLive, At::self}}},

    {.op = NodeOp::AverageDown,
     .levels = Levels::interface,
     .guard = Guard::flux_contributed,
     .forbids = {{Fact::FluxDebtLive, At::self}}},
    {.op = NodeOp::AverageDown,
     .levels = Levels::interface,
     .sets = {{Fact::InterfaceSynchronized, At::self}},
     .clears = {{Fact::AverageDownPending, At::self},
                {Fact::GhostsValid, At::self}}},

    // HierarchySynchronized is the plan's name for the forbids on these rows.
    {.op = NodeOp::Diagnostics,
     .needs = {{Fact::CandidateValidated, At::base},
               {Fact::HierarchySynchronized, At::hierarchy}},
     .forbids = {{Fact::CandidateValidated, At::every_fine_level},
                 {Fact::FluxDebtLive, At::every_level},
                 {Fact::AverageDownPending, At::every_level}}},
    {.op = NodeOp::SteeringSafePoint,
     .needs = {{Fact::HierarchySynchronized, At::hierarchy}}},
    {.op = NodeOp::OptionalCheckpoint,
     .needs = {{Fact::CandidateValidated, At::base},
               {Fact::HierarchySynchronized, At::hierarchy}},
     .forbids = {{Fact::CandidateValidated, At::every_fine_level},
                 {Fact::FluxDebtLive, At::every_level},
                 {Fact::AverageDownPending, At::every_level}}},
    {.op = NodeOp::CommitCoarseStep,
     .needs = {{Fact::CandidateValidated, At::base},
               {Fact::HierarchySynchronized, At::hierarchy}},
     .forbids = {{Fact::CandidateValidated, At::every_fine_level}},
     .sets = {{Fact::CommittedStepStart, At::base}}},

    // BeginSubcycle and EndSubcycle have no lifecycle rows; their structure is
    // checked by validate_subcycles.
};

constexpr std::size_t tracked_fact_count = 4;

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
  case When::later_stage:
    return node.stage_index > 0;
  case When::last_stage:
    return is_last_stage(node);
  case When::before_last_stage:
    return !is_last_stage(node);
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
  case At::hierarchy:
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
        bits_(tracked_fact_count * width_, false) {}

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

std::string recorded_text(Term const &term, ResolvedNode const &node,
                          bool establishes) {
  int const level = node.level.value_or(0);
  std::string const name = fact_name(term.fact);
  switch (term.at) {
  case At::hierarchy:
    return name;
  case At::self_and_finer:
    return name + "(level>=" + std::to_string(level) + ")";
  case At::every_level:
    return name + "(level=*)";
  case At::every_fine_level:
    return name + "(level>=1)";
  case At::self:
  case At::parent:
  case At::base:
    break;
  }
  int const target = term.at == At::self     ? level
                     : term.at == At::parent ? level - 1
                                             : 0;
  std::string result = name + "(level=" + std::to_string(target);
  if (term.fact == Fact::StageReady) {
    // A stage requires its own readiness and establishes the next stage's.
    result +=
        ",stage=" + std::to_string(node.stage_index + (establishes ? 1 : 0));
  }
  return result + ")";
}

std::vector<std::string> recorded(std::span<Rule const> table,
                                  ResolvedNode const &node, bool establishes) {
  std::vector<std::string> result;
  for (auto const &rule : table) {
    if (!matches(rule, node)) {
      continue;
    }
    for (auto const &term : establishes ? rule.sets : rule.needs) {
      if (term.record == Record::in_plan) {
        result.push_back(recorded_text(term, node, establishes));
      }
    }
  }
  return result;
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
  case Fact::StageReady:
    return "StageReady";
  case Fact::HierarchySynchronized:
    return "HierarchySynchronized";
  case Fact::CommittedStepStart:
    return "CommittedStepStart";
  case Fact::HierarchyEpochCurrent:
    return "HierarchyEpochCurrent";
  case Fact::FluxRegisterZeroed:
    return "FluxRegisterZeroed";
  case Fact::CommittedSubstep:
    return "CommittedSubstep";
  case Fact::FluxCorrected:
    return "FluxCorrected";
  case Fact::InterfaceSynchronized:
    return "InterfaceSynchronized";
  }
  return "";
}

bool fact_is_tracked(Fact fact) {
  return static_cast<std::size_t>(fact) < tracked_fact_count;
}

void apply_lifecycle_rules(std::span<Rule const> table,
                           std::vector<ResolvedNode> const &nodes,
                           int max_level, bool operator_contributes_flux) {
  FactSet state(max_level);
  for (auto const &node : nodes) {
    int const level = node.level.value_or(0);
    for (auto const &rule : table) {
      if (!matches(rule, node) || (rule.guard == Guard::flux_contributed &&
                                   !operator_contributes_flux)) {
        continue;
      }
      if (!in_domain(rule.levels, node, max_level)) {
        throw GraphFailure(describe(node) + " " +
                           domain_requirement(rule.levels));
      }
      for (auto const &term : rule.needs) {
        if (!fact_is_tracked(term.fact)) {
          continue;
        }
        auto const [lower, upper] = targets(term, level, max_level);
        if (is_point(term.at) && lower > upper) {
          throw GraphFailure(describe(node) + " requires " +
                             recorded_text(term, node, false) +
                             ", which does not exist on this hierarchy");
        }
        for (int target = lower; target <= upper; ++target) {
          if (!state.holds(term.fact, target)) {
            throw GraphFailure(describe(node) + " requires " +
                               level_text(term.fact, target));
          }
        }
      }
      for (auto const &term : rule.forbids) {
        if (!fact_is_tracked(term.fact)) {
          continue;
        }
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
          if (!fact_is_tracked(term.fact)) {
            continue;
          }
          auto const [lower, upper] = targets(term, level, max_level);
          for (int target = lower; target <= upper; ++target) {
            state.assign(term.fact, target, column == &rule.sets);
          }
        }
      }
    }
  }
}

std::vector<std::string> recorded_requires(std::span<Rule const> table,
                                           ResolvedNode const &node) {
  return recorded(table, node, false);
}

std::vector<std::string> recorded_establishes(std::span<Rule const> table,
                                              ResolvedNode const &node) {
  return recorded(table, node, true);
}

} // namespace pyquokka::compiler::detail
