// ABOUTME: Declares the lifecycle rule table: per operation, the facts it
// needs, ABOUTME: forbids, sets and clears. One table drives validation and
// plan text.
#pragma once

#include "graph.hpp"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace pyquokka::compiler::detail {

// Tracked facts are one bit per level (or per coarse-fine interface) and are
// enforced by apply_lifecycle_rules. Label facts carry no state: they are
// names the canonical Execution Plan has always recorded, kept so the plan
// text, plan hash and restart identity do not change. A label on a row is a
// declaration, not a check.
enum class Fact {
  // Tracked per level, 0..max_level.
  GhostsValid,
  CandidateValidated,
  // Tracked per interface below a fine level, 0..max_level-1.
  FluxDebtLive,
  AverageDownPending,
  // Labels.
  StageReady,
  HierarchySynchronized,
  CommittedStepStart,
  HierarchyEpochCurrent,
  FluxRegisterZeroed,
  CommittedSubstep,
  FluxCorrected,
  InterfaceSynchronized,
};

// Which levels a term addresses, relative to the node's level. A missing node
// level is read as level 0.
enum class At {
  self,
  parent,
  base,
  self_and_finer,
  every_level,
  every_fine_level,
  hierarchy, // no level argument; only meaningful for label facts
};

// Stage position of an Advance. Operations without stages match only `always`.
// An Advance without stage metadata counts as both first and last stage.
enum class When {
  always,
  first_stage,       // stage_index <= 0
  later_stage,       // stage_index > 0
  last_stage,        // no later stage in this method
  before_last_stage, // a later stage follows
};

// Levels the operation may be scheduled on. A node outside its row's domain
// is rejected.
enum class Levels {
  any,
  leveled,   // the node must name a level
  base_only, // level 0
  fine_only, // level > 0
  interface, // names a level with a finer level above it
};

// A row with Guard::flux_contributed is enforced only when some operator
// contributes a face flux. Without one, no flux debt ever exists.
enum class Guard { none, flux_contributed };

// Whether a term appears in the plan's requires/establishes strings. Only
// needs and sets can be recorded; the plan format has no slot for forbids or
// clears. Terms marked `unrecorded` are enforced but were never part of the
// plan text.
enum class Record { in_plan, unrecorded };

struct Term {
  Fact fact;
  At at;
  Record record = Record::in_plan;
};

struct Terms {
  std::array<Term, 4> items{};
  std::size_t count = 0;

  constexpr Terms() = default;
  constexpr Terms(std::initializer_list<Term> terms) {
    if (terms.size() > items.size()) {
      throw std::length_error("too many terms in one lifecycle rule column");
    }
    for (auto const &term : terms) {
      items[count++] = term;
    }
  }
  [[nodiscard]] constexpr Term const *begin() const { return items.data(); }
  [[nodiscard]] constexpr Term const *end() const {
    return items.data() + count;
  }
};

// Within one row the interpreter checks needs, then forbids, then applies
// clears, then sets. Rows for the same node apply in table order.
struct Rule {
  NodeOp op;
  When when = When::always;
  Levels levels = Levels::any;
  Guard guard = Guard::none;
  Terms needs{};   // must hold before
  Terms forbids{}; // must not hold before
  Terms sets{};    // holds after
  Terms clears{};  // no longer holds after
};

[[nodiscard]] std::span<Rule const> lifecycle_rules();
[[nodiscard]] const char *fact_name(Fact fact);
[[nodiscard]] bool fact_is_tracked(Fact fact);

// Walks `nodes` once and throws GraphFailure at the first node whose row
// domain, needs or forbids do not hold. Guarantees: the accept/reject decision
// depends only on `rules`, the node sequence, `max_level` and the flux flag.
// Valid input: node levels, when present, lie in [0, max_level]; out-of-range
// targets are treated as nonexistent, never dereferenced. Limitation: it sees
// the lexical node list, so a subcycle body is checked once (see
// validate_subcycles for why that suffices).
void apply_lifecycle_rules(std::span<Rule const> rules,
                           std::vector<ResolvedNode> const &nodes,
                           int max_level, bool operator_contributes_flux);

// The plan-visible strings for one node, generated from the rows that match
// its operation and stage position. Guards and level domains are ignored here:
// the plan records the rule as declared.
[[nodiscard]] std::vector<std::string>
recorded_requires(std::span<Rule const> rules, ResolvedNode const &node);
[[nodiscard]] std::vector<std::string>
recorded_establishes(std::span<Rule const> rules, ResolvedNode const &node);

} // namespace pyquokka::compiler::detail
