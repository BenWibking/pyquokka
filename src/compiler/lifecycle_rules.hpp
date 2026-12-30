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

// Every fact is one bit per level, or per coarse-fine interface, and every
// term in the table is enforced by apply_lifecycle_rules. The plan records the
// same terms, so there are no names in the plan without a check behind them.
enum class Fact {
  // Per level, 0..max_level.
  GhostsValid,
  CandidateValidated,
  // Per interface below a fine level, 0..max_level-1.
  FluxDebtLive,
  AverageDownPending,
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
};

// Stage position of an Advance. Operations without stages match only `always`.
// An Advance without stage metadata counts as both first and last stage.
enum class When {
  always,
  first_stage, // stage_index <= 0
  last_stage,  // no later stage in this method
  end_half,    // split sources at the end of a step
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
// contributes a face flux. Without one, no flux debt ever exists. A row with
// Guard::lockstep is enforced only when all levels share one timestep.
enum class Guard { none, flux_contributed, lockstep };

struct Term {
  Fact fact;
  At at;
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

// Walks `nodes` once and throws GraphFailure at the first node whose row
// domain, needs or forbids do not hold. Guarantees: the accept/reject decision
// depends only on `rules`, the node sequence, `max_level` and the flux flag.
// Valid input: node levels, when present, lie in [0, max_level]; out-of-range
// targets are treated as nonexistent, never dereferenced. Limitation: it sees
// the lexical node list, so a subcycle body is checked once (see
// validate_subcycles for why that suffices).
void apply_lifecycle_rules(std::span<Rule const> rules,
                           std::vector<ResolvedNode> const &nodes,
                           int max_level, bool operator_contributes_flux,
                           bool lockstep = false);

// What the plan records for one node: the terms of every row that applies to
// it, resolved to concrete levels with the same matching, guard and target
// logic the interpreter uses. Text is "Fact(level=L)" or "Fact(level=A..B)".
// A term whose target does not exist on this hierarchy is omitted.
struct LifecycleRecord {
  std::vector<std::string> requires_facts;
  std::vector<std::string> forbids_facts;
  std::vector<std::string> establishes_facts;
  std::vector<std::string> invalidates_facts;
};

[[nodiscard]] LifecycleRecord record_lifecycle(std::span<Rule const> rules,
                                               ResolvedNode const &node,
                                               int max_level,
                                               bool operator_contributes_flux,
                                               bool lockstep = false);

} // namespace pyquokka::compiler::detail
