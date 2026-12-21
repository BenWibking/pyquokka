// ABOUTME: Tests the lifecycle rule table against a frozen copy of the
// validators ABOUTME: it replaced: plan strings, accept/reject decisions, and
// mutation power.
#include "lifecycle_rules.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace pyquokka::compiler;
using namespace pyquokka::compiler::detail;

// ---------------------------------------------------------------------------
// Frozen reference. These four functions are the pre-table implementation,
// copied from schedule_validation.cpp and canonical.cpp at commit ded5289 with
// only their names changed. They are the independent oracle for this file. Do
// not edit them to follow the table. When a lifecycle rule is changed on
// purpose, replace the affected comparison with a test of the new rule.
// ---------------------------------------------------------------------------

void reference_synchronization_debt(std::vector<ResolvedNode> const &nodes,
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

void reference_lifecycle_predicates(std::vector<ResolvedNode> const &nodes,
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

std::vector<std::string> reference_requires(ResolvedNode const &node) {
  int const lvl = node.level.value_or(0);
  int const stage_index = node.stage_index;
  switch (node.op) {
  case NodeOp::FillPatch:
    return {"CandidateValidated(level=" + std::to_string(lvl - 1) + ")"};
  case NodeOp::Advance:
    if (stage_index <= 0) {
      return {"GhostsValid(level=" + std::to_string(lvl) + ")"};
    }
    return {"StageReady(level=" + std::to_string(lvl) +
            ",stage=" + std::to_string(stage_index) + ")"};
  case NodeOp::CommitFineSubstep:
    return {"CandidateValidated(level=" + std::to_string(lvl) + ")"};
  case NodeOp::Reflux:
    return {"FluxDebtLive(level=" + std::to_string(lvl) + ")"};
  case NodeOp::Diagnostics:
  case NodeOp::OptionalCheckpoint:
  case NodeOp::CommitCoarseStep:
    return {"CandidateValidated(level=0)", "HierarchySynchronized"};
  case NodeOp::SteeringSafePoint:
    return {"HierarchySynchronized"};
  case NodeOp::BeginCoarseStep:
  case NodeOp::MaybeRegrid:
  case NodeOp::ZeroFluxRegister:
  case NodeOp::FillGhosts:
  case NodeOp::AverageDown:
  case NodeOp::BeginSubcycle:
  case NodeOp::EndSubcycle:
    return {};
  }
  return {};
}

std::vector<std::string> reference_establishes(ResolvedNode const &node) {
  int const lvl = node.level.value_or(0);
  int const stage_index = node.stage_index;
  int const stage_count = node.stage_count;
  switch (node.op) {
  case NodeOp::BeginCoarseStep:
  case NodeOp::CommitCoarseStep:
    return {"CommittedStepStart(level=0)"};
  case NodeOp::MaybeRegrid:
    return {"HierarchyEpochCurrent(level=" + std::to_string(lvl) + ")"};
  case NodeOp::ZeroFluxRegister:
    return {"FluxRegisterZeroed(level=" + std::to_string(lvl) + ")"};
  case NodeOp::FillGhosts:
  case NodeOp::FillPatch:
    return {"GhostsValid(level=" + std::to_string(lvl) + ")"};
  case NodeOp::Advance:
    if (stage_index < 0 || stage_count <= 1 || stage_index + 1 >= stage_count) {
      return {"CandidateValidated(level=" + std::to_string(lvl) + ")"};
    }
    return {"StageReady(level=" + std::to_string(lvl) +
            ",stage=" + std::to_string(stage_index + 1) + ")"};
  case NodeOp::CommitFineSubstep:
    return {"CommittedSubstep(level=" + std::to_string(lvl) + ")"};
  case NodeOp::Reflux:
    return {"FluxCorrected(level=" + std::to_string(lvl) + ")"};
  case NodeOp::AverageDown:
    return {"InterfaceSynchronized(level=" + std::to_string(lvl) + ")"};
  case NodeOp::Diagnostics:
  case NodeOp::SteeringSafePoint:
  case NodeOp::OptionalCheckpoint:
  case NodeOp::BeginSubcycle:
  case NodeOp::EndSubcycle:
    return {};
  }
  return {};
}

// ---------------------------------------------------------------------------

constexpr NodeOp all_ops[] = {
    NodeOp::BeginCoarseStep,   NodeOp::MaybeRegrid,
    NodeOp::ZeroFluxRegister,  NodeOp::FillGhosts,
    NodeOp::Advance,           NodeOp::FillPatch,
    NodeOp::CommitFineSubstep, NodeOp::Reflux,
    NodeOp::AverageDown,       NodeOp::Diagnostics,
    NodeOp::SteeringSafePoint, NodeOp::OptionalCheckpoint,
    NodeOp::CommitCoarseStep,  NodeOp::BeginSubcycle,
    NodeOp::EndSubcycle,
};

struct Sample {
  std::vector<ResolvedNode> nodes;
  int max_level = 0;
  bool flux = false;
};

std::string describe(Sample const &sample) {
  std::string text = "max_level=" + std::to_string(sample.max_level) +
                     " flux=" + (sample.flux ? "1" : "0") + ":";
  for (auto const &node : sample.nodes) {
    text += std::string(" ") + node_op_name(node.op);
    text += node.level ? "@" + std::to_string(*node.level) : "@-";
    if (node.op == NodeOp::Advance) {
      text += "[" + std::to_string(node.stage_index) + "/" +
              std::to_string(node.stage_count) + "]";
    }
  }
  return text;
}

bool reference_accepts(Sample const &sample) {
  try {
    reference_synchronization_debt(sample.nodes, sample.max_level,
                                   sample.max_level > 0, sample.flux);
    reference_lifecycle_predicates(sample.nodes, sample.max_level);
  } catch (GraphFailure const &) {
    return false;
  }
  return true;
}

bool table_accepts(std::span<Rule const> rules, Sample const &sample,
                   std::string *message = nullptr) {
  try {
    apply_lifecycle_rules(rules, sample.nodes, sample.max_level, sample.flux);
  } catch (GraphFailure const &error) {
    if (message != nullptr) {
      *message = error.what();
    }
    return false;
  }
  return true;
}

ResolvedNode make(NodeOp op, std::optional<int> level, int stage_index = 0,
                  int stage_count = 1) {
  ResolvedNode node(0, op);
  node.level = level;
  if (op == NodeOp::Advance) {
    node.stage_index = stage_index;
    node.stage_count = stage_count;
  }
  return node;
}

// The lexical node list ScheduleBuilder::subcycled_amr emits, rebuilt here so
// the corpus has accepted schedules to mutate.
void append_step(std::vector<ResolvedNode> &nodes, int level, int max_level,
                 int stages) {
  if (level < max_level) {
    nodes.push_back(make(NodeOp::MaybeRegrid, level));
    nodes.push_back(make(NodeOp::ZeroFluxRegister, level));
  }
  nodes.push_back(
      make(level == 0 ? NodeOp::FillGhosts : NodeOp::FillPatch, level));
  for (int stage = 0; stage < stages; ++stage) {
    nodes.push_back(make(NodeOp::Advance, level, stage, stages));
  }
  if (level < max_level) {
    nodes.push_back(make(NodeOp::BeginSubcycle, level + 1));
    append_step(nodes, level + 1, max_level, stages);
    nodes.push_back(make(NodeOp::EndSubcycle, level + 1));
    nodes.push_back(make(NodeOp::Reflux, level));
    nodes.push_back(make(NodeOp::AverageDown, level));
  }
  if (level > 0) {
    nodes.push_back(make(NodeOp::CommitFineSubstep, level));
  }
}

std::vector<ResolvedNode> valid_schedule(int max_level, int stages) {
  std::vector<ResolvedNode> nodes{make(NodeOp::BeginCoarseStep, 0)};
  append_step(nodes, 0, max_level, stages);
  nodes.push_back(make(NodeOp::Diagnostics, std::nullopt));
  nodes.push_back(make(NodeOp::SteeringSafePoint, std::nullopt));
  nodes.push_back(make(NodeOp::OptionalCheckpoint, std::nullopt));
  nodes.push_back(make(NodeOp::CommitCoarseStep, 0));
  return nodes;
}

// Inputs satisfy what validate_schedule establishes before the lifecycle pass:
// a present level lies in [0, max_level], and an Advance has a stage index in
// [0, stage_count). An Advance may lack a level; both sides must reject it.
class Generator {
public:
  explicit Generator(std::uint64_t seed) : rng_(seed) {}

  Sample next() {
    Sample sample;
    sample.max_level = below(4);
    sample.flux = below(4) != 0;
    int const mode = below(4);
    if (mode == 0) {
      int const length = 1 + below(12);
      for (int i = 0; i < length; ++i) {
        sample.nodes.push_back(random_node(sample.max_level));
      }
      return sample;
    }
    if (mode == 1) {
      // A random walk that mostly keeps nodes the reference accepts, so the
      // corpus reaches states far from any stock schedule. One rejected node
      // may end the walk.
      for (int step = 0; step < 16; ++step) {
        sample.nodes.push_back(random_node(sample.max_level));
        if (!reference_accepts(sample)) {
          if (below(8) == 0) {
            break;
          }
          sample.nodes.pop_back();
        }
      }
      return sample;
    }
    sample.nodes = valid_schedule(sample.max_level, 1 + below(3));
    int const edits = below(3);
    for (int edit = 0; edit < edits; ++edit) {
      auto &nodes = sample.nodes;
      auto const at = static_cast<std::ptrdiff_t>(below(size(nodes)));
      switch (below(5)) {
      case 0:
        nodes.erase(nodes.begin() + at);
        break;
      case 1:
        nodes.insert(nodes.begin() + at, random_node(sample.max_level));
        break;
      case 2:
        std::swap(nodes[static_cast<std::size_t>(at)],
                  nodes[static_cast<std::size_t>(below(size(nodes)))]);
        break;
      case 3:
        nodes.insert(nodes.begin() + at, nodes[static_cast<std::size_t>(at)]);
        break;
      default:
        nodes[static_cast<std::size_t>(at)] = random_node(sample.max_level);
        break;
      }
      if (nodes.empty()) {
        break;
      }
    }
    return sample;
  }

  // A sequence the reference accepts, grown one random node at a time.
  Sample accepted_walk() {
    Sample sample;
    sample.max_level = below(4);
    sample.flux = below(4) != 0;
    for (int step = 0; step < 16; ++step) {
      sample.nodes.push_back(random_node(sample.max_level));
      if (!reference_accepts(sample)) {
        sample.nodes.pop_back();
      }
    }
    return sample;
  }

private:
  static int size(std::vector<ResolvedNode> const &nodes) {
    return static_cast<int>(nodes.size());
  }
  int below(int bound) {
    return static_cast<int>(rng_() % static_cast<std::uint64_t>(bound));
  }
  ResolvedNode random_node(int max_level) {
    NodeOp const op = all_ops[below(static_cast<int>(std::size(all_ops)))];
    std::optional<int> level = below(max_level + 1);
    if (below(10) == 0) {
      level.reset();
    }
    int const stage_count = 1 + below(3);
    return make(op, level, below(stage_count), stage_count);
  }
  std::mt19937_64 rng_;
};

std::vector<Sample> make_corpus() {
  std::vector<Sample> corpus;
  // Every unmodified stock-shaped schedule, with and without flux.
  for (int max_level = 0; max_level <= maximum_amr_level; ++max_level) {
    for (int stages = 1; stages <= 3; ++stages) {
      for (bool flux : {false, true}) {
        corpus.push_back({valid_schedule(max_level, stages), max_level, flux});
      }
    }
  }
  Generator generator(0x9e3779b97f4a7c15ULL);
  for (int i = 0; i < 10000; ++i) {
    corpus.push_back(generator.next());
  }
  // Random sampling rarely pairs an unusual state with the one operation that
  // tests it, so probe reachable states exhaustively: after an accepted
  // sequence, try every operation on every level and without a level.
  auto add_probes = [&](Sample const &accepted) {
    for (NodeOp op : all_ops) {
      for (int level = -1; level <= accepted.max_level; ++level) {
        Sample probe = accepted;
        probe.nodes.push_back(
            make(op, level < 0 ? std::nullopt : std::optional<int>(level)));
        corpus.push_back(std::move(probe));
      }
    }
  };
  for (int i = 0; i < 500; ++i) {
    add_probes(generator.accepted_walk());
  }
  // Every prefix of every stock-shaped schedule with at most one node
  // deleted, keeping only the nodes the reference still accepts.
  for (int max_level = 0; max_level <= 2; ++max_level) {
    for (int stages = 1; stages <= (max_level < 2 ? 2 : 1); ++stages) {
      for (bool flux : {false, true}) {
        auto const stock = valid_schedule(max_level, stages);
        for (std::size_t skip = 0; skip <= stock.size(); ++skip) {
          Sample prefix{{}, max_level, flux};
          for (std::size_t i = 0; i < stock.size(); ++i) {
            if (i == skip) {
              continue;
            }
            prefix.nodes.push_back(stock[i]);
            if (!reference_accepts(prefix)) {
              prefix.nodes.pop_back();
              continue;
            }
            add_probes(prefix);
          }
        }
      }
    }
  }
  return corpus;
}

// The recorded strings must equal the old switch for every operation, level
// and stage position, including nodes no valid plan contains. A wrong label,
// a wrong level offset, a wrong stage number or a reordered term fails here.
void test_recorded_strings_match_reference() {
  for (NodeOp op : all_ops) {
    for (int level = -1; level <= 4; ++level) {
      for (int stage_count = 0; stage_count <= 4; ++stage_count) {
        for (int stage_index = -1; stage_index <= 4; ++stage_index) {
          ResolvedNode node(0, op);
          if (level >= 0) {
            node.level = level;
          }
          node.stage_index = stage_index;
          node.stage_count = stage_count;
          assert(node.required_predicates() == reference_requires(node));
          assert(node.established_predicates() == reference_establishes(node));
        }
      }
    }
  }
}

// The table must accept exactly the node sequences the old validators did.
void test_decisions_match_reference(std::vector<Sample> const &corpus,
                                    std::vector<bool> const &expected) {
  std::size_t accepted = 0;
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    std::string message;
    bool const actual = table_accepts(lifecycle_rules(), corpus[i], &message);
    if (actual != expected[i]) {
      std::cerr << "decision mismatch (reference "
                << (expected[i] ? "accepts" : "rejects")
                << "): " << describe(corpus[i]) << "\n  " << message << "\n";
      assert(false && "table and reference validators disagree");
    }
    accepted += actual ? 1 : 0;
  }
  // Both outcomes must be well represented or the comparison proves little.
  assert(accepted > corpus.size() / 20);
  assert(corpus.size() - accepted > corpus.size() / 20);
}

// Every enforced entry in the table must matter: deleting any tracked term, or
// widening any level domain, must change at least one decision on the corpus.
// This shows the comparison above can catch a dropped precondition, a missing
// invalidation or a missing level check in every row. The two mutants listed
// as equivalent are redundant with a neighbouring check, as explained there.
void test_every_table_entry_is_detected(std::vector<Sample> const &corpus,
                                        std::vector<bool> const &expected) {
  auto const original = lifecycle_rules();
  auto detected = [&](std::vector<Rule> const &mutant) {
    for (std::size_t i = 0; i < corpus.size(); ++i) {
      if (table_accepts(mutant, corpus[i]) != expected[i]) {
        return true;
      }
    }
    return false;
  };
  auto column_name = [](Terms Rule::*column) {
    return column == &Rule::needs     ? "needs"
           : column == &Rule::forbids ? "forbids"
           : column == &Rule::sets    ? "sets"
                                      : "clears";
  };
  int mutants = 0;
  for (std::size_t row = 0; row < original.size(); ++row) {
    for (Terms Rule::*column :
         {&Rule::needs, &Rule::forbids, &Rule::sets, &Rule::clears}) {
      Terms const &terms = original[row].*column;
      for (std::size_t drop = 0; drop < terms.count; ++drop) {
        if (!fact_is_tracked(terms.items[drop].fact)) {
          continue;
        }
        std::vector<Rule> mutant(original.begin(), original.end());
        Terms reduced;
        for (std::size_t keep = 0; keep < terms.count; ++keep) {
          if (keep != drop) {
            reduced.items[reduced.count++] = terms.items[keep];
          }
        }
        mutant[row].*column = reduced;
        ++mutants;
        if (!detected(mutant)) {
          std::cerr << "undetected: row " << row << " ("
                    << node_op_name(original[row].op) << ") without "
                    << column_name(column) << " "
                    << fact_name(terms.items[drop].fact) << "\n";
          assert(false && "a table term has no observable effect");
        }
      }
    }
    if (original[row].levels != Levels::any) {
      std::vector<Rule> mutant(original.begin(), original.end());
      mutant[row].levels = Levels::any;
      // Equivalent mutants. FillPatch needs CandidateValidated on its parent,
      // and level 0 has none. The flux-guarded AverageDown row shares its node
      // with the unguarded row, which performs the same level check.
      bool const redundant = original[row].op == NodeOp::FillPatch ||
                             (original[row].op == NodeOp::AverageDown &&
                              original[row].guard == Guard::flux_contributed);
      // All Advance rows share one domain; widening a single row is masked by
      // the others, so widen them together.
      if (original[row].op == NodeOp::Advance) {
        for (auto &rule : mutant) {
          if (rule.op == NodeOp::Advance) {
            rule.levels = Levels::any;
          }
        }
      }
      ++mutants;
      if (detected(mutant) == redundant) {
        std::cerr << "level-domain mutant on row " << row << " ("
                  << node_op_name(original[row].op) << ") was "
                  << (redundant ? "detected but listed as equivalent"
                                : "not detected")
                  << "\n";
        assert(false && "level-domain mutation result is unexpected");
      }
    }
  }
  assert(mutants > 30);
}

// Minimized counterexamples for the rules ADR 0003 names, with the generated
// message each must produce.
void test_messages_come_from_rows() {
  auto expect = [](Sample const &sample, std::string const &fragment) {
    std::string message;
    bool const accepted = table_accepts(lifecycle_rules(), sample, &message);
    if (accepted || message.find(fragment) == std::string::npos) {
      std::cerr << "expected \"" << fragment << "\", got \"" << message
                << "\" for " << describe(sample) << "\n";
      assert(false && "unexpected lifecycle message");
    }
  };
  expect({{make(NodeOp::Advance, 1)}, 1, false},
         "Advance on level 1 requires GhostsValid(level=1)");
  expect({{make(NodeOp::FillPatch, 1)}, 1, false},
         "FillPatch on level 1 requires CandidateValidated(level=0)");
  expect({{make(NodeOp::FillGhosts, 1)}, 1, false},
         "FillGhosts on level 1 is only valid on level 0");
  expect({{make(NodeOp::Reflux, 0)}, 1, true},
         "Reflux on level 0 requires FluxDebtLive(level=0)");
  expect({{make(NodeOp::ZeroFluxRegister, 1)}, 1, true},
         "ZeroFluxRegister on level 1 requires a coarse-fine interface level");
  expect({{make(NodeOp::FillGhosts, 0), make(NodeOp::Advance, 0),
           make(NodeOp::AverageDown, 0)},
          1,
          true},
         "AverageDown on level 0 forbids FluxDebtLive(level=0)");
  expect({{make(NodeOp::FillGhosts, 0), make(NodeOp::Advance, 0),
           make(NodeOp::FillPatch, 1), make(NodeOp::Advance, 1),
           make(NodeOp::Diagnostics, std::nullopt)},
          1,
          false},
         "Diagnostics forbids CandidateValidated(level=1)");
  expect({{make(NodeOp::FillGhosts, 0), make(NodeOp::Advance, 0),
           make(NodeOp::FillPatch, 1), make(NodeOp::Advance, 1),
           make(NodeOp::CommitFineSubstep, 1),
           make(NodeOp::OptionalCheckpoint, std::nullopt)},
          1,
          false},
         "OptionalCheckpoint forbids AverageDownPending(level=0)");
}

} // namespace

int main() {
  test_recorded_strings_match_reference();
  auto const corpus = make_corpus();
  std::vector<bool> expected;
  expected.reserve(corpus.size());
  for (auto const &sample : corpus) {
    expected.push_back(reference_accepts(sample));
  }
  test_decisions_match_reference(corpus, expected);
  test_every_table_entry_is_detected(corpus, expected);
  test_messages_come_from_rows();
  return 0;
}
