#include "component_catalog.hpp"
#include "graph.hpp"

#include <pyquokka/generated/build_identity.hpp>
#include <pyquokka/source/v1/plugin.hpp>

#include <cassert>
#include <functional>
#include <iostream>
#include <string>

namespace {

using namespace pyquokka::compiler;

constexpr char field_id[] = "test.conserved.cell_average@1";

ResolvedNode node(std::int64_t index, NodeOp op, int level = 0) {
  ResolvedNode result(index, op);
  result.level = level;
  if (op == NodeOp::Advance) {
    result.dt_divisor = level == 0 ? 1 : 2;
    result.stage_index = 0;
    result.stage_count = 1;
  }
  if (op == NodeOp::SteeringSafePoint) {
    result.level.reset();
    result.safe_point = SafePoint::AfterCoarseStep;
  }
  if (op == NodeOp::Diagnostics || op == NodeOp::OptionalCheckpoint) {
    result.level.reset();
  }
  return result;
}

CompileInput local_source_input() {
  ComponentContract source;
  source.component_id = "test:source";
  source.kind = "operator";
  source.semantic_types.push_back(
      {field_id,
       pyquokka::ValueType::real64,
       {},
       pyquokka::DimensionSpec::mass_density(),
       pyquokka::Layout::cell,
       pyquokka::Sampling::cell_average,
       pyquokka::Persistence::checkpointed,
       pyquokka::Evolution::conserved,
       pyquokka::Measure::proper,
       pyquokka::Frame::none});
  source.fields.push_back({field_id,
                           pyquokka::Layout::cell,
                           1,
                           pyquokka::ValueType::real64,
                           pyquokka::Persistence::checkpointed,
                           pyquokka::Evolution::conserved,
                           pyquokka::CheckpointPolicy::always,
                           pyquokka::AmrPolicy::conservative_cell_average});
  source.owns.push_back(field_id);
  source.provides = {std::string("field:") + field_id,
                     std::string("effect:physical_source:") + field_id};
  source.source_contribute_authority.push_back(std::string("source:") +
                                               field_id);
  TaskContract task;
  task.id = "LocalHeating";
  task.integration_form = "method_of_lines";
  task.reads.push_back(field_id);
  task.source_contributions.push_back(std::string("source:") + field_id);
  task.scope = "level";
  source.tasks.push_back(std::move(task));

  ComponentContract integrator;
  integrator.component_id = "test:integrator";
  integrator.kind = "integrator";

  CompileInput input;
  input.dimension = PYQUOKKA_SPACEDIM;
  input.mesh = {PYQUOKKA_SPACEDIM,
                std::vector<double>(PYQUOKKA_SPACEDIM, 0.0),
                std::vector<double>(PYQUOKKA_SPACEDIM, 1.0),
                std::vector<int>(PYQUOKKA_SPACEDIM, 16),
                16,
                1,
                2,
                -1,
                true,
                std::vector<int>(PYQUOKKA_SPACEDIM, 1)};
  input.components = {
      {"source", "operator", std::move(source), {}, nullptr},
      {"integrator", "integrator", std::move(integrator), {}, nullptr}};
  input.initial_conditions.emplace(field_id, "test.initialize");
  input.integrator_nodes = {
      node(0, NodeOp::BeginCoarseStep),   node(1, NodeOp::FillGhosts),
      node(2, NodeOp::Advance),           node(3, NodeOp::FillPatch, 1),
      node(4, NodeOp::Advance, 1),        node(5, NodeOp::CommitFineSubstep, 1),
      node(6, NodeOp::AverageDown),       node(7, NodeOp::Diagnostics),
      node(8, NodeOp::SteeringSafePoint), node(9, NodeOp::OptionalCheckpoint),
      node(10, NodeOp::CommitCoarseStep),
  };
  return input;
}

void expect_contract_failure(CompileInput input,
                             std::string const &message_fragment) {
  try {
    static_cast<void>(compile(input));
  } catch (ContractFailure const &error) {
    assert(std::string(error.what()).find(message_fragment) !=
           std::string::npos);
    return;
  }
  assert(false && "expected contract failure");
}

void expect_graph_failure(CompileInput input,
                          std::string const &message_fragment) {
  try {
    static_cast<void>(compile(input));
  } catch (GraphFailure const &error) {
    if (std::string(error.what()).find(message_fragment) == std::string::npos) {
      std::cerr << "expected \"" << message_fragment << "\", got \""
                << error.what() << "\"\n";
      assert(false && "unexpected graph failure message");
    }
    return;
  }
  assert(false && "expected graph failure");
}

// Members of a family that components share through a Field.
struct Species {
  static constexpr char const *name = "species";
};
struct Groups {
  static constexpr char const *name = "groups";
};
struct MemberTag {};
using Member = pyquokka::Quantity<MemberTag>;
template <typename Tag> struct FamilyReads {
  pyquokka::FamilyReadView<Member, Tag> members;
};
struct TwoFamilyReads {
  pyquokka::FamilyReadView<Member, Species> members;
  pyquokka::FamilyReadView<Member, Species> others;
};

template <typename Tag> pyquokka::plugin::Field family_field(char const *id) {
  pyquokka::plugin::Field field(id);
  field.members<Tag>();
  return field;
}

template <typename Views, typename... Bindings>
pyquokka::plugin::Task family_task(Bindings... bindings) {
  using namespace pyquokka::plugin;
  return typed_task("ReadMembers")
      .method_of_lines()
      .scope(Scope::level)
      .template reads<Views>(bindings...)
      .evaluate_rhs([](TaskContext const &, ParameterLookup const &,
                       Views const &) { return 0; })
      .build();
}

Value family_mapping(std::vector<std::pair<std::string, Value>> entries) {
  Value::Array result;
  result.reserve(entries.size());
  for (auto &[name, val] : entries) {
    result.emplace_back(Value::Array{Value(std::move(name)), std::move(val)});
  }
  return Value(std::move(result));
}

Value numbered_family_mapping(int members, double value = 1.0) {
  Value::Array result;
  result.reserve(static_cast<std::size_t>(members));
  for (int i = 0; i < members; ++i) {
    result.emplace_back(
        Value::Array{Value("m" + std::to_string(i)), Value(value)});
  }
  return Value(std::move(result));
}

// Owners size their own Field; readers only read it, as gravity reads the
// partial densities of a hydro operator.
pyquokka::plugin::Plugin family_plugin() {
  using namespace pyquokka::plugin;
  auto const members = family_field<Species>("test.members.cell_average@1");
  auto const others = family_field<Species>("test.others.cell_average@1");
  auto const wrong = family_field<Groups>("test.members.cell_average@1");
  Field vec_members("test.vec_members.cell_average@1");
  vec_members.shape({3}).members<Species>();
  FamilyRealParameter<Species> const weight{"weight", 1.0};
  FamilyRealParameter<Species> const sibling{"sibling", 2.5};
  FamilyRealParameter<Species> const rate{"rate", 1.0};

  Plugin plugin("test.family", "0.1.0");
  plugin.add(Component::operator_component("test:owner"))
      .field(members)
      .task(family_task<FamilyReads<Species>>(
          read_family<Member, Species>(members)))
      .parameter(weight)
      .parameter(sibling);
  plugin.add(Component::operator_component("test:other_owner"))
      .field(others)
      .task(family_task<FamilyReads<Species>>(
          read_family<Member, Species>(others)))
      .parameter(weight);
  plugin.add(Component::operator_component("test:vec_owner"))
      .field(vec_members)
      .task(Task("ReadVecMembers")
                .method_of_lines()
                .scope(Scope::level)
                .reads({vec_members.resource()})
                .uses_family(vec_members, 3, vec_members.resource().wire_name())
                .evaluate_rhs([](OperatorInvocation const &) { return 0; }))
      .parameter(weight);
  plugin.add(Component::operator_component("test:reader"))
      .task(family_task<FamilyReads<Species>>(
          read_family<Member, Species>(members)))
      .parameter(rate);
  plugin.add(Component::operator_component("test:reader_without_list"))
      .task(family_task<FamilyReads<Species>>(
          read_family<Member, Species>(members)));
  plugin.add(Component::operator_component("test:two_field_reader"))
      .task(family_task<TwoFamilyReads>(read_family<Member, Species>(members),
                                        read_family<Member, Species>(others)));
  plugin.add(Component::operator_component("test:wrong_family_reader"))
      .task(family_task<FamilyReads<Groups>>(
          read_family<Member, Groups>(wrong)));
  plugin.add(Component::operator_component("test:untyped_reader"))
      .task(Task("UntypedRead")
                .method_of_lines()
                .scope(Scope::level)
                .reads({members.resource()})
                .evaluate_rhs([](OperatorInvocation const &) { return 0; }));
  plugin.add(Component::operator_component("test:mixed_scalar_vec_reader"))
      .task(Task("ReadScalarAndVec")
                .method_of_lines()
                .scope(Scope::level)
                .reads({members.resource(), vec_members.resource()})
                .uses_family(members, 1, members.resource().wire_name())
                .uses_family(vec_members, 3, vec_members.resource().wire_name())
                .evaluate_rhs([](OperatorInvocation const &) { return 0; }));
  plugin.add(Component::operator_component("test:scalar_on_vec_reader"))
      .task(Task("ReadVecAsScalar")
                .method_of_lines()
                .scope(Scope::level)
                .reads({vec_members.resource()})
                .uses_family(vec_members, 1, vec_members.resource().wire_name())
                .evaluate_rhs([](OperatorInvocation const &) { return 0; }));
  return plugin;
}

ComponentInstance family_instance(std::string const &name,
                                  std::string const &parameter = "",
                                  int members = 0) {
  ComponentInstance instance{
      name, "operator",
      pyquokka::runtime::compiled_components().at("test:" + name).contract,
      {}, nullptr};
  if (!parameter.empty()) {
    instance.supplied_parameters[parameter] = numbered_family_mapping(members);
  }
  return instance;
}

CompileInput family_input(std::vector<ComponentInstance> operators) {
  auto input = local_source_input();
  input.components.erase(input.components.begin());
  input.initial_conditions.clear();
  for (auto &instance : operators) {
    for (auto const &field : instance.contract.fields) {
      input.initial_conditions.emplace(field.semantic_type_id,
                                       "test.initialize");
    }
    input.components.push_back(std::move(instance));
  }
  return input;
}

// A member taken from one view or mapping indexes every other one unchecked, so
// a Task whose family Fields and mappings differ in count, names, order, or
// per-member component count must not compile (ADR 0009).
void verify_family_extents() {
  pyquokka::runtime::register_compiled_plugin(&family_plugin);

  for (int owned = 1; owned <= 4; ++owned) {
    auto const owner = family_instance("owner", "weight", owned);
    for (int listed = 1; listed <= 4; ++listed) {
      auto const reader = family_instance("reader", "rate", listed);
      // Components may be added in either order.
      for (auto const &operators :
           {std::vector{owner, reader}, std::vector{reader, owner}}) {
        auto input = family_input(operators);
        if (listed == owned) {
          static_cast<void>(compile(input));
        } else {
          expect_contract_failure(std::move(input),
                                  "would mix different member sets of species");
        }
      }
      auto const other = family_instance("other_owner", "weight", listed);
      auto two_fields =
          family_input({owner, other, family_instance("two_field_reader")});
      if (listed == owned) {
        static_cast<void>(compile(two_fields));
      } else {
        expect_contract_failure(std::move(two_fields),
                                "would mix different member sets of species");
      }
      // Components that share no Field may size the family differently.
      static_cast<void>(compile(family_input({owner, other})));
    }
    // A reader without a mapping takes the member set from the Field.
    static_cast<void>(compile(
        family_input({owner, family_instance("reader_without_list")})));
  }

  // Member order mismatch between two mappings or across components.
  {
    auto owner_ab = family_instance("owner");
    owner_ab.supplied_parameters["weight"] =
        family_mapping({{"a", Value(1.0)}, {"b", Value(2.0)}});
    auto reader_ba = family_instance("reader");
    reader_ba.supplied_parameters["rate"] =
        family_mapping({{"b", Value(2.0)}, {"a", Value(1.0)}});
    expect_contract_failure(family_input({owner_ab, reader_ba}),
                            "would mix different member sets of species");

    auto mismatched_sibling = owner_ab;
    mismatched_sibling.supplied_parameters["sibling"] =
        family_mapping({{"b", Value(2.5)}, {"a", Value(2.5)}});
    expect_contract_failure(family_input({mismatched_sibling}),
                            "parameters disagree on the members of species");
  }

  // Omitting all per-member parameters of a family is rejected.
  expect_contract_failure(family_input({family_instance("owner")}),
                          "must supply at least one per-member mapping");

  // Duplicate, empty, and non-string member names rejected by C++ compiler.
  {
    auto dup = family_instance("owner");
    dup.supplied_parameters["weight"] =
        family_mapping({{"gas", Value(1.0)}, {"gas", Value(2.0)}});
    expect_contract_failure(family_input({dup}), "duplicate member name");

    auto empty_key = family_instance("owner");
    empty_key.supplied_parameters["weight"] =
        family_mapping({{"", Value(1.0)}});
    expect_contract_failure(family_input({empty_key}),
                            "member names must be non-empty strings");

    auto non_str_key = family_instance("owner");
    non_str_key.supplied_parameters["weight"] =
        Value(Value::Array{Value::Array{Value(1), Value(1.0)}});
    expect_contract_failure(family_input({non_str_key}),
                            "member names must be non-empty strings");
  }

  // Omitted sibling default materializes identically to explicit mapping, and
  // integer literals normalize to double so plan_hash, ResolvedPlan, and
  // SemanticGraph match bit for bit.
  {
    auto omitted = family_instance("owner");
    omitted.supplied_parameters["weight"] =
        family_mapping({{"gas", Value(1)}, {"rock", Value(2.0)}});
    auto explicit_sibling = family_instance("owner");
    explicit_sibling.supplied_parameters["weight"] =
        family_mapping({{"gas", Value(1.0)}, {"rock", Value(2.0)}});
    explicit_sibling.supplied_parameters["sibling"] =
        family_mapping({{"gas", Value(2.5)}, {"rock", Value(2.5)}});
    auto const plan_omitted = compile(family_input({omitted}));
    auto const plan_explicit = compile(family_input({explicit_sibling}));
    assert(plan_omitted.plan_hash() == plan_explicit.plan_hash());
    assert(plan_omitted.resolved_plan.sha256() ==
           plan_explicit.resolved_plan.sha256());
    assert(pyquokka::compiler::canonical_json(
               plan_omitted.semantic_graph.canonical()) ==
           pyquokka::compiler::canonical_json(
               plan_explicit.semantic_graph.canonical()));
  }

  // Steerable family parameter rejected even if mutable_at is set directly.
  {
    auto steerable = family_instance("owner", "weight", 2);
    steerable.contract.parameters.at("weight").mutable_at =
        "AFTER_COARSE_STEP";
    expect_contract_failure(family_input({steerable}), "cannot be steered");
  }

  // Separate member_count vs member_components: 3-vector family Field preserves
  // member_components == 3, components == 3 * N, records metadata on
  // StorageBinding & ResolvedPlan::fields, allows co-binding with a scalar
  // family Field of the same tag, and rejects Q::components mismatch.
  {
    auto const owner = family_instance("owner", "weight", 2);
    auto const vec_owner = family_instance("vec_owner", "weight", 2);
    auto const compiled = compile(family_input(
        {owner, vec_owner, family_instance("mixed_scalar_vec_reader")}));
    bool saw_vec = false;
    for (auto const &storage : compiled.execution_plan.storage) {
      if (storage.semantic_type_id == "test.vec_members.cell_average@1") {
        assert(storage.member_count == 2);
        assert(storage.member_components == 3);
        assert(storage.components == 6);
        assert((storage.member_names == std::vector<std::string>{"m0", "m1"}));
        saw_vec = true;
      }
    }
    assert(saw_vec);

    expect_contract_failure(
        family_input({vec_owner, family_instance("scalar_on_vec_reader")}),
        "with 1 components per member, but its owner declares 3");
  }

  // Duplicate mixed family + non-family read of the same family Field, and an
  // empty-resource wildcard FamilyUseContract, must both be rejected.
  {
    auto const owner = family_instance("owner", "weight", 3);
    auto mixed = family_instance("reader", "rate", 3);
    mixed.contract.tasks[0].reads.push_back(mixed.contract.tasks[0].reads[0]);
    expect_contract_failure(family_input({owner, mixed}),
                            "through a non-family read binding");

    auto wildcard = family_instance("untyped_reader");
    wildcard.contract.tasks[0].family_uses.push_back(
        {"test.members.cell_average@1", "species", 1, ""});
    expect_contract_failure(family_input({owner, wildcard}),
                            "without a bound resource");

    auto extra_use = family_instance("reader", "rate", 3);
    extra_use.contract.tasks[0].family_uses.push_back(
        {"test.members.cell_average@1", "species", 1,
         "test.members.cell_average@1"});
    expect_contract_failure(family_input({owner, extra_use}),
                            "unmatched family use");

    auto mismatched_res = family_instance("untyped_reader");
    mismatched_res.contract.tasks[0].family_uses.push_back(
        {"test.members.cell_average@1", "species", 1, "test.other@1"});
    expect_contract_failure(family_input({owner, mismatched_res}),
                            "mismatched resource");
  }

  // Non-family binding (including untyped Task) on a family Field is rejected,
  // even when N = 1 (scalar collision) or N = 3 (3-vector collision).
  for (int n : {1, 3}) {
    auto const owner_n = family_instance("owner", "weight", n);
    expect_contract_failure(
        family_input({owner_n, family_instance("untyped_reader")}),
        "through a non-family read binding");
  }

  auto const owner = family_instance("owner", "weight", 2);
  expect_contract_failure(
      family_input({owner, family_instance("wrong_family_reader")}),
      "as a family of groups, but its owner declares a family of species");

  auto scalar_owner = owner;
  scalar_owner.contract.fields[0].family.clear();
  scalar_owner.contract.fields[0].member_components = 0;
  scalar_owner.contract.fields[0].components = 1;
  scalar_owner.contract.tasks[0].family_uses.clear();
  expect_contract_failure(
      family_input({scalar_owner, family_instance("reader", "rate", 2)}),
      "uses non-family field test.members.cell_average@1 as a family of "
      "species");

  expect_contract_failure(
      family_input({family_instance("reader", "rate", 2)}),
      "which no component declares");
}

ResolvedNode split_node(TimePoint time, int level) {
  auto result = node(0, NodeOp::ApplySplitSources, level);
  result.time = time;
  result.dt_divisor = level == 0 ? 2 : 4;
  return result;
}

// The heating source, applied around the stages of each level instead of in
// them: Begin, split0, Fill, Advance, split0, split1, FillPatch, Advance,
// split1, Commit, ...
CompileInput split_source_input() {
  auto input = local_source_input();
  input.components[0].contract.tasks[0].integration_form = "split_source";
  auto &nodes = input.integrator_nodes;
  nodes.insert(nodes.begin() + 5, split_node(TimePoint::End, 1));
  nodes.insert(nodes.begin() + 3, split_node(TimePoint::Start, 1));
  nodes.insert(nodes.begin() + 3, split_node(TimePoint::End, 0));
  nodes.insert(nodes.begin() + 1, split_node(TimePoint::Start, 0));
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    nodes[i].index = static_cast<std::int64_t>(i);
  }
  return input;
}

void test_split_sources() {
  auto const compiled = compile(split_source_input());
  auto const &bound = compiled.execution_plan.bound_nodes;
  for (std::size_t const advance : {3, 7}) {
    double const scale = *bound[advance].dt_scale;
    std::size_t const before = advance - 2;
    std::size_t const after = advance + 1;
    assert(bound[advance].op == NodeOp::Advance);
    // The source acts beside the stages and never inside them as well.
    assert(bound[advance].invocations.empty());
    for (std::size_t const at : {before, after}) {
      assert(bound[at].op == NodeOp::ApplySplitSources);
      assert(bound[at].level == bound[advance].level);
      assert(bound[at].dt_scale == 0.5 * scale);
      assert(bound[at].invocations.size() == 1);
      assert(bound[at].invocations[0].task_id == "LocalHeating");
      assert(bound[at].invocations[0].source_contributions.size() == 1);
    }
    assert(bound[before].time_offset == 0.0);
    assert(bound[after].time_offset == 1.0);
  }
  assert(compiled.plan_hash() != compile(local_source_input()).plan_hash());

  auto reject = [](auto const &change, std::string const &message) {
    auto input = split_source_input();
    change(input.integrator_nodes);
    expect_graph_failure(std::move(input), message);
  };
  using Nodes = std::vector<ResolvedNode>;
  std::string const halves = "must apply split sources for half a step";
  // An integrator that does not know about split sources would drop them.
  auto ignored = split_source_input();
  ignored.integrator_nodes = local_source_input().integrator_nodes;
  expect_graph_failure(std::move(ignored), halves);
  for (int const at : {1, 4, 5, 8}) {
    reject([&](Nodes &nodes) { nodes.erase(nodes.begin() + at); },
           at == 1 || at == 5 ? halves : "split sources");
    reject([&](Nodes &nodes) { nodes[at].dt_divisor = 1; }, halves);
    reject([&](Nodes &nodes) { nodes[at].dt_divisor.reset(); },
           at == 1 || at == 5 ? "outside a level's step" : halves);
    reject([&](Nodes &nodes) { nodes[at].time.reset(); },
           at == 1 || at == 5 ? "outside a level's step" : halves);
    reject([&](Nodes &nodes) { nodes[at].level = 1 - *nodes[at].level; },
           at == 1 ? halves : "split sources");
  }
  reject([](Nodes &nodes) { nodes.insert(nodes.begin() + 1, nodes[1]); },
         "outside a level's step");
  reject([](Nodes &nodes) { nodes.insert(nodes.begin() + 9, nodes[1]); },
         "without a following advance");
  // Regridding or a zero divisor between Start and Advance must be rejected.
  reject(
      [](Nodes &nodes) {
        nodes.insert(nodes.begin() + 2, node(99, NodeOp::MaybeRegrid, 0));
      },
      "without intervening regrids");
  reject([](Nodes &nodes) { nodes[1].dt_divisor = 0; },
         "outside a level's step");
  // Ghosts filled before the first half step are stale.
  reject([](Nodes &nodes) { std::swap(nodes[1], nodes[2]); },
         "Advance on level 0 requires GhostsValid(level=0)");
  // Without a split source the schedule may not claim to apply one.
  auto unused = split_source_input();
  unused.components[0].contract.tasks[0].integration_form = "method_of_lines";
  expect_graph_failure(std::move(unused), "outside a level's step");

  auto flux = split_source_input();
  auto &task = flux.components[0].contract.tasks[0];
  task.flux_contributions = std::move(task.source_contributions);
  task.source_contributions.clear();
  expect_contract_failure(std::move(flux), "no transport flux");
  auto idle = split_source_input();
  idle.components[0].contract.tasks[0].source_contributions.clear();
  expect_contract_failure(std::move(idle), "contributes local sources");
}

// The heating source on three levels that share one timestep.
CompileInput lockstep_input(bool split) {
  auto input = local_source_input();
  int const finest = input.mesh.max_level = 2;
  input.mesh.subcycling = false;
  auto &nodes = input.integrator_nodes;
  nodes.clear();
  auto add = [&](NodeOp op, int level) {
    nodes.push_back(node(static_cast<std::int64_t>(nodes.size()), op, level));
    if (op == NodeOp::Advance) {
      nodes.back().dt_divisor = 1;
    }
  };
  auto half_step = [&](TimePoint time) {
    for (int level = 0; split && level <= finest; ++level) {
      add(NodeOp::ApplySplitSources, level);
      nodes.back().time = time;
      nodes.back().dt_divisor = 2;
    }
  };
  add(NodeOp::BeginCoarseStep, 0);
  add(NodeOp::MaybeRegrid, 0);
  add(NodeOp::SelectTimestep, 0);
  half_step(TimePoint::Start);
  for (int level = 0; level <= finest; ++level) {
    if (level < finest) {
      add(NodeOp::ZeroFluxRegister, level);
    }
    add(level == 0 ? NodeOp::FillGhosts : NodeOp::FillPatch, level);
    add(NodeOp::Advance, level);
  }
  for (int level = finest - 1; level >= 0; --level) {
    add(NodeOp::CommitFineSubstep, level + 1);
    add(NodeOp::Reflux, level);
    add(NodeOp::AverageDown, level);
  }
  half_step(TimePoint::End);
  for (int level = finest - 1; split && level >= 0; --level) {
    add(NodeOp::AverageDown, level);
  }
  for (auto op : {NodeOp::Diagnostics, NodeOp::SteeringSafePoint,
                  NodeOp::OptionalCheckpoint, NodeOp::CommitCoarseStep}) {
    add(op, 0);
  }
  if (split) {
    input.components[0].contract.tasks[0].integration_form = "split_source";
  }
  return input;
}

void test_lockstep_shape() {
  auto rejected = [](CompileInput input) {
    try {
      (void)compile(std::move(input));
    } catch (GraphFailure const &) {
      return true;
    }
    return false;
  };
  for (bool const split : {false, true}) {
    auto const compiled = compile(lockstep_input(split));
    int kicks = 0;
    for (auto const &bound : compiled.execution_plan.bound_nodes) {
      if (bound.op == NodeOp::Advance) {
        assert(bound.dt_scale == 1.0);
      }
      if (bound.op == NodeOp::ApplySplitSources) {
        ++kicks;
        assert(bound.dt_scale == 0.5);
        // Only the second half leaves covered coarse cells stale.
        assert(bound.establishes_predicates.size() ==
               (bound.time_offset == 1.0 && bound.level > 0 ? 1u : 0u));
      }
    }
    assert(kicks == (split ? 6 : 0));

    // Losing, repeating, delaying or moving any one operation is an error.
    auto const count = lockstep_input(split).integrator_nodes.size();
    for (std::size_t at = 0; at < count; ++at) {
      auto const offset = static_cast<std::ptrdiff_t>(at);
      auto input = lockstep_input(split);
      auto &nodes = input.integrator_nodes;
      nodes.erase(nodes.begin() + offset);
      assert(rejected(std::move(input)));
      input = lockstep_input(split);
      auto const copy = input.integrator_nodes[at];
      input.integrator_nodes.insert(input.integrator_nodes.begin() + offset,
                                    copy);
      assert(rejected(std::move(input)));
      if (at + 1 < count) {
        input = lockstep_input(split);
        std::swap(input.integrator_nodes[at], input.integrator_nodes[at + 1]);
        assert(rejected(std::move(input)));
      }
      auto const op = copy.op;
      if (op == NodeOp::Advance || op == NodeOp::ApplySplitSources) {
        input = lockstep_input(split);
        *input.integrator_nodes[at].dt_divisor *= 2;
        assert(rejected(std::move(input)));
      }
      if (op == NodeOp::ApplySplitSources) {
        input = lockstep_input(split);
        auto &time = input.integrator_nodes[at].time;
        time = time == TimePoint::Start ? TimePoint::End : TimePoint::Start;
        assert(rejected(std::move(input)));
      }
    }

    // The schedule must be the one the case asked for.
    auto wrong = lockstep_input(split);
    wrong.mesh.subcycling = true;
    assert(rejected(std::move(wrong)));
  }
  auto subcycled = local_source_input();
  subcycled.mesh.subcycling = false;
  expect_graph_failure(std::move(subcycled), "invalid lockstep structure");
  // An integrator that ignores split sources, and one that invents them.
  auto ignored = lockstep_input(true);
  ignored.integrator_nodes = lockstep_input(false).integrator_nodes;
  assert(rejected(std::move(ignored)));
  auto invented = lockstep_input(false);
  invented.integrator_nodes = lockstep_input(true).integrator_nodes;
  assert(rejected(std::move(invented)));
}

} // namespace

int main() {
  verify_family_extents();

  auto valid = local_source_input();
  auto compiled = compile(valid);
  auto const &invocation =
      compiled.execution_plan.bound_nodes[2].invocations[0];
  assert(invocation.creates.empty());
  assert(invocation.flux_contributions.empty());
  assert(invocation.source_contributions.size() == 1);
  assert(invocation.source_contributions[0].bundle == "cell_source");
  assert(invocation.reads[0].ghost_cells == 0);
  for (auto const &resolved : compiled.resolved_plan.nodes) {
    assert(resolved.op != NodeOp::ZeroFluxRegister);
    assert(resolved.op != NodeOp::Reflux);
  }

  auto non_mol = local_source_input();
  non_mol.components[0].contract.tasks[0].integration_form.clear();
  expect_contract_failure(std::move(non_mol),
                          "must declare method-of-lines integration");

  test_split_sources();
  test_lockstep_shape();

  auto parameterized = local_source_input();
  auto &parameterized_instance = parameterized.components[0];
  auto &parameterized_contract = parameterized_instance.contract;
  parameterized_contract.parameters.emplace(
      "field", ParameterPolicy{"semantic_type", field_id, std::nullopt});
  parameterized_contract.provides.back() = "effect:physical_source:$field";
  parameterized_contract.source_contribute_authority[0] = "source:$field";
  parameterized_contract.tasks[0].reads[0] = "$field";
  parameterized_contract.tasks[0].source_contributions[0] = "source:$field";
  auto parameterized_compiled = compile(parameterized);
  auto const &parameterized_invocation =
      parameterized_compiled.execution_plan.bound_nodes[2].invocations[0];
  assert(parameterized_invocation.source_contributions[0].semantic_type_id ==
         field_id);

  auto nonlocal = local_source_input();
  nonlocal.components[0].contract.tasks[0].footprint_lower = -1;
  nonlocal.components[0].contract.tasks[0].footprint_upper = 1;
  expect_contract_failure(std::move(nonlocal), "zero-width spatial footprint");

  auto unauthorized = local_source_input();
  unauthorized.components[0].contract.provides.pop_back();
  expect_contract_failure(std::move(unauthorized), "physical-source authority");

  auto mixed = local_source_input();
  auto &mixed_contract = mixed.components[0].contract;
  mixed_contract.provides.push_back(std::string("flux:") + field_id);
  mixed_contract.flux_contribute_authority.push_back(std::string("flux:") +
                                                     field_id);
  mixed_contract.tasks[0].flux_contributions.push_back(std::string("flux:") +
                                                       field_id);
  expect_contract_failure(std::move(mixed),
                          "both a transport flux and local source");

  auto flux_without_reflux = local_source_input();
  auto &flux_contract = flux_without_reflux.components[0].contract;
  flux_contract.provides.back() = std::string("flux:") + field_id;
  flux_contract.source_contribute_authority.clear();
  flux_contract.flux_contribute_authority.push_back(std::string("flux:") +
                                                    field_id);
  flux_contract.tasks[0].source_contributions.clear();
  flux_contract.tasks[0].flux_contributions.push_back(std::string("flux:") +
                                                      field_id);
  expect_graph_failure(std::move(flux_without_reflux),
                       "omits required node ZeroFluxRegister");

  auto creates = local_source_input();
  creates.components[0].contract.tasks[0].creates.push_back(
      "next:test.conserved.cell_average@1");
  creates.components[0].contract.create_authority.push_back(
      "next:test.conserved.cell_average@1");
  expect_contract_failure(std::move(creates), "cannot create next state");

  auto two_level_flux_input = [&] {
    auto input = local_source_input();
    input.mesh.max_level = 2;
    auto &contract = input.components[0].contract;
    contract.provides.back() = std::string("flux:") + field_id;
    contract.source_contribute_authority.clear();
    contract.flux_contribute_authority.push_back(std::string("flux:") +
                                                 field_id);
    contract.tasks[0].source_contributions.clear();
    contract.tasks[0].flux_contributions.push_back(std::string("flux:") +
                                                   field_id);
    input.integrator_nodes = {
        node(0, NodeOp::BeginCoarseStep),
        node(1, NodeOp::ZeroFluxRegister, 0),
        node(2, NodeOp::FillGhosts, 0),
        node(3, NodeOp::Advance, 0),
        node(4, NodeOp::ZeroFluxRegister, 1),
        node(5, NodeOp::FillPatch, 1),
        node(6, NodeOp::Advance, 1),
        node(7, NodeOp::FillPatch, 2),
        node(8, NodeOp::Advance, 2),
        node(9, NodeOp::CommitFineSubstep, 2),
        node(10, NodeOp::Reflux, 1),
        node(11, NodeOp::AverageDown, 1),
        node(12, NodeOp::CommitFineSubstep, 1),
        node(13, NodeOp::Reflux, 0),
        node(14, NodeOp::AverageDown, 0),
        node(15, NodeOp::Diagnostics),
        node(16, NodeOp::SteeringSafePoint),
        node(17, NodeOp::OptionalCheckpoint),
        node(18, NodeOp::CommitCoarseStep),
    };
    return input;
  };
  static_cast<void>(compile(two_level_flux_input()));

  auto nested = two_level_flux_input();
  auto &body = nested.integrator_nodes;
  body[8].dt_divisor = 4;
  body.insert(body.begin() + 13, node(0, NodeOp::EndSubcycle, 1));
  body.insert(body.begin() + 10, node(0, NodeOp::EndSubcycle, 2));
  body.insert(body.begin() + 7, node(0, NodeOp::BeginSubcycle, 2))->repeat_count = 2;
  body.insert(body.begin() + 4, node(0, NodeOp::MaybeRegrid, 1));
  body.insert(body.begin() + 4, node(0, NodeOp::BeginSubcycle, 1))->repeat_count = 2;
  body.insert(body.begin() + 1, node(0, NodeOp::MaybeRegrid));
  for (std::size_t i = 0; i < body.size(); ++i) {
    body[i].index = static_cast<std::int64_t>(i);
  }
  auto structured = compile(nested);
  assert(structured.execution_plan.bound_nodes[5].repeat_count == 2);
  auto changed = structured.execution_plan;
  changed.bound_nodes[5].repeat_count = 3;
  assert(changed.sha256() != structured.plan_hash());
  for (int count : {-1, 0, 1, 3, 1000000}) {
    auto invalid = nested;
    invalid.integrator_nodes[5].repeat_count = count;
    expect_graph_failure(std::move(invalid), "repeat count");
  }
  auto crossed = nested;
  crossed.integrator_nodes[14].level = 1;
  expect_graph_failure(std::move(crossed), "expected EndSubcycle");
  auto bad_scale = nested;
  bad_scale.integrator_nodes[12].dt_divisor = 2;
  expect_graph_failure(std::move(bad_scale), "subcycle depth");
  auto control_in_loop = nested;
  control_in_loop.integrator_nodes[13] = node(13, NodeOp::Diagnostics);
  expect_graph_failure(std::move(control_in_loop), "expected CommitFineSubstep");

  auto late_coarse_average_down = two_level_flux_input();
  std::swap(late_coarse_average_down.integrator_nodes[14],
            late_coarse_average_down.integrator_nodes[15]);
  expect_graph_failure(std::move(late_coarse_average_down),
                       "Diagnostics forbids AverageDownPending(level=0)");

  auto average_down_before_reflux = two_level_flux_input();
  std::swap(average_down_before_reflux.integrator_nodes[13],
            average_down_before_reflux.integrator_nodes[14]);
  expect_graph_failure(std::move(average_down_before_reflux),
                       "AverageDown on level 0 forbids FluxDebtLive(level=0)");

  auto missing_level_in_schedule = local_source_input();
  missing_level_in_schedule.mesh.max_level = 2;
  expect_graph_failure(std::move(missing_level_in_schedule),
                       "does not match configured mesh max_level");

  auto duplicate_diagnostics = local_source_input();
  duplicate_diagnostics.integrator_nodes.insert(
      duplicate_diagnostics.integrator_nodes.begin() + 8,
      node(11, NodeOp::Diagnostics));
  expect_graph_failure(std::move(duplicate_diagnostics),
                       "control nodes must order");

  // A Field may be interpolated relative to a carrier of the same component,
  // with one coefficient per carrier component from a fixed parameter.
  auto carried_input = [&] {
    auto input = local_source_input();
    auto &contract = input.components[0].contract;
    auto semantic = contract.semantic_types[0];
    semantic.id = "test.energy@1";
    contract.semantic_types.push_back(semantic);
    auto energy = contract.fields[0];
    energy.semantic_type_id = semantic.id;
    energy.interpolation_carrier = field_id;
    energy.interpolation_coefficient = "offset";
    contract.fields.push_back(energy);
    contract.owns.push_back(semantic.id);
    contract.provides.push_back("field:" + semantic.id);
    contract.parameters["offset"] = {"real", Value(-5.0), std::nullopt, ""};
    input.initial_conditions.emplace(semantic.id, "test.initialize");
    return input;
  };
  {
    auto const plan = compile(carried_input());
    int related = 0;
    for (auto const &item : plan.execution_plan.storage) {
      if (item.semantic_type_id == "test.energy@1") {
        ++related;
        assert(item.interpolation_carrier == field_id);
        assert(item.interpolation_coefficients == std::vector<double>{-5.0});
      } else {
        assert(item.interpolation_carrier.empty());
      }
    }
    assert(related == 1);
  }
  auto missing_carrier = carried_input();
  missing_carrier.components[0].contract.fields[1].interpolation_carrier =
      "test.absent@1";
  expect_contract_failure(std::move(missing_carrier),
                          "the component does not declare that field");
  auto self_carrier = carried_input();
  self_carrier.components[0].contract.fields[1].interpolation_carrier =
      "test.energy@1";
  expect_contract_failure(std::move(self_carrier),
                          "the carrier interpolated as it is");
  auto missing_coefficient = carried_input();
  missing_coefficient.components[0].contract.parameters.clear();
  expect_contract_failure(std::move(missing_coefficient),
                          "no parameter offset");
  auto steerable = carried_input();
  steerable.components[0].contract.parameters["offset"].mutable_at =
      "AFTER_COARSE_STEP";
  expect_contract_failure(std::move(steerable), "is steerable");
  auto wrong_count = carried_input();
  wrong_count.components[0].contract.parameters["offset"] = {
      "real_vector", Value(Value::Array{Value(1.0), Value(2.0)}), std::nullopt,
      ""};
  expect_contract_failure(std::move(wrong_count),
                          "has 2 values for 1 carrier components");
  auto empty_carrier_with_coeff = carried_input();
  empty_carrier_with_coeff.components[0]
      .contract.fields[1]
      .interpolation_carrier.clear();
  expect_contract_failure(std::move(empty_carrier_with_coeff),
                          "without a carrier field");
  auto int_coeff = carried_input();
  int_coeff.components[0].contract.parameters["offset"] = {
      "int", Value(std::int64_t{-5}), std::nullopt};
  expect_contract_failure(std::move(int_coeff),
                          "must have real");
  auto kind_mismatch = carried_input();
  kind_mismatch.components[0].contract.parameters["offset"] = {
      "real_vector", Value(Value::Array{Value(1.0), Value(2.0)}), std::nullopt};
  kind_mismatch.components[0].supplied_parameters["offset"] = Value(1.0);
  expect_contract_failure(std::move(kind_mismatch),
                          "does not match declared kind real_vector");
  auto nonfinite_coeff = carried_input();
  nonfinite_coeff.components[0].supplied_parameters["offset"] =
      Value(std::numeric_limits<double>::quiet_NaN());
  expect_contract_failure(std::move(nonfinite_coeff),
                          "does not match declared kind real");
  auto chained_carrier = carried_input();
  {
    auto &contract = chained_carrier.components[0].contract;
    auto third_sem = contract.semantic_types[0];
    third_sem.id = "test.third@1";
    contract.semantic_types.push_back(third_sem);
    auto third = contract.fields[0];
    third.semantic_type_id = third_sem.id;
    third.interpolation_carrier = "test.energy@1";
    third.interpolation_coefficient = "offset";
    contract.fields.push_back(third);
    contract.owns.push_back(third_sem.id);
    contract.provides.push_back("field:" + third_sem.id);
    chained_carrier.initial_conditions.emplace(third_sem.id, "test.initialize");
  }
  expect_contract_failure(std::move(chained_carrier),
                          "the carrier interpolated as it is");
  auto zero_carrier = carried_input();
  zero_carrier.components[0].contract.fields[0].components = 0;
  zero_carrier.components[0].contract.parameters["offset"] = {
      "real_vector", Value(Value::Array{}), std::nullopt};
  expect_contract_failure(std::move(zero_carrier),
                          "positive component count");
  {
    auto vector_carrier = carried_input();
    vector_carrier.components[0].contract.fields[0].components = 3;
    vector_carrier.components[0].contract.fields[0].spatial_vector = true;
    vector_carrier.components[0].contract.semantic_types[0].shape = {3};
    vector_carrier.components[0].contract.parameters["offset"] = {
        "real_vector",
        Value(Value::Array{Value(1.0), Value(2.0), Value(3.0)}),
        std::nullopt,
        ""};
    expect_contract_failure(std::move(vector_carrier),
                            "the carrier cannot be a spatial_vector");
  }

  // A physical boundary needs to know which components are a vector, and an
  // outflow side needs the momentum.
  using pyquokka::compiler::BoundaryKind;
  auto bounded = local_source_input();
  bounded.components[0].contract.fields[0].components = 3;
  bounded.components[0].contract.semantic_types[0].shape = {3};
  bounded.mesh.periodic[0] = 0;
  bounded.mesh.boundaries.assign(
      PYQUOKKA_SPACEDIM, {BoundaryKind::periodic, BoundaryKind::periodic});
  bounded.mesh.boundaries[0] = {BoundaryKind::reflecting,
                                BoundaryKind::reflecting};
  expect_contract_failure(bounded, "neither a spatial_vector nor");
  bounded.components[0].contract.fields[0].spatial_vector = true;
  {
    auto const storage = compile(bounded).execution_plan.storage;
    assert(storage[0].reflects_as_vector && !storage[0].decides_outflow);
  }
  {
    auto bad_vector_width = bounded;
    bad_vector_width.components[0].contract.fields[0].components = 2;
    bad_vector_width.components[0].contract.semantic_types[0].shape = {2};
    expect_contract_failure(std::move(bad_vector_width),
                            "must have 3 components, got 2");
  }
  {
    // spatial_vector invariants are checked even on all-periodic meshes, and
    // explicit all-periodic mesh.boundaries normalizes to empty in the plan.
    auto periodic_bad_vec = local_source_input();
    periodic_bad_vec.components[0].contract.fields[0].components = 2;
    periodic_bad_vec.components[0].contract.fields[0].spatial_vector = true;
    periodic_bad_vec.components[0].contract.semantic_types[0].shape = {2};
    expect_contract_failure(std::move(periodic_bad_vec),
                            "must have 3 components, got 2");

    auto explicit_periodic = local_source_input();
    explicit_periodic.mesh.boundaries.assign(
        PYQUOKKA_SPACEDIM, {BoundaryKind::periodic, BoundaryKind::periodic});
    auto const plan_default = compile(local_source_input());
    auto const plan_explicit = compile(explicit_periodic);
    assert(plan_explicit.execution_plan.mesh.boundaries.empty());
    assert(plan_explicit.plan_hash() == plan_default.plan_hash());
  }
  {
    auto vec_owner = family_instance("vec_owner", "weight", 2);
    vec_owner.contract.fields[0].spatial_vector = true;
    auto family_vector_bounded = family_input({vec_owner});
    family_vector_bounded.mesh.periodic[0] = 0;
    family_vector_bounded.mesh.boundaries.assign(
        PYQUOKKA_SPACEDIM, {BoundaryKind::periodic, BoundaryKind::periodic});
    family_vector_bounded.mesh.boundaries[0] = {BoundaryKind::reflecting,
                                                BoundaryKind::reflecting};
    expect_contract_failure(std::move(family_vector_bounded),
                            "cannot be both a family and a spatial_vector");
  }
  bounded.mesh.boundaries[0][1] = BoundaryKind::outflow;
  expect_contract_failure(bounded, "this simulation has 0 and 1");
  bounded.components[0].contract.semantic_types[0].dimensions =
      pyquokka::DimensionSpec::momentum_density();
  expect_contract_failure(bounded, "this simulation has 1 and 0");
  {
    auto &contract = bounded.components[0].contract;
    auto semantic = contract.semantic_types[0];
    semantic.id = "test.mass@1";
    semantic.shape = {};
    semantic.dimensions = pyquokka::DimensionSpec::mass_density();
    contract.semantic_types.push_back(semantic);
    auto mass = contract.fields[0];
    mass.semantic_type_id = semantic.id;
    mass.components = 1;
    mass.spatial_vector = false;
    contract.fields.push_back(mass);
    contract.owns.push_back(semantic.id);
    contract.provides.push_back("field:" + semantic.id);
    bounded.initial_conditions.emplace(semantic.id, "test.initialize");
    int marked = 0;
    for (auto const &item : compile(bounded).execution_plan.storage) {
      bool const is_mass = item.semantic_type_id == semantic.id;
      assert(item.blocks_inflow == is_mass && item.decides_outflow == !is_mass);
      ++marked;
    }
    assert(marked == 2);
  }
  auto missing_boundary = local_source_input();
  missing_boundary.mesh.periodic[0] = 0;
  expect_contract_failure(std::move(missing_boundary),
                          "axis 0 is not periodic and needs");

  // Structured metadata negative contract tests:
  auto none_evolution = local_source_input();
  none_evolution.components[0].contract.semantic_types[0].evolution =
      pyquokka::Evolution::none;
  none_evolution.components[0].contract.fields[0].evolution =
      pyquokka::Evolution::none;
  expect_contract_failure(std::move(none_evolution),
                          "must declare a non-none evolution policy");

  auto schema_descriptor_mismatch = local_source_input();
  schema_descriptor_mismatch.components[0].contract.fields[0].evolution =
      pyquokka::Evolution::carried;
  expect_contract_failure(std::move(schema_descriptor_mismatch),
                          "field schema disagrees with semantic descriptor");

  auto incompatible_dimensions = local_source_input();
  auto bad_desc = incompatible_dimensions.components[0].contract.semantic_types[0];
  bad_desc.dimensions = pyquokka::DimensionSpec::energy_density();
  incompatible_dimensions.components[1].contract.semantic_types.push_back(
      bad_desc);
  expect_contract_failure(std::move(incompatible_dimensions),
                          "incompatible descriptors registered");

  auto incompatible_measure = local_source_input();
  auto comoving_desc =
      incompatible_measure.components[0].contract.semantic_types[0];
  comoving_desc.measure = pyquokka::Measure::comoving;
  incompatible_measure.components[1].contract.semantic_types.push_back(
      comoving_desc);
  expect_contract_failure(std::move(incompatible_measure),
                          "incompatible descriptors registered");

  auto incompatible_frame = local_source_input();
  auto particle_desc =
      incompatible_frame.components[0].contract.semantic_types[0];
  particle_desc.frame = pyquokka::Frame::particle;
  incompatible_frame.components[1].contract.semantic_types.push_back(
      particle_desc);
  expect_contract_failure(std::move(incompatible_frame),
                          "incompatible descriptors registered");

  auto unsupported_face_layout = local_source_input();
  unsupported_face_layout.components[0].contract.semantic_types[0].layout =
      pyquokka::Layout::face_vector;
  unsupported_face_layout.components[0].contract.fields[0].layout =
      pyquokka::Layout::face_vector;
  expect_contract_failure(std::move(unsupported_face_layout),
                          "checkpointed float64 cell fields only");

  auto unsupported_amr_policy = local_source_input();
  unsupported_amr_policy.components[0].contract.fields[0].amr_policy =
      pyquokka::AmrPolicy::divergence_preserving;
  expect_contract_failure(std::move(unsupported_amr_policy),
                          "does not implement field policy");

  // Per-resource, per-axis stencil validation and storage derivation:
  {
    auto input = local_source_input();
    auto &contract = input.components[0].contract;
    constexpr char second_field_id[] = "test.second.cell_average@1";
    auto second_desc = contract.semantic_types[0];
    second_desc.id = second_field_id;
    auto second_field = contract.fields[0];
    second_field.semantic_type_id = second_field_id;
    contract.semantic_types.push_back(second_desc);
    contract.fields.push_back(second_field);
    contract.owns.push_back(second_field_id);
    contract.provides.push_back(std::string("field:") + second_field_id);
    contract.provides[1] = std::string("flux:") + field_id;
    contract.source_contribute_authority.clear();
    contract.flux_contribute_authority.push_back(std::string("flux:") +
                                                 field_id);
    contract.tasks[0].source_contributions.clear();
    contract.tasks[0].flux_contributions.push_back(std::string("flux:") +
                                                   field_id);
    contract.tasks[0].reads.push_back(second_field_id);
#if PYQUOKKA_SPACEDIM == 1
    auto const field_stencil = pyquokka::Stencil::cells({{-2, 2}});
#else
    auto const field_stencil = pyquokka::Stencil::cells({{-2, 2}, {-1, 1}});
#endif
    contract.tasks[0].read_stencils = {
        {field_id, field_stencil},
        {second_field_id, pyquokka::Stencil::zero()},
    };
    input.initial_conditions.emplace(second_field_id, "test.initialize");
    input.mesh.max_level = 0;
    input.integrator_nodes = {
        node(0, NodeOp::BeginCoarseStep),
        node(1, NodeOp::FillGhosts),
        node(2, NodeOp::Advance),
        node(3, NodeOp::Diagnostics),
        node(4, NodeOp::SteeringSafePoint),
        node(5, NodeOp::OptionalCheckpoint),
        node(6, NodeOp::CommitCoarseStep),
    };
    auto compiled_stencils = compile(input);
    auto find_storage = [&](std::string const &id) -> StorageBinding const & {
      for (auto const &s : compiled_stencils.execution_plan.storage) {
        if (s.semantic_type_id == id) {
          return s;
        }
      }
      assert(false && "missing storage binding");
      return compiled_stencils.execution_plan.storage[0];
    };
    auto const &primary_storage = find_storage(field_id);
    auto const &secondary_storage = find_storage(second_field_id);
    assert(primary_storage.ghost_cells == 2);
    assert(secondary_storage.ghost_cells == 0);
#if PYQUOKKA_SPACEDIM == 1
    assert((primary_storage.ghost_axes == std::vector<int>{2}));
    assert((secondary_storage.ghost_axes == std::vector<int>{0}));
#else
    assert((primary_storage.ghost_axes == std::vector<int>{2, 1}));
    assert((secondary_storage.ghost_axes == std::vector<int>{0, 0}));
#endif
    auto const &adv_inv =
        compiled_stencils.execution_plan.bound_nodes[2].invocations[0];
    assert(adv_inv.reads[0].ghost_axes == primary_storage.ghost_axes);
    assert(adv_inv.reads[1].ghost_axes == secondary_storage.ghost_axes);
  }

  auto invalid_stencil_range = local_source_input();
  invalid_stencil_range.components[0].contract.tasks[0].read_stencils = {
      {field_id, pyquokka::Stencil::cells({{1, -1}})}};
  expect_contract_failure(std::move(invalid_stencil_range),
                          "invalid stencil range");

  auto inactive_axis_stencil = local_source_input();
  inactive_axis_stencil.components[0].contract.tasks[0].read_stencils = {
      {field_id, pyquokka::Stencil::cells({{0, 0}, {0, 0}, {-1, 1}})}};
  expect_contract_failure(std::move(inactive_axis_stencil),
                          "stencil on an inactive axis");

  auto nonzero_source_stencil = local_source_input();
  nonzero_source_stencil.components[0].contract.tasks[0].read_stencils = {
      {field_id, pyquokka::Stencil::cells({{-1, 1}})}};
  expect_contract_failure(std::move(nonzero_source_stencil),
                          "zero-width spatial footprint");

  // Plan-visible lifecycle predicate tests:
  {
    auto const &bound = compiled.execution_plan.bound_nodes;
    assert((bound[1].establishes_predicates ==
            std::vector<std::string>{"GhostsValid(level=0)"}));
    assert((bound[2].requires_predicates ==
            std::vector<std::string>{"GhostsValid(level=0)"}));
    assert((bound[2].establishes_predicates ==
            std::vector<std::string>{"CandidateValidated(level=0)"}));
    assert((bound[3].requires_predicates ==
            std::vector<std::string>{"CandidateValidated(level=0)"}));
    assert((bound[3].establishes_predicates ==
            std::vector<std::string>{"GhostsValid(level=1)"}));
    assert((bound[2].invalidates_predicates ==
            std::vector<std::string>{"GhostsValid(level=0)"}));
    assert((bound[7].requires_predicates ==
            std::vector<std::string>{"CandidateValidated(level=0)"}));
    assert((bound[7].forbids_predicates ==
            std::vector<std::string>{"CandidateValidated(level=1)",
                                     "FluxDebtLive(level=0)",
                                     "AverageDownPending(level=0)"}));
    // The resolved graph and the Execution Plan record the same facts.
    auto const &resolved = compiled.resolved_plan.nodes;
    for (std::size_t i = 0; i < bound.size(); ++i) {
      assert(resolved[i].requires_predicates == bound[i].requires_predicates);
      assert(resolved[i].forbids_predicates == bound[i].forbids_predicates);
      assert(resolved[i].establishes_predicates ==
             bound[i].establishes_predicates);
      assert(resolved[i].invalidates_predicates ==
             bound[i].invalidates_predicates);
    }
  }

  auto advance_without_ghosts = local_source_input();
  advance_without_ghosts.integrator_nodes.erase(
      advance_without_ghosts.integrator_nodes.begin() + 1);
  expect_graph_failure(std::move(advance_without_ghosts),
                       "Advance on level 0 requires GhostsValid(level=0)");

  auto regrid_invalidates_ghosts = local_source_input();
  regrid_invalidates_ghosts.integrator_nodes.insert(
      regrid_invalidates_ghosts.integrator_nodes.begin() + 2,
      node(2, NodeOp::MaybeRegrid, 0));
  expect_graph_failure(std::move(regrid_invalidates_ghosts),
                       "Advance on level 0 requires GhostsValid(level=0)");

  auto fill_patch_before_coarse_advance = local_source_input();
  std::swap(fill_patch_before_coarse_advance.integrator_nodes[2],
            fill_patch_before_coarse_advance.integrator_nodes[3]);
  expect_graph_failure(std::move(fill_patch_before_coarse_advance),
                       "FillPatch on level 1 requires CandidateValidated(level=0)");

  auto commit_without_advance = local_source_input();
  commit_without_advance.integrator_nodes.insert(
      commit_without_advance.integrator_nodes.begin() + 6,
      node(6, NodeOp::CommitFineSubstep, 1));
  expect_graph_failure(std::move(commit_without_advance),
                       "CommitFineSubstep on level 1 requires CandidateValidated");
}
