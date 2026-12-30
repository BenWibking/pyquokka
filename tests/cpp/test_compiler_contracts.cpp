#include "graph.hpp"

#include <pyquokka/generated/build_identity.hpp>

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

} // namespace

int main() {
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
    contract.parameters["offset"] = {"real", Value(-5.0), std::nullopt};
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
      "real_vector", Value(Value::Array{Value(1.0), Value(2.0)}), std::nullopt};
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
