// ABOUTME: Orchestrates the native graph compiler pipeline from contracts to plan.
// ABOUTME: Delegates validation, schedule checking, lowering, and canonicalization.
#include "compiler_internal.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace pyquokka::compiler {

CompiledPlan compile(CompileInput const &unresolved) {
  auto input = unresolved;
  for (auto &instance : input.components) {
    detail::resolve_families(instance);
    detail::resolve_interpolation(instance);
  }
  auto const validated = detail::validate_contracts(input);
  if (std::all_of(input.mesh.periodic.begin(), input.mesh.periodic.end(),
                  [](int p) { return p != 0; })) {
    input.mesh.boundaries.clear();
  }
  auto storage =
      detail::plan_storage(input.components, validated.fields, input.dimension);
  detail::plan_boundaries(storage, validated, input.mesh);
  detail::validate_schedule(input.integrator_nodes, input.components,
                            input.mesh);
  // The plan records the lifecycle facts that were just enforced.
  auto nodes = input.integrator_nodes;
  detail::record_lifecycle_facts(nodes, input.components, input.mesh);

  Value::Array semantic_components;
  std::vector<Value::Object> component_records;
  std::vector<RuntimeParameterBinding> runtime_parameters;
  for (auto const &instance : input.components) {
    Value::Object parameters;
    for (auto const &[name, policy] : instance.contract.parameters) {
      parameters[name] = policy.default_value;
    }
    for (auto const &[name, value] : instance.supplied_parameters) {
      parameters[name] = value;
    }
    for (auto const &[name, policy] : instance.contract.parameters) {
      auto const value = detail::parameter_value(instance, name);
      if (!common::value_matches_kind(value, policy.kind)) {
        throw ContractFailure(instance.instance_id + "." + name +
                              " does not match declared kind " + policy.kind);
      }
      if (policy.kind == "semantic_type") {
        auto const &semantic_type_id = std::get<std::string>(value.storage);
        if (!validated.fields.contains(semantic_type_id)) {
          throw ContractFailure(instance.instance_id + "." + name +
                                " references unknown field " +
                                semantic_type_id);
        }
      }
      if (policy.kind != "null") {
        runtime_parameters.push_back({instance.instance_id, name, policy.kind,
                                      value, policy.mutable_at, policy.family});
      }
    }
    component_records.push_back(
        {{"component_id", instance.contract.component_id},
         {"instance_id", instance.instance_id},
         {"kind", instance.contract.kind},
         {"parameters", parameters}});
    semantic_components.emplace_back(Value::Object{
        {"component_id", instance.contract.component_id},
        {"instance_id", instance.instance_id},
        {"kind", instance.contract.kind},
        {"owns", detail::strings(instance.contract.owns)},
        {"parameters", parameters},
        {"provides", detail::strings(instance.contract.provides)},
        {"requires", detail::strings(instance.contract.requirements)}});
  }

  Value::Array semantic_fields;
  std::vector<Value::Object> field_records;
  for (auto const &[semantic_type_id, field] : validated.fields) {
    auto const owner = validated.owners.at(semantic_type_id).front();
    semantic_fields.emplace_back(Value::Object{
        {"owner", owner}, {"semantic_type_id", semantic_type_id}});
    auto const binding = std::find_if(
        storage.begin(), storage.end(), [&](StorageBinding const &candidate) {
          return candidate.semantic_type_id == semantic_type_id;
        });
    Value::Object field_record{
        {"centering", centering_name(field.layout)},
        {"checkpoint_policy", checkpoint_policy_name(field.checkpoint_policy)},
        {"components", field.components},
        {"persistence", persistence_name(field.persistence)},
        {"scalar_type", value_type_name(field.value_type)},
        {"semantic_type_id", semantic_type_id},
        {"storage", binding->canonical()},
        {"transfer_policy", amr_policy_name(field.amr_policy)}};
    if (field.member_count > 0) {
      field_record["member_components"] = field.member_components;
      field_record["member_count"] = field.member_count;
      field_record["member_names"] = detail::strings(field.member_names);
    }
    field_records.push_back(std::move(field_record));
  }

  Value::Array initial;
  for (auto const &[semantic_type_id, callback] : input.initial_conditions) {
    initial.emplace_back(Value::Object{{"callback", callback},
                                       {"semantic_type_id", semantic_type_id}});
  }
  Value::Array steering;
  for (auto const &handler : input.steering_handlers) {
    steering.emplace_back(handler);
  }
  Value semantic =
      Value::Object{{"components", std::move(semantic_components)},
                    {"fields", std::move(semantic_fields)},
                    {"initial_conditions", std::move(initial)},
                    {"refinement_policy", input.refinement_policy
                                              ? Value(*input.refinement_policy)
                                              : Value(nullptr)},
                    {"refinement_field", input.refinement_field
                                             ? Value(*input.refinement_field)
                                             : Value(nullptr)},
                    {"steering_handlers", std::move(steering)}};

  std::vector<std::string> safe_points;
  for (auto const &node : input.integrator_nodes) {
    if (node.safe_point) {
      safe_points.emplace_back(safe_point_name(*node.safe_point));
    }
  }
  ResolvedPlan resolved{input.dimension,
                        0,
                        input.mesh,
                        std::move(component_records),
                        std::move(field_records),
                        nodes,
                        std::move(safe_points),
                        input.compiled_components};
  ExecutionPlan execution{0, input.mesh, std::move(storage),
                          std::move(runtime_parameters)};
  execution.bound_nodes =
      bind_nodes(nodes, input.components, execution.storage, input.dimension);
  return CompiledPlan{SemanticGraph{std::move(semantic)}, std::move(resolved),
                      std::move(execution)};
}

} // namespace pyquokka::compiler
