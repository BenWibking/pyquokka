// ABOUTME: Validates mesh, component, field, ownership, and task contracts.
// ABOUTME: Resolves parameterized resources and checks initial-condition coverage.
#include "compiler_internal.hpp"

#include <pyquokka/generated/build_identity.hpp>

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace pyquokka::compiler::detail {
namespace {

using common::value_matches_kind;

bool contains(std::vector<std::string> const &values,
              std::string const &candidate) {
  return std::find(values.begin(), values.end(), candidate) != values.end();
}

bool contains_resolved(ComponentInstance const &instance,
                       std::vector<std::string> const &values,
                       std::string const &candidate) {
  return std::any_of(values.begin(), values.end(), [&](auto const &value) {
    return resolve_resource(instance, value) == candidate;
  });
}

void validate_boundaries(MeshConfiguration const &mesh) {
  if (!mesh.boundaries.empty() &&
      mesh.boundaries.size() != mesh.periodic.size()) {
    throw ContractFailure("mesh needs a boundary pair for each axis");
  }
  for (std::size_t axis = 0; axis < mesh.periodic.size(); ++axis) {
    auto const [lower, upper] =
        mesh.boundaries.empty()
            ? std::array{BoundaryKind::periodic, BoundaryKind::periodic}
            : mesh.boundaries[axis];
    bool const periodic = mesh.periodic[axis] != 0;
    if ((lower == BoundaryKind::periodic) != periodic ||
        (upper == BoundaryKind::periodic) != periodic) {
      throw ContractFailure("axis " + std::to_string(axis) +
                            (periodic ? " is periodic and cannot have"
                                      : " is not periodic and needs") +
                            " a physical boundary on each side");
    }
  }
}

void validate_mesh(CompileInput const &input) {
  if (input.dimension != PYQUOKKA_SPACEDIM ||
      input.mesh.dimension != input.dimension) {
    throw ContractFailure("simulation dimension does not match the compiled "
                          "PyQuokka backend");
  }
  auto const dimensions = static_cast<std::size_t>(input.dimension);
  if (input.mesh.lower.size() != dimensions ||
      input.mesh.upper.size() != dimensions ||
      input.mesh.base_cells.size() != dimensions ||
      input.mesh.periodic.size() != dimensions ||
      input.mesh.max_grid_size <= 0 || input.mesh.max_level < 0 ||
      input.mesh.max_level > maximum_amr_level ||
      input.mesh.refinement_ratio <= 0 || input.mesh.regrid_interval == 0 ||
      input.mesh.regrid_interval < -1) {
    throw ContractFailure("compiled mesh configuration is invalid");
  }
  for (std::size_t axis = 0; axis < dimensions; ++axis) {
    if (!(input.mesh.upper[axis] > input.mesh.lower[axis]) ||
        input.mesh.base_cells[axis] <= 0 ||
        (input.mesh.periodic[axis] != 0 && input.mesh.periodic[axis] != 1)) {
      throw ContractFailure("compiled mesh configuration is invalid");
    }
    // AMReX builds integer index domains even for currently inactive levels.
    int cells = input.mesh.base_cells[axis];
    for (int level = 1; level <= input.mesh.max_level; ++level) {
      if (cells > std::numeric_limits<int>::max() / input.mesh.refinement_ratio) {
        throw ContractFailure("refined mesh exceeds AMReX integer index range");
      }
      cells *= input.mesh.refinement_ratio;
    }
  }
  validate_boundaries(input.mesh);
}

void validate_component_task(ComponentInstance const &instance,
                             TaskContract const &task, int dimension) {
  if (instance.contract.kind == "operator" && task.scope != "level") {
    throw ContractFailure("operator task " + task.id +
                          " must have level scope");
  }
  if (instance.contract.kind == "operator" &&
      task.integration_form != "method_of_lines") {
    throw ContractFailure("operator task " + task.id +
                          " must declare method-of-lines integration");
  }
  if (instance.contract.kind == "diagnostic" && task.scope != "hierarchy") {
    throw ContractFailure("diagnostic task " + task.id +
                          " must have hierarchy scope");
  }
  if (instance.contract.kind == "operator" && !task.creates.empty()) {
    throw ContractFailure("operator task " + task.id +
                          " cannot create next state; Advance owns the "
                          "finite-volume stage update");
  }
  for (auto const &created : task.creates) {
    if (!contains(instance.contract.create_authority, created)) {
      throw ContractFailure("task " + task.id + " exceeds " +
                            instance.instance_id + " authority: " + created);
    }
  }
  std::set<std::string> flux_targets;
  for (auto const &contributed : task.flux_contributions) {
    auto const resolved = resolve_resource(instance, contributed);
    if (!resolved.starts_with("flux:")) {
      throw ContractFailure("task " + task.id +
                            " declares a non-flux Resource as a transport "
                            "flux: " +
                            resolved);
    }
    if (!contains_resolved(instance,
                           instance.contract.flux_contribute_authority,
                           resolved) ||
        !contains_resolved(instance, instance.contract.provides, resolved)) {
      throw ContractFailure("task " + task.id +
                            " lacks transport-flux "
                            "authority: " +
                            resolved);
    }
    flux_targets.insert(semantic_type_id_from_resource(resolved));
  }
  std::set<std::string> source_targets;
  for (auto const &contributed : task.source_contributions) {
    auto const resolved = resolve_resource(instance, contributed);
    if (!resolved.starts_with("source:")) {
      throw ContractFailure("task " + task.id +
                            " declares a non-source Resource as a local "
                            "source: " +
                            resolved);
    }
    auto const target = semantic_type_id_from_resource(resolved);
    auto const capability = "effect:physical_source:" + target;
    if (!contains_resolved(instance,
                           instance.contract.source_contribute_authority,
                           resolved) ||
        !contains_resolved(instance, instance.contract.provides, capability)) {
      throw ContractFailure("task " + task.id +
                            " lacks physical-source authority: " + target);
    }
    source_targets.insert(target);
  }
  if (task.footprint_lower > 0 || task.footprint_upper < 0) {
    throw ContractFailure("task " + task.id +
                          " declares an invalid footprint range");
  }
  for (auto const &entry : task.read_stencils) {
    for (int axis = 0; axis < 3; ++axis) {
      auto const &range = entry.stencil.axes[static_cast<std::size_t>(axis)];
      if (axis < dimension) {
        if (range.lower > 0 || range.upper < 0) {
          throw ContractFailure("task " + task.id +
                                " declares an invalid stencil range for " +
                                entry.resource);
        }
      } else if (range.lower != 0 || range.upper != 0) {
        throw ContractFailure("task " + task.id +
                              " declares a stencil on an inactive axis for " +
                              entry.resource);
      }
    }
  }
  bool const has_nonzero_read_stencil = std::any_of(
      task.read_stencils.begin(), task.read_stencils.end(),
      [&](ReadStencilContract const &entry) {
        return !entry.stencil.is_zero(dimension);
      });
  if (!task.source_contributions.empty() &&
      (task.footprint_lower != 0 || task.footprint_upper != 0 ||
       has_nonzero_read_stencil)) {
    throw ContractFailure("local-source task " + task.id +
                          " must have zero-width spatial footprint");
  }
  for (auto const &target : source_targets) {
    if (flux_targets.contains(target)) {
      throw ContractFailure("task " + task.id +
                            " contributes both a "
                            "transport flux and local source for " +
                            target);
    }
  }
  if (instance.contract.kind == "diagnostic" &&
      (!task.creates.empty() || !task.flux_contributions.empty() ||
       !task.source_contributions.empty())) {
    throw ContractFailure("diagnostic " + instance.instance_id +
                          " requests state write access");
  }
}

void validate_initial_conditions_and_refinement(
    CompileInput const &input,
    std::map<std::string, FieldSchema> const &fields) {
  std::set<std::string> persistent;
  for (auto const &[semantic_type_id, field] : fields) {
    if (field.persistence == pyquokka::Persistence::checkpointed) {
      persistent.insert(semantic_type_id);
    }
  }
  std::vector<std::string> missing;
  for (auto const &semantic_type_id : persistent) {
    if (!input.initial_conditions.contains(semantic_type_id)) {
      missing.push_back(semantic_type_id);
    }
  }
  if (!missing.empty()) {
    std::string joined;
    for (auto const &value : missing) {
      if (!joined.empty()) {
        joined += ", ";
      }
      joined += value;
    }
    throw ContractFailure(
        "missing Python initial condition for persistent fields: " + joined);
  }
  if (input.refinement_field && !persistent.contains(*input.refinement_field)) {
    throw ContractFailure(
        "refinement policy references unknown persistent field " +
        *input.refinement_field);
  }
  if (input.refinement_field && !input.refinement_policy) {
    throw ContractFailure("refinement field requires a refinement policy");
  }
}

} // namespace

Value parameter_value(ComponentInstance const &instance,
                      std::string const &name) {
  auto const supplied = instance.supplied_parameters.find(name);
  if (supplied != instance.supplied_parameters.end()) {
    return supplied->second;
  }
  auto const policy = instance.contract.parameters.find(name);
  if (policy == instance.contract.parameters.end()) {
    throw ContractFailure(instance.instance_id + " has no parameter " + name);
  }
  return policy->second.default_value;
}

std::string resolve_resource(ComponentInstance const &instance,
                             std::string const &resource) {
  std::size_t const marker = resource.find('$');
  if (marker == std::string::npos) {
    return resource;
  }
  std::string const prefix = resource.substr(0, marker);
  std::string const parameter = resource.substr(marker + 1);
  auto const value = parameter_value(instance, parameter);
  auto const *semantic = std::get_if<std::string>(&value.storage);
  if (semantic == nullptr || semantic->empty()) {
    throw ContractFailure(instance.instance_id + "." + parameter +
                          " must resolve to a semantic ID");
  }
  return prefix + *semantic;
}

std::string semantic_type_id_from_resource(std::string resource) {
  for (std::string_view const prefix :
       {std::string_view("next:"), std::string_view("flux:"),
        std::string_view("source:")}) {
    if (resource.starts_with(prefix)) {
      resource.erase(0, prefix.size());
      break;
    }
  }
  return resource;
}

namespace {

// The resolved member set of a family, and what sets it, for error messages.
struct FamilyExtent {
  std::string source;
  int members = 0;
  std::vector<std::string> names;
};

// Validates and normalizes an ordered family mapping wire sequence:
// `[[name, value], ...]` with non-empty unique string names and finite numeric
// values normalized to double.
std::pair<std::vector<std::string>, Value::Array>
parse_family_mapping(Value const &value, std::string const &label) {
  auto const *entries = std::get_if<Value::Array>(&value.storage);
  if (entries == nullptr || entries->empty()) {
    throw ContractFailure(label +
                          " must be a non-empty ordered mapping from member "
                          "name to finite real value");
  }
  std::vector<std::string> names;
  names.reserve(entries->size());
  Value::Array normalized;
  normalized.reserve(entries->size());
  std::set<std::string> seen;
  for (auto const &entry : *entries) {
    auto const *pair = std::get_if<Value::Array>(&entry.storage);
    if (pair == nullptr || pair->size() != 2) {
      throw ContractFailure(label +
                            " must be a non-empty ordered mapping from member "
                            "name to finite real value");
    }
    auto const *key = std::get_if<std::string>(&(*pair)[0].storage);
    if (key == nullptr || key->empty()) {
      throw ContractFailure(label + " member names must be non-empty strings");
    }
    if (!seen.insert(*key).second) {
      throw ContractFailure(label + " contains duplicate member name '" + *key +
                            "'");
    }
    double const numeric = common::require_real(
        (*pair)[1], label + "['" + *key + "']",
        [](std::string const &message) { throw ContractFailure(message); });
    names.push_back(*key);
    normalized.emplace_back(Value::Array{Value(*key), Value(numeric)});
  }
  return {std::move(names), std::move(normalized)};
}

std::string format_member_names(std::vector<std::string> const &names) {
  std::string out = "[";
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += "'" + names[i] + "'";
  }
  out += "]";
  return out;
}

// The resolved member set of each family for which the instance has resolved
// family_real parameters. Call after resolve_families().
std::map<std::string, FamilyExtent>
family_extents(ComponentInstance const &instance) {
  std::map<std::string, FamilyExtent> extents;
  for (auto const &[name, policy] : instance.contract.parameters) {
    if (policy.family.empty()) {
      continue;
    }
    auto const value = parameter_value(instance, name);
    auto [names, ignored] =
        parse_family_mapping(value, instance.instance_id + "." + name);
    int const members = static_cast<int>(names.size());
    auto const found = extents.find(policy.family);
    if (found == extents.end()) {
      extents.emplace(policy.family,
                      FamilyExtent{name, members, std::move(names)});
    } else if (found->second.members != members ||
               found->second.names != names) {
      throw ContractFailure(
          instance.instance_id + " parameters disagree on the members of " +
          policy.family);
    }
  }
  return extents;
}

// Kernels take a member from one family view or mapping and use it to index
// another without a bounds check. So all that a Task uses of one family must
// have the same member count and ordered member names, and no Task (including
// untyped and diagnostic Tasks) may bind a family Field through a non-family
// binding or bind a non-family Field as a family (ADR 0009 decision 6).
void validate_family_uses(ComponentInstance const &instance,
                          TaskContract const &task,
                          std::map<std::string, FieldSchema> const &fields) {
  auto extents = family_extents(instance);

  // Validate every declared family_use entry on the Task, and count each
  // (field, resolved resource) pair so every family access matches 1-to-1.
  std::map<std::pair<std::string, std::string>, int> family_use_counts;
  for (auto const &use : task.family_uses) {
    if (use.resource.empty()) {
      throw ContractFailure("task " + task.id + " of " + instance.instance_id +
                            " declares family use for " + use.field +
                            " without a bound resource");
    }
    auto const field = fields.find(use.field);
    if (field == fields.end()) {
      throw ContractFailure("task " + task.id + " of " + instance.instance_id +
                            " uses family field " + use.field +
                            ", which no component declares");
    }
    if (field->second.family.empty()) {
      throw ContractFailure("task " + task.id + " of " + instance.instance_id +
                            " uses non-family field " + use.field +
                            " as a family of " + use.family);
    }
    if (field->second.family != use.family) {
      throw ContractFailure(
          "task " + task.id + " of " + instance.instance_id + " uses field " +
          use.field + " as a family of " + use.family +
          ", but its owner declares a family of " + field->second.family);
    }
    if (use.member_components != field->second.member_components) {
      throw ContractFailure(
          "task " + task.id + " of " + instance.instance_id + " binds family "
          "field " +
          use.field + " with " + std::to_string(use.member_components) +
          " components per member, but its owner declares " +
          std::to_string(field->second.member_components));
    }
    int const members = field->second.member_count;
    auto const &names = field->second.member_names;
    auto const [found, inserted] = extents.try_emplace(
        use.family, FamilyExtent{use.field, members, names});
    if (!inserted &&
        (found->second.members != members || found->second.names != names)) {
      throw ContractFailure(
          "task " + task.id + " of " + instance.instance_id +
          " would mix different member sets of " + use.family + ": " +
          found->second.source + " has " +
          format_member_names(found->second.names) + ", " + use.field +
          " has " + format_member_names(names));
    }
    auto const resolved_use_resource = resolve_resource(instance, use.resource);
    if (semantic_type_id_from_resource(resolved_use_resource) != use.field) {
      throw ContractFailure("task " + task.id + " of " + instance.instance_id +
                            " declares family use for " + use.field +
                            " with mismatched resource " +
                            resolved_use_resource);
    }
    ++family_use_counts[{use.field, resolved_use_resource}];
  }

  // Reject binding any family Field through a non-family read/create/flux/
  // source access (including untyped, diagnostic, or duplicate mixed-binding
  // Tasks, even when N * member_components == Q::components).
  auto const consume_family_use = [&](std::string const &field_id,
                                      std::string const &resolved_resource) {
    auto it = family_use_counts.find({field_id, resolved_resource});
    if (it == family_use_counts.end() || it->second <= 0) {
      return false;
    }
    --(it->second);
    return true;
  };
  auto const check_resources = [&](std::vector<std::string> const &resources,
                                   char const *access_kind) {
    for (auto const &raw : resources) {
      auto const resolved = resolve_resource(instance, raw);
      auto const field_id = semantic_type_id_from_resource(resolved);
      auto const found = fields.find(field_id);
      if (found != fields.end() && !found->second.family.empty() &&
          !consume_family_use(field_id, resolved)) {
        throw ContractFailure(
            "task " + task.id + " of " + instance.instance_id + " binds family "
            "field " +
            field_id + " (family " + found->second.family + ") through a "
            "non-family " +
            access_kind + " binding");
      }
    }
  };
  check_resources(task.reads, "read");
  check_resources(task.creates, "create");
  check_resources(task.flux_contributions, "flux");
  check_resources(task.source_contributions, "source");
  for (auto const &[key, remaining] : family_use_counts) {
    if (remaining != 0) {
      throw ContractFailure("task " + task.id + " of " + instance.instance_id +
                            " declares unmatched family use for " + key.first +
                            " on resource " + key.second);
    }
  }
}

} // namespace

void resolve_families(ComponentInstance &instance) {
  // Check family parameter policy invariants first (e.g. non-steerable).
  std::set<std::string> referenced_families;
  for (auto const &[name, policy] : instance.contract.parameters) {
    bool const is_family_kind = policy.kind == "family_real";
    if (is_family_kind && policy.family.empty()) {
      throw ContractFailure(instance.instance_id + "." + name +
                            " has kind family_real without a family tag");
    }
    if (!policy.family.empty() && !is_family_kind) {
      throw ContractFailure(instance.instance_id + "." + name +
                            " declares family " + policy.family +
                            " with unsupported kind " + policy.kind);
    }
    if (is_family_kind) {
      if (policy.mutable_at) {
        throw ContractFailure(instance.instance_id + "." + name +
                              " is a family parameter and cannot be steered");
      }
      referenced_families.insert(policy.family);
    }
  }
  for (auto const &field : instance.contract.fields) {
    if (!field.family.empty()) {
      referenced_families.insert(field.family);
    }
  }

  // Resolve each family tag independently within this component instance.
  std::map<std::string, FamilyExtent> resolved;
  for (auto const &family : referenced_families) {
    std::optional<FamilyExtent> extent;
    std::vector<std::string> omitted;
    for (auto const &[name, policy] : instance.contract.parameters) {
      if (policy.family != family) {
        continue;
      }
      auto supplied = instance.supplied_parameters.find(name);
      if (supplied == instance.supplied_parameters.end()) {
        omitted.push_back(name);
        continue;
      }
      auto [names, normalized] = parse_family_mapping(
          supplied->second, instance.instance_id + "." + name);
      int const members = static_cast<int>(names.size());
      if (!extent) {
        extent = FamilyExtent{name, members, names};
      } else if (extent->members != members || extent->names != names) {
        throw ContractFailure(
            instance.instance_id + " parameters disagree on the members of " +
            family + ": " + extent->source + " has " +
            format_member_names(extent->names) + ", " + name + " has " +
            format_member_names(names));
      }
      supplied->second = Value(std::move(normalized));
    }
    if (!extent) {
      throw ContractFailure(
          instance.instance_id + " must supply at least one per-member "
          "mapping for family " +
          family);
    }
    // Materialize omitted sibling parameters by broadcasting their scalar
    // default across the resolved ordered member names.
    for (auto const &name : omitted) {
      auto const &policy = instance.contract.parameters.at(name);
      double const default_real = common::require_real(
          policy.default_value,
          instance.instance_id + "." + name + " default value",
          [](std::string const &message) { throw ContractFailure(message); });
      Value::Array materialized;
      materialized.reserve(extent->names.size());
      for (auto const &member_name : extent->names) {
        materialized.emplace_back(
            Value::Array{Value(member_name), Value(default_real)});
      }
      instance.supplied_parameters[name] = Value(std::move(materialized));
    }
    resolved.emplace(family, std::move(*extent));
  }

  for (auto &field : instance.contract.fields) {
    if (field.family.empty()) {
      continue;
    }
    auto const &extent = resolved.at(field.family);
    int const per_member =
        field.member_components > 0 ? field.member_components : field.components;
    if (per_member <= 0) {
      throw ContractFailure("family field " + field.semantic_type_id +
                            " must have a positive per-member component count");
    }
    if (extent.members > std::numeric_limits<int>::max() / per_member) {
      throw ContractFailure("family field " + field.semantic_type_id +
                            " exceeds component count limit");
    }
    field.member_components = per_member;
    field.member_count = extent.members;
    field.member_names = extent.names;
    field.components = extent.members * per_member;
  }
}

void resolve_interpolation(ComponentInstance &instance) {
  auto &fields = instance.contract.fields;
  for (auto &field : fields) {
    if (field.interpolation_carrier.empty()) {
      if (!field.interpolation_coefficient.empty()) {
        throw ContractFailure("field " + field.semantic_type_id +
                              " declares interpolation coefficient " +
                              field.interpolation_coefficient +
                              " without a carrier field");
      }
      field.interpolation_coefficients.clear();
      continue;
    }
    auto const fail = [&](std::string const &problem) {
      throw ContractFailure("field " + field.semantic_type_id +
                            " cannot be interpolated relative to " +
                            field.interpolation_carrier + ": " + problem);
    };
    auto const carrier =
        std::find_if(fields.begin(), fields.end(), [&](FieldSchema const &f) {
          return f.semantic_type_id == field.interpolation_carrier;
        });
    if (carrier == fields.end()) {
      fail("the component does not declare that field");
    }
    if (field.components != 1 || !field.family.empty() || field.spatial_vector ||
        !carrier->interpolation_carrier.empty()) {
      fail("it must be scalar, and the carrier interpolated as it is");
    }
    if (carrier->components <= 0) {
      fail("the carrier must have positive component count");
    }
    if (carrier->spatial_vector) {
      fail("the carrier cannot be a spatial_vector");
    }
    auto const policy =
        instance.contract.parameters.find(field.interpolation_coefficient);
    if (policy == instance.contract.parameters.end()) {
      fail("no parameter " + field.interpolation_coefficient);
    }
    if (policy->second.kind != "real" && policy->second.kind != "real_vector" &&
        policy->second.kind != "family_real") {
      fail("parameter " + field.interpolation_coefficient +
           " must have real, real_vector, or family_real kind, not " +
           policy->second.kind);
    }
    if (policy->second.mutable_at) {
      fail("parameter " + field.interpolation_coefficient + " is steerable");
    }
    if (policy->second.family != carrier->family) {
      fail("parameter " + field.interpolation_coefficient +
           " does not match the carrier's family");
    }
    auto const value = parameter_value(instance, policy->first);
    if (!common::value_matches_kind(value, policy->second.kind)) {
      throw ContractFailure(instance.instance_id + "." + policy->first +
                            " does not match declared kind " +
                            policy->second.kind);
    }
    field.interpolation_coefficients.clear();
    if (policy->second.kind == "family_real") {
      auto const [names, normalized] =
          parse_family_mapping(value, "parameter " + field.interpolation_coefficient);
      (void)names;
      for (auto const &entry : normalized) {
        auto const &pair = std::get<Value::Array>(entry.storage);
        field.interpolation_coefficients.push_back(
            std::get<double>(pair[1].storage));
      }
    } else if (auto const *list = std::get_if<Value::Array>(&value.storage)) {
      for (auto const &item : *list) {
        field.interpolation_coefficients.push_back(common::require_real(
            item, "parameter " + field.interpolation_coefficient, fail));
      }
    } else {
      field.interpolation_coefficients.push_back(common::require_real(
          value, "parameter " + field.interpolation_coefficient, fail));
    }
    if (static_cast<int>(field.interpolation_coefficients.size()) !=
        carrier->components) {
      fail("parameter " + field.interpolation_coefficient + " has " +
           std::to_string(field.interpolation_coefficients.size()) +
           " values for " + std::to_string(carrier->components) +
           " carrier components");
    }
  }
}

void plan_boundaries(std::vector<StorageBinding> &storage,
                     ValidatedContracts const &contracts,
                     MeshConfiguration const &mesh) {
  if (mesh.boundaries.empty()) {
    return;
  }
  int momenta = 0;
  int masses = 0;
  for (auto &item : storage) {
    if (item.bundle != "cell_state") {
      continue;
    }
    auto const &field = contracts.fields.at(item.semantic_type_id);
    int const per_member_components =
        field.family.empty() ? field.components : field.member_components;
    if (field.spatial_vector && !field.family.empty()) {
      throw ContractFailure(
          "field " + item.semantic_type_id +
          " cannot be both a family and a spatial_vector with physical "
          "boundaries");
    }
    if (field.spatial_vector && per_member_components != 3) {
      throw ContractFailure("spatial_vector field " + item.semantic_type_id +
                            " must have 3 components, got " +
                            std::to_string(per_member_components));
    }
    if (per_member_components > 1 && !field.spatial_vector) {
      throw ContractFailure("field " + item.semantic_type_id +
                            " has several components but is neither a "
                            "spatial_vector nor a scalar family, so a physical "
                            "boundary is undefined for it");
    }
    item.reflects_as_vector = field.spatial_vector;
    if (mesh.has_boundary(BoundaryKind::outflow)) {
      auto const dimensions =
          contracts.semantic_types.at(item.semantic_type_id).dimensions;
      item.decides_outflow =
          field.spatial_vector &&
          dimensions == pyquokka::DimensionSpec::momentum_density();
      item.blocks_inflow =
          dimensions == pyquokka::DimensionSpec::mass_density();
      momenta += item.decides_outflow ? 1 : 0;
      masses += item.blocks_inflow ? 1 : 0;
    }
    for (std::size_t axis = 0; axis < mesh.boundaries.size(); ++axis) {
      if (mesh.periodic[axis] == 0 &&
          mesh.base_cells[axis] < item.ghost_cells) {
        throw ContractFailure("axis " + std::to_string(axis) +
                              " is not periodic and needs at least " +
                              std::to_string(item.ghost_cells) + " cells");
      }
    }
  }
  if (mesh.has_boundary(BoundaryKind::outflow) &&
      (momenta != 1 || masses == 0)) {
    throw ContractFailure(
        "an outflow boundary keeps gas from flowing in, so it needs exactly one "
        "spatial_vector field with dimensions of momentum density and at least "
        "one mass density; this simulation has " +
        std::to_string(momenta) + " and " + std::to_string(masses));
  }
}

ValidatedContracts validate_contracts(CompileInput const &input) {
  validate_mesh(input);

  ValidatedContracts validated;
  std::map<std::string, std::vector<std::string>> providers;
  int integrators = 0;
  int operators = 0;

  for (auto const &instance : input.components) {
    if (instance.contract.kind != instance.role) {
      throw ContractFailure(instance.contract.component_id + " is a " +
                            instance.contract.kind + ", not " + instance.role);
    }
    integrators += instance.role == "integrator" ? 1 : 0;
    operators += instance.role == "operator" ? 1 : 0;
    for (auto const &[name, value] : instance.supplied_parameters) {
      auto const policy = instance.contract.parameters.find(name);
      if (policy == instance.contract.parameters.end()) {
        throw ContractFailure("unknown parameters for " +
                              instance.contract.component_id + ": " + name);
      }
      if (!value_matches_kind(value, policy->second.kind)) {
        throw ContractFailure(instance.instance_id + "." + name +
                              " does not match declared kind " +
                              policy->second.kind);
      }
    }
    for (auto const &descriptor : instance.contract.semantic_types) {
      auto const found = validated.semantic_types.find(descriptor.id);
      if (found != validated.semantic_types.end() &&
          found->second != descriptor) {
        throw ContractFailure("incompatible descriptors registered for " +
                              descriptor.id);
      }
      validated.semantic_types[descriptor.id] = descriptor;
    }
    for (auto const &field : instance.contract.fields) {
      if (field.value_type != pyquokka::ValueType::real64 ||
          field.layout != pyquokka::Layout::cell ||
          field.persistence != pyquokka::Persistence::checkpointed) {
        throw ContractFailure(
            "the native runtime currently supports checkpointed float64 "
            "cell fields only: " +
            field.semantic_type_id);
      }
      if (field.evolution == pyquokka::Evolution::none) {
        throw ContractFailure(
            "evolved field must declare a non-none evolution policy: " +
            field.semantic_type_id);
      }
      if (field.checkpoint_policy != pyquokka::CheckpointPolicy::always ||
          field.amr_policy !=
              pyquokka::AmrPolicy::conservative_cell_average) {
        throw ContractFailure(
            "the native runtime does not implement field policy for " +
            field.semantic_type_id);
      }
      int const per_member_components =
          field.family.empty() ? field.components : field.member_components;
      if (field.spatial_vector && !field.family.empty()) {
        throw ContractFailure("field " + field.semantic_type_id +
                              " cannot be both a family and a spatial_vector");
      }
      if (field.spatial_vector && per_member_components != 3) {
        throw ContractFailure("spatial_vector field " + field.semantic_type_id +
                              " must have 3 components, got " +
                              std::to_string(per_member_components));
      }
      auto const found = validated.fields.find(field.semantic_type_id);
      if (found != validated.fields.end() && found->second != field) {
        throw ContractFailure("incompatible field schemas registered for " +
                              field.semantic_type_id);
      }
      validated.fields[field.semantic_type_id] = field;
      auto const semantic_it =
          validated.semantic_types.find(field.semantic_type_id);
      if (semantic_it == validated.semantic_types.end()) {
        throw ContractFailure("field " + field.semantic_type_id +
                              " has no semantic descriptor");
      }
      if (semantic_it->second.value_type != field.value_type ||
          semantic_it->second.layout != field.layout ||
          semantic_it->second.persistence != field.persistence ||
          semantic_it->second.evolution != field.evolution) {
        throw ContractFailure("field schema disagrees with semantic "
                              "descriptor for " +
                              field.semantic_type_id);
      }
    }
    for (auto const &owned : instance.contract.owns) {
      validated.owners[owned].push_back(instance.instance_id);
    }
    for (auto const &provided : instance.contract.provides) {
      providers[provided].push_back(instance.instance_id);
    }
  }
  if (integrators != 1) {
    throw ContractFailure(
        "a simulation requires exactly one integrator; found " +
        std::to_string(integrators));
  }
  if (operators == 0) {
    throw ContractFailure("a simulation requires at least one operator");
  }
  for (auto const &[semantic_type_id, candidates] : validated.owners) {
    if (candidates.size() != 1) {
      std::string joined;
      for (auto const &candidate : candidates) {
        if (!joined.empty()) {
          joined += ", ";
        }
        joined += candidate;
      }
      throw ContractFailure(semantic_type_id + " must have one owner; found " +
                            joined);
    }
  }
  for (auto const &instance : input.components) {
    if (instance.contract.kind == "operator" &&
        instance.contract.tasks.empty()) {
      throw ContractFailure("operator " + instance.instance_id +
                            " must declare at least one level task");
    }
    if (instance.contract.kind == "diagnostic" &&
        instance.contract.tasks.size() != 1) {
      throw ContractFailure("diagnostic " + instance.instance_id +
                            " must declare exactly one hierarchy task");
    }
    for (auto const &required : instance.contract.requirements) {
      auto const resolved_required = resolve_resource(instance, required);
      auto const found = providers.find(resolved_required);
      auto const count = found == providers.end() ? 0 : found->second.size();
      if (count != 1) {
        throw ContractFailure(instance.instance_id + " requires " +
                              resolved_required + ", but found " +
                              std::to_string(count) + " providers");
      }
    }
    for (auto const &task : instance.contract.tasks) {
      validate_component_task(instance, task, input.dimension);
      validate_family_uses(instance, task, validated.fields);
    }
  }
  validate_initial_conditions_and_refinement(input, validated.fields);
  return validated;
}

} // namespace pyquokka::compiler::detail
