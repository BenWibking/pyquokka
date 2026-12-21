// ABOUTME: Internal declarations shared across the native graph compiler passes.
// ABOUTME: Keeps validation, lowering, and canonicalization decoupled privately.
#pragma once

#include "graph.hpp"

#include <map>
#include <string>
#include <vector>

namespace pyquokka::compiler::detail {

inline Value strings(std::vector<std::string> const &values) {
  Value::Array result;
  result.reserve(values.size());
  for (auto const &value : values) {
    result.emplace_back(value);
  }
  return result;
}

template <typename T> inline Value numbers(std::vector<T> const &values) {
  Value::Array result;
  result.reserve(values.size());
  for (auto const &value : values) {
    result.emplace_back(value);
  }
  return result;
}

struct ValidatedContracts {
  std::map<std::string, SemanticType> semantic_types;
  std::map<std::string, FieldSchema> fields;
  std::map<std::string, std::vector<std::string>> owners;
};

Value parameter_value(ComponentInstance const &instance,
                      std::string const &name);
std::string resolve_resource(ComponentInstance const &instance,
                             std::string const &resource);
std::string semantic_type_id_from_resource(std::string resource);

// Resolves each family Field's member names, member count, and total component
// count from the family's per-member parameter mappings.
void resolve_families(ComponentInstance &instance);

// Checks each Field interpolated relative to a carrier and reads its
// coefficients from the instance's parameters. Call after resolve_families.
void resolve_interpolation(ComponentInstance &instance);

// Marks the vectors a physical boundary flips and the momentum that decides
// outflow, and rejects Fields and meshes for which a boundary is undefined.
void plan_boundaries(std::vector<StorageBinding> &storage,
                     ValidatedContracts const &contracts,
                     MeshConfiguration const &mesh);

ValidatedContracts validate_contracts(CompileInput const &input);

void validate_schedule(std::vector<ResolvedNode> const &nodes,
                       std::vector<ComponentInstance> const &instances,
                       MeshConfiguration const &mesh);

// True when some operator Task contributes a face flux, which is what makes
// flux-register debt exist.
bool operator_contributes_flux(std::vector<ComponentInstance> const &instances);

// Fills each node's lifecycle predicate lists with the facts validate_schedule
// enforced at it. Call only on a schedule that validate_schedule accepted.
void record_lifecycle_facts(std::vector<ResolvedNode> &nodes,
                            std::vector<ComponentInstance> const &instances,
                            MeshConfiguration const &mesh);

std::vector<StorageBinding>
plan_storage(std::vector<ComponentInstance> const &instances,
             std::map<std::string, FieldSchema> const &fields, int dimension);

} // namespace pyquokka::compiler::detail
