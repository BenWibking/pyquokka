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

ValidatedContracts validate_contracts(CompileInput const &input);

void validate_schedule(std::vector<ResolvedNode> const &nodes,
                       std::vector<ComponentInstance> const &instances,
                       MeshConfiguration const &mesh);

std::vector<StorageBinding>
plan_storage(std::vector<ComponentInstance> const &instances,
             std::map<std::string, FieldSchema> const &fields, int dimension);

} // namespace pyquokka::compiler::detail
