// ABOUTME: Implements canonical JSON serialization and SHA-256 plan hashing.
// ABOUTME: Defines symbolic node names and canonical plan representations.
#include "compiler_internal.hpp"

#include <algorithm>
#include <openssl/evp.h>

#include <iomanip>
#include <new>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace pyquokka::compiler {

const char *value_type_name(pyquokka::ValueType value) {
  switch (value) {
  case pyquokka::ValueType::real64:
    return "float64";
  }
  return "unknown";
}

const char *layout_name(pyquokka::Layout value) {
  switch (value) {
  case pyquokka::Layout::cell:
    return "cell";
  case pyquokka::Layout::face_vector:
    return "face_vector";
  }
  return "unknown";
}

const char *centering_name(pyquokka::Layout value) {
  switch (value) {
  case pyquokka::Layout::cell:
    return "cell";
  case pyquokka::Layout::face_vector:
    return "face";
  }
  return "unknown";
}

const char *sampling_name(pyquokka::Sampling value) {
  switch (value) {
  case pyquokka::Sampling::cell_average:
    return "cell_average";
  case pyquokka::Sampling::face_average:
    return "face_average";
  case pyquokka::Sampling::constant:
    return "constant";
  case pyquokka::Sampling::composite_reduction:
    return "composite_reduction";
  }
  return "unknown";
}

const char *persistence_name(pyquokka::Persistence value) {
  switch (value) {
  case pyquokka::Persistence::checkpointed:
    return "checkpointed";
  case pyquokka::Persistence::transient:
    return "transient";
  }
  return "unknown";
}

const char *evolution_name(pyquokka::Evolution value) {
  switch (value) {
  case pyquokka::Evolution::none:
    return "none";
  case pyquokka::Evolution::conserved:
    return "conserved";
  case pyquokka::Evolution::constrained:
    return "constrained";
  case pyquokka::Evolution::carried:
    return "carried";
  }
  return "unknown";
}

const char *measure_name(pyquokka::Measure value) {
  switch (value) {
  case pyquokka::Measure::proper:
    return "proper";
  case pyquokka::Measure::comoving:
    return "comoving";
  }
  return "unknown";
}

const char *frame_name(pyquokka::Frame value) {
  switch (value) {
  case pyquokka::Frame::none:
    return "none";
  case pyquokka::Frame::grid:
    return "grid";
  case pyquokka::Frame::particle:
    return "particle";
  }
  return "unknown";
}

const char *checkpoint_policy_name(pyquokka::CheckpointPolicy value) {
  switch (value) {
  case pyquokka::CheckpointPolicy::always:
    return "always";
  case pyquokka::CheckpointPolicy::never:
    return "never";
  }
  return "unknown";
}

const char *amr_policy_name(pyquokka::AmrPolicy value) {
  switch (value) {
  case pyquokka::AmrPolicy::conservative_cell_average:
    return "conservative_cell_average";
  case pyquokka::AmrPolicy::divergence_preserving:
    return "divergence_preserving";
  }
  return "unknown";
}

std::string canonical_dimensions(pyquokka::DimensionSpec value) {
  std::string out;
  auto append_term = [&](char const *symbol, std::int8_t exponent) {
    if (exponent == 0) {
      return;
    }
    if (!out.empty()) {
      out.push_back('*');
    }
    out += symbol;
    if (exponent != 1) {
      out.push_back('^');
      out += std::to_string(static_cast<int>(exponent));
    }
  };
  append_term("M", value.mass);
  append_term("L", value.length);
  append_term("T", value.time);
  append_term("Theta", value.temperature);
  append_term("I", value.current);
  return out.empty() ? "1" : out;
}

const char *node_op_name(NodeOp op) {
  switch (op) {
  case NodeOp::BeginSubcycle:
    return "BeginSubcycle";
  case NodeOp::EndSubcycle:
    return "EndSubcycle";
  case NodeOp::ApplySplitSources:
    return "ApplySplitSources";
  case NodeOp::SelectTimestep:
    return "SelectTimestep";
  case NodeOp::BeginCoarseStep:
    return "BeginCoarseStep";
  case NodeOp::MaybeRegrid:
    return "MaybeRegrid";
  case NodeOp::ZeroFluxRegister:
    return "ZeroFluxRegister";
  case NodeOp::FillGhosts:
    return "FillGhosts";
  case NodeOp::Advance:
    return "Advance";
  case NodeOp::FillPatch:
    return "FillPatch";
  case NodeOp::CommitFineSubstep:
    return "CommitFineSubstep";
  case NodeOp::Reflux:
    return "Reflux";
  case NodeOp::AverageDown:
    return "AverageDown";
  case NodeOp::Diagnostics:
    return "Diagnostics";
  case NodeOp::SteeringSafePoint:
    return "SteeringSafePoint";
  case NodeOp::OptionalCheckpoint:
    return "OptionalCheckpoint";
  case NodeOp::CommitCoarseStep:
    return "CommitCoarseStep";
  }
  return "unknown";
}

const char *time_point_name(TimePoint time) {
  switch (time) {
  case TimePoint::Start:
    return "t";
  case TimePoint::Midpoint:
    return "t+dt/2";
  case TimePoint::End:
    return "t+dt";
  }
  return "unknown";
}

const char *safe_point_name(SafePoint safe_point) {
  switch (safe_point) {
  case SafePoint::AfterCoarseStep:
    return "AFTER_COARSE_STEP";
  }
  return "unknown";
}

std::string canonical_json(Value const &value) {
  try {
    return common::canonical_json(value);
  } catch (common::ValueError const &error) {
    throw GraphFailure(error.what());
  }
}

Value parse_json(std::string_view json) {
  try {
    return common::parse_json(json);
  } catch (common::ValueError const &error) {
    throw GraphFailure(error.what());
  }
}

std::string sha256_hex(std::string const &value) {
  auto *context = EVP_MD_CTX_new();
  if (context == nullptr) {
    throw std::bad_alloc();
  }
  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned int size = 0;
  bool const ok = EVP_DigestInit_ex(context, EVP_sha256(), nullptr) == 1 &&
                  EVP_DigestUpdate(context, value.data(), value.size()) == 1 &&
                  EVP_DigestFinal_ex(context, digest, &size) == 1;
  EVP_MD_CTX_free(context);
  if (!ok) {
    throw GraphFailure("failed to compute plan SHA-256");
  }
  std::ostringstream stream;
  stream << std::hex << std::setfill('0');
  for (unsigned int index = 0; index < size; ++index) {
    stream << std::setw(2) << static_cast<unsigned int>(digest[index]);
  }
  return stream.str();
}

std::vector<std::string> ResolvedNode::logical_reads() const {
  if (op != NodeOp::Advance || stage_index < 0 || !level) {
    return {};
  }
  std::string const prefix = "state:level=" + std::to_string(*level) + ":";
  std::vector<std::string> result{
      prefix + (stage_index == 0 ? "step_start"
                                 : "stage=" + std::to_string(stage_index))};
  if (start_weight != 0.0 && stage_index != 0) {
    result.push_back(prefix + "step_start");
  }
  return result;
}

std::vector<std::string> ResolvedNode::logical_creates() const {
  if (op != NodeOp::Advance || stage_index < 0 || !level) {
    return {};
  }
  std::string const prefix = "state:level=" + std::to_string(*level) + ":";
  return {prefix + (stage_index + 1 == stage_count
                        ? "next"
                        : "stage=" + std::to_string(stage_index + 1))};
}

Value ResolvedNode::canonical() const {
  auto const creates = logical_creates();
  Value::Object result{{"contributes", Value::Array{}},
                       {"creates", detail::strings(creates)},
                       {"establishes", detail::strings(establishes_predicates)},
                       {"forbids", detail::strings(forbids_predicates)},
                       {"index", index},
                       {"invalidates", detail::strings(invalidates_predicates)},
                       {"kind", node_op_name(op)},
                       {"level", level ? Value(*level) : Value(nullptr)},
                       {"produces", detail::strings(creates)},
                       {"reads", detail::strings(logical_reads())},
                       {"requires", detail::strings(requires_predicates)}};
  if (time) {
    result["time"] = time_point_name(*time);
  }
  if (dt_divisor) {
    result["dt"] = *dt_divisor == 1
                       ? Value("dt")
                       : Value("dt/" + std::to_string(*dt_divisor));
  }
  if (op == NodeOp::BeginSubcycle) {
    result["repeat_count"] = repeat_count;
  }
  if (stage_index >= 0) {
    result["time"] = stage_time;
    result["stage"] = stage_index;
    result["stage_count"] = stage_count;
    result["start_weight"] = start_weight;
    result["input_weight"] = input_weight;
    result["rhs_weight"] = rhs_weight;
    result["flux_weight"] = flux_weight;
  }
  Value::Object metadata;
  if (coarse_temporal_interpolation) {
    metadata["coarse_temporal_interpolation"] = true;
  }
  if (safe_point) {
    metadata["safe_point"] = safe_point_name(*safe_point);
  }
  if (!metadata.empty()) {
    result["metadata"] = std::move(metadata);
  }
  return result;
}

Value StorageBinding::canonical() const {
  Value::Object result{
      {"bundle", bundle},         {"component_offset", component_offset},
      {"components", components}, {"ghost_cells", ghost_cells},
      {"reason", reason},         {"semantic_type_id", semantic_type_id}};
  if (!ghost_axes.empty()) {
    result["ghost_axes"] = detail::numbers(ghost_axes);
  }
  if (!interpolation_carrier.empty()) {
    result["interpolated_relative_to"] = Value::Object{
        {"carrier", interpolation_carrier},
        {"coefficients", detail::numbers(interpolation_coefficients)}};
  }
  if (member_count > 0) {
    result["member_components"] = member_components;
    result["member_count"] = member_count;
    result["member_names"] = detail::strings(member_names);
  }
  if (reflects_as_vector) {
    result["reflects_as_vector"] = true;
  }
  if (decides_outflow) {
    result["decides_outflow"] = true;
  }
  if (blocks_inflow) {
    result["blocks_inflow"] = true;
  }
  return result;
}

const char *boundary_kind_name(BoundaryKind value) {
  switch (value) {
  case BoundaryKind::periodic:
    return "periodic";
  case BoundaryKind::outflow:
    return "outflow";
  case BoundaryKind::reflecting:
    return "reflecting";
  }
  throw ContractFailure("unknown boundary kind");
}

BoundaryKind parse_boundary_kind(std::string_view name) {
  for (auto const kind : {BoundaryKind::periodic, BoundaryKind::outflow,
                          BoundaryKind::reflecting}) {
    if (name == boundary_kind_name(kind)) {
      return kind;
    }
  }
  throw ContractFailure("unknown boundary kind " + std::string(name));
}

bool MeshConfiguration::has_boundary(BoundaryKind kind) const {
  return std::any_of(boundaries.begin(), boundaries.end(), [&](auto const &pair) {
    return pair[0] == kind || pair[1] == kind;
  });
}

Value MeshConfiguration::canonical() const {
  Value::Object result{{"base_cells", detail::numbers(base_cells)},
                       {"dimension", dimension},
                       {"lower", detail::numbers(lower)},
                       {"max_grid_size", max_grid_size},
                       {"max_level", max_level},
                       {"periodic", detail::numbers(periodic)},
                       {"refinement_ratio", refinement_ratio},
                       {"regrid_interval", regrid_interval},
                       {"subcycling", subcycling},
                       {"upper", detail::numbers(upper)}};
  if (!boundaries.empty()) {
    Value::Array axes;
    for (auto const &[lower_kind, upper_kind] : boundaries) {
      axes.emplace_back(Value::Array{Value(boundary_kind_name(lower_kind)),
                                     Value(boundary_kind_name(upper_kind))});
    }
    result["boundaries"] = std::move(axes);
  }
  return result;
}

Value RuntimeParameterBinding::canonical() const {
  Value::Object result{{"instance_id", instance_id},
                       {"kind", kind},
                       {"name", name},
                       {"value", value}};
  if (!family.empty()) {
    result["family"] = family;
  }
  result["mutable_at"] = mutable_at ? Value(*mutable_at) : Value(nullptr);
  return result;
}

Value ResourceBinding::canonical() const {
  Value::Object result{{"bundle", bundle},
                       {"component_offset", component_offset},
                       {"components", components},
                       {"ghost_cells", ghost_cells},
                       {"semantic_type_id", semantic_type_id}};
  if (!ghost_axes.empty()) {
    result["ghost_axes"] = detail::numbers(ghost_axes);
  }
  return result;
}

Value InvocationBinding::canonical() const {
  auto resources = [](std::vector<ResourceBinding> const &bindings) {
    Value::Array result;
    for (auto const &binding : bindings) {
      result.push_back(binding.canonical());
    }
    return result;
  };
  return Value::Object{
      {"creates", resources(creates)},
      {"flux_contributions", resources(flux_contributions)},
      {"instance_id", instance_id},
      {"source_contributions", resources(source_contributions)},
      {"task_id", task_id},
      {"reads", resources(reads)}};
}

Value BoundNode::canonical() const {
  Value::Array invocation_values;
  for (auto const &invocation : invocations) {
    invocation_values.push_back(invocation.canonical());
  }
  Value::Object result{
      {"establishes_predicates", detail::strings(establishes_predicates)},
      {"forbids_predicates", detail::strings(forbids_predicates)},
      {"invalidates_predicates", detail::strings(invalidates_predicates)},
      {"invocations", std::move(invocation_values)},
      {"level", level},
      {"op", std::string(node_op_name(op))},
      {"requires_predicates", detail::strings(requires_predicates)}};
  if (time_offset) {
    result["time_offset"] = *time_offset;
  }
  if (dt_scale) {
    result["dt_scale"] = *dt_scale;
  }
  if (coarse_temporal_interpolation) {
    result["coarse_temporal_interpolation"] = true;
  }
  if (safe_point) {
    result["safe_point"] = safe_point_name(*safe_point);
  }
  if (op == NodeOp::BeginSubcycle) {
    result["repeat_count"] = repeat_count;
  }
  if (stage_index >= 0) {
    result["stage"] = stage_index;
    result["stage_count"] = stage_count;
    result["start_weight"] = start_weight;
    result["input_weight"] = input_weight;
    result["rhs_weight"] = rhs_weight;
    result["flux_weight"] = flux_weight;
  }
  return result;
}

Value ResolvedPlan::canonical() const {
  Value::Array component_values;
  for (auto const &component : components) {
    component_values.emplace_back(component);
  }
  Value::Array field_values;
  for (auto const &field : fields) {
    field_values.emplace_back(field);
  }
  Value::Array node_values;
  for (auto const &node : nodes) {
    node_values.push_back(node.canonical());
  }
  Value::Array artifacts;
  for (auto const &artifact : compiled_components) {
    artifacts.emplace_back(artifact);
  }
  return Value::Object{{"components", std::move(component_values)},
                       {"dimension", dimension},
                       {"fields", std::move(field_values)},
                       {"mesh", mesh.canonical()},
                       {"mesh_epoch", mesh_epoch},
                       {"nodes", std::move(node_values)},
                       {"compiled_components", std::move(artifacts)},
                       {"safe_points", detail::strings(safe_points)},
                       {"schema", 1}};
}

std::string ResolvedPlan::sha256() const {
  return sha256_hex(compiler::canonical_json(canonical()));
}

Value ExecutionPlan::canonical() const {
  Value::Array storage_values;
  for (auto const &binding : storage) {
    storage_values.push_back(binding.canonical());
  }
  Value::Array parameter_values;
  for (auto const &parameter : parameters) {
    parameter_values.push_back(parameter.canonical());
  }
  Value::Array bound_node_values;
  for (auto const &node : bound_nodes) {
    bound_node_values.push_back(node.canonical());
  }
  return Value::Object{{"mesh_epoch", mesh_epoch},
                       {"bound_nodes", std::move(bound_node_values)},
                       {"mesh", mesh.canonical()},
                       {"parameters", std::move(parameter_values)},
                       {"storage", std::move(storage_values)}};
}

std::string ExecutionPlan::sha256() const {
  return sha256_hex(compiler::canonical_json(canonical()));
}

std::string CompiledPlan::plan_hash() const { return execution_plan.sha256(); }

} // namespace pyquokka::compiler
