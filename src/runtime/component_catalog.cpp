#include "component_catalog.hpp"

#include <pyquokka/source/v1/plugin.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace pyquokka::runtime {
namespace {

std::vector<std::string> span_strings(pyquokka_string_span_v1 span) {
  if (span.size != 0 && span.data == nullptr) {
    throw std::runtime_error("plugin contract contains a null string span");
  }
  std::vector<std::string> result;
  result.reserve(span.size);
  for (std::size_t index = 0; index < span.size; ++index) {
    if (span.data[index] == nullptr) {
      throw std::runtime_error("plugin contract contains a null string");
    }
    result.emplace_back(span.data[index]);
  }
  return result;
}

std::string centering(pyquokka_centering_v1 value) {
  switch (value) {
  case PYQUOKKA_CENTERING_CELL_V1:
    return "cell";
  case PYQUOKKA_CENTERING_FACE_V1:
    return "face";
  }
  throw std::runtime_error("plugin contract has an invalid centering");
}

std::string persistence(pyquokka_persistence_v1 value) {
  switch (value) {
  case PYQUOKKA_PERSISTENCE_CHECKPOINTED_V1:
    return "checkpointed";
  case PYQUOKKA_PERSISTENCE_TRANSIENT_V1:
    return "transient";
  }
  throw std::runtime_error("plugin contract has an invalid persistence");
}

compiler::Value parameter_default(pyquokka_parameter_v1 const &value) {
  switch (value.kind) {
  case PYQUOKKA_PARAMETER_NULL_V1:
    return nullptr;
  case PYQUOKKA_PARAMETER_INT_V1:
    return value.default_int;
  case PYQUOKKA_PARAMETER_REAL_V1:
    return value.default_real;
  case PYQUOKKA_PARAMETER_REAL_VECTOR_V1: {
    if (value.default_real_vector.size != 0 &&
        value.default_real_vector.data == nullptr) {
      throw std::runtime_error("plugin parameter has a null vector default");
    }
    compiler::Value::Array result;
    for (std::size_t index = 0; index < value.default_real_vector.size;
         ++index) {
      result.emplace_back(value.default_real_vector.data[index]);
    }
    return result;
  }
  case PYQUOKKA_PARAMETER_SEMANTIC_TYPE_V1:
    return value.default_semantic_type == nullptr
               ? compiler::Value(nullptr)
               : compiler::Value(value.default_semantic_type);
  }
  throw std::runtime_error("plugin parameter has an invalid default kind");
}

std::string parameter_kind(pyquokka_parameter_kind_v1 kind) {
  switch (kind) {
  case PYQUOKKA_PARAMETER_NULL_V1:
    return "null";
  case PYQUOKKA_PARAMETER_INT_V1:
    return "int";
  case PYQUOKKA_PARAMETER_REAL_V1:
    return "real";
  case PYQUOKKA_PARAMETER_REAL_VECTOR_V1:
    return "real_vector";
  case PYQUOKKA_PARAMETER_SEMANTIC_TYPE_V1:
    return "semantic_type";
  }
  throw std::runtime_error("plugin parameter has an invalid kind");
}

compiler::ComponentContract
copy_contract(pyquokka_component_v1 const &component) {
  if (component.contract == nullptr) {
    throw std::runtime_error("compiled component has no typed contract");
  }
  auto const &source = *component.contract;
  compiler::ComponentContract result;
  if (component.component_id == nullptr) {
    throw std::runtime_error("plugin registered a null component ID");
  }
  result.component_id = component.component_id;
  switch (component.kind) {
  case PYQUOKKA_COMPONENT_OPERATOR_V1:
    result.kind = "operator";
    break;
  case PYQUOKKA_COMPONENT_INTEGRATOR_V1:
    result.kind = "integrator";
    break;
  case PYQUOKKA_COMPONENT_DIAGNOSTIC_V1:
    result.kind = "diagnostic";
    break;
  default:
    throw std::runtime_error("plugin registered an invalid component kind");
  }
  if (source.semantic_type_count != 0 && source.semantic_types == nullptr) {
    throw std::runtime_error(
        "plugin contract contains a null semantic_types array");
  }
  for (std::size_t index = 0; index < source.semantic_type_count; ++index) {
    auto const &item = source.semantic_types[index];
    std::vector<int> shape;
    if (item.shape.size != 0 && item.shape.data == nullptr) {
      throw std::runtime_error("plugin semantic type contains a null shape");
    }
    shape.assign(item.shape.data, item.shape.data + item.shape.size);
    result.semantic_types.push_back(
        {item.id, item.scalar_type, std::move(shape), item.dimensions,
         centering(item.centering), item.sampling,
         persistence(item.persistence), item.conservation_role});
  }
  if (source.field_count != 0 && source.fields == nullptr) {
    throw std::runtime_error("plugin contract contains a null field array");
  }
  for (std::size_t index = 0; index < source.field_count; ++index) {
    auto const &item = source.fields[index];
    result.fields.push_back({item.semantic_type_id, centering(item.centering),
                             item.components, item.scalar_type,
                             persistence(item.persistence),
                             item.checkpoint_policy, item.transfer_policy});
  }
  result.owns = span_strings(source.owns);
  result.provides = span_strings(source.provides);
  result.requirements = span_strings(source.requirements);
  result.create_authority = span_strings(source.create_authority);
  result.flux_contribute_authority =
      span_strings(source.flux_contribute_authority);
  result.source_contribute_authority =
      span_strings(source.source_contribute_authority);
  if (source.task_count != 0 && source.tasks == nullptr) {
    throw std::runtime_error("plugin contract contains a null task array");
  }
  for (std::size_t index = 0; index < source.task_count; ++index) {
    auto const &item = source.tasks[index];
    result.tasks.push_back(
        {item.id, span_strings(item.reads), span_strings(item.creates),
         span_strings(item.flux_contributions),
         span_strings(item.source_contributions), item.footprint_lower,
         item.footprint_upper, item.scope,
         item.integration_form == nullptr ? "" : item.integration_form,
         item.requires_synchronized_hierarchy != 0});
  }
  if (source.parameter_count != 0 && source.parameters == nullptr) {
    throw std::runtime_error("plugin contract contains a null parameter array");
  }
  for (std::size_t index = 0; index < source.parameter_count; ++index) {
    auto const &item = source.parameters[index];
    result.parameters.emplace(
        item.name, compiler::ParameterPolicy{
                       parameter_kind(item.kind), parameter_default(item),
                       item.mutable_at == nullptr
                           ? std::nullopt
                           : std::optional<std::string>(item.mutable_at)});
  }
  if (source.exposed_field_count != 0 && source.exposed_fields == nullptr) {
    throw std::runtime_error(
        "plugin contract contains a null exposed-field array");
  }
  for (std::size_t index = 0; index < source.exposed_field_count; ++index) {
    auto const &item = source.exposed_fields[index];
    result.exposed_fields.emplace(item.name, item.semantic_type_id);
  }
  return result;
}

struct RegistrationContext {
  std::map<std::string, LoadedComponent> components;
};

compiler::ResolvedNode resolved_node(pyquokka_graph_node_v1 const &source,
                                     std::int64_t index) {
  using compiler::NodeOp;
  using compiler::SafePoint;
  using compiler::TimePoint;

  auto const operation = [&] {
    switch (source.kind) {
    case PYQUOKKA_NODE_BEGIN_COARSE_STEP_V1:
      return NodeOp::BeginCoarseStep;
    case PYQUOKKA_NODE_MAYBE_REGRID_V1:
      return NodeOp::MaybeRegrid;
    case PYQUOKKA_NODE_ZERO_FLUX_REGISTER_V1:
      return NodeOp::ZeroFluxRegister;
    case PYQUOKKA_NODE_FILL_GHOSTS_V1:
      return NodeOp::FillGhosts;
    case PYQUOKKA_NODE_ADVANCE_V1:
      return NodeOp::Advance;
    case PYQUOKKA_NODE_FILL_PATCH_V1:
      return NodeOp::FillPatch;
    case PYQUOKKA_NODE_COMMIT_FINE_SUBSTEP_V1:
      return NodeOp::CommitFineSubstep;
    case PYQUOKKA_NODE_REFLUX_V1:
      return NodeOp::Reflux;
    case PYQUOKKA_NODE_AVERAGE_DOWN_V1:
      return NodeOp::AverageDown;
    case PYQUOKKA_NODE_DIAGNOSTICS_V1:
      return NodeOp::Diagnostics;
    case PYQUOKKA_NODE_STEERING_SAFE_POINT_V1:
      return NodeOp::SteeringSafePoint;
    case PYQUOKKA_NODE_OPTIONAL_CHECKPOINT_V1:
      return NodeOp::OptionalCheckpoint;
    case PYQUOKKA_NODE_COMMIT_COARSE_STEP_V1:
      return NodeOp::CommitCoarseStep;
    default:
      throw std::runtime_error("integrator emitted an invalid node kind");
    }
  }();
  compiler::ResolvedNode node(index, operation);
  if (source.level >= 0)
    node.level = source.level;
  node.time = [&]() -> std::optional<TimePoint> {
    switch (source.time) {
    case PYQUOKKA_TIME_NONE_V1:
      return std::nullopt;
    case PYQUOKKA_TIME_T_V1:
      return TimePoint::Start;
    case PYQUOKKA_TIME_HALF_V1:
      return TimePoint::Midpoint;
    case PYQUOKKA_TIME_FULL_V1:
      return TimePoint::End;
    }
    throw std::runtime_error("integrator emitted an invalid time point");
  }();
  if (source.dt_divisor < 0) {
    throw std::runtime_error("integrator emitted a negative timestep divisor");
  }
  if (source.dt_divisor > 0)
    node.dt_divisor = source.dt_divisor;
  if (operation == NodeOp::Advance) {
    if (source.stage_index < 0 || source.stage_count <= 0 ||
        source.stage_index >= source.stage_count ||
        !std::isfinite(source.stage_time) || source.stage_time < 0.0 ||
        source.stage_time > 1.0 || !std::isfinite(source.start_weight) ||
        !std::isfinite(source.input_weight) ||
        !std::isfinite(source.rhs_weight) ||
        !std::isfinite(source.flux_weight)) {
      throw std::runtime_error("integrator emitted an invalid explicit stage");
    }
    node.stage_index = source.stage_index;
    node.stage_count = source.stage_count;
    node.stage_time = source.stage_time;
    node.start_weight = source.start_weight;
    node.input_weight = source.input_weight;
    node.rhs_weight = source.rhs_weight;
    node.flux_weight = source.flux_weight;
  }
  if (source.coarse_temporal_interpolation != 0 &&
      source.coarse_temporal_interpolation != 1) {
    throw std::runtime_error(
        "integrator emitted an invalid temporal interpolation flag");
  }
  if (source.coarse_temporal_interpolation != 0 &&
      operation != NodeOp::FillPatch) {
    throw std::runtime_error(
        "temporal interpolation is only valid for fill-patch nodes");
  }
  node.coarse_temporal_interpolation =
      source.coarse_temporal_interpolation != 0;
  if (operation == NodeOp::SteeringSafePoint)
    node.safe_point = SafePoint::AfterCoarseStep;
  return node;
}

} // namespace

namespace {
struct CompiledCatalog {
  std::map<std::string, LoadedComponent> components;
  std::vector<CompiledPluginRecord> plugins;
  std::vector<std::string> errors;
};

CompiledCatalog &catalog() {
  static CompiledCatalog value;
  return value;
}
} // namespace

void register_compiled_plugin(plugin::Plugin const &plugin) noexcept {
  RegistrationContext context;
  auto &target = catalog();
  if (std::any_of(
          target.plugins.begin(), target.plugins.end(),
          [&](auto const &record) { return record.id == plugin.id(); })) {
    target.errors.push_back("duplicate source plugin " + plugin.id());
    return;
  }
  try {
    plugin.visit_components([&](pyquokka_component_v1 const &component) {
      auto contract = copy_contract(component);
      auto const component_id = contract.component_id;
      if (!context.components
               .emplace(component_id,
                        LoadedComponent{std::move(contract),
                                        reinterpret_cast<std::uintptr_t>(
                                            component.component_api)})
               .second) {
        throw std::runtime_error("duplicate component " + component_id);
      }
    });
  } catch (std::exception const &error) {
    target.errors.push_back(error.what());
    return;
  } catch (...) {
    target.errors.push_back("compiled plugin registration failed");
    return;
  }
  for (auto &[component_id, component] : context.components) {
    if (!target.components.emplace(component_id, std::move(component)).second) {
      target.errors.push_back("duplicate compiled component " + component_id);
    }
  }
  CompiledPluginRecord record{plugin.id(), plugin.version(), {}};
  for (auto const &[component_id, component] : context.components) {
    static_cast<void>(component);
    record.components.push_back(component_id);
  }
  target.plugins.push_back(std::move(record));
}

std::map<std::string, LoadedComponent> const &compiled_components() {
  auto const &source = catalog();
  if (!source.errors.empty()) {
    throw std::runtime_error(source.errors.front());
  }
  return source.components;
}

std::vector<CompiledPluginRecord> const &compiled_plugin_records() {
  static_cast<void>(compiled_components());
  return catalog().plugins;
}

std::vector<compiler::ResolvedNode>
expand_integrator(std::uintptr_t api_pointer, int max_level,
                  int refinement_ratio, bool subcycling) {
  if (api_pointer == 0)
    throw std::runtime_error("integrator has a null API");
  auto const &api =
      *reinterpret_cast<pyquokka_integrator_api_v1 const *>(api_pointer);
  if (api.expand == nullptr) {
    throw std::runtime_error("compiled integrator has no expansion callback");
  }
  std::vector<pyquokka_graph_node_v1> logical;
  auto append = [](void *context, pyquokka_graph_node_v1 const *node) {
    if (node == nullptr)
      return 1;
    static_cast<std::vector<pyquokka_graph_node_v1> *>(context)->push_back(
        *node);
    return 0;
  };
  pyquokka_graph_builder_v1 builder{&logical, append};
  int const status = api.expand(max_level, refinement_ratio,
                                static_cast<int>(subcycling), &builder);
  if (status != 0) {
    throw std::runtime_error(
        "native integrator rejected the requested hierarchy");
  }
  std::vector<compiler::ResolvedNode> result;
  result.reserve(logical.size());
  for (std::size_t index = 0; index < logical.size(); ++index) {
    result.push_back(
        resolved_node(logical[index], static_cast<std::int64_t>(index)));
  }
  return result;
}

} // namespace pyquokka::runtime
