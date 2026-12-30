// ABOUTME: Implements the native compiled-component catalog and integrator expansion.
// ABOUTME: Reads typed C++ plugin contracts directly without C-ABI lowering.
#include "component_catalog.hpp"

#include <pyquokka/source/v1/plugin.hpp>

#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <utility>

namespace pyquokka::runtime {
namespace {

std::string component_kind_name(plugin::ComponentKind kind) {
  switch (kind) {
  case plugin::ComponentKind::operator_component:
    return "operator";
  case plugin::ComponentKind::integrator:
    return "integrator";
  case plugin::ComponentKind::diagnostic:
    return "diagnostic";
  }
  throw std::runtime_error("plugin registered an invalid component kind");
}

std::string scope_name(plugin::Scope scope) {
  switch (scope) {
  case plugin::Scope::level:
    return "level";
  case plugin::Scope::hierarchy:
    return "hierarchy";
  }
  throw std::runtime_error("plugin task has an invalid scope");
}

std::string parameter_kind_name(plugin::ParameterKind kind) {
  switch (kind) {
  case plugin::ParameterKind::integer:
    return "int";
  case plugin::ParameterKind::real:
    return "real";
  case plugin::ParameterKind::real_vector:
    return "real_vector";
  case plugin::ParameterKind::family_real:
    return "family_real";
  case plugin::ParameterKind::semantic_type:
    return "semantic_type";
  }
  throw std::runtime_error("plugin parameter has an invalid kind");
}

compiler::Value parameter_default(plugin::Parameter const &value) {
  switch (value.kind()) {
  case plugin::ParameterKind::integer:
    return value.default_int();
  case plugin::ParameterKind::real:
    return value.default_real();
  case plugin::ParameterKind::real_vector: {
    compiler::Value::Array result;
    result.reserve(value.default_real_vector().size());
    for (amrex::Real item : value.default_real_vector()) {
      result.emplace_back(item);
    }
    return result;
  }
  case plugin::ParameterKind::family_real:
    return value.default_real();
  case plugin::ParameterKind::semantic_type:
    return value.default_semantic_type().empty()
               ? compiler::Value(nullptr)
               : compiler::Value(value.default_semantic_type());
  }
  throw std::runtime_error("plugin parameter has an invalid default kind");
}

void append_unique(std::vector<std::string> const &source,
                   std::vector<std::string> &target) {
  for (auto const &value : source) {
    if (std::find(target.begin(), target.end(), value) == target.end()) {
      target.push_back(value);
    }
  }
}

compiler::SemanticType
convert_semantic_type(plugin::SemanticType const &source) {
  return {source.id(),
          source.value_type_value(),
          source.shape_value(),
          source.dimensions_value(),
          source.layout_value(),
          source.sampling_value(),
          source.persistence_value(),
          source.evolution_value(),
          source.measure_value(),
          source.frame_value()};
}

compiler::ComponentContract build_contract(plugin::Component const &component) {
  compiler::ComponentContract result;
  result.component_id = component.id();
  result.kind = component_kind_name(component.kind());
  for (auto const &item : component.semantic_types()) {
    result.semantic_types.push_back(convert_semantic_type(item));
  }
  for (auto const &field : component.fields()) {
    auto const &semantic = field.semantic_type();
    result.semantic_types.push_back(convert_semantic_type(semantic));
    result.fields.push_back({semantic.id(),
                             semantic.layout_value(),
                             field.components(),
                             semantic.value_type_value(),
                             semantic.persistence_value(),
                             semantic.evolution_value(),
                             field.checkpoint_policy_value(),
                             field.amr_policy_value(),
                             field.family(),
                             field.family().empty() ? 0 : field.components(),
                             0,
                             {},
                             field.interpolation_carrier(),
                             field.interpolation_coefficient(),
                             {},
                             field.is_spatial_vector()});
  }
  result.owns = component.owns();
  result.provides = component.provides_list();
  result.requirements = component.requirements_list();
  for (auto const &task : component.tasks()) {
    append_unique(task.creates_list(), result.create_authority);
    append_unique(task.flux_contributions_list(),
                  result.flux_contribute_authority);
    append_unique(task.source_contributions_list(),
                  result.source_contribute_authority);
    std::vector<compiler::ReadStencilContract> read_stencils;
    read_stencils.reserve(task.read_stencils().size());
    for (auto const &entry : task.read_stencils()) {
      read_stencils.push_back({entry.resource, entry.stencil});
    }
    std::vector<compiler::FamilyUseContract> family_uses;
    family_uses.reserve(task.family_uses().size());
    for (auto const &use : task.family_uses()) {
      family_uses.push_back(
          {use.field, use.family, use.member_components, use.resource});
    }
    result.tasks.push_back({task.id(), task.reads_list(),
                            std::move(read_stencils), task.creates_list(),
                            task.flux_contributions_list(),
                            task.source_contributions_list(),
                            task.footprint_lower(), task.footprint_upper(),
                            scope_name(task.scope_value()),
                            task.integration_form(),
                            task.requires_synchronized_hierarchy_value(),
                            std::move(family_uses)});
  }
  for (auto const &parameter : component.parameters()) {
    result.parameters.emplace(
        parameter.name(),
        compiler::ParameterPolicy{
            parameter_kind_name(parameter.kind()),
            parameter_default(parameter),
            parameter.mutable_at_value().empty()
                ? std::nullopt
                : std::optional<std::string>(parameter.mutable_at_value()),
            parameter.family()});
  }
  for (auto const &exposed : component.exposed_fields()) {
    result.exposed_fields.emplace(exposed.name, exposed.semantic_type_id);
  }
  return result;
}

compiler::ResolvedNode resolved_node(plugin::ScheduleNode const &source,
                                     std::int64_t index) {
  using compiler::NodeOp;
  using compiler::SafePoint;
  using compiler::TimePoint;

  auto const operation = [&] {
    switch (source.kind) {
    case plugin::ScheduleNodeKind::begin_subcycle:
      return NodeOp::BeginSubcycle;
    case plugin::ScheduleNodeKind::end_subcycle:
      return NodeOp::EndSubcycle;
    case plugin::ScheduleNodeKind::apply_split_sources:
      return NodeOp::ApplySplitSources;
    case plugin::ScheduleNodeKind::select_timestep:
      return NodeOp::SelectTimestep;
    case plugin::ScheduleNodeKind::begin_coarse_step:
      return NodeOp::BeginCoarseStep;
    case plugin::ScheduleNodeKind::maybe_regrid:
      return NodeOp::MaybeRegrid;
    case plugin::ScheduleNodeKind::zero_flux_register:
      return NodeOp::ZeroFluxRegister;
    case plugin::ScheduleNodeKind::fill_ghosts:
      return NodeOp::FillGhosts;
    case plugin::ScheduleNodeKind::advance:
      return NodeOp::Advance;
    case plugin::ScheduleNodeKind::fill_patch:
      return NodeOp::FillPatch;
    case plugin::ScheduleNodeKind::commit_fine_substep:
      return NodeOp::CommitFineSubstep;
    case plugin::ScheduleNodeKind::reflux:
      return NodeOp::Reflux;
    case plugin::ScheduleNodeKind::average_down:
      return NodeOp::AverageDown;
    case plugin::ScheduleNodeKind::diagnostics:
      return NodeOp::Diagnostics;
    case plugin::ScheduleNodeKind::steering_safe_point:
      return NodeOp::SteeringSafePoint;
    case plugin::ScheduleNodeKind::optional_checkpoint:
      return NodeOp::OptionalCheckpoint;
    case plugin::ScheduleNodeKind::commit_coarse_step:
      return NodeOp::CommitCoarseStep;
    }
    throw std::runtime_error("integrator emitted an invalid node kind");
  }();
  compiler::ResolvedNode node(index, operation);
  node.repeat_count = source.repeat_count;
  if (source.level >= 0) {
    node.level = source.level;
  }
  node.time = [&]() -> std::optional<TimePoint> {
    switch (source.time) {
    case plugin::TimePoint::none:
      return std::nullopt;
    case plugin::TimePoint::start:
      return TimePoint::Start;
    case plugin::TimePoint::midpoint:
      return TimePoint::Midpoint;
    case plugin::TimePoint::end:
      return TimePoint::End;
    }
    throw std::runtime_error("integrator emitted an invalid time point");
  }();
  if (source.dt_divisor < 0) {
    throw std::runtime_error("integrator emitted a negative timestep divisor");
  }
  if (source.dt_divisor > 0) {
    node.dt_divisor = source.dt_divisor;
  }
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
  if (source.coarse_temporal_interpolation && operation != NodeOp::FillPatch) {
    throw std::runtime_error(
        "temporal interpolation is only valid for fill-patch nodes");
  }
  node.coarse_temporal_interpolation = source.coarse_temporal_interpolation;
  if (operation == NodeOp::SteeringSafePoint) {
    node.safe_point = SafePoint::AfterCoarseStep;
  }
  return node;
}

struct CompiledCatalog {
  // std::deque keeps plugin::Component addresses stable across registrations.
  std::deque<plugin::Plugin> owned_plugins;
  std::map<std::string, LoadedComponent> components;
  std::vector<CompiledPluginRecord> plugins;
  std::vector<std::string> errors;
};

CompiledCatalog &catalog() {
  static CompiledCatalog value;
  return value;
}

} // namespace

void register_compiled_plugin(plugin::Plugin (*factory)()) noexcept {
  auto &target = catalog();
  try {
    if (factory == nullptr) {
      target.errors.emplace_back("compiled plugin factory is null");
      return;
    }
    plugin::Plugin plugin = factory();
    if (std::any_of(
            target.plugins.begin(), target.plugins.end(),
            [&](auto const &record) { return record.id == plugin.id(); })) {
      target.errors.push_back("duplicate source plugin " + plugin.id());
      return;
    }
    std::map<std::string, compiler::ComponentContract> staged_contracts;
    std::vector<std::string> component_ids;
    component_ids.reserve(plugin.components().size());
    for (auto const &component : plugin.components()) {
      auto contract = build_contract(component);
      auto const id = contract.component_id;
      if (target.components.contains(id) || staged_contracts.contains(id)) {
        target.errors.push_back("duplicate compiled component " + id);
        return;
      }
      staged_contracts.emplace(id, std::move(contract));
      component_ids.push_back(id);
    }
    // Commit atomically: push into pointer-stable deque before storing pointers.
    target.owned_plugins.push_back(std::move(plugin));
    auto const &stored = target.owned_plugins.back();
    for (auto const &component : stored.components()) {
      auto const &id = component.id();
      target.components.emplace(
          id, LoadedComponent{std::move(staged_contracts.at(id)), &component});
    }
    target.plugins.push_back(CompiledPluginRecord{
        stored.id(), stored.version(), std::move(component_ids)});
  } catch (std::exception const &error) {
    try {
      target.errors.push_back(error.what());
    } catch (...) {
    }
  } catch (...) {
    try {
      target.errors.emplace_back("compiled plugin registration failed");
    } catch (...) {
    }
  }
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
expand_integrator(plugin::Component const *component, int max_level,
                  int refinement_ratio, bool subcycling, bool split_sources) {
  if (component == nullptr) {
    throw std::runtime_error("integrator has a null component");
  }
  if (!component->has_integrator_expansion()) {
    throw std::runtime_error("compiled integrator has no expansion callback");
  }
  std::vector<plugin::ScheduleNode> logical;
  try {
    logical =
        component->expand_integrator(max_level, refinement_ratio, subcycling,
                                     split_sources);
  } catch (std::exception const &error) {
    throw std::runtime_error(
        std::string("native integrator rejected the requested hierarchy: ") +
        error.what());
  } catch (...) {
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
