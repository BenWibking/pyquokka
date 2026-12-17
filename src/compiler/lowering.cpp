// ABOUTME: Plans field storage bundles, ghost widths, and execution bindings.
// ABOUTME: Lowers resolved integrator nodes into typed BoundNode invocations.
#include "compiler_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace pyquokka::compiler {
namespace {

ResourceBinding bind_resource(ComponentInstance const &instance,
                              std::string const &name,
                              std::vector<StorageBinding> const &storage,
                              std::string_view contribution_bundle = {},
                              int read_ghost_cells = -1) {
  std::string const semantic_type_id = detail::semantic_type_id_from_resource(
      detail::resolve_resource(instance, name));
  auto const found = std::find_if(
      storage.begin(), storage.end(), [&](StorageBinding const &candidate) {
        return candidate.semantic_type_id == semantic_type_id;
      });
  if (found == storage.end()) {
    throw GraphFailure("cannot bind runtime resource " + name);
  }
  return ResourceBinding{
      semantic_type_id,
      contribution_bundle.empty() ? found->bundle
                                  : std::string(contribution_bundle),
      found->component_offset, found->components,
      read_ghost_cells >= 0 ? read_ghost_cells : found->ghost_cells};
}

std::vector<InvocationBinding>
bind_invocations(std::string_view kind,
                 std::vector<ComponentInstance> const &instances,
                 std::vector<StorageBinding> const &storage) {
  std::vector<InvocationBinding> result;
  for (auto const &instance : instances) {
    if (instance.role != kind) {
      continue;
    }
    for (auto const &task : instance.contract.tasks) {
      int const task_ghost_cells = std::max(std::abs(task.footprint_lower),
                                            std::abs(task.footprint_upper));
      InvocationBinding invocation;
      invocation.instance_id = instance.instance_id;
      invocation.task_id = task.id;
      invocation.component = instance.component;
      for (auto const &resource : task.reads) {
        invocation.reads.push_back(
            bind_resource(instance, resource, storage, {}, task_ghost_cells));
      }
      for (auto const &resource : task.creates) {
        invocation.creates.push_back(
            bind_resource(instance, resource, storage));
      }
      for (auto const &resource : task.flux_contributions) {
        invocation.flux_contributions.push_back(
            bind_resource(instance, resource, storage, "face_flux"));
      }
      for (auto const &resource : task.source_contributions) {
        invocation.source_contributions.push_back(
            bind_resource(instance, resource, storage, "cell_source"));
      }
      result.push_back(std::move(invocation));
    }
  }
  return result;
}

} // namespace

namespace detail {

std::vector<StorageBinding>
plan_storage(std::vector<ComponentInstance> const &instances,
             std::map<std::string, FieldSchema> const &fields) {
  std::vector<StorageBinding> result;
  std::map<std::tuple<pyquokka::Layout, pyquokka::ValueType,
                      pyquokka::Persistence>,
           int>
      offsets;
  for (auto const &[semantic_type_id, field] : fields) {
    int footprint = 0;
    std::string reason = "no stencil consumers";
    for (auto const &instance : instances) {
      for (auto const &task : instance.contract.tasks) {
        bool const reads_field = std::any_of(
            task.reads.begin(), task.reads.end(), [&](std::string const &read) {
              return resolve_resource(instance, read) == semantic_type_id;
            });
        if (reads_field) {
          int const width = std::max(std::abs(task.footprint_lower),
                                     std::abs(task.footprint_upper));
          if (width > footprint) {
            footprint = width;
            reason = task.id + " reads offsets [" +
                     std::to_string(task.footprint_lower) + "," +
                     std::to_string(task.footprint_upper) + "]";
          }
        }
      }
    }
    auto const group =
        std::make_tuple(field.layout, field.value_type, field.persistence);
    int const offset = offsets[group];
    offsets[group] += field.components;
    result.push_back(StorageBinding{
        semantic_type_id,
        field.layout == pyquokka::Layout::cell &&
                field.persistence == pyquokka::Persistence::checkpointed
            ? "cell_state"
            : std::string(centering_name(field.layout)) + "_" +
                  persistence_name(field.persistence),
        offset, field.components, footprint, reason});
  }
  return result;
}

} // namespace detail

std::vector<BoundNode>
bind_nodes(std::vector<ResolvedNode> const &nodes,
           std::vector<ComponentInstance> const &instances,
           std::vector<StorageBinding> const &storage) {
  std::vector<BoundNode> result;
  result.reserve(nodes.size());
  for (auto const &node : nodes) {
    BoundNode bound;
    bound.op = node.op;
    bound.repeat_count = node.repeat_count;
    if (node.op == NodeOp::Advance) {
      bound.invocations = bind_invocations("operator", instances, storage);
      bound.stage_index = node.stage_index;
      bound.stage_count = node.stage_count;
      bound.start_weight = node.start_weight;
      bound.input_weight = node.input_weight;
      bound.rhs_weight = node.rhs_weight;
      bound.flux_weight = node.flux_weight;
      if (node.stage_index >= 0) {
        bound.time_offset = node.stage_time;
      }
    } else if (node.op == NodeOp::Diagnostics) {
      bound.invocations = bind_invocations("diagnostic", instances, storage);
    }
    bound.level = node.level.value_or(0);
    if (node.time && node.stage_index < 0) {
      switch (*node.time) {
      case TimePoint::Start:
        bound.time_offset = 0.0;
        break;
      case TimePoint::Midpoint:
        bound.time_offset = 0.5;
        break;
      case TimePoint::End:
        bound.time_offset = 1.0;
        break;
      }
    }
    if (node.dt_divisor) {
      bound.dt_scale = 1.0 / static_cast<double>(*node.dt_divisor);
    }
    bound.coarse_temporal_interpolation = node.coarse_temporal_interpolation;
    bound.safe_point = node.safe_point;
    result.push_back(std::move(bound));
  }
  return result;
}

} // namespace pyquokka::compiler
