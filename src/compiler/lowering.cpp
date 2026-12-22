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

pyquokka::Stencil resolve_read_stencil(ComponentInstance const &instance,
                                       TaskContract const &task,
                                       std::string const &resource_name,
                                       int dimension) {
  std::string const resolved_target =
      detail::resolve_resource(instance, resource_name);
  bool found_any = false;
  pyquokka::Stencil combined{};
  for (auto const &entry : task.read_stencils) {
    if (entry.resource == resource_name ||
        detail::resolve_resource(instance, entry.resource) == resolved_target) {
      if (!found_any) {
        combined = entry.stencil;
        found_any = true;
      } else {
        for (int axis = 0; axis < dimension && axis < 3; ++axis) {
          auto &dst = combined.axes[static_cast<std::size_t>(axis)];
          auto const &src = entry.stencil.axes[static_cast<std::size_t>(axis)];
          dst.lower = std::min(dst.lower, src.lower);
          dst.upper = std::max(dst.upper, src.upper);
        }
      }
    }
  }
  if (found_any) {
    return combined;
  }
  return pyquokka::Stencil::isotropic_range(task.footprint_lower,
                                            task.footprint_upper, dimension);
}

std::vector<int> axes_vector(pyquokka::Stencil const &stencil, int dimension) {
  std::vector<int> result(static_cast<std::size_t>(dimension), 0);
  for (int axis = 0; axis < dimension && axis < 3; ++axis) {
    result[static_cast<std::size_t>(axis)] = stencil.axis_ghost_width(axis);
  }
  return result;
}

std::string format_stencil_reason(std::string const &task_id,
                                  pyquokka::Stencil const &stencil,
                                  int dimension) {
  bool isotropic = true;
  auto const first = stencil.axes[0];
  for (int axis = 1; axis < dimension && axis < 3; ++axis) {
    if (stencil.axes[static_cast<std::size_t>(axis)] != first) {
      isotropic = false;
      break;
    }
  }
  if (isotropic) {
    return task_id + " reads offsets [" + std::to_string(first.lower) + "," +
           std::to_string(first.upper) + "]";
  }
  std::string out = task_id + " reads axes [";
  for (int axis = 0; axis < dimension && axis < 3; ++axis) {
    if (axis > 0) {
      out += ",";
    }
    auto const &range = stencil.axes[static_cast<std::size_t>(axis)];
    out += "[" + std::to_string(range.lower) + "," +
           std::to_string(range.upper) + "]";
  }
  out += "]";
  return out;
}

ResourceBinding bind_resource(ComponentInstance const &instance,
                              std::string const &name,
                              std::vector<StorageBinding> const &storage,
                              std::string_view contribution_bundle = {},
                              std::vector<int> read_ghost_axes = {}) {
  std::string const semantic_type_id = detail::semantic_type_id_from_resource(
      detail::resolve_resource(instance, name));
  auto const found = std::find_if(
      storage.begin(), storage.end(), [&](StorageBinding const &candidate) {
        return candidate.semantic_type_id == semantic_type_id;
      });
  if (found == storage.end()) {
    throw GraphFailure("cannot bind runtime resource " + name);
  }
  auto const axes =
      read_ghost_axes.empty() ? found->ghost_axes : std::move(read_ghost_axes);
  int max_ghost = 0;
  for (int width : axes) {
    max_ghost = std::max(max_ghost, width);
  }
  return ResourceBinding{
      semantic_type_id,
      contribution_bundle.empty() ? found->bundle
                                  : std::string(contribution_bundle),
      found->component_offset, found->components,
      axes.empty() ? found->ghost_cells : max_ghost, axes};
}

std::vector<InvocationBinding>
bind_invocations(std::string_view kind, bool split_sources,
                 std::vector<ComponentInstance> const &instances,
                 std::vector<StorageBinding> const &storage, int dimension) {
  std::vector<InvocationBinding> result;
  for (auto const &instance : instances) {
    if (instance.role != kind) {
      continue;
    }
    for (auto const &task : instance.contract.tasks) {
      if (is_split_source(task) != split_sources) {
        continue;
      }
      InvocationBinding invocation;
      invocation.instance_id = instance.instance_id;
      invocation.task_id = task.id;
      invocation.component = instance.component;
      for (auto const &resource : task.reads) {
        auto const stencil =
            resolve_read_stencil(instance, task, resource, dimension);
        invocation.reads.push_back(bind_resource(
            instance, resource, storage, {}, axes_vector(stencil, dimension)));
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
             std::map<std::string, FieldSchema> const &fields, int dimension) {
  std::vector<StorageBinding> result;
  std::map<std::tuple<pyquokka::Layout, pyquokka::ValueType,
                      pyquokka::Persistence>,
           int>
      offsets;
  for (auto const &[semantic_type_id, field] : fields) {
    std::vector<int> ghost_axes(static_cast<std::size_t>(dimension), 0);
    int footprint = 0;
    std::string reason = "no stencil consumers";
    for (auto const &instance : instances) {
      for (auto const &task : instance.contract.tasks) {
        for (auto const &read : task.reads) {
          if (resolve_resource(instance, read) != semantic_type_id) {
            continue;
          }
          auto const stencil =
              resolve_read_stencil(instance, task, read, dimension);
          bool widened = false;
          for (int axis = 0; axis < dimension && axis < 3; ++axis) {
            int const axis_width = stencil.axis_ghost_width(axis);
            if (axis_width > ghost_axes[static_cast<std::size_t>(axis)]) {
              ghost_axes[static_cast<std::size_t>(axis)] = axis_width;
              widened = true;
            }
          }
          int const width = stencil.max_ghost_width(dimension);
          if (width > footprint || (widened && width >= footprint)) {
            footprint = std::max(footprint, width);
            reason = format_stencil_reason(task.id, stencil, dimension);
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
        offset, field.components, footprint, reason, std::move(ghost_axes),
        field.interpolation_carrier, field.interpolation_coefficients,
        field.member_count, field.member_components, field.member_names});
  }
  return result;
}

} // namespace detail

std::vector<BoundNode>
bind_nodes(std::vector<ResolvedNode> const &nodes,
           std::vector<ComponentInstance> const &instances,
           std::vector<StorageBinding> const &storage, int dimension) {
  std::vector<BoundNode> result;
  result.reserve(nodes.size());
  for (auto const &node : nodes) {
    BoundNode bound;
    bound.op = node.op;
    bound.repeat_count = node.repeat_count;
    bound.requires_predicates = node.requires_predicates;
    bound.forbids_predicates = node.forbids_predicates;
    bound.establishes_predicates = node.establishes_predicates;
    bound.invalidates_predicates = node.invalidates_predicates;
    if (node.op == NodeOp::Advance) {
      bound.invocations =
          bind_invocations("operator", false, instances, storage, dimension);
      bound.stage_index = node.stage_index;
      bound.stage_count = node.stage_count;
      bound.start_weight = node.start_weight;
      bound.input_weight = node.input_weight;
      bound.rhs_weight = node.rhs_weight;
      bound.flux_weight = node.flux_weight;
      if (node.stage_index >= 0) {
        bound.time_offset = node.stage_time;
      }
    } else if (node.op == NodeOp::ApplySplitSources) {
      bound.invocations =
          bind_invocations("operator", true, instances, storage, dimension);
    } else if (node.op == NodeOp::Diagnostics) {
      bound.invocations =
          bind_invocations("diagnostic", false, instances, storage, dimension);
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
