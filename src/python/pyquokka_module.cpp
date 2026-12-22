// ABOUTME: Defines the _native nanobind module: plan inspection, compiled
// components, and kernels. ABOUTME: Exposes the compiled plan forms, including
// bound nodes, as read-only Python objects.
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <pyquokka/generated/build_identity.hpp>

#include "amr_driver_bindings.hpp"
#include "checkpoint_bindings.hpp"
#include "component_catalog.hpp"
#include "execution_bindings.hpp"
#include "fatal_error_bindings.hpp"
#include "graph.hpp"
#include "value_conversion.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace nb = nanobind;

namespace {

using pyquokka::compiler::CompileInput;
using pyquokka::compiler::ComponentContract;
using pyquokka::compiler::ComponentInstance;
using pyquokka::compiler::FieldSchema;
using pyquokka::compiler::ParameterPolicy;
using pyquokka::compiler::ResolvedNode;
using pyquokka::compiler::SemanticType;
using pyquokka::compiler::TaskContract;
using pyquokka::compiler::Value;
using pyquokka::native::value_to_python;

template <typename T> nb::tuple vector_to_tuple(std::vector<T> const &items) {
  nb::list result;
  for (auto const &item : items) {
    result.append(nb::cast(item));
  }
  return nb::tuple(result);
}

std::vector<pyquokka::runtime::CompiledPluginRecord> sorted_plugin_records() {
  auto records = pyquokka::runtime::compiled_plugin_records();
  std::sort(records.begin(), records.end(),
            [](auto const &left, auto const &right) {
              return left.id < right.id;
            });
  for (auto &record : records) {
    std::sort(record.components.begin(), record.components.end());
  }
  return records;
}

std::optional<std::string> optional_string(nb::handle value) {
  return value.is_none() ? std::nullopt
                         : std::optional(nb::cast<std::string>(value));
}

Value::Object object_from_python(nb::handle value) {
  return pyquokka::native::object_from_python(value, "value", "native graph");
}

CompileInput compile_input_from_python(nb::dict raw) {
  CompileInput input;
  if (raw.contains("compiled_components")) {
    throw pyquokka::compiler::ContractFailure(
        "compiled-component provenance is resolved by the native catalog");
  }
  input.dimension = nb::cast<int>(raw["dimension"]);
  auto mesh = nb::cast<nb::dict>(raw["mesh"]);
  input.mesh = pyquokka::compiler::MeshConfiguration{
      input.dimension,
      nb::cast<std::vector<double>>(mesh["lower"]),
      nb::cast<std::vector<double>>(mesh["upper"]),
      nb::cast<std::vector<int>>(mesh["base_cells"]),
      nb::cast<int>(mesh["max_grid_size"]),
      nb::cast<int>(mesh["max_level"]),
      nb::cast<int>(mesh["refinement_ratio"]),
      nb::cast<int>(mesh["regrid_interval"]),
      nb::cast<bool>(mesh["subcycling"]),
      nb::cast<std::vector<int>>(mesh["periodic"]),
      {}};
  for (auto const &[lower, upper] :
       nb::cast<std::vector<std::pair<std::string, std::string>>>(
           mesh["boundaries"])) {
    input.mesh.boundaries.push_back(
        {pyquokka::compiler::parse_boundary_kind(lower),
         pyquokka::compiler::parse_boundary_kind(upper)});
  }
  std::vector<pyquokka::plugin::Component const *> integrator_components;
  auto const &catalog = pyquokka::runtime::compiled_components();
  for (auto item : nb::borrow<nb::list>(raw["components"])) {
    auto component = nb::cast<nb::dict>(item);
    if (component.contains("contract") || component.contains("api_pointer")) {
      throw pyquokka::compiler::ContractFailure(
          "component contracts and executable addresses are resolved by the "
          "native catalog");
    }
    auto const component_id = nb::cast<std::string>(component["component_id"]);
    auto const found = catalog.find(component_id);
    if (found == catalog.end()) {
      throw pyquokka::compiler::ContractFailure(
          "component " + component_id +
          " is not present in the native compiled catalog");
    }
    auto const role = nb::cast<std::string>(component["role"]);
    input.components.push_back(
        ComponentInstance{nb::cast<std::string>(component["instance_id"]), role,
                          found->second.contract,
                          object_from_python(component["supplied_parameters"]),
                          found->second.component});
    if (role == "integrator" &&
        input.components.back().contract.kind == "integrator") {
      integrator_components.push_back(found->second.component);
    }
  }
  for (auto [semantic_type_id, callback] :
       nb::cast<nb::dict>(raw["initial_conditions"])) {
    input.initial_conditions.emplace(nb::cast<std::string>(semantic_type_id),
                                     nb::cast<std::string>(callback));
  }
  input.refinement_policy = optional_string(raw["refinement_policy"]);
  input.refinement_field = optional_string(raw["refinement_field"]);
  for (auto item : nb::borrow<nb::list>(raw["steering_handlers"])) {
    input.steering_handlers.push_back(object_from_python(item));
  }
  for (auto const &record : sorted_plugin_records()) {
    Value::Array components;
    for (auto const &component_id : record.components) {
      components.emplace_back(component_id);
    }
    input.compiled_components.push_back({{"components", std::move(components)},
                                         {"id", record.id},
                                         {"version", record.version}});
  }
  if (integrator_components.size() == 1) {
    input.integrator_nodes = pyquokka::runtime::expand_integrator(
        integrator_components.front(), input.mesh.max_level,
        input.mesh.refinement_ratio, input.mesh.subcycling,
        pyquokka::compiler::has_split_sources(input.components));
  }
  return input;
}

} // namespace

NB_MODULE(PYQUOKKA_MODULE_NAME, module) {
  module.doc() = "PyQuokka native graph compiler and AMR runtime";
  module.attr("spacedim") = PYQUOKKA_SPACEDIM;
  pyquokka::native::bind_fatal_errors(module);
  bind_native_amr_driver(module);
  bind_native_checkpoint(module);
  pyquokka::native::bind_native_execution(module);
  nb::exception<pyquokka::compiler::ContractFailure>(module,
                                                     "NativeContractError");
  nb::exception<pyquokka::compiler::GraphFailure>(module,
                                                  "NativeGraphValidationError");
  nb::class_<SemanticType>(module, "SemanticType")
      .def_ro("id", &SemanticType::id)
      .def_prop_ro("scalar_type",
                   [](SemanticType const &value) {
                     return std::string(
                         pyquokka::compiler::value_type_name(value.value_type));
                   })
      .def_prop_ro("value_type",
                   [](SemanticType const &value) {
                     return std::string(
                         pyquokka::compiler::value_type_name(value.value_type));
                   })
      .def_prop_ro("shape", [](SemanticType const &value) {
        return vector_to_tuple(value.shape);
      })
      .def_prop_ro("dimensions",
                   [](SemanticType const &value) {
                     return pyquokka::compiler::canonical_dimensions(
                         value.dimensions);
                   })
      .def_prop_ro("dimension_exponents",
                   [](SemanticType const &value) {
                     nb::dict out;
                     out["mass"] = static_cast<int>(value.dimensions.mass);
                     out["length"] = static_cast<int>(value.dimensions.length);
                     out["time"] = static_cast<int>(value.dimensions.time);
                     out["temperature"] =
                         static_cast<int>(value.dimensions.temperature);
                     out["current"] =
                         static_cast<int>(value.dimensions.current);
                     return out;
                   })
      .def_prop_ro("centering",
                   [](SemanticType const &value) {
                     return std::string(
                         pyquokka::compiler::centering_name(value.layout));
                   })
      .def_prop_ro("layout",
                   [](SemanticType const &value) {
                     return std::string(
                         pyquokka::compiler::layout_name(value.layout));
                   })
      .def_prop_ro("sampling",
                   [](SemanticType const &value) {
                     return std::string(
                         pyquokka::compiler::sampling_name(value.sampling));
                   })
      .def_prop_ro("persistence",
                   [](SemanticType const &value) {
                     return std::string(pyquokka::compiler::persistence_name(
                         value.persistence));
                   })
      .def_prop_ro("conservation_role",
                   [](SemanticType const &value) {
                     return std::string(
                         pyquokka::compiler::evolution_name(value.evolution));
                   })
      .def_prop_ro("evolution",
                   [](SemanticType const &value) {
                     return std::string(
                         pyquokka::compiler::evolution_name(value.evolution));
                   })
      .def_prop_ro("measure",
                   [](SemanticType const &value) {
                     return std::string(
                         pyquokka::compiler::measure_name(value.measure));
                   })
      .def_prop_ro("frame", [](SemanticType const &value) {
        return std::string(pyquokka::compiler::frame_name(value.frame));
      });
  nb::class_<FieldSchema>(module, "FieldSchema")
      .def_ro("semantic_type_id", &FieldSchema::semantic_type_id)
      .def_prop_ro("centering",
                   [](FieldSchema const &value) {
                     return std::string(
                         pyquokka::compiler::centering_name(value.layout));
                   })
      .def_prop_ro("layout",
                   [](FieldSchema const &value) {
                     return std::string(
                         pyquokka::compiler::layout_name(value.layout));
                   })
      .def_ro("components", &FieldSchema::components)
      .def_ro("family", &FieldSchema::family)
      .def_ro("member_components", &FieldSchema::member_components)
      .def_ro("member_count", &FieldSchema::member_count)
      .def_prop_ro("member_names", [](FieldSchema const &value) {
        return vector_to_tuple(value.member_names);
      })
      .def_prop_ro("scalar_type",
                   [](FieldSchema const &value) {
                     return std::string(
                         pyquokka::compiler::value_type_name(value.value_type));
                   })
      .def_prop_ro("value_type",
                   [](FieldSchema const &value) {
                     return std::string(
                         pyquokka::compiler::value_type_name(value.value_type));
                   })
      .def_prop_ro("persistence",
                   [](FieldSchema const &value) {
                     return std::string(pyquokka::compiler::persistence_name(
                         value.persistence));
                   })
      .def_prop_ro("evolution",
                   [](FieldSchema const &value) {
                     return std::string(
                         pyquokka::compiler::evolution_name(value.evolution));
                   })
      .def_prop_ro("checkpoint_policy",
                   [](FieldSchema const &value) {
                     return std::string(
                         pyquokka::compiler::checkpoint_policy_name(
                             value.checkpoint_policy));
                   })
      .def_prop_ro("transfer_policy",
                   [](FieldSchema const &value) {
                     return std::string(
                         pyquokka::compiler::amr_policy_name(value.amr_policy));
                   })
      .def_prop_ro("amr_policy", [](FieldSchema const &value) {
        return std::string(
            pyquokka::compiler::amr_policy_name(value.amr_policy));
      });
  nb::class_<TaskContract>(module, "TaskContract")
      .def_ro("id", &TaskContract::id)
      .def_prop_ro("reads", [](TaskContract const &value) {
        return vector_to_tuple(value.reads);
      })
      .def_prop_ro("creates", [](TaskContract const &value) {
        return vector_to_tuple(value.creates);
      })
      .def_prop_ro("flux_contributions", [](TaskContract const &value) {
        return vector_to_tuple(value.flux_contributions);
      })
      .def_prop_ro("source_contributions", [](TaskContract const &value) {
        return vector_to_tuple(value.source_contributions);
      })
      .def_prop_ro("footprint", [](TaskContract const &value) {
        return nb::make_tuple(value.footprint_lower, value.footprint_upper);
      })
      .def_ro("scope", &TaskContract::scope)
      .def_ro("requires_synchronized_hierarchy",
              &TaskContract::requires_synchronized_hierarchy);
  nb::class_<ParameterPolicy>(module, "ParameterPolicy")
      .def_ro("kind", &ParameterPolicy::kind)
      .def_ro("family", &ParameterPolicy::family)
      .def_prop_ro("default", [](ParameterPolicy const &value) {
        return value_to_python(value.default_value);
      })
      .def_prop_ro("mutable_at",
                   [](ParameterPolicy const &value) -> nb::object {
                     return value.mutable_at ? nb::cast(*value.mutable_at)
                                             : nb::none();
                   })
      .def_prop_ro("mutable", [](ParameterPolicy const &value) {
        return value.mutable_at.has_value();
      });
  nb::class_<ComponentContract>(module, "ComponentContract")
      .def_ro("component_id", &ComponentContract::component_id)
      .def_ro("kind", &ComponentContract::kind)
      .def_prop_ro("semantic_types", [](ComponentContract const &value) {
        return vector_to_tuple(value.semantic_types);
      })
      .def_prop_ro("fields", [](ComponentContract const &value) {
        return vector_to_tuple(value.fields);
      })
      .def_prop_ro("owns", [](ComponentContract const &value) {
        return vector_to_tuple(value.owns);
      })
      .def_prop_ro("provides", [](ComponentContract const &value) {
        return vector_to_tuple(value.provides);
      })
      .def_prop_ro("requires", [](ComponentContract const &value) {
        return vector_to_tuple(value.requirements);
      })
      .def_prop_ro("create_authority", [](ComponentContract const &value) {
        return vector_to_tuple(value.create_authority);
      })
      .def_prop_ro("flux_contribute_authority",
                   [](ComponentContract const &value) {
                     return vector_to_tuple(value.flux_contribute_authority);
                   })
      .def_prop_ro("source_contribute_authority",
                   [](ComponentContract const &value) {
                     return vector_to_tuple(value.source_contribute_authority);
                   })
      .def_prop_ro("tasks", [](ComponentContract const &value) {
        return vector_to_tuple(value.tasks);
      })
      .def_prop_ro("parameters", [](ComponentContract const &value) {
        nb::dict result;
        for (auto const &[name, policy] : value.parameters) {
          result[nb::str(name.data(), name.size())] = nb::cast(policy);
        }
        return result;
      })
      .def_prop_ro("exposed_fields", [](ComponentContract const &value) {
        nb::dict result;
        for (auto const &[name, semantic_type_id] : value.exposed_fields) {
          result[nb::str(name.data(), name.size())] = semantic_type_id;
        }
        return result;
      });
  nb::class_<ResolvedNode>(module, "ResolvedNode")
      .def_ro("repeat_count", &ResolvedNode::repeat_count)
      .def_prop_ro("index", [](ResolvedNode const &value) { return value.index; })
      .def_prop_ro("kind", [](ResolvedNode const &value) {
        return pyquokka::compiler::node_op_name(value.op);
      })
      .def_prop_ro("level",
                   [](ResolvedNode const &value) -> nb::object {
                     return value.level ? nb::cast(*value.level) : nb::none();
                   })
      .def_prop_ro("reads", [](ResolvedNode const &value) {
        return nb::cast(value.logical_reads());
      })
      .def_prop_ro("creates", [](ResolvedNode const &value) {
        return nb::cast(value.logical_creates());
      })
      .def_prop_ro("contributes",
                   [](ResolvedNode const &) { return nb::tuple(); })
      .def_prop_ro("requires", [](ResolvedNode const &value) {
        return vector_to_tuple(value.requires_predicates);
      })
      .def_prop_ro("forbids", [](ResolvedNode const &value) {
        return vector_to_tuple(value.forbids_predicates);
      })
      .def_prop_ro("establishes", [](ResolvedNode const &value) {
        return vector_to_tuple(value.establishes_predicates);
      })
      .def_prop_ro("invalidates", [](ResolvedNode const &value) {
        return vector_to_tuple(value.invalidates_predicates);
      })
      .def_prop_ro("produces", [](ResolvedNode const &value) {
        return nb::cast(value.logical_creates());
      })
      .def_prop_ro("time",
                   [](ResolvedNode const &value) -> nb::object {
                     if (value.stage_index >= 0)
                       return nb::cast(value.stage_time);
                     return value.time
                                ? nb::cast(pyquokka::compiler::time_point_name(
                                      *value.time))
                                : nb::none();
                   })
      .def_prop_ro("dt",
                   [](ResolvedNode const &value) -> nb::object {
                     if (!value.dt_divisor)
                       return nb::none();
                     return nb::cast(*value.dt_divisor == 1
                                         ? std::string("dt")
                                         : "dt/" +
                                               std::to_string(
                                                   *value.dt_divisor));
                   })
      .def_prop_ro("metadata",
                   [](ResolvedNode const &value) -> nb::object {
                     Value::Object metadata;
                     if (value.coarse_temporal_interpolation) {
                       metadata["coarse_temporal_interpolation"] = true;
                     }
                     if (value.safe_point) {
                       metadata["safe_point"] =
                           pyquokka::compiler::safe_point_name(
                               *value.safe_point);
                     }
                     return value_to_python(Value(std::move(metadata)));
                   })
      .def("canonical", [](ResolvedNode const &value) {
        return value_to_python(value.canonical());
      });
  nb::class_<pyquokka::compiler::StorageBinding>(module, "StorageBinding")
      .def_ro("semantic_type_id",
              &pyquokka::compiler::StorageBinding::semantic_type_id)
      .def_ro("bundle", &pyquokka::compiler::StorageBinding::bundle)
      .def_ro("component_offset",
              &pyquokka::compiler::StorageBinding::component_offset)
      .def_ro("components", &pyquokka::compiler::StorageBinding::components)
      .def_ro("member_count", &pyquokka::compiler::StorageBinding::member_count)
      .def_ro("member_components",
              &pyquokka::compiler::StorageBinding::member_components)
      .def_prop_ro("member_names",
                   [](pyquokka::compiler::StorageBinding const &value) {
                     return vector_to_tuple(value.member_names);
                   })
      .def_ro("ghost_cells", &pyquokka::compiler::StorageBinding::ghost_cells)
      .def_prop_ro("ghost_axes",
                   [](pyquokka::compiler::StorageBinding const &value) {
                     return vector_to_tuple(value.ghost_axes);
                   })
      .def_ro("interpolation_carrier",
              &pyquokka::compiler::StorageBinding::interpolation_carrier)
      .def_prop_ro("interpolation_coefficients",
                   [](pyquokka::compiler::StorageBinding const &value) {
                     return vector_to_tuple(value.interpolation_coefficients);
                   })
      .def_ro("reflects_as_vector",
              &pyquokka::compiler::StorageBinding::reflects_as_vector)
      .def_ro("decides_outflow",
              &pyquokka::compiler::StorageBinding::decides_outflow)
      .def_ro("blocks_inflow",
              &pyquokka::compiler::StorageBinding::blocks_inflow)
      .def_ro("reason", &pyquokka::compiler::StorageBinding::reason)
      .def("canonical", [](pyquokka::compiler::StorageBinding const &value) {
        return value_to_python(value.canonical());
      });
  nb::class_<pyquokka::compiler::SemanticGraph>(module, "SemanticGraph")
      .def("canonical", [](pyquokka::compiler::SemanticGraph const &value) {
        return value_to_python(value.canonical());
      });
  nb::class_<pyquokka::compiler::ResolvedPlan>(module, "ResolvedPlan")
      .def_ro("dimension", &pyquokka::compiler::ResolvedPlan::dimension)
      .def_ro("mesh_epoch", &pyquokka::compiler::ResolvedPlan::mesh_epoch)
      .def_ro("nodes", &pyquokka::compiler::ResolvedPlan::nodes)
      .def_prop_ro("sha256", &pyquokka::compiler::ResolvedPlan::sha256)
      .def("canonical", [](pyquokka::compiler::ResolvedPlan const &value) {
        return value_to_python(value.canonical());
      });
  nb::class_<pyquokka::compiler::MeshConfiguration>(module, "MeshConfiguration")
      .def_ro("dimension", &pyquokka::compiler::MeshConfiguration::dimension)
      .def_ro("lower", &pyquokka::compiler::MeshConfiguration::lower)
      .def_ro("upper", &pyquokka::compiler::MeshConfiguration::upper)
      .def_ro("base_cells", &pyquokka::compiler::MeshConfiguration::base_cells)
      .def_ro("max_grid_size",
              &pyquokka::compiler::MeshConfiguration::max_grid_size)
      .def_ro("max_level", &pyquokka::compiler::MeshConfiguration::max_level)
      .def_ro("refinement_ratio",
              &pyquokka::compiler::MeshConfiguration::refinement_ratio)
      .def_ro("regrid_interval",
              &pyquokka::compiler::MeshConfiguration::regrid_interval)
      .def_ro("subcycling", &pyquokka::compiler::MeshConfiguration::subcycling)
      .def_ro("periodic", &pyquokka::compiler::MeshConfiguration::periodic)
      .def_prop_ro("boundaries",
                   [](pyquokka::compiler::MeshConfiguration const &value) {
                     nb::list result;
                     for (auto const &[lower_kind, upper_kind] :
                          value.boundaries) {
                       result.append(nb::make_tuple(
                           pyquokka::compiler::boundary_kind_name(lower_kind),
                           pyquokka::compiler::boundary_kind_name(upper_kind)));
                     }
                     return nb::tuple(result);
                   });
  nb::class_<pyquokka::compiler::RuntimeParameterBinding>(
      module, "RuntimeParameterBinding")
      .def_ro("instance_id",
              &pyquokka::compiler::RuntimeParameterBinding::instance_id)
      .def_ro("name", &pyquokka::compiler::RuntimeParameterBinding::name)
      .def_ro("kind", &pyquokka::compiler::RuntimeParameterBinding::kind)
      .def_ro("family", &pyquokka::compiler::RuntimeParameterBinding::family)
      .def_prop_ro(
          "value",
          [](pyquokka::compiler::RuntimeParameterBinding const &value) {
            return value_to_python(value.value);
          })
      .def_prop_ro(
          "mutable_at",
          [](pyquokka::compiler::RuntimeParameterBinding const &value)
              -> nb::object {
            return value.mutable_at ? nb::cast(*value.mutable_at) : nb::none();
          });
  nb::class_<pyquokka::compiler::ResourceBinding>(module, "ResourceBinding")
      .def_ro("semantic_type_id",
              &pyquokka::compiler::ResourceBinding::semantic_type_id)
      .def_ro("bundle", &pyquokka::compiler::ResourceBinding::bundle)
      .def_ro("component_offset",
              &pyquokka::compiler::ResourceBinding::component_offset)
      .def_ro("components", &pyquokka::compiler::ResourceBinding::components)
      .def_ro("ghost_cells", &pyquokka::compiler::ResourceBinding::ghost_cells)
      .def_prop_ro("ghost_axes",
                   [](pyquokka::compiler::ResourceBinding const &value) {
                     return vector_to_tuple(value.ghost_axes);
                   });
  nb::class_<pyquokka::compiler::InvocationBinding>(module, "InvocationBinding")
      .def_ro("instance_id",
              &pyquokka::compiler::InvocationBinding::instance_id)
      .def_ro("task_id", &pyquokka::compiler::InvocationBinding::task_id)
      .def_ro("reads", &pyquokka::compiler::InvocationBinding::reads)
      .def_ro("creates", &pyquokka::compiler::InvocationBinding::creates)
      .def_ro("flux_contributions",
              &pyquokka::compiler::InvocationBinding::flux_contributions)
      .def_ro("source_contributions",
              &pyquokka::compiler::InvocationBinding::source_contributions);
  nb::class_<pyquokka::compiler::BoundNode>(module, "BoundNode")
      .def_prop_ro("op",
                   [](pyquokka::compiler::BoundNode const &value) {
                     return std::string(
                         pyquokka::compiler::node_op_name(value.op));
                   })
      .def_prop_ro("level", [](pyquokka::compiler::BoundNode const &value) {
        return value.level;
      })
      .def_prop_ro("requires_predicates",
                   [](pyquokka::compiler::BoundNode const &value) {
                     return vector_to_tuple(value.requires_predicates);
                   })
      .def_prop_ro("forbids_predicates",
                   [](pyquokka::compiler::BoundNode const &value) {
                     return vector_to_tuple(value.forbids_predicates);
                   })
      .def_prop_ro("establishes_predicates",
                   [](pyquokka::compiler::BoundNode const &value) {
                     return vector_to_tuple(value.establishes_predicates);
                   })
      .def_prop_ro("invalidates_predicates",
                   [](pyquokka::compiler::BoundNode const &value) {
                     return vector_to_tuple(value.invalidates_predicates);
                   })
      .def_prop_ro(
          "time_offset",
          [](pyquokka::compiler::BoundNode const &value) -> nb::object {
            return value.time_offset ? nb::cast(*value.time_offset)
                                     : nb::none();
          })
      .def_prop_ro(
          "dt_scale",
          [](pyquokka::compiler::BoundNode const &value) -> nb::object {
            return value.dt_scale ? nb::cast(*value.dt_scale) : nb::none();
          })
      .def_prop_ro("coarse_temporal_interpolation",
                   [](pyquokka::compiler::BoundNode const &value) {
                     return value.coarse_temporal_interpolation;
                   })
      .def_ro("repeat_count", &pyquokka::compiler::BoundNode::repeat_count)
      .def_ro("stage_index", &pyquokka::compiler::BoundNode::stage_index)
      .def_ro("stage_count", &pyquokka::compiler::BoundNode::stage_count)
      .def_ro("start_weight", &pyquokka::compiler::BoundNode::start_weight)
      .def_ro("input_weight", &pyquokka::compiler::BoundNode::input_weight)
      .def_ro("rhs_weight", &pyquokka::compiler::BoundNode::rhs_weight)
      .def_ro("flux_weight", &pyquokka::compiler::BoundNode::flux_weight)
      .def_prop_ro(
          "safe_point",
          [](pyquokka::compiler::BoundNode const &value) -> nb::object {
            return value.safe_point
                       ? nb::cast(pyquokka::compiler::safe_point_name(
                             *value.safe_point))
                       : nb::none();
          })
      .def_ro("invocations", &pyquokka::compiler::BoundNode::invocations);
  nb::class_<pyquokka::compiler::ExecutionPlan>(module, "ExecutionPlan")
      .def_ro("mesh_epoch", &pyquokka::compiler::ExecutionPlan::mesh_epoch)
      .def_ro("storage", &pyquokka::compiler::ExecutionPlan::storage)
      .def_ro("mesh", &pyquokka::compiler::ExecutionPlan::mesh)
      .def_ro("parameters", &pyquokka::compiler::ExecutionPlan::parameters)
      .def_ro("bound_nodes", &pyquokka::compiler::ExecutionPlan::bound_nodes)
      .def_prop_ro("sha256", &pyquokka::compiler::ExecutionPlan::sha256)
      .def("canonical", [](pyquokka::compiler::ExecutionPlan const &value) {
        return value_to_python(value.canonical());
      })
      .def("canonical_json",
           [](pyquokka::compiler::ExecutionPlan const &value) {
             return pyquokka::compiler::canonical_json(value.canonical());
           });
  nb::class_<pyquokka::compiler::CompiledPlan>(module, "CompiledPlan")
      .def_ro("semantic_graph",
              &pyquokka::compiler::CompiledPlan::semantic_graph)
      .def_ro("resolved_plan", &pyquokka::compiler::CompiledPlan::resolved_plan)
      .def_ro("execution_plan",
              &pyquokka::compiler::CompiledPlan::execution_plan)
      .def_prop_ro("plan_hash", &pyquokka::compiler::CompiledPlan::plan_hash);
  module.def("compile_graph", [](nb::dict input) {
    return pyquokka::compiler::compile(compile_input_from_python(input));
  });
  module.def("compiled_component_contracts", [] {
    nb::dict result;
    for (auto const &[component_id, component] :
         pyquokka::runtime::compiled_components()) {
      result[nb::str(component_id.data(), component_id.size())] =
          nb::cast(&component.contract, nb::rv_policy::reference);
    }
    return result;
  });
  module.def("compiled_source_plugin_records", [] {
    nb::list result;
    for (auto const &record : sorted_plugin_records()) {
      nb::dict entry;
      entry["id"] = record.id;
      entry["version"] = record.version;
      entry["components"] = record.components;
      result.append(std::move(entry));
    }
    return result;
  });
  module.def("runtime_build_id", [] { return PYQUOKKA_BUILD_ID; });
  module.def("runtime_identity_json",
             [] { return PYQUOKKA_BUILD_IDENTITY_JSON; });
}
