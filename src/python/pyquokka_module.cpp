// ABOUTME: Defines the _native pybind11 module: plan inspection, compiled
// components, and kernels. ABOUTME: Exposes the compiled plan forms, including
// bound nodes, as read-only Python objects.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <pyquokka/generated/build_identity.hpp>

#include "amr_driver_bindings.hpp"
#include "checkpoint_bindings.hpp"
#include "component_catalog.hpp"
#include "execution_bindings.hpp"
#include "graph.hpp"
#include "value_conversion.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace pybind11::literals;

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

template <typename T> py::tuple vector_to_tuple(std::vector<T> const &items) {
  py::tuple result(items.size());
  for (std::size_t index = 0; index < items.size(); ++index) {
    result[index] = py::cast(items[index]);
  }
  return result;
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

std::optional<std::string> optional_string(py::handle value) {
  return value.is_none() ? std::nullopt
                         : std::optional(py::cast<std::string>(value));
}

Value::Object object_from_python(py::handle value) {
  return pyquokka::native::object_from_python(value, "value", "native graph");
}

CompileInput compile_input_from_python(py::dict raw) {
  CompileInput input;
  if (raw.contains("compiled_components")) {
    throw pyquokka::compiler::ContractFailure(
        "compiled-component provenance is resolved by the native catalog");
  }
  input.dimension = py::cast<int>(raw["dimension"]);
  auto mesh = py::cast<py::dict>(raw["mesh"]);
  input.mesh = pyquokka::compiler::MeshConfiguration{
      input.dimension,
      py::cast<std::vector<double>>(mesh["lower"]),
      py::cast<std::vector<double>>(mesh["upper"]),
      py::cast<std::vector<int>>(mesh["base_cells"]),
      py::cast<int>(mesh["max_grid_size"]),
      py::cast<int>(mesh["max_level"]),
      py::cast<int>(mesh["refinement_ratio"]),
      py::cast<int>(mesh["regrid_interval"]),
      py::cast<bool>(mesh["subcycling"]),
      py::cast<std::vector<int>>(mesh["periodic"])};
  std::vector<pyquokka::plugin::Component const *> integrator_components;
  auto const &catalog = pyquokka::runtime::compiled_components();
  for (auto item : py::reinterpret_borrow<py::list>(raw["components"])) {
    auto component = py::cast<py::dict>(item);
    if (component.contains("contract") || component.contains("api_pointer")) {
      throw pyquokka::compiler::ContractFailure(
          "component contracts and executable addresses are resolved by the "
          "native catalog");
    }
    auto const component_id = py::cast<std::string>(component["component_id"]);
    auto const found = catalog.find(component_id);
    if (found == catalog.end()) {
      throw pyquokka::compiler::ContractFailure(
          "component " + component_id +
          " is not present in the native compiled catalog");
    }
    auto const role = py::cast<std::string>(component["role"]);
    input.components.push_back(
        ComponentInstance{py::cast<std::string>(component["instance_id"]), role,
                          found->second.contract,
                          object_from_python(component["supplied_parameters"]),
                          found->second.component});
    if (role == "integrator" &&
        input.components.back().contract.kind == "integrator") {
      integrator_components.push_back(found->second.component);
    }
  }
  for (auto const &[semantic_type_id, callback] :
       py::cast<py::dict>(raw["initial_conditions"])) {
    input.initial_conditions.emplace(py::cast<std::string>(semantic_type_id),
                                     py::cast<std::string>(callback));
  }
  input.refinement_policy = optional_string(raw["refinement_policy"]);
  input.refinement_field = optional_string(raw["refinement_field"]);
  for (auto item : py::reinterpret_borrow<py::list>(raw["steering_handlers"])) {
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
        input.mesh.refinement_ratio, input.mesh.subcycling);
  }
  return input;
}

} // namespace

PYBIND11_MODULE(_native, module) {
  using namespace pybind11::literals;
  module.doc() = "PyQuokka native graph compiler and AMR runtime";
  bind_native_amr_driver(module);
  bind_native_checkpoint(module);
  pyquokka::native::bind_native_execution(module);
  auto native_contract_error =
      py::exception<pyquokka::compiler::ContractFailure>(module,
                                                         "NativeContractError");
  auto native_graph_error = py::exception<pyquokka::compiler::GraphFailure>(
      module, "NativeGraphValidationError");
  py::class_<SemanticType>(module, "SemanticType")
      .def_readonly("id", &SemanticType::id)
      .def_readonly("scalar_type", &SemanticType::scalar_type)
      .def_property_readonly(
          "shape",
          [](SemanticType const &value) { return vector_to_tuple(value.shape); })
      .def_readonly("dimensions", &SemanticType::dimensions)
      .def_readonly("centering", &SemanticType::centering)
      .def_readonly("sampling", &SemanticType::sampling)
      .def_readonly("persistence", &SemanticType::persistence)
      .def_readonly("conservation_role", &SemanticType::conservation_role);
  py::class_<FieldSchema>(module, "FieldSchema")
      .def_readonly("semantic_type_id", &FieldSchema::semantic_type_id)
      .def_readonly("centering", &FieldSchema::centering)
      .def_readonly("components", &FieldSchema::components)
      .def_readonly("scalar_type", &FieldSchema::scalar_type)
      .def_readonly("persistence", &FieldSchema::persistence)
      .def_readonly("checkpoint_policy", &FieldSchema::checkpoint_policy)
      .def_readonly("transfer_policy", &FieldSchema::transfer_policy);
  py::class_<TaskContract>(module, "TaskContract")
      .def_readonly("id", &TaskContract::id)
      .def_property_readonly(
          "reads",
          [](TaskContract const &value) { return vector_to_tuple(value.reads); })
      .def_property_readonly("creates",
                             [](TaskContract const &value) {
                               return vector_to_tuple(value.creates);
                             })
      .def_property_readonly("flux_contributions",
                             [](TaskContract const &value) {
                               return vector_to_tuple(value.flux_contributions);
                             })
      .def_property_readonly(
          "source_contributions",
          [](TaskContract const &value) {
            return vector_to_tuple(value.source_contributions);
          })
      .def_property_readonly("footprint",
                             [](TaskContract const &value) {
                               return py::make_tuple(value.footprint_lower,
                                                     value.footprint_upper);
                             })
      .def_readonly("scope", &TaskContract::scope)
      .def_readonly("requires_synchronized_hierarchy",
                    &TaskContract::requires_synchronized_hierarchy);
  py::class_<ParameterPolicy>(module, "ParameterPolicy")
      .def_readonly("kind", &ParameterPolicy::kind)
      .def_property_readonly("default",
                             [](ParameterPolicy const &value) {
                               return value_to_python(value.default_value);
                             })
      .def_property_readonly(
          "mutable_at",
          [](ParameterPolicy const &value) -> py::object {
            return value.mutable_at ? py::cast(*value.mutable_at) : py::none();
          })
      .def_property_readonly("mutable", [](ParameterPolicy const &value) {
        return value.mutable_at.has_value();
      });
  py::class_<ComponentContract>(module, "ComponentContract")
      .def_readonly("component_id", &ComponentContract::component_id)
      .def_readonly("kind", &ComponentContract::kind)
      .def_property_readonly("semantic_types",
                             [](ComponentContract const &value) {
                               return vector_to_tuple(value.semantic_types);
                             })
      .def_property_readonly("fields",
                             [](ComponentContract const &value) {
                               return vector_to_tuple(value.fields);
                             })
      .def_property_readonly("owns",
                             [](ComponentContract const &value) {
                               return vector_to_tuple(value.owns);
                             })
      .def_property_readonly("provides",
                             [](ComponentContract const &value) {
                               return vector_to_tuple(value.provides);
                             })
      .def_property_readonly("requires",
                             [](ComponentContract const &value) {
                               return vector_to_tuple(value.requirements);
                             })
      .def_property_readonly("create_authority",
                             [](ComponentContract const &value) {
                               return vector_to_tuple(value.create_authority);
                             })
      .def_property_readonly(
          "flux_contribute_authority",
          [](ComponentContract const &value) {
            return vector_to_tuple(value.flux_contribute_authority);
          })
      .def_property_readonly(
          "source_contribute_authority",
          [](ComponentContract const &value) {
            return vector_to_tuple(value.source_contribute_authority);
          })
      .def_property_readonly("tasks",
                             [](ComponentContract const &value) {
                               return vector_to_tuple(value.tasks);
                             })
      .def_property_readonly("parameters",
                             [](ComponentContract const &value) {
                               py::dict result;
                               for (auto const &[name, policy] :
                                    value.parameters) {
                                 result[py::str(name)] = py::cast(policy);
                               }
                               return result;
                             })
      .def_property_readonly("exposed_fields",
                             [](ComponentContract const &value) {
                               py::dict result;
                               for (auto const &[name, semantic_type_id] :
                                    value.exposed_fields) {
                                 result[py::str(name)] = semantic_type_id;
                               }
                               return result;
                             });
  py::class_<ResolvedNode>(module, "ResolvedNode")
      .def_property_readonly(
          "index", [](ResolvedNode const &value) { return value.index; })
      .def_property_readonly("kind",
                             [](ResolvedNode const &value) {
                               return pyquokka::compiler::node_op_name(
                                   value.op);
                             })
      .def_property_readonly("level",
                             [](ResolvedNode const &value) -> py::object {
                               return value.level ? py::cast(*value.level)
                                                  : py::none();
                             })
      .def_property_readonly("reads",
                             [](ResolvedNode const &value) {
                               return py::cast(value.logical_reads());
                             })
      .def_property_readonly("creates",
                             [](ResolvedNode const &value) {
                               return py::cast(value.logical_creates());
                             })
      .def_property_readonly("contributes",
                             [](ResolvedNode const &) { return py::tuple(); })
      .def_property_readonly("requires",
                             [](ResolvedNode const &) { return py::tuple(); })
      .def_property_readonly("produces",
                             [](ResolvedNode const &value) {
                               return py::cast(value.logical_creates());
                             })
      .def_property_readonly(
          "time",
          [](ResolvedNode const &value) -> py::object {
            if (value.stage_index >= 0)
              return py::cast(value.stage_time);
            return value.time ? py::cast(pyquokka::compiler::time_point_name(
                                    *value.time))
                              : py::none();
          })
      .def_property_readonly(
          "dt",
          [](ResolvedNode const &value) -> py::object {
            if (!value.dt_divisor)
              return py::none();
            return py::cast(*value.dt_divisor == 1
                                ? std::string("dt")
                                : "dt/" + std::to_string(*value.dt_divisor));
          })
      .def_property_readonly(
          "metadata",
          [](ResolvedNode const &value) -> py::object {
            Value::Object metadata;
            if (value.coarse_temporal_interpolation) {
              metadata["coarse_temporal_interpolation"] = true;
            }
            if (value.safe_point) {
              metadata["safe_point"] =
                  pyquokka::compiler::safe_point_name(*value.safe_point);
            }
            return value_to_python(Value(std::move(metadata)));
          })
      .def("canonical", [](ResolvedNode const &value) {
        return value_to_python(value.canonical());
      });
  py::class_<pyquokka::compiler::StorageBinding>(module, "StorageBinding")
      .def_readonly("semantic_type_id",
                    &pyquokka::compiler::StorageBinding::semantic_type_id)
      .def_readonly("bundle", &pyquokka::compiler::StorageBinding::bundle)
      .def_readonly("component_offset",
                    &pyquokka::compiler::StorageBinding::component_offset)
      .def_readonly("components",
                    &pyquokka::compiler::StorageBinding::components)
      .def_readonly("ghost_cells",
                    &pyquokka::compiler::StorageBinding::ghost_cells)
      .def_readonly("reason", &pyquokka::compiler::StorageBinding::reason)
      .def("canonical", [](pyquokka::compiler::StorageBinding const &value) {
        return value_to_python(value.canonical());
      });
  py::class_<pyquokka::compiler::SemanticGraph>(module, "SemanticGraph")
      .def("canonical", [](pyquokka::compiler::SemanticGraph const &value) {
        return value_to_python(value.canonical());
      });
  py::class_<pyquokka::compiler::ResolvedPlan>(module, "ResolvedPlan")
      .def_readonly("dimension", &pyquokka::compiler::ResolvedPlan::dimension)
      .def_readonly("mesh_epoch", &pyquokka::compiler::ResolvedPlan::mesh_epoch)
      .def_readonly("nodes", &pyquokka::compiler::ResolvedPlan::nodes)
      .def_property_readonly("sha256",
                             &pyquokka::compiler::ResolvedPlan::sha256)
      .def("canonical", [](pyquokka::compiler::ResolvedPlan const &value) {
        return value_to_python(value.canonical());
      });
  py::class_<pyquokka::compiler::MeshConfiguration>(module, "MeshConfiguration")
      .def_readonly("dimension",
                    &pyquokka::compiler::MeshConfiguration::dimension)
      .def_readonly("lower", &pyquokka::compiler::MeshConfiguration::lower)
      .def_readonly("upper", &pyquokka::compiler::MeshConfiguration::upper)
      .def_readonly("base_cells",
                    &pyquokka::compiler::MeshConfiguration::base_cells)
      .def_readonly("max_grid_size",
                    &pyquokka::compiler::MeshConfiguration::max_grid_size)
      .def_readonly("max_level",
                    &pyquokka::compiler::MeshConfiguration::max_level)
      .def_readonly("refinement_ratio",
                    &pyquokka::compiler::MeshConfiguration::refinement_ratio)
      .def_readonly("regrid_interval",
                    &pyquokka::compiler::MeshConfiguration::regrid_interval)
      .def_readonly("subcycling",
                    &pyquokka::compiler::MeshConfiguration::subcycling)
      .def_readonly("periodic",
                    &pyquokka::compiler::MeshConfiguration::periodic);
  py::class_<pyquokka::compiler::RuntimeParameterBinding>(
      module, "RuntimeParameterBinding")
      .def_readonly("instance_id",
                    &pyquokka::compiler::RuntimeParameterBinding::instance_id)
      .def_readonly("name", &pyquokka::compiler::RuntimeParameterBinding::name)
      .def_readonly("kind", &pyquokka::compiler::RuntimeParameterBinding::kind)
      .def_property_readonly(
          "value",
          [](pyquokka::compiler::RuntimeParameterBinding const &value) {
            return value_to_python(value.value);
          })
      .def_property_readonly(
          "mutable_at",
          [](pyquokka::compiler::RuntimeParameterBinding const &value)
              -> py::object {
            return value.mutable_at ? py::cast(*value.mutable_at) : py::none();
          });
  py::class_<pyquokka::compiler::ResourceBinding>(module, "ResourceBinding")
      .def_readonly("semantic_type_id",
                    &pyquokka::compiler::ResourceBinding::semantic_type_id)
      .def_readonly("bundle", &pyquokka::compiler::ResourceBinding::bundle)
      .def_readonly("component_offset",
                    &pyquokka::compiler::ResourceBinding::component_offset)
      .def_readonly("components",
                    &pyquokka::compiler::ResourceBinding::components)
      .def_readonly("ghost_cells",
                    &pyquokka::compiler::ResourceBinding::ghost_cells);
  py::class_<pyquokka::compiler::InvocationBinding>(module, "InvocationBinding")
      .def_readonly("instance_id",
                    &pyquokka::compiler::InvocationBinding::instance_id)
      .def_readonly("task_id", &pyquokka::compiler::InvocationBinding::task_id)
      .def_readonly("reads", &pyquokka::compiler::InvocationBinding::reads)
      .def_readonly("creates", &pyquokka::compiler::InvocationBinding::creates)
      .def_readonly("flux_contributions",
                    &pyquokka::compiler::InvocationBinding::flux_contributions)
      .def_readonly(
          "source_contributions",
          &pyquokka::compiler::InvocationBinding::source_contributions);
  py::class_<pyquokka::compiler::BoundNode>(module, "BoundNode")
      .def_property_readonly("op",
                             [](pyquokka::compiler::BoundNode const &value) {
                               return std::string(
                                   pyquokka::compiler::node_op_name(value.op));
                             })
      .def_property_readonly("level",
                             [](pyquokka::compiler::BoundNode const &value) {
                               return value.level;
                             })
      .def_property_readonly(
          "time_offset",
          [](pyquokka::compiler::BoundNode const &value) -> py::object {
            return value.time_offset ? py::cast(*value.time_offset)
                                     : py::none();
          })
      .def_property_readonly(
          "dt_scale",
          [](pyquokka::compiler::BoundNode const &value) -> py::object {
            return value.dt_scale ? py::cast(*value.dt_scale) : py::none();
          })
      .def_property_readonly("coarse_temporal_interpolation",
                             [](pyquokka::compiler::BoundNode const &value) {
                               return value.coarse_temporal_interpolation;
                             })
      .def_readonly("stage_index", &pyquokka::compiler::BoundNode::stage_index)
      .def_readonly("stage_count", &pyquokka::compiler::BoundNode::stage_count)
      .def_readonly("start_weight",
                    &pyquokka::compiler::BoundNode::start_weight)
      .def_readonly("input_weight",
                    &pyquokka::compiler::BoundNode::input_weight)
      .def_readonly("rhs_weight", &pyquokka::compiler::BoundNode::rhs_weight)
      .def_readonly("flux_weight", &pyquokka::compiler::BoundNode::flux_weight)
      .def_property_readonly(
          "safe_point",
          [](pyquokka::compiler::BoundNode const &value) -> py::object {
            return value.safe_point
                       ? py::cast(pyquokka::compiler::safe_point_name(
                             *value.safe_point))
                       : py::none();
          })
      .def_readonly("invocations", &pyquokka::compiler::BoundNode::invocations);
  py::class_<pyquokka::compiler::ExecutionPlan>(module, "ExecutionPlan")
      .def_readonly("mesh_epoch",
                    &pyquokka::compiler::ExecutionPlan::mesh_epoch)
      .def_readonly("storage", &pyquokka::compiler::ExecutionPlan::storage)
      .def_readonly("mesh", &pyquokka::compiler::ExecutionPlan::mesh)
      .def_readonly("parameters",
                    &pyquokka::compiler::ExecutionPlan::parameters)
      .def_readonly("bound_nodes",
                    &pyquokka::compiler::ExecutionPlan::bound_nodes)
      .def_property_readonly("sha256",
                             &pyquokka::compiler::ExecutionPlan::sha256)
      .def("canonical", [](pyquokka::compiler::ExecutionPlan const &value) {
        return value_to_python(value.canonical());
      })
      .def("canonical_json", [](pyquokka::compiler::ExecutionPlan const &value) {
        return pyquokka::compiler::canonical_json(value.canonical());
      });
  py::class_<pyquokka::compiler::CompiledPlan>(module, "CompiledPlan")
      .def_readonly("semantic_graph",
                    &pyquokka::compiler::CompiledPlan::semantic_graph)
      .def_readonly("resolved_plan",
                    &pyquokka::compiler::CompiledPlan::resolved_plan)
      .def_readonly("execution_plan",
                    &pyquokka::compiler::CompiledPlan::execution_plan)
      .def_property_readonly("plan_hash",
                             &pyquokka::compiler::CompiledPlan::plan_hash);
  module.def("compile_graph", [native_contract_error,
                               native_graph_error](py::dict input) {
    try {
      return pyquokka::compiler::compile(compile_input_from_python(input));
    } catch (pyquokka::compiler::ContractFailure const &error) {
      PyErr_SetString(native_contract_error.ptr(), error.what());
      throw py::error_already_set();
    } catch (pyquokka::compiler::GraphFailure const &error) {
      PyErr_SetString(native_graph_error.ptr(), error.what());
      throw py::error_already_set();
    }
  });
  module.def("compiled_component_contracts", [] {
    py::dict result;
    for (auto const &[component_id, component] :
         pyquokka::runtime::compiled_components()) {
      result[py::str(component_id)] =
          py::cast(&component.contract, py::return_value_policy::reference);
    }
    return result;
  });
  module.def("compiled_source_plugin_records", [] {
    py::list result;
    for (auto const &record : sorted_plugin_records()) {
      result.append(py::dict("id"_a = record.id, "version"_a = record.version,
                             "components"_a = record.components));
    }
    return result;
  });
  module.def("runtime_build_id", [] { return PYQUOKKA_BUILD_ID; });
  module.def("runtime_identity_json",
             [] { return PYQUOKKA_BUILD_IDENTITY_JSON; });
}
