// ABOUTME: Defines the _native pybind11 module: plan inspection, plugin
// loading, and kernels. ABOUTME: Exposes the compiled plan forms, including
// bound nodes, as read-only Python objects.
#include <AMReX_MultiFab.H>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include "amr_driver_bindings.hpp"
#include "checkpoint_bindings.hpp"
#include "execution_bindings.hpp"
#include "graph.hpp"
#include "plugin_catalog.hpp"

#include <algorithm>
#include <cstdint>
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
using pyquokka::compiler::Node;
using pyquokka::compiler::ParameterPolicy;
using pyquokka::compiler::SemanticDescriptor;
using pyquokka::compiler::TaskContract;
using pyquokka::compiler::Value;

Value value_from_python(py::handle value) {
  if (value.is_none())
    return nullptr;
  if (py::isinstance<py::bool_>(value))
    return py::cast<bool>(value);
  if (py::isinstance<py::int_>(value)) {
    return py::cast<std::int64_t>(value);
  }
  if (py::isinstance<py::float_>(value))
    return py::cast<double>(value);
  if (py::isinstance<py::str>(value))
    return py::cast<std::string>(value);
  if (py::isinstance<py::dict>(value)) {
    Value::Object result;
    for (auto const &[key, child] : py::reinterpret_borrow<py::dict>(value)) {
      result.emplace(py::cast<std::string>(key), value_from_python(child));
    }
    return result;
  }
  if (py::isinstance<py::sequence>(value)) {
    Value::Array result;
    for (auto const &child : py::reinterpret_borrow<py::sequence>(value)) {
      result.push_back(value_from_python(child));
    }
    return result;
  }
  throw py::type_error("native graph values must be JSON-compatible");
}

py::object value_to_python(Value const &value) {
  return std::visit(
      [](auto const &item) -> py::object {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) {
          return py::none();
        } else if constexpr (std::is_same_v<T, Value::Array>) {
          py::list result;
          for (auto const &child : item)
            result.append(value_to_python(child));
          return std::move(result);
        } else if constexpr (std::is_same_v<T, Value::Object>) {
          py::dict result;
          for (auto const &[key, child] : item) {
            result[py::str(key)] = value_to_python(child);
          }
          return std::move(result);
        } else {
          return py::cast(item);
        }
      },
      value.storage);
}

std::vector<std::string> string_vector(py::handle value) {
  std::vector<std::string> result;
  for (auto const &item : py::reinterpret_borrow<py::sequence>(value)) {
    result.push_back(py::cast<std::string>(item));
  }
  return result;
}

std::optional<std::string> optional_string(py::handle value) {
  return value.is_none() ? std::nullopt
                         : std::optional(py::cast<std::string>(value));
}

Value::Object object_from_python(py::handle value) {
  return std::get<Value::Object>(value_from_python(value).storage);
}

ComponentContract contract_from_python(py::dict raw) {
  ComponentContract result;
  result.component_id = py::cast<std::string>(raw["component_id"]);
  result.kind = py::cast<std::string>(raw["kind"]);
  for (auto item : py::reinterpret_borrow<py::list>(raw["semantics"])) {
    auto descriptor = py::cast<py::dict>(item);
    SemanticDescriptor value;
    value.id = py::cast<std::string>(descriptor["id"]);
    value.scalar_type = py::cast<std::string>(descriptor["scalar_type"]);
    value.shape = py::cast<std::vector<int>>(descriptor["shape"]);
    value.dimensions = py::cast<std::string>(descriptor["dimensions"]);
    value.centering = py::cast<std::string>(descriptor["centering"]);
    value.sampling = py::cast<std::string>(descriptor["sampling"]);
    value.persistence = py::cast<std::string>(descriptor["persistence"]);
    value.conservation_role =
        py::cast<std::string>(descriptor["conservation_role"]);
    result.semantics.push_back(std::move(value));
  }
  for (auto item : py::reinterpret_borrow<py::list>(raw["fields"])) {
    auto field = py::cast<py::dict>(item);
    result.fields.push_back(
        FieldSchema{py::cast<std::string>(field["semantic_id"]),
                    py::cast<std::string>(field["centering"]),
                    py::cast<int>(field["components"]),
                    py::cast<std::string>(field["scalar_type"]),
                    py::cast<std::string>(field["persistence"]),
                    py::cast<std::string>(field["checkpoint_policy"]),
                    py::cast<std::string>(field["transfer_policy"])});
  }
  result.owns = string_vector(raw["owns"]);
  result.provides = string_vector(raw["provides"]);
  result.requirements = string_vector(raw["requires"]);
  result.create_authority = string_vector(raw["create_authority"]);
  result.contribute_authority = string_vector(raw["contribute_authority"]);
  for (auto item : py::reinterpret_borrow<py::list>(raw["tasks"])) {
    auto task = py::cast<py::dict>(item);
    result.tasks.push_back(TaskContract{
        py::cast<std::string>(task["id"]), string_vector(task["reads"]),
        string_vector(task["creates"]), string_vector(task["contributes"]),
        py::cast<int>(task["footprint_lower"]),
        py::cast<int>(task["footprint_upper"]),
        py::cast<std::string>(task["scope"]),
        py::cast<bool>(task["requires_synchronized_hierarchy"])});
  }
  for (auto const &[name, item] : py::cast<py::dict>(raw["parameters"])) {
    auto policy = py::cast<py::dict>(item);
    result.parameters.emplace(
        py::cast<std::string>(name),
        ParameterPolicy{py::cast<std::string>(policy["kind"]),
                        value_from_python(policy["default"]),
                        optional_string(policy["mutable_at"])});
  }
  for (auto const &[name, semantic_id] :
       py::cast<py::dict>(raw["exposed_fields"])) {
    result.exposed_fields.emplace(py::cast<std::string>(name),
                                  py::cast<std::string>(semantic_id));
  }
  return result;
}

Node node_from_python(py::dict raw, std::int64_t index) {
  Node node;
  node.index = index;
  node.kind = py::cast<std::string>(raw["kind"]);
  node.level = raw["level"].is_none()
                   ? std::nullopt
                   : std::optional(py::cast<int>(raw["level"]));
  node.reads = string_vector(raw["reads"]);
  node.creates = string_vector(raw["creates"]);
  node.contributes = string_vector(raw["contributes"]);
  node.requirements = string_vector(raw["requires"]);
  node.produces = string_vector(raw["produces"]);
  node.time = optional_string(raw["time"]);
  node.dt = optional_string(raw["dt"]);
  node.metadata = object_from_python(raw["metadata"]);
  return node;
}

CompileInput compile_input_from_python(py::dict raw) {
  CompileInput input;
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
  std::vector<std::uintptr_t> integrator_api_pointers;
  for (auto item : py::reinterpret_borrow<py::list>(raw["components"])) {
    auto component = py::cast<py::dict>(item);
    ComponentContract contract;
    if (component.contains("native_plugin")) {
      auto plugin = py::cast<std::shared_ptr<pyquokka::runtime::LoadedPlugin>>(
          component["native_plugin"]);
      auto const component_id =
          py::cast<std::string>(component["component_id"]);
      auto const found = plugin->components.find(component_id);
      if (found == plugin->components.end()) {
        throw py::key_error("native plugin does not contain " + component_id);
      }
      contract = found->second.contract;
      if (std::find_if(input.plugins.begin(), input.plugins.end(),
                       [&plugin](auto const &existing) {
                         return existing.get() == plugin.get();
                       }) == input.plugins.end()) {
        input.plugins.push_back(std::move(plugin));
      }
    } else {
      contract =
          contract_from_python(py::cast<py::dict>(component["contract"]));
    }
    input.components.push_back(ComponentInstance{
        py::cast<std::string>(component["instance_id"]),
        py::cast<std::string>(component["role"]), std::move(contract),
        object_from_python(component["supplied_parameters"]),
        py::cast<std::uintptr_t>(component["api_pointer"])});
    if (py::cast<std::string>(component["role"]) == "integrator" &&
        input.components.back().contract.kind == "integrator") {
      integrator_api_pointers.push_back(
          py::cast<std::uintptr_t>(component["api_pointer"]));
    }
  }
  for (auto const &[semantic_id, callback] :
       py::cast<py::dict>(raw["initial_conditions"])) {
    input.initial_conditions.emplace(py::cast<std::string>(semantic_id),
                                     py::cast<std::string>(callback));
  }
  input.refinement_policy = optional_string(raw["refinement_policy"]);
  input.refinement_field = optional_string(raw["refinement_field"]);
  for (auto item : py::reinterpret_borrow<py::list>(raw["steering_handlers"])) {
    input.steering_handlers.push_back(object_from_python(item));
  }
  for (auto item : py::reinterpret_borrow<py::list>(raw["plugin_artifacts"])) {
    input.plugin_artifacts.push_back(object_from_python(item));
  }
  if (integrator_api_pointers.size() == 1) {
    input.integrator_nodes = pyquokka::runtime::expand_integrator(
        integrator_api_pointers.front(), input.mesh.max_level,
        input.mesh.refinement_ratio, input.mesh.subcycling);
  }
  return input;
}

py::dict contract_to_python(ComponentContract const &contract) {
  py::list semantics;
  for (auto const &item : contract.semantics) {
    semantics.append(
        py::dict("id"_a = item.id, "scalar_type"_a = item.scalar_type,
                 "shape"_a = item.shape, "dimensions"_a = item.dimensions,
                 "centering"_a = item.centering, "sampling"_a = item.sampling,
                 "persistence"_a = item.persistence,
                 "conservation_role"_a = item.conservation_role));
  }
  py::list fields;
  for (auto const &item : contract.fields) {
    fields.append(py::dict(
        "semantic_id"_a = item.semantic_id, "centering"_a = item.centering,
        "components"_a = item.components, "scalar_type"_a = item.scalar_type,
        "persistence"_a = item.persistence,
        "checkpoint_policy"_a = item.checkpoint_policy,
        "transfer_policy"_a = item.transfer_policy));
  }
  py::list tasks;
  for (auto const &item : contract.tasks) {
    tasks.append(
        py::dict("id"_a = item.id, "reads"_a = item.reads,
                 "creates"_a = item.creates, "contributes"_a = item.contributes,
                 "footprint"_a =
                     py::make_tuple(item.footprint_lower, item.footprint_upper),
                 "scope"_a = item.scope,
                 "requires_synchronized_hierarchy"_a =
                     item.requires_synchronized_hierarchy));
  }
  py::dict parameters;
  for (auto const &[name, policy] : contract.parameters) {
    parameters[py::str(name)] = py::dict(
        "kind"_a = policy.kind,
        "default"_a = value_to_python(policy.default_value),
        "mutable_at"_a =
            policy.mutable_at ? py::cast(*policy.mutable_at) : py::none());
  }
  py::dict exposed_fields;
  for (auto const &[name, semantic_id] : contract.exposed_fields) {
    exposed_fields[py::str(name)] = semantic_id;
  }
  return py::dict(
      "kind"_a = contract.kind, "semantics"_a = std::move(semantics),
      "fields"_a = std::move(fields), "owns"_a = contract.owns,
      "provides"_a = contract.provides, "requires"_a = contract.requirements,
      "authority"_a = py::dict("create"_a = contract.create_authority,
                               "contribute"_a = contract.contribute_authority),
      "tasks"_a = std::move(tasks), "parameters"_a = std::move(parameters),
      "exposed_fields"_a = std::move(exposed_fields));
}

} // namespace

PYBIND11_MODULE(_native, module) {
  using namespace pybind11::literals;
  module.doc() = "PyQuokka native runtime and pyAMReX interoperability spike";
  bind_native_amr_driver(module);
  bind_native_checkpoint(module);
  pyquokka::native::bind_native_execution(module);
  auto native_contract_error =
      py::exception<pyquokka::compiler::ContractFailure>(module,
                                                         "NativeContractError");
  auto native_graph_error = py::exception<pyquokka::compiler::GraphFailure>(
      module, "NativeGraphValidationError");
  py::class_<pyquokka::compiler::Node>(module, "ResolvedNode")
      .def_property_readonly("index",
                             [](Node const &value) { return value.index; })
      .def_property_readonly("kind",
                             [](Node const &value) { return value.kind; })
      .def_property_readonly("level",
                             [](Node const &value) -> py::object {
                               return value.level ? py::cast(*value.level)
                                                  : py::none();
                             })
      .def_property_readonly(
          "reads",
          [](Node const &value) { return py::tuple(py::cast(value.reads)); })
      .def_property_readonly(
          "creates",
          [](Node const &value) { return py::tuple(py::cast(value.creates)); })
      .def_property_readonly("contributes",
                             [](Node const &value) {
                               return py::tuple(py::cast(value.contributes));
                             })
      .def_property_readonly("requires",
                             [](Node const &value) {
                               return py::tuple(py::cast(value.requirements));
                             })
      .def_property_readonly(
          "produces",
          [](Node const &value) { return py::tuple(py::cast(value.produces)); })
      .def_property_readonly("time",
                             [](Node const &value) -> py::object {
                               return value.time ? py::cast(*value.time)
                                                 : py::none();
                             })
      .def_property_readonly("dt",
                             [](Node const &value) -> py::object {
                               return value.dt ? py::cast(*value.dt)
                                               : py::none();
                             })
      .def_property_readonly("metadata",
                             [](Node const &value) {
                               return value_to_python(Value(value.metadata));
                             })
      .def("canonical", [](Node const &value) {
        return value_to_python(value.canonical());
      });
  py::class_<pyquokka::compiler::StorageBinding>(module, "StorageBinding")
      .def_readonly("semantic_id",
                    &pyquokka::compiler::StorageBinding::semantic_id)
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
      .def_readonly("semantic_id",
                    &pyquokka::compiler::ResourceBinding::semantic_id)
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
      .def_readonly("contributes",
                    &pyquokka::compiler::InvocationBinding::contributes);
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
      .def_property_readonly(
          "safe_point",
          [](pyquokka::compiler::BoundNode const &value) -> py::object {
            return value.safe_point ? py::cast(*value.safe_point) : py::none();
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
  py::class_<pyquokka::runtime::LoadedPlugin,
             std::shared_ptr<pyquokka::runtime::LoadedPlugin>>(module,
                                                               "LoadedPlugin")
      .def_readonly("distribution",
                    &pyquokka::runtime::LoadedPlugin::distribution)
      .def_readonly("path", &pyquokka::runtime::LoadedPlugin::path)
      .def_readonly("manifest_json",
                    &pyquokka::runtime::LoadedPlugin::manifest_json)
      .def_readonly("dso_sha256", &pyquokka::runtime::LoadedPlugin::dso_sha256)
      .def_property_readonly(
          "component_records",
          [](pyquokka::runtime::LoadedPlugin const &plugin) {
            py::list result;
            for (auto const &[component_id, component] : plugin.components) {
              result.append(py::dict("component_id"_a = component_id,
                                     "contract"_a =
                                         contract_to_python(component.contract),
                                     "api_pointer"_a = component.api_pointer));
            }
            return result;
          });
  module.def("load_plugin_v1", &pyquokka::runtime::load_plugin,
             py::arg("distribution"), py::arg("path"));
  module.def("runtime_sdk_build_id", [] { return PYQUOKKA_SDK_BUILD_ID; });
  module.def("runtime_identity_json",
             [] { return PYQUOKKA_SDK_IDENTITY_JSON; });
}
