// ABOUTME: Defines the _native pybind11 module: plan inspection, plugin loading, and kernels.
// ABOUTME: Exposes the compiled plan forms, including bound nodes, as read-only Python objects.
#include <AMReX_BC_TYPES.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_FluxRegister.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PhysBCFunct.H>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include "graph.hpp"
#include "plugin_catalog.hpp"
#include "amr_driver_bindings.hpp"
#include "execution_bindings.hpp"

#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace pybind11::literals;

namespace {

template <typename Api>
Api const& component_api(std::uintptr_t address) {
  if (address == 0) {
    throw py::value_error("plugin registered a null component API");
  }
  auto const& api = *reinterpret_cast<Api const*>(address);
  if (api.api_version != 1 || api.struct_size < sizeof(Api)) {
    throw py::value_error("plugin registered an incompatible component API");
  }
  return api;
}

amrex::Box cell_box(py::ssize_t cells) {
  if (cells <= 0 || cells > std::numeric_limits<int>::max()) {
    throw py::value_error("array does not contain a representable cell region");
  }
  return {amrex::IntVect(AMREX_D_DECL(0, 0, 0)),
          amrex::IntVect(AMREX_D_DECL(static_cast<int>(cells) - 1, 0, 0))};
}

std::unique_ptr<amrex::MultiFab>
make_face_flux_1d(amrex::MultiFab const& state) {
  auto const face_boxes = amrex::convert(
      state.boxArray(), amrex::IntVect::TheDimensionVector(0));
  return std::make_unique<amrex::MultiFab>(face_boxes,
                                           state.DistributionMap(), 1, 0);
}

class FluxRegister1D {
public:
  FluxRegister1D(amrex::MultiFab const& fine_state, int refinement_ratio)
      : register_(fine_state.boxArray(), fine_state.DistributionMap(),
                  amrex::IntVect(refinement_ratio), 1, 1) {
    if (refinement_ratio <= 0) {
      throw py::value_error("refinement ratio must be positive");
    }
    reset();
  }

  void reset() { register_.setVal(0.0); }

  void add_coarse(amrex::MultiFab const& flux, amrex::Real dt) {
    register_.CrseInit(flux, 0, 0, 0, 1, -dt,
                       amrex::FluxRegister::COPY);
  }

  void add_fine(amrex::MultiFab const& flux, amrex::Real dt) {
    register_.FineAdd(flux, 0, 0, 0, 1, dt);
  }

  void reflux(amrex::MultiFab& coarse_state,
              amrex::Geometry const& coarse_geometry) {
    register_.Reflux(coarse_state, 1.0, 0, 0, 1, coarse_geometry);
  }

private:
  amrex::FluxRegister register_;
};

amrex::Real local_composite_mass(
    pyquokka_diagnostic_api_v1 const& api, amrex::MultiFab const& values,
    amrex::iMultiFab const& included, amrex::Real cell_volume) {
  amrex::Real result = 0.0;
  for (amrex::MFIter iterator(values); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    pyquokka::RealCellReadView1D const values_view(
        valid_box, values.const_array(iterator));
    pyquokka::CellMaskReadView1D const included_view(
        valid_box, included.const_array(iterator));
    result += api.composite_mass(values_view, included_view, cell_volume);
  }
  return result;
}

std::uint64_t mix64(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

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
  if (value.is_none()) return nullptr;
  if (py::isinstance<py::bool_>(value)) return py::cast<bool>(value);
  if (py::isinstance<py::int_>(value)) {
    return py::cast<std::int64_t>(value);
  }
  if (py::isinstance<py::float_>(value)) return py::cast<double>(value);
  if (py::isinstance<py::str>(value)) return py::cast<std::string>(value);
  if (py::isinstance<py::dict>(value)) {
    Value::Object result;
    for (auto const& [key, child] : py::reinterpret_borrow<py::dict>(value)) {
      result.emplace(py::cast<std::string>(key), value_from_python(child));
    }
    return result;
  }
  if (py::isinstance<py::sequence>(value)) {
    Value::Array result;
    for (auto const& child : py::reinterpret_borrow<py::sequence>(value)) {
      result.push_back(value_from_python(child));
    }
    return result;
  }
  throw py::type_error("native graph values must be JSON-compatible");
}

py::object value_to_python(Value const& value) {
  return std::visit(
      [](auto const& item) -> py::object {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) {
          return py::none();
        } else if constexpr (std::is_same_v<T, Value::Array>) {
          py::list result;
          for (auto const& child : item) result.append(value_to_python(child));
          return std::move(result);
        } else if constexpr (std::is_same_v<T, Value::Object>) {
          py::dict result;
          for (auto const& [key, child] : item) {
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
  for (auto const& item : py::reinterpret_borrow<py::sequence>(value)) {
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
    result.fields.push_back(FieldSchema{
        py::cast<std::string>(field["semantic_id"]),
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
        py::cast<std::string>(task["id"]),
        string_vector(task["reads"]),
        string_vector(task["creates"]),
        string_vector(task["contributes"]),
        py::cast<int>(task["footprint_lower"]),
        py::cast<int>(task["footprint_upper"]),
        py::cast<std::string>(task["scope"]),
        py::cast<bool>(task["requires_synchronized_hierarchy"])});
  }
  for (auto const& [name, item] : py::cast<py::dict>(raw["parameters"])) {
    auto policy = py::cast<py::dict>(item);
    result.parameters.emplace(
        py::cast<std::string>(name),
        ParameterPolicy{value_from_python(policy["default"]),
                        optional_string(policy["mutable_at"])});
  }
  for (auto const& [name, semantic_id] :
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
  input.max_level = py::cast<int>(raw["max_level"]);
  input.refinement_ratio = py::cast<int>(raw["refinement_ratio"]);
  input.subcycling = py::cast<bool>(raw["subcycling"]);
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
    } else {
      contract = contract_from_python(py::cast<py::dict>(component["contract"]));
    }
    input.components.push_back(ComponentInstance{
        py::cast<std::string>(component["instance_id"]),
        py::cast<std::string>(component["role"]),
        std::move(contract),
        object_from_python(component["supplied_parameters"])});
    if (py::cast<std::string>(component["role"]) == "integrator" &&
        input.components.back().contract.kind == "integrator") {
      integrator_api_pointers.push_back(
          py::cast<std::uintptr_t>(component["api_pointer"]));
    }
  }
  for (auto const& [semantic_id, callback] :
       py::cast<py::dict>(raw["initial_conditions"])) {
    input.initial_conditions.emplace(py::cast<std::string>(semantic_id),
                                     py::cast<std::string>(callback));
  }
  input.refinement_policy = optional_string(raw["refinement_policy"]);
  for (auto item : py::reinterpret_borrow<py::list>(raw["steering_handlers"])) {
    input.steering_handlers.push_back(object_from_python(item));
  }
  for (auto item : py::reinterpret_borrow<py::list>(raw["plugin_artifacts"])) {
    input.plugin_artifacts.push_back(object_from_python(item));
  }
  if (integrator_api_pointers.size() == 1) {
    input.integrator_nodes = pyquokka::runtime::expand_integrator(
        integrator_api_pointers.front(), input.max_level,
        input.refinement_ratio, input.subcycling);
  }
  return input;
}

py::dict contract_to_python(ComponentContract const& contract) {
  py::list semantics;
  for (auto const& item : contract.semantics) {
    semantics.append(py::dict(
        "id"_a = item.id, "scalar_type"_a = item.scalar_type,
        "shape"_a = item.shape, "dimensions"_a = item.dimensions,
        "centering"_a = item.centering, "sampling"_a = item.sampling,
        "persistence"_a = item.persistence,
        "conservation_role"_a = item.conservation_role));
  }
  py::list fields;
  for (auto const& item : contract.fields) {
    fields.append(py::dict(
        "semantic_id"_a = item.semantic_id, "centering"_a = item.centering,
        "components"_a = item.components, "scalar_type"_a = item.scalar_type,
        "persistence"_a = item.persistence,
        "checkpoint_policy"_a = item.checkpoint_policy,
        "transfer_policy"_a = item.transfer_policy));
  }
  py::list tasks;
  for (auto const& item : contract.tasks) {
    tasks.append(py::dict(
        "id"_a = item.id, "reads"_a = item.reads,
        "creates"_a = item.creates, "contributes"_a = item.contributes,
        "footprint"_a = py::make_tuple(item.footprint_lower,
                                        item.footprint_upper),
        "scope"_a = item.scope,
        "requires_synchronized_hierarchy"_a =
            item.requires_synchronized_hierarchy));
  }
  py::dict parameters;
  for (auto const& [name, policy] : contract.parameters) {
    parameters[py::str(name)] = py::dict(
        "default"_a = value_to_python(policy.default_value),
        "mutable_at"_a = policy.mutable_at ? py::cast(*policy.mutable_at)
                                             : py::none());
  }
  py::dict exposed_fields;
  for (auto const& [name, semantic_id] : contract.exposed_fields) {
    exposed_fields[py::str(name)] = semantic_id;
  }
  return py::dict(
      "kind"_a = contract.kind, "semantics"_a = std::move(semantics),
      "fields"_a = std::move(fields), "owns"_a = contract.owns,
      "provides"_a = contract.provides,
      "requires"_a = contract.requirements,
      "authority"_a = py::dict("create"_a = contract.create_authority,
                                "contribute"_a =
                                    contract.contribute_authority),
      "tasks"_a = std::move(tasks), "parameters"_a = std::move(parameters),
      "exposed_fields"_a = std::move(exposed_fields));
}

} // namespace

PYBIND11_MODULE(_native, module) {
  using namespace pybind11::literals;
  module.doc() = "PyQuokka native runtime and pyAMReX interoperability spike";
  bind_native_amr_driver(module);
  bind_native_execution(module);
  auto native_contract_error =
      py::exception<pyquokka::compiler::ContractFailure>(
          module, "NativeContractError");
  auto native_graph_error = py::exception<pyquokka::compiler::GraphFailure>(
      module, "NativeGraphValidationError");
  py::class_<pyquokka::compiler::Node>(module, "ResolvedNode")
      .def_property_readonly("index", [](Node const& value) { return value.index; })
      .def_property_readonly("kind", [](Node const& value) { return value.kind; })
      .def_property_readonly("level", [](Node const& value) -> py::object {
        return value.level ? py::cast(*value.level) : py::none();
      })
      .def_property_readonly("reads", [](Node const& value) { return py::tuple(py::cast(value.reads)); })
      .def_property_readonly("creates", [](Node const& value) { return py::tuple(py::cast(value.creates)); })
      .def_property_readonly("contributes", [](Node const& value) { return py::tuple(py::cast(value.contributes)); })
      .def_property_readonly("requires", [](Node const& value) { return py::tuple(py::cast(value.requirements)); })
      .def_property_readonly("produces", [](Node const& value) { return py::tuple(py::cast(value.produces)); })
      .def_property_readonly("time", [](Node const& value) -> py::object {
        return value.time ? py::cast(*value.time) : py::none();
      })
      .def_property_readonly("dt", [](Node const& value) -> py::object {
        return value.dt ? py::cast(*value.dt) : py::none();
      })
      .def_property_readonly("metadata", [](Node const& value) {
        return value_to_python(Value(value.metadata));
      })
      .def("canonical", [](Node const& value) { return value_to_python(value.canonical()); });
  py::class_<pyquokka::compiler::StorageBinding>(module, "StorageBinding")
      .def_readonly("semantic_id", &pyquokka::compiler::StorageBinding::semantic_id)
      .def_readonly("bundle", &pyquokka::compiler::StorageBinding::bundle)
      .def_readonly("component_offset", &pyquokka::compiler::StorageBinding::component_offset)
      .def_readonly("components", &pyquokka::compiler::StorageBinding::components)
      .def_property_readonly("time_slots", [](pyquokka::compiler::StorageBinding const& value) { return py::tuple(py::cast(value.time_slots)); })
      .def_readonly("ghost_cells", &pyquokka::compiler::StorageBinding::ghost_cells)
      .def_readonly("reason", &pyquokka::compiler::StorageBinding::reason)
      .def("canonical", [](pyquokka::compiler::StorageBinding const& value) { return value_to_python(value.canonical()); });
  py::class_<pyquokka::compiler::SemanticGraph>(module, "SemanticGraph")
      .def("canonical", [](pyquokka::compiler::SemanticGraph const& value) { return value_to_python(value.canonical()); });
  py::class_<pyquokka::compiler::ResolvedPlan>(module, "ResolvedPlan")
      .def_readonly("dimension", &pyquokka::compiler::ResolvedPlan::dimension)
      .def_readonly("mesh_epoch", &pyquokka::compiler::ResolvedPlan::mesh_epoch)
      .def_readonly("nodes", &pyquokka::compiler::ResolvedPlan::nodes)
      .def_property_readonly("sha256", &pyquokka::compiler::ResolvedPlan::sha256)
      .def("canonical", [](pyquokka::compiler::ResolvedPlan const& value) { return value_to_python(value.canonical()); });
  py::class_<pyquokka::compiler::BoundNode>(module, "BoundNode")
      .def_property_readonly("op", [](pyquokka::compiler::BoundNode const& value) {
        return std::string(pyquokka::compiler::node_op_name(value.op));
      })
      .def_property_readonly("level", [](pyquokka::compiler::BoundNode const& value) {
        return value.level;
      })
      .def_property_readonly("time_offset", [](pyquokka::compiler::BoundNode const& value) -> py::object {
        return value.time_offset ? py::cast(*value.time_offset) : py::none();
      })
      .def_property_readonly("dt_scale", [](pyquokka::compiler::BoundNode const& value) -> py::object {
        return value.dt_scale ? py::cast(*value.dt_scale) : py::none();
      })
      .def_property_readonly("coarse_temporal_interpolation", [](pyquokka::compiler::BoundNode const& value) {
        return value.coarse_temporal_interpolation;
      })
      .def_property_readonly("safe_point", [](pyquokka::compiler::BoundNode const& value) -> py::object {
        return value.safe_point ? py::cast(*value.safe_point) : py::none();
      });
  py::class_<pyquokka::compiler::ExecutionPlan>(module, "ExecutionPlan")
      .def_readonly("mesh_epoch", &pyquokka::compiler::ExecutionPlan::mesh_epoch)
      .def_readonly("storage", &pyquokka::compiler::ExecutionPlan::storage)
      .def_readonly("nodes", &pyquokka::compiler::ExecutionPlan::nodes)
      .def_readonly("bound_nodes", &pyquokka::compiler::ExecutionPlan::bound_nodes)
      .def("canonical", [](pyquokka::compiler::ExecutionPlan const& value) { return value_to_python(value.canonical()); });
  py::class_<pyquokka::compiler::CompiledPlan>(module, "CompiledPlan")
      .def_readonly("semantic_graph", &pyquokka::compiler::CompiledPlan::semantic_graph)
      .def_readonly("resolved_plan", &pyquokka::compiler::CompiledPlan::resolved_plan)
      .def_readonly("execution_plan", &pyquokka::compiler::CompiledPlan::execution_plan)
      .def_property_readonly("plan_hash", &pyquokka::compiler::CompiledPlan::plan_hash);
  module.def("compile_graph", [native_contract_error, native_graph_error](
                                  py::dict input) {
    try {
      return pyquokka::compiler::compile(compile_input_from_python(input));
    } catch (pyquokka::compiler::ContractFailure const& error) {
      PyErr_SetString(native_contract_error.ptr(), error.what());
      throw py::error_already_set();
    } catch (pyquokka::compiler::GraphFailure const& error) {
      PyErr_SetString(native_graph_error.ptr(), error.what());
      throw py::error_already_set();
    }
  });
  py::class_<pyquokka::runtime::LoadedPlugin,
             std::shared_ptr<pyquokka::runtime::LoadedPlugin>>(
      module, "LoadedPlugin")
      .def_readonly("distribution",
                    &pyquokka::runtime::LoadedPlugin::distribution)
      .def_readonly("path", &pyquokka::runtime::LoadedPlugin::path)
      .def_readonly("manifest_json",
                    &pyquokka::runtime::LoadedPlugin::manifest_json)
      .def_readonly("dso_sha256",
                    &pyquokka::runtime::LoadedPlugin::dso_sha256)
      .def_property_readonly(
          "component_records", [](pyquokka::runtime::LoadedPlugin const& plugin) {
            py::list result;
            for (auto const& [component_id, component] : plugin.components) {
              result.append(py::dict(
                  "component_id"_a = component_id,
                  "contract"_a = contract_to_python(component.contract),
                  "api_pointer"_a = component.api_pointer));
            }
            return result;
          });
  module.def("load_plugin_v2", &pyquokka::runtime::load_plugin,
             py::arg("distribution"), py::arg("path"));
  module.def(
      "expand_integrator_v2",
      [](std::uintptr_t api_pointer, int max_level, int refinement_ratio,
         bool subcycling) {
        py::list result;
        for (auto const& node : pyquokka::runtime::expand_integrator(
                 api_pointer, max_level, refinement_ratio, subcycling)) {
          result.append(value_to_python(node.canonical()));
        }
        return result;
      },
      py::arg("api_pointer"), py::arg("max_level"),
      py::arg("refinement_ratio"), py::arg("subcycling"));
  module.def("runtime_sdk_build_id", [] { return PYQUOKKA_SDK_BUILD_ID; });
  module.def("runtime_identity_json", [] { return PYQUOKKA_SDK_IDENTITY_JSON; });
  module.def(
      "round_trip_multifab",
      [](amrex::MultiFab& multifab, double value) -> amrex::MultiFab& {
        multifab.setVal(value);
        return multifab;
      },
      py::arg("multifab"), py::arg("value") = 42.0,
      py::return_value_policy::reference,
      "Set a pyAMReX MultiFab in place and return the same C++ object.");
  module.def("make_face_flux_1d", &make_face_flux_1d, py::arg("state"));
  module.def(
      "operator_dt_constraint",
      [](std::uintptr_t api_address, amrex::Real dx, amrex::Real velocity,
         amrex::Real cfl) {
        auto const& api =
            component_api<pyquokka_advection_api_v1>(api_address);
        if (api.dt_constraint == nullptr) {
          throw py::value_error("operator registered no timestep constraint");
        }
        return api.dt_constraint(dx, velocity, cfl);
      },
      py::arg("api_address"), py::arg("dx"), py::arg("velocity"),
      py::arg("cfl"));
  py::class_<FluxRegister1D>(module, "FluxRegister1D")
      .def(py::init<amrex::MultiFab const&, int>(), py::arg("fine_state"),
           py::arg("refinement_ratio"))
      .def("reset", &FluxRegister1D::reset)
      .def("add_coarse", &FluxRegister1D::add_coarse, py::arg("flux"),
           py::arg("dt"))
      .def("add_fine", &FluxRegister1D::add_fine, py::arg("flux"),
           py::arg("dt"))
      .def("reflux", &FluxRegister1D::reflux, py::arg("coarse_state"),
           py::arg("coarse_geometry"));
  module.def(
      "fill_patch_two_levels_1d",
      [](amrex::MultiFab& fine_state, amrex::Real time,
         amrex::MultiFab& coarse_old, amrex::Real coarse_old_time,
         amrex::MultiFab& coarse_new, amrex::Real coarse_new_time,
         amrex::Real fine_time, amrex::Geometry const& coarse_geometry,
         amrex::Geometry const& fine_geometry, int refinement_ratio) {
        if (refinement_ratio <= 0) {
          throw py::value_error("refinement ratio must be positive");
        }
        amrex::Vector<amrex::MultiFab*> coarse_sources{&coarse_old,
                                                       &coarse_new};
        amrex::Vector<amrex::Real> coarse_times{coarse_old_time,
                                                coarse_new_time};
        amrex::Vector<amrex::MultiFab*> fine_sources{&fine_state};
        amrex::Vector<amrex::Real> fine_times{fine_time};
        amrex::Vector<amrex::BCRec> boundary_conditions(1);
        boundary_conditions[0].setLo(0, amrex::BCType::int_dir);
        boundary_conditions[0].setHi(0, amrex::BCType::int_dir);
        amrex::PhysBCFunctNoOp coarse_boundary;
        amrex::PhysBCFunctNoOp fine_boundary;
        amrex::FillPatchTwoLevels(
            fine_state, time, coarse_sources, coarse_times, fine_sources,
            fine_times, 0, 0, 1, coarse_geometry, fine_geometry,
            coarse_boundary, 0, fine_boundary, 0,
            amrex::IntVect(refinement_ratio), &amrex::cell_cons_interp,
            boundary_conditions, 0);
      },
      py::arg("fine_state"), py::arg("time"), py::arg("coarse_old"),
      py::arg("coarse_old_time"), py::arg("coarse_new"),
      py::arg("coarse_new_time"), py::arg("fine_time"),
      py::arg("coarse_geometry"), py::arg("fine_geometry"),
      py::arg("refinement_ratio"));
  module.def(
      "advance_multifab_1d",
      [](std::uintptr_t api_address, amrex::MultiFab const& old_state,
         amrex::MultiFab& next_state, amrex::MultiFab& face_flux,
         amrex::Real dx, amrex::Real dt, amrex::Real velocity) {
        if (old_state.nComp() != 1 || next_state.nComp() != 1 ||
            face_flux.nComp() != 1 || old_state.nGrow() < 1 ||
            old_state.boxArray() != next_state.boxArray() ||
            face_flux.boxArray() != amrex::convert(
                                        old_state.boxArray(),
                                        amrex::IntVect::TheDimensionVector(0))) {
          throw py::value_error("incompatible MultiFab operator bindings");
        }
        auto const& api =
            component_api<pyquokka_advection_api_v1>(api_address);
        for (amrex::MFIter iterator(old_state); iterator.isValid(); ++iterator) {
          auto const valid_box = iterator.validbox();
          auto const ghost_box = amrex::grow(valid_box, 1);
          auto const flux_box = amrex::surroundingNodes(valid_box, 0);
          pyquokka::RealCellReadView1D const old_view(
              ghost_box, old_state.const_array(iterator));
          pyquokka::RealCellWriteView1D const next_view(
              valid_box, next_state.array(iterator));
          pyquokka::RealFaceFluxView1D const flux_view(
              flux_box, face_flux.array(iterator));
          int const status =
              api.advance(old_view, next_view, flux_view, dx, dt, velocity);
          if (status != 0) {
            throw py::value_error("native MultiFab advance failed with status " +
                                  std::to_string(status));
          }
        }
      },
      py::arg("api_address"), py::arg("old_state"),
      py::arg("next_state"), py::arg("face_flux"), py::arg("dx"),
      py::arg("dt"), py::arg("velocity"));
  module.def(
      "average_down_1d",
      [](amrex::MultiFab const& fine_state, amrex::MultiFab& coarse_state,
         amrex::Geometry const& fine_geometry,
         amrex::Geometry const& coarse_geometry, int refinement_ratio) {
        amrex::average_down(fine_state, coarse_state, fine_geometry,
                            coarse_geometry, 0, 1,
                            amrex::IntVect(refinement_ratio));
      },
      py::arg("fine_state"), py::arg("coarse_state"),
      py::arg("fine_geometry"), py::arg("coarse_geometry"),
      py::arg("refinement_ratio"));
  module.def(
      "composite_mass_multifab_1d",
      [](std::uintptr_t api_address, amrex::MultiFab const& state,
         amrex::Real cell_volume) {
        auto const& api =
            component_api<pyquokka_diagnostic_api_v1>(api_address);
        amrex::iMultiFab included(state.boxArray(), state.DistributionMap(), 1,
                                  0);
        included.setVal(1);
        amrex::Real result =
            local_composite_mass(api, state, included, cell_volume);
        amrex::ParallelDescriptor::ReduceRealSum(result);
        return result;
      },
      py::arg("api_address"), py::arg("state"), py::arg("cell_volume"));
  module.def(
      "composite_mass_two_levels_1d",
      [](std::uintptr_t api_address, amrex::MultiFab const& coarse_state,
         amrex::MultiFab const& fine_state,
         amrex::Geometry const& coarse_geometry, int refinement_ratio,
         amrex::Real coarse_cell_volume) {
        if (refinement_ratio <= 0) {
          throw py::value_error("refinement ratio must be positive");
        }
        auto const& api =
            component_api<pyquokka_diagnostic_api_v1>(api_address);
        auto coarse_included = amrex::makeFineMask(
            coarse_state, fine_state.boxArray(),
            amrex::IntVect(refinement_ratio), coarse_geometry.periodicity(), 1,
            0);
        amrex::iMultiFab fine_included(
            fine_state.boxArray(), fine_state.DistributionMap(), 1, 0);
        fine_included.setVal(1);
        amrex::Real result = local_composite_mass(
            api, coarse_state, coarse_included, coarse_cell_volume);
        result += local_composite_mass(
            api, fine_state, fine_included,
            coarse_cell_volume / static_cast<amrex::Real>(refinement_ratio));
        amrex::ParallelDescriptor::ReduceRealSum(result);
        return result;
      },
      py::arg("api_address"), py::arg("coarse_state"),
      py::arg("fine_state"), py::arg("coarse_geometry"),
      py::arg("refinement_ratio"), py::arg("coarse_cell_volume"));
  module.def(
      "local_multifab_fingerprint_1d",
      [](amrex::MultiFab const& state, int level) {
        std::uint64_t sum = 0;
        std::uint64_t xor_value = 0;
        std::uint64_t cells = 0;
        amrex::Gpu::streamSynchronize();
        for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
          auto const valid_box = iterator.validbox();
          auto const values = state.const_array(iterator);
          for (amrex::BoxIterator cell(valid_box); cell.ok(); ++cell) {
            auto const& index = cell();
            std::uint64_t bits = 0;
            amrex::Real const value = values(index, 0);
            static_assert(sizeof(bits) == sizeof(value));
            std::memcpy(&bits, &value, sizeof(bits));
            auto const key = mix64(
                bits ^ mix64(static_cast<std::uint64_t>(index[0])) ^
                mix64(static_cast<std::uint64_t>(level)));
            sum += key;
            xor_value ^= mix64(key + 0x517cc1b727220a95ULL);
            ++cells;
          }
        }
        return py::make_tuple(sum, xor_value, cells);
      },
      py::arg("state"), py::arg("level"));
  module.def(
      "periodic_sine_l1_error_1d",
      [](amrex::MultiFab const& state, amrex::Real lower,
         amrex::Real cell_width, amrex::Real time, amrex::Real velocity) {
        amrex::Real error = 0.0;
        amrex::Long cells = 0;
        amrex::Gpu::streamSynchronize();
        for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
          auto const valid_box = iterator.validbox();
          auto const values = state.const_array(iterator);
          for (amrex::BoxIterator cell(valid_box); cell.ok(); ++cell) {
            auto const& index = cell();
            amrex::Real const x =
                lower + (static_cast<amrex::Real>(index[0]) + 0.5) *
                            cell_width;
            amrex::Real const exact =
                1.0 + 0.1 * std::sin(2.0 * std::acos(-1.0) *
                                     (x - velocity * time));
            error += std::abs(values(index, 0) - exact);
            ++cells;
          }
        }
        amrex::ParallelDescriptor::ReduceRealSum(error);
        amrex::ParallelDescriptor::ReduceLongSum(cells);
        return error / static_cast<amrex::Real>(cells);
      },
      py::arg("state"), py::arg("lower"), py::arg("cell_width"),
      py::arg("time"), py::arg("velocity"));
  module.def(
      "advance_1d",
      [](std::uintptr_t api_address,
         py::array_t<amrex::Real,
                     py::array::c_style | py::array::forcecast> old_state,
         int ghost_cells, amrex::Real dx, amrex::Real dt,
         amrex::Real velocity) {
        if (old_state.ndim() != 1 || ghost_cells < 1) {
          throw py::value_error(
              "old state must be one-dimensional with at least one ghost cell");
        }
        py::ssize_t const cells = old_state.size() - 2 * ghost_cells;
        auto const valid_box = cell_box(cells);
        auto const ghost_box = amrex::grow(valid_box, ghost_cells);
        auto const flux_box = amrex::surroundingNodes(valid_box, 0);

        py::array_t<amrex::Real> next_state(cells);
        py::array_t<amrex::Real> face_flux(cells + 1);
        pyquokka::RealCellReadView1D const old_view(
            ghost_box,
            amrex::Array4<amrex::Real const>(old_state.data(), ghost_box, 1));
        pyquokka::RealCellWriteView1D const next_view(
            valid_box,
            amrex::Array4<amrex::Real>(next_state.mutable_data(), valid_box, 1));
        pyquokka::RealFaceFluxView1D const flux_view(
            flux_box,
            amrex::Array4<amrex::Real>(face_flux.mutable_data(), flux_box, 1));

        auto const& api =
            component_api<pyquokka_advection_api_v1>(api_address);
        int const status = api.advance(old_view, next_view, flux_view, dx, dt,
                                       velocity);
        return py::make_tuple(status, std::move(next_state),
                              std::move(face_flux));
      },
      py::arg("api_address"), py::arg("old_state"), py::arg("ghost_cells"),
      py::arg("dx"), py::arg("dt"), py::arg("velocity"));
  module.def(
      "composite_mass_1d",
      [](std::uintptr_t api_address,
         py::array_t<amrex::Real,
                     py::array::c_style | py::array::forcecast> values,
         py::array_t<int, py::array::c_style | py::array::forcecast> included,
         amrex::Real cell_volume) {
        if (values.ndim() != 1 || included.ndim() != 1 ||
            values.size() != included.size()) {
          throw py::value_error(
              "diagnostic data and inclusion mask must be matching 1D arrays");
        }
        auto const& api =
            component_api<pyquokka_diagnostic_api_v1>(api_address);
        if (values.size() == 0) {
          return amrex::Real{0.0};
        }
        auto const region = cell_box(values.size());
        pyquokka::RealCellReadView1D const values_view(
            region,
            amrex::Array4<amrex::Real const>(values.data(), region, 1));
        pyquokka::CellMaskReadView1D const included_view(
            region, amrex::Array4<int const>(included.data(), region, 1));
        return api.composite_mass(values_view, included_view, cell_volume);
      },
      py::arg("api_address"), py::arg("values"), py::arg("included"),
      py::arg("cell_volume"));
}
