// ABOUTME: Adapts Python case configuration and callbacks to AmrHierarchy.
// ABOUTME: Native hierarchy allocation and state ownership stay in the runtime.
#include "amr_driver_bindings.hpp"

#include "amr_hierarchy.hpp"
#include "graph.hpp"
#include "runtime_environment.hpp"

#include <AMReX_BoxIterator.H>
#include <AMReX_MFIter.H>
#include <AMReX_TagBox.H>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;

namespace {

template <typename T>
std::array<T, AMREX_SPACEDIM> fixed_array(std::vector<T> const &values,
                                          char const *name) {
  if (values.size() != AMREX_SPACEDIM) {
    amrex::Abort(std::string(name) + " does not match the compiled dimension");
  }
  std::array<T, AMREX_SPACEDIM> result{};
  std::copy(values.begin(), values.end(), result.begin());
  return result;
}

struct FieldCallbackBinding {
  int component_offset = 0;
  int components = 0;
  py::object callback;
};

FieldCallbackBinding
cell_state_binding(pyquokka::compiler::ExecutionPlan const &plan,
                   std::string const &semantic_type_id, py::object callback,
                   char const *role) {
  for (auto const &storage : plan.storage) {
    if (storage.semantic_type_id == semantic_type_id &&
        storage.bundle == "cell_state") {
      return FieldCallbackBinding{storage.component_offset, storage.components,
                                  std::move(callback)};
    }
  }
  amrex::Abort(std::string(role) + " has no cell-state binding: " +
               semantic_type_id);
  return {};
}

std::optional<FieldCallbackBinding>
refinement_binding(pyquokka::compiler::ExecutionPlan const &plan,
                   py::handle compiled) {
  auto field = compiled.attr("refinement_field");
  auto callback = compiled.attr("refinement_policy");
  if (field.is_none()) {
    return std::nullopt;
  }
  return cell_state_binding(plan, py::cast<std::string>(field),
                            py::reinterpret_borrow<py::object>(callback),
                            "refinement field");
}

std::vector<FieldCallbackBinding>
initializer_bindings(pyquokka::compiler::ExecutionPlan const &plan,
                     py::handle compiled) {
  auto callbacks = py::cast<py::dict>(compiled.attr("initial_conditions"));
  std::vector<FieldCallbackBinding> result;
  result.reserve(callbacks.size());
  for (auto const &[semantic_type_handle, callback_handle] : callbacks) {
    result.push_back(cell_state_binding(
        plan, py::cast<std::string>(semantic_type_handle),
        py::reinterpret_borrow<py::object>(callback_handle),
        "initial condition"));
  }
  return result;
}

pyquokka::runtime::AmrHierarchyConfig
hierarchy_config(pyquokka::compiler::ExecutionPlan const &plan) {
  int ghosts = 0;
  int state_components = 0;
  for (auto const &item : plan.storage) {
    if (item.bundle == "cell_state") {
      state_components =
          std::max(state_components, item.component_offset + item.components);
      ghosts = std::max(ghosts, item.ghost_cells);
    }
  }
  return pyquokka::runtime::AmrHierarchyConfig{
      fixed_array<amrex::Real>(plan.mesh.lower, "mesh lower bounds"),
      fixed_array<amrex::Real>(plan.mesh.upper, "mesh upper bounds"),
      fixed_array<int>(plan.mesh.base_cells, "mesh cell counts"),
      plan.mesh.max_level,
      plan.mesh.refinement_ratio,
      state_components,
      ghosts,
      fixed_array<int>(plan.mesh.periodic, "mesh periodicity"),
  };
}

void validate_mask_shape(py::buffer_info const &info, amrex::Box const &box,
                         char const *error_message) {
  if (info.ndim != AMREX_SPACEDIM ||
      info.itemsize != static_cast<py::ssize_t>(sizeof(bool))) {
    amrex::Abort(error_message);
  }
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    if (info.shape[axis] != static_cast<py::ssize_t>(box.length(axis))) {
      amrex::Abort(error_message);
    }
  }
}

class PythonAmrCore {
public:
  // The core extracts everything it needs from the compiled simulation at
  // construction; it does not retain the compiled object. Component invocation
  // tables have the lifetime of the native extension.
  explicit PythonAmrCore(py::object compiled)
      : PythonAmrCore(py::cast<pyquokka::compiler::ExecutionPlan const &>(
                          compiled.attr("execution_plan")),
                      compiled) {}

  PythonAmrCore(pyquokka::compiler::ExecutionPlan const &plan,
                py::handle compiled)
      : config_(hierarchy_config(plan)),
        driver_module_(py::module_::import("pyquokka.amr_driver")),
        initializers_(initializer_bindings(plan, compiled)),
        refinement_policy_(compiled.attr("refinement_policy")),
        refinement_binding_(refinement_binding(plan, compiled)) {
    pyquokka::runtime::AmrHierarchyCallbacks callbacks;
    callbacks.initialize = [this](int level, amrex::Real time,
                                  amrex::Geometry const &geometry,
                                  amrex::MultiFab &state) {
      initialize_level(level, time, geometry, state);
    };
    if (!refinement_policy_.is_none()) {
      callbacks.tag_cells = [this](int level, amrex::Geometry const &geometry,
                                   amrex::MultiFab const &state,
                                   amrex::TagBoxArray &tags) {
        tag_cells(level, geometry, state, tags);
      };
    }
    hierarchy_ = std::make_unique<pyquokka::runtime::AmrHierarchy>(
        config_, std::move(callbacks));
  }

  void init_from_scratch(amrex::Real time) {
    hierarchy_->initialize_from_scratch(time);
  }

  void clear() { hierarchy_->clear(); }

  int finest_level() const { return hierarchy_->finest_level(); }

  int maximum_level() const { return hierarchy_->maximum_level(); }

  amrex::Real level_min(int level) const {
    return hierarchy_->old_state(level).min(0);
  }

  amrex::Real level_max(int level) const {
    return hierarchy_->old_state(level).max(0);
  }

  py::object fine_coarse_bounds() const {
    auto const bounds = hierarchy_->fine_coarse_bounds();
    if (!bounds) {
      return py::none();
    }
    return py::make_tuple(bounds->first, bounds->second);
  }

  pyquokka::runtime::AmrHierarchy &native_hierarchy() { return *hierarchy_; }

private:
  void initialize_level(int level, amrex::Real time,
                        amrex::Geometry const &geometry,
                        amrex::MultiFab &state) {
    py::gil_scoped_acquire acquire;
    for (auto const &initializer : initializers_) {
      initialize_field(level, time, geometry, state, initializer);
    }
  }

  py::list build_field_blocks(amrex::Geometry const &geometry,
                              amrex::MultiFab const &state,
                              FieldCallbackBinding const &binding,
                              char const *block_class_name,
                              py::object const &generation) const {
    py::capsule state_view_owner(const_cast<amrex::MultiFab *>(&state),
                                 [](void *) {});
    py::list blocks;
    auto const spacing = geometry.CellSizeArray();
    auto block_type = driver_module_.attr(block_class_name);

    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      auto const valid = iterator.validbox();
      std::vector<py::ssize_t> shape;
      std::vector<py::ssize_t> strides;
      py::tuple lower(AMREX_SPACEDIM);
      py::tuple upper(AMREX_SPACEDIM);
      py::list centers;
      auto const &fab_box = state[iterator].box();
      py::ssize_t stride = sizeof(amrex::Real);
      for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
        int const count = valid.length(axis);
        shape.push_back(static_cast<py::ssize_t>(count));
        strides.push_back(stride);
        stride *= static_cast<py::ssize_t>(fab_box.length(axis));
        lower[axis] = valid.smallEnd(axis);
        upper[axis] = valid.bigEnd(axis);
        py::array_t<double> axis_centers(count);
        auto center_values = axis_centers.mutable_unchecked<1>();
        for (int index = 0; index < count; ++index) {
          center_values(index) =
              config_.lower[axis] +
              (static_cast<amrex::Real>(valid.smallEnd(axis) + index) + 0.5) *
                  spacing[axis];
        }
        centers.append(std::move(axis_centers));
      }
      auto const component_stride = static_cast<py::ssize_t>(
          fab_box.numPts() * sizeof(amrex::Real));
      auto values = state.const_array(iterator);
      amrex::Real const *pointer =
          &values(valid.smallEnd(), binding.component_offset);
      if (binding.components > 1) {
        shape.push_back(binding.components);
        strides.push_back(component_stride);
      }
      py::array array(py::dtype::of<amrex::Real>(), shape, strides,
                      const_cast<amrex::Real *>(pointer), state_view_owner);
      blocks.append(block_type(array, py::tuple(centers),
                               py::make_tuple(lower, upper), generation));
    }
    return blocks;
  }

  void initialize_field(int level, amrex::Real time,
                        amrex::Geometry const &geometry, amrex::MultiFab &state,
                        FieldCallbackBinding const &initializer) {
    py::object generation = driver_module_.attr("_LeaseGeneration")();
    py::list blocks = build_field_blocks(geometry, state, initializer,
                                         "AMReXBlock", generation);
    py::object context = driver_module_.attr("AMReXInitializationContext")(
        py::arg("level") = level, py::arg("time") = time,
        py::arg("blocks") = blocks);
    try {
      initializer.callback(context);
    } catch (std::exception const &error) {
      amrex::Abort(std::string("Python mesh callback failed: ") + error.what());
    } catch (...) {
      amrex::Abort("Python mesh callback failed with an unknown exception");
    }
    context.attr("invalidate")();
  }

  void tag_cells(int level, amrex::Geometry const &geometry,
                 amrex::MultiFab const &state, amrex::TagBoxArray &tags) {
    py::gil_scoped_acquire acquire;
    if (refinement_binding_) {
      tag_field_blocks(level, geometry, state, tags, *refinement_binding_);
      return;
    }
    auto const domain = geometry.Domain();
    auto const spacing = geometry.CellSizeArray();
    py::list centers;
    py::tuple shape(AMREX_SPACEDIM);
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      int const cells = domain.length(axis);
      shape[axis] = cells;
      py::array_t<double> axis_centers(cells);
      auto center_values = axis_centers.mutable_unchecked<1>();
      for (int index = 0; index < cells; ++index) {
        center_values(index) =
            config_.lower[axis] +
            (static_cast<double>(domain.smallEnd(axis) + index) + 0.5) *
                spacing[axis];
      }
      centers.append(std::move(axis_centers));
    }
    py::object context =
        driver_module_.attr("_PolicyContext")(py::tuple(centers), shape);
    try {
      refinement_policy_(context);
      py::array mask = py::cast<py::array>(context.attr("_tags"));
      auto const info = mask.request();
      validate_mask_shape(info, domain, "refinement mask has an invalid shape");
      auto const *data = static_cast<bool const *>(info.ptr);
      for (amrex::BoxIterator cell(domain); cell.ok(); ++cell) {
        auto const &index = cell();
        py::ssize_t offset = 0;
        for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
          offset +=
              static_cast<py::ssize_t>(index[axis] - domain.smallEnd(axis)) *
              info.strides[axis];
        }
        auto const *tagged = reinterpret_cast<bool const *>(
            reinterpret_cast<char const *>(data) + offset);
        if (*tagged) {
          tags.setVal(amrex::TagBox::SET, amrex::Box(index, index), 0);
        }
      }
    } catch (std::exception const &error) {
      amrex::Abort(std::string("Python mesh callback failed: ") + error.what());
    } catch (...) {
      amrex::Abort("Python mesh callback failed with an unknown exception");
    }
    context.attr("invalidate")();
  }

  void tag_field_blocks(int level, amrex::Geometry const &geometry,
                        amrex::MultiFab const &state, amrex::TagBoxArray &tags,
                        FieldCallbackBinding const &binding) {
    py::object generation = driver_module_.attr("_LeaseGeneration")();
    py::list blocks = build_field_blocks(geometry, state, binding,
                                         "AMReXTaggingBlock", generation);
    py::object context = driver_module_.attr("AMReXTaggingContext")(
        py::arg("level") = level, py::arg("blocks") = blocks);
    try {
      binding.callback(context);
      std::size_t block_index = 0;
      for (amrex::MFIter iterator(tags); iterator.isValid(); ++iterator) {
        py::array mask =
            py::cast<py::array>(blocks[block_index++].attr("_tags"));
        auto const info = mask.request();
        auto const valid = iterator.validbox();
        validate_mask_shape(info, valid,
                            "refinement block mask has an invalid shape");
        auto tag_values = tags.array(iterator);
        for (amrex::BoxIterator cell(valid); cell.ok(); ++cell) {
          auto const &index = cell();
          py::ssize_t offset = 0;
          for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
            offset +=
                static_cast<py::ssize_t>(index[axis] - valid.smallEnd(axis)) *
                info.strides[axis];
          }
          auto const *tagged = reinterpret_cast<bool const *>(
              static_cast<char const *>(info.ptr) + offset);
          if (*tagged) {
            tag_values(index) = amrex::TagBox::SET;
          }
        }
      }
    } catch (std::exception const &error) {
      amrex::Abort(std::string("Python mesh callback failed: ") + error.what());
    } catch (...) {
      amrex::Abort("Python mesh callback failed with an unknown exception");
    }
    context.attr("invalidate")();
  }

  pyquokka::runtime::AmrHierarchyConfig config_;
  py::module_ driver_module_;
  std::vector<FieldCallbackBinding> initializers_;
  py::object refinement_policy_;
  std::optional<FieldCallbackBinding> refinement_binding_;
  std::unique_ptr<pyquokka::runtime::AmrHierarchy> hierarchy_;
};

} // namespace

void bind_native_amr_driver(py::module_ &module) {
  py::class_<pyquokka::runtime::RuntimeEnvironment>(module,
                                                    "RuntimeEnvironment")
      .def(py::init<int>(), py::arg("max_grid_size"))
      .def("close", &pyquokka::runtime::RuntimeEnvironment::close)
      .def_property_readonly(
          "owns_runtime", &pyquokka::runtime::RuntimeEnvironment::owns_runtime);
  py::class_<pyquokka::runtime::AmrHierarchy>(module, "_AmrHierarchy");
  py::class_<PythonAmrCore>(module, "NativeAmrCore")
      .def(py::init<py::object>(), py::arg("compiled"))
      .def("init_from_scratch", &PythonAmrCore::init_from_scratch,
           py::arg("time"))
      .def("clear", &PythonAmrCore::clear)
      .def_property_readonly("finest_level", &PythonAmrCore::finest_level)
      .def_property_readonly("max_level", &PythonAmrCore::maximum_level)
      .def("level_min", &PythonAmrCore::level_min, py::arg("level"))
      .def("level_max", &PythonAmrCore::level_max, py::arg("level"))
      .def_property_readonly("fine_coarse_bounds",
                             &PythonAmrCore::fine_coarse_bounds)
      .def_property_readonly("_native_hierarchy",
                             &PythonAmrCore::native_hierarchy,
                             py::return_value_policy::reference_internal);
}
