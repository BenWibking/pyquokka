// ABOUTME: Adapts Python case configuration and callbacks to AmrHierarchy.
// ABOUTME: Native hierarchy allocation and state ownership stay in the runtime.
#include "amr_driver_bindings.hpp"

#include "amr_hierarchy.hpp"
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
std::array<T, AMREX_SPACEDIM> fixed_array(py::handle value, char const *name) {
  auto values = py::cast<std::vector<T>>(value);
  if (values.size() != AMREX_SPACEDIM) {
    amrex::Abort(std::string(name) + " does not match the compiled dimension");
  }
  std::array<T, AMREX_SPACEDIM> result{};
  std::copy(values.begin(), values.end(), result.begin());
  return result;
}

struct InitializerBinding {
  int component_offset = 0;
  int components = 0;
  py::object callback;
};

struct RefinementBinding {
  int component_offset = 0;
  int components = 0;
  py::object callback;
};

std::optional<RefinementBinding> refinement_binding(py::handle compiled) {
  auto field = compiled.attr("refinement_field");
  auto callback = compiled.attr("refinement_policy");
  if (field.is_none()) {
    return std::nullopt;
  }
  std::string const semantic_type_id = py::cast<std::string>(field);
  for (auto storage : compiled.attr("execution_plan").attr("storage")) {
    if (py::cast<std::string>(storage.attr("semantic_type_id")) ==
            semantic_type_id &&
        py::cast<std::string>(storage.attr("bundle")) == "cell_state") {
      return RefinementBinding{py::cast<int>(storage.attr("component_offset")),
                               py::cast<int>(storage.attr("components")),
                               callback};
    }
  }
  amrex::Abort("refinement field has no cell-state binding: " +
               semantic_type_id);
  return {};
}

std::vector<InitializerBinding> initializer_bindings(py::handle compiled) {
  auto callbacks = py::cast<py::dict>(compiled.attr("initial_conditions"));
  std::vector<InitializerBinding> result;
  result.reserve(callbacks.size());
  for (auto const &[semantic_type_handle, callback_handle] : callbacks) {
    std::string const semantic_type_id =
        py::cast<std::string>(semantic_type_handle);
    bool found = false;
    for (auto storage : compiled.attr("execution_plan").attr("storage")) {
      if (py::cast<std::string>(storage.attr("semantic_type_id")) ==
              semantic_type_id &&
          py::cast<std::string>(storage.attr("bundle")) == "cell_state") {
        result.push_back(InitializerBinding{
            py::cast<int>(storage.attr("component_offset")),
            py::cast<int>(storage.attr("components")),
            py::reinterpret_borrow<py::object>(callback_handle)});
        found = true;
        break;
      }
    }
    if (!found) {
      amrex::Abort("initial condition has no cell-state binding: " +
                   semantic_type_id);
    }
  }
  return result;
}

pyquokka::runtime::AmrHierarchyConfig hierarchy_config(py::handle compiled) {
  auto plan = compiled.attr("execution_plan");
  auto mesh = plan.attr("mesh");
  int ghosts = 0;
  int state_components = 0;
  for (auto item : plan.attr("storage")) {
    if (py::cast<std::string>(item.attr("bundle")) == "cell_state") {
      int const offset = py::cast<int>(item.attr("component_offset"));
      int const components = py::cast<int>(item.attr("components"));
      state_components = std::max(state_components, offset + components);
      ghosts = std::max(ghosts, py::cast<int>(item.attr("ghost_cells")));
    }
  }
  return pyquokka::runtime::AmrHierarchyConfig{
      fixed_array<amrex::Real>(mesh.attr("lower"), "mesh lower bounds"),
      fixed_array<amrex::Real>(mesh.attr("upper"), "mesh upper bounds"),
      fixed_array<int>(mesh.attr("base_cells"), "mesh cell counts"),
      py::cast<int>(mesh.attr("max_level")),
      py::cast<int>(mesh.attr("refinement_ratio")),
      state_components,
      ghosts,
      fixed_array<int>(mesh.attr("periodic"), "mesh periodicity"),
  };
}

class PythonAmrCore {
public:
  // The core extracts everything it needs from the compiled simulation at
  // construction; it does not retain the compiled object. Component invocation
  // tables have the lifetime of the native extension.
  explicit PythonAmrCore(py::object compiled)
      : config_(hierarchy_config(compiled)),
        initializers_(initializer_bindings(compiled)),
        refinement_policy_(compiled.attr("refinement_policy")),
        refinement_binding_(refinement_binding(compiled)) {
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

  void initialize_field(int level, amrex::Real time,
                        amrex::Geometry const &geometry, amrex::MultiFab &state,
                        InitializerBinding const &initializer) {
    auto driver_module = py::module_::import("pyquokka.amr_driver");
    py::object generation = driver_module.attr("_LeaseGeneration")();
    py::capsule state_view_owner(&state, [](void *) {});
    py::list blocks;
    auto const spacing = geometry.CellSizeArray();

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
          state[iterator].box().numPts() * sizeof(amrex::Real));
      auto values = state.array(iterator);
      amrex::Real *pointer =
          &values(valid.smallEnd(), initializer.component_offset);
      if (initializer.components > 1) {
        shape.push_back(initializer.components);
        strides.push_back(component_stride);
      }
      py::array array(py::dtype::of<amrex::Real>(), shape, strides, pointer,
                      state_view_owner);
      blocks.append(driver_module.attr("AMReXBlock")(
          array, py::tuple(centers), py::make_tuple(lower, upper), generation));
    }
    py::object context = driver_module.attr("AMReXInitializationContext")(
        py::arg("level") = level, py::arg("time") = time,
        py::arg("geometry") = py::cast(
            &geometry, py::return_value_policy::reference, py::cast(this)),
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
    auto driver_module = py::module_::import("pyquokka.amr_driver");
    py::object context =
        driver_module.attr("_PolicyContext")(py::tuple(centers), shape);
    try {
      refinement_policy_(context);
      py::array mask = py::cast<py::array>(context.attr("_tags"));
      auto const info = mask.request();
      if (info.ndim != AMREX_SPACEDIM ||
          info.itemsize != static_cast<py::ssize_t>(sizeof(bool))) {
        amrex::Abort("refinement mask has an invalid shape");
      }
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
                        RefinementBinding const &binding) {
    auto driver_module = py::module_::import("pyquokka.amr_driver");
    py::object generation = driver_module.attr("_LeaseGeneration")();
    py::capsule state_view_owner(const_cast<amrex::MultiFab *>(&state),
                                 [](void *) {});
    py::list blocks;
    auto const spacing = geometry.CellSizeArray();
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
          state[iterator].box().numPts() * sizeof(amrex::Real));
      auto values = state.const_array(iterator);
      amrex::Real const *pointer =
          &values(valid.smallEnd(), binding.component_offset);
      if (binding.components > 1) {
        shape.push_back(binding.components);
        strides.push_back(component_stride);
      }
      py::array array(py::dtype::of<amrex::Real>(), shape, strides, pointer,
                      state_view_owner);
      blocks.append(driver_module.attr("AMReXTaggingBlock")(
          array, py::tuple(centers), py::make_tuple(lower, upper), generation));
    }
    py::object context = driver_module.attr("AMReXTaggingContext")(
        py::arg("level") = level, py::arg("blocks") = blocks);
    try {
      binding.callback(context);
      std::size_t block_index = 0;
      for (amrex::MFIter iterator(tags); iterator.isValid(); ++iterator) {
        py::array mask =
            py::cast<py::array>(blocks[block_index++].attr("_tags"));
        auto const info = mask.request();
        auto const valid = iterator.validbox();
        if (info.ndim != AMREX_SPACEDIM ||
            info.itemsize != static_cast<py::ssize_t>(sizeof(bool))) {
          amrex::Abort("refinement block mask has an invalid shape");
        }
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
  std::vector<InitializerBinding> initializers_;
  py::object refinement_policy_;
  std::optional<RefinementBinding> refinement_binding_;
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
