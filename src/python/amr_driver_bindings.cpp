// ABOUTME: Adapts Python case configuration and callbacks to AmrHierarchy.
// ABOUTME: Native hierarchy allocation and state ownership stay in the runtime.
#include "amr_driver_bindings.hpp"

#include "amr_hierarchy.hpp"
#include "runtime_environment.hpp"

#include <AMReX_MFIter.H>
#include <AMReX_TagBox.H>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;

namespace {

struct InitializerBinding {
  int component_offset = 0;
  int components = 0;
  py::object callback;
};

std::vector<InitializerBinding> initializer_bindings(py::handle compiled) {
  auto callbacks = py::cast<py::dict>(compiled.attr("initial_conditions"));
  std::vector<InitializerBinding> result;
  result.reserve(callbacks.size());
  for (auto const &[semantic_handle, callback_handle] : callbacks) {
    std::string const semantic_id = py::cast<std::string>(semantic_handle);
    bool found = false;
    for (auto storage : compiled.attr("execution_plan").attr("storage")) {
      if (py::cast<std::string>(storage.attr("semantic_id")) == semantic_id &&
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
      throw std::runtime_error("initial condition has no cell-state binding: " +
                               semantic_id);
    }
  }
  return result;
}

pyquokka::runtime::AmrHierarchyConfig hierarchy_config(py::handle simulation,
                                                       py::handle compiled) {
  auto domain = simulation.attr("domain");
  auto amr = simulation.attr("amr");
  int const dimension = py::cast<int>(simulation.attr("dimension"));
  auto cells = py::cast<py::tuple>(domain.attr("cells_tuple")(dimension));
  auto lower = py::cast<py::tuple>(domain.attr("lower"));
  auto upper = py::cast<py::tuple>(domain.attr("upper"));
  auto periodic = py::cast<py::tuple>(domain.attr("periodic"));

  int ghosts = 0;
  int state_components = 0;
  for (auto item : compiled.attr("execution_plan").attr("storage")) {
    if (py::cast<std::string>(item.attr("bundle")) == "cell_state") {
      int const offset = py::cast<int>(item.attr("component_offset"));
      int const components = py::cast<int>(item.attr("components"));
      state_components = std::max(state_components, offset + components);
      ghosts = std::max(ghosts, py::cast<int>(item.attr("ghost_cells")));
    }
  }
  return pyquokka::runtime::AmrHierarchyConfig{
      py::cast<amrex::Real>(lower[0]),
      py::cast<amrex::Real>(upper[0]),
      py::cast<int>(cells[0]),
      py::cast<int>(amr.attr("max_level")),
      py::cast<int>(amr.attr("refinement_ratio")),
      state_components,
      ghosts,
      py::cast<bool>(periodic[0]),
  };
}

class PythonAmrCore {
public:
  PythonAmrCore(py::object simulation, py::object compiled)
      : simulation_(std::move(simulation)), compiled_(std::move(compiled)),
        config_(hierarchy_config(simulation_, compiled_)),
        initializers_(initializer_bindings(compiled_)),
        refinement_policy_(compiled_.attr("refinement_policy")) {
    pyquokka::runtime::AmrHierarchyCallbacks callbacks;
    callbacks.initialize = [this](int level, amrex::Real time,
                                  amrex::Geometry const &geometry,
                                  amrex::MultiFab &state) {
      initialize_level(level, time, geometry, state);
    };
    if (!refinement_policy_.is_none()) {
      callbacks.tag_cells = [this](int level, amrex::Geometry const &geometry,
                                   amrex::TagBoxArray &tags) {
        tag_cells(level, geometry, tags);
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
    amrex::Real const lower = config_.lower;
    int level_scale = 1;
    for (int index = 0; index < level; ++index) {
      level_scale *= config_.refinement_ratio;
    }
    amrex::Real const dx =
        hierarchy_->coarse_dx() / static_cast<amrex::Real>(level_scale);

    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      auto const valid = iterator.validbox();
      int const valid_lo = valid.smallEnd(0);
      int const count = valid.length(0);
      auto const component_stride = static_cast<py::ssize_t>(
          state[iterator].box().numPts() * sizeof(amrex::Real));
      auto values = state.array(iterator);
      amrex::Real *pointer =
          &values(valid_lo, 0, 0, initializer.component_offset);
      py::array array =
          initializer.components == 1
              ? py::array(py::dtype::of<amrex::Real>(),
                          {static_cast<py::ssize_t>(count)},
                          {static_cast<py::ssize_t>(sizeof(amrex::Real))},
                          pointer, state_view_owner)
              : py::array(py::dtype::of<amrex::Real>(),
                          {static_cast<py::ssize_t>(count),
                           static_cast<py::ssize_t>(initializer.components)},
                          {static_cast<py::ssize_t>(sizeof(amrex::Real)),
                           component_stride},
                          pointer, state_view_owner);
      py::array_t<double> centers(count);
      auto center_values = centers.mutable_unchecked<1>();
      for (int index = 0; index < count; ++index) {
        center_values(index) =
            lower + (static_cast<amrex::Real>(valid_lo + index) + 0.5) * dx;
      }
      blocks.append(driver_module.attr("AMReXBlock")(
          array, centers, py::make_tuple(valid_lo, valid.bigEnd(0)),
          generation));
    }
    py::object context = driver_module.attr("AMReXInitializationContext")(
        py::arg("level") = level, py::arg("time") = time,
        py::arg("geometry") = py::cast(
            &geometry, py::return_value_policy::reference, py::cast(this)),
        py::arg("blocks") = blocks);
    try {
      initializer.callback(context);
    } catch (...) {
      context.attr("invalidate")();
      throw;
    }
    context.attr("invalidate")();
  }

  void tag_cells(int level, amrex::Geometry const &, amrex::TagBoxArray &tags) {
    py::gil_scoped_acquire acquire;
    int cells = config_.base_cells;
    for (int index = 0; index < level; ++index) {
      cells *= config_.refinement_ratio;
    }
    double const dx =
        (config_.upper - config_.lower) / static_cast<double>(cells);
    py::array_t<double> centers(cells);
    auto center_values = centers.mutable_unchecked<1>();
    for (int index = 0; index < cells; ++index) {
      center_values(index) =
          config_.lower + (static_cast<double>(index) + 0.5) * dx;
    }
    auto driver_module = py::module_::import("pyquokka.amr_driver");
    py::object context = driver_module.attr("_PolicyContext")(centers);
    try {
      refinement_policy_(context);
      auto mask = py::cast<
          py::array_t<bool, py::array::c_style | py::array::forcecast>>(
          context.attr("_tags"));
      auto values = mask.unchecked<1>();
      int start = -1;
      for (int index = 0; index <= cells; ++index) {
        bool const tagged = index < cells && values(index);
        if (tagged && start < 0) {
          start = index;
        }
        if (!tagged && start >= 0) {
          tags.setVal(
              amrex::TagBox::SET,
              amrex::Box(amrex::IntVect(start), amrex::IntVect(index - 1)), 0);
          start = -1;
        }
      }
    } catch (...) {
      context.attr("invalidate")();
      throw;
    }
    context.attr("invalidate")();
  }

  py::object simulation_;
  py::object compiled_;
  pyquokka::runtime::AmrHierarchyConfig config_;
  std::vector<InitializerBinding> initializers_;
  py::object refinement_policy_;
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
      .def(py::init<py::object, py::object>(), py::arg("simulation"),
           py::arg("compiled"))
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
