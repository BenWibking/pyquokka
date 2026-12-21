// ABOUTME: Adapts Python case configuration and callbacks to AmrHierarchy.
// ABOUTME: Native hierarchy allocation and state ownership stay in the runtime.
#include "amr_driver_bindings.hpp"

#include "amr_hierarchy.hpp"
#include "fatal_error_bindings.hpp"
#include "graph.hpp"
#include "runtime_environment.hpp"

#include <AMReX_BoxIterator.H>
#include <AMReX_MFIter.H>
#include <AMReX_TagBox.H>

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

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

nb::object make_centers_array(int count, amrex::Real lower, int small_end,
                              amrex::Real spacing) {
  auto *values = new double[static_cast<std::size_t>(count)];
  for (int index = 0; index < count; ++index) {
    values[index] =
        lower + (static_cast<double>(small_end + index) + 0.5) * spacing;
  }
  nb::capsule owner(values, [](void *ptr) noexcept {
    delete[] static_cast<double *>(ptr);
  });
  std::size_t const shape[1] = {static_cast<std::size_t>(count)};
  return nb::cast(nb::ndarray<nb::numpy, double>(values, 1, shape, owner));
}

// Expires a callback lease on every exit, including a raised fatal error.
class LeaseScope {
public:
  explicit LeaseScope(nb::object context) : context_(std::move(context)) {}
  LeaseScope(LeaseScope const &) = delete;
  LeaseScope &operator=(LeaseScope const &) = delete;
  ~LeaseScope() {
    try {
      context_.attr("invalidate")();
    } catch (...) {
      // A destructor must not throw; the lease check fails closed instead.
    }
  }

private:
  nb::object context_;
};

struct FieldCallbackBinding {
  int component_offset = 0;
  int components = 0;
  int member_count = 0;
  int member_components = 0;
  std::vector<std::string> member_names;
  nb::object callback;
};

FieldCallbackBinding
cell_state_binding(pyquokka::compiler::ExecutionPlan const &plan,
                   std::string const &semantic_type_id, nb::object callback,
                   char const *role) {
  for (auto const &storage : plan.storage) {
    if (storage.semantic_type_id == semantic_type_id &&
        storage.bundle == "cell_state") {
      return FieldCallbackBinding{storage.component_offset,
                                  storage.components,
                                  storage.member_count,
                                  storage.member_components,
                                  storage.member_names,
                                  std::move(callback)};
    }
  }
  amrex::Abort(std::string(role) + " has no cell-state binding: " +
               semantic_type_id);
  return {};
}

std::optional<FieldCallbackBinding>
refinement_binding(pyquokka::compiler::ExecutionPlan const &plan,
                   nb::handle compiled) {
  auto field = compiled.attr("refinement_field");
  auto callback = compiled.attr("refinement_policy");
  if (field.is_none()) {
    return std::nullopt;
  }
  return cell_state_binding(plan, nb::cast<std::string>(field),
                            nb::borrow<nb::object>(callback),
                            "refinement field");
}

std::vector<FieldCallbackBinding>
initializer_bindings(pyquokka::compiler::ExecutionPlan const &plan,
                     nb::handle compiled) {
  auto callbacks = nb::cast<nb::dict>(compiled.attr("initial_conditions"));
  std::vector<FieldCallbackBinding> result;
  result.reserve(callbacks.size());
  for (auto [semantic_type_handle, callback_handle] : callbacks) {
    result.push_back(cell_state_binding(
        plan, nb::cast<std::string>(semantic_type_handle),
        nb::borrow<nb::object>(callback_handle), "initial condition"));
  }
  return result;
}

pyquokka::runtime::BoundaryRules
boundary_rules(pyquokka::compiler::ExecutionPlan const &plan,
               int state_components) {
  using pyquokka::compiler::BoundaryKind;
  if (plan.mesh.boundaries.empty()) {
    return {};
  }
  pyquokka::runtime::BoundaryRules result;
  result.conditions.resize(static_cast<std::size_t>(state_components));
  for (auto const &item : plan.storage) {
    if (item.bundle != "cell_state") {
      continue;
    }
    if (item.reflects_as_vector) {
      result.vectors.push_back(item.component_offset);
    }
    if (item.decides_outflow) {
      result.momentum = item.component_offset;
    }
    if (item.blocks_inflow) {
      for (int n = 0; n < item.components; ++n) {
        result.masses.push_back(item.component_offset + n);
      }
    }
    for (int component = 0; component < item.components; ++component) {
      auto &condition = result.conditions.at(
          static_cast<std::size_t>(item.component_offset + component));
      for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
        auto const rule = [&](BoundaryKind kind) -> int {
          switch (kind) {
          case BoundaryKind::periodic:
            return amrex::BCType::int_dir;
          case BoundaryKind::outflow:
            return amrex::BCType::foextrap;
          case BoundaryKind::reflecting:
            return item.reflects_as_vector && component == axis
                       ? amrex::BCType::reflect_odd
                       : amrex::BCType::reflect_even;
          }
          amrex::Abort("unknown boundary kind");
          return amrex::BCType::bogus;
        };
        auto const &pair = plan.mesh.boundaries.at(static_cast<std::size_t>(axis));
        condition.setLo(axis, rule(pair[0]));
        condition.setHi(axis, rule(pair[1]));
      }
    }
  }
  return result;
}

pyquokka::runtime::AmrHierarchyConfig
hierarchy_config(pyquokka::compiler::ExecutionPlan const &plan) {
  int ghosts = 0;
  int state_components = 0;
  std::vector<pyquokka::runtime::InterpolationReference> references;
  for (auto const &item : plan.storage) {
    if (item.bundle == "cell_state") {
      state_components =
          std::max(state_components, item.component_offset + item.components);
      ghosts = std::max(ghosts, item.ghost_cells);
    }
    if (!item.interpolation_carrier.empty()) {
      auto const carrier = std::find_if(
          plan.storage.begin(), plan.storage.end(), [&](auto const &other) {
            return other.semantic_type_id == item.interpolation_carrier;
          });
      if (carrier == plan.storage.end() || carrier->bundle != item.bundle) {
        amrex::Abort("interpolation carrier is not in the state bundle");
      }
      references.push_back({item.component_offset, carrier->component_offset,
                            {item.interpolation_coefficients.begin(),
                             item.interpolation_coefficients.end()}});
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
      std::move(references),
      boundary_rules(plan, state_components),
  };
}

void validate_mask_shape(nb::ndarray<nb::ro, nb::device::cpu> const &mask,
                         amrex::Box const &box, char const *error_message) {
  if (mask.ndim() != AMREX_SPACEDIM || mask.dtype() != nb::dtype<bool>()) {
    amrex::Abort(error_message);
  }
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    if (static_cast<int>(mask.shape(axis)) != box.length(axis)) {
      amrex::Abort(error_message);
    }
  }
}

class PythonAmrCore {
public:
  // The core extracts everything it needs from the compiled simulation at
  // construction; it does not retain the compiled object. Component invocation
  // tables have the lifetime of the native extension.
  explicit PythonAmrCore(nb::object compiled)
      : PythonAmrCore(nb::cast<pyquokka::compiler::ExecutionPlan const &>(
                          compiled.attr("execution_plan")),
                      compiled) {}

  PythonAmrCore(pyquokka::compiler::ExecutionPlan const &plan,
                nb::handle compiled)
      : config_(hierarchy_config(plan)),
        driver_module_(nb::module_::import_("pyquokka.amr_driver")),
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

  nb::object fine_coarse_bounds() const {
    auto const bounds = hierarchy_->fine_coarse_bounds();
    if (!bounds) {
      return nb::none();
    }
    return nb::make_tuple(bounds->first, bounds->second);
  }

  pyquokka::runtime::AmrHierarchy &native_hierarchy() { return *hierarchy_; }

private:
  void initialize_level(int level, amrex::Real time,
                        amrex::Geometry const &geometry,
                        amrex::MultiFab &state) {
    nb::gil_scoped_acquire acquire;
    for (auto const &initializer : initializers_) {
      initialize_field(level, time, geometry, state, initializer);
    }
  }

  nb::list build_field_blocks(amrex::Geometry const &geometry,
                              amrex::MultiFab const &state,
                              FieldCallbackBinding const &binding,
                              char const *block_class_name,
                              nb::object const &generation) const {
    nb::capsule state_view_owner(const_cast<amrex::MultiFab *>(&state),
                                 [](void *) noexcept {});
    nb::list blocks;
    auto const spacing = geometry.CellSizeArray();
    auto block_type = driver_module_.attr(block_class_name);

    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      auto const valid = iterator.validbox();
      std::vector<std::size_t> shape;
      std::vector<std::int64_t> strides;
      nb::list lower;
      nb::list upper;
      nb::list centers;
      auto const &fab_box = state[iterator].box();
      std::int64_t stride = 1;
      for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
        int const count = valid.length(axis);
        shape.push_back(static_cast<std::size_t>(count));
        strides.push_back(stride);
        stride *= static_cast<std::int64_t>(fab_box.length(axis));
        lower.append(valid.smallEnd(axis));
        upper.append(valid.bigEnd(axis));
        centers.append(make_centers_array(count, config_.lower[axis],
                                          valid.smallEnd(axis), spacing[axis]));
      }
      auto const component_stride =
          static_cast<std::int64_t>(fab_box.numPts());
      auto values = state.const_array(iterator);
      amrex::Real const *pointer =
          &values(valid.smallEnd(), binding.component_offset);
      nb::list member_names;
      if (binding.member_count > 0) {
        if (binding.member_components > 1) {
          shape.push_back(static_cast<std::size_t>(binding.member_count));
          strides.push_back(static_cast<std::int64_t>(binding.member_components) *
                            component_stride);
          shape.push_back(static_cast<std::size_t>(binding.member_components));
          strides.push_back(component_stride);
        } else {
          shape.push_back(static_cast<std::size_t>(binding.member_count));
          strides.push_back(component_stride);
        }
        for (auto const &name : binding.member_names) {
          member_names.append(nb::str(name.data(), name.size()));
        }
      } else if (binding.components > 1) {
        shape.push_back(static_cast<std::size_t>(binding.components));
        strides.push_back(component_stride);
      }
      nb::ndarray<nb::numpy, amrex::Real> array(
          const_cast<amrex::Real *>(pointer), shape.size(), shape.data(),
          state_view_owner, strides.data());
      blocks.append(block_type(nb::cast(array), nb::tuple(centers),
                               nb::make_tuple(nb::tuple(lower),
                                              nb::tuple(upper)),
                               generation, nb::tuple(member_names)));
    }
    return blocks;
  }

  void initialize_field(int level, amrex::Real time,
                        amrex::Geometry const &geometry, amrex::MultiFab &state,
                        FieldCallbackBinding const &initializer) {
    nb::object generation = driver_module_.attr("_LeaseGeneration")();
    nb::list blocks = build_field_blocks(geometry, state, initializer,
                                         "AMReXBlock", generation);
    nb::object context = driver_module_.attr("AMReXInitializationContext")(
        nb::arg("level") = level, nb::arg("time") = time,
        nb::arg("blocks") = blocks);
    LeaseScope lease(context);
    try {
      initializer.callback(context);
    } catch (nb::python_error &error) {
      pyquokka::native::fail_from_python_callback(
          error, "Python mesh callback failed: ");
    } catch (pyquokka::runtime::FatalError const &) {
      throw;
    } catch (std::exception const &error) {
      amrex::Abort(std::string("Python mesh callback failed: ") + error.what());
    } catch (...) {
      amrex::Abort("Python mesh callback failed with an unknown exception");
    }
  }

  nb::list build_tagging_blocks(amrex::Geometry const &geometry,
                                amrex::MultiFab const &state,
                                amrex::TagBoxArray const &tags,
                                FieldCallbackBinding const *binding,
                                nb::object const &generation) const {
    if (binding != nullptr) {
      return build_field_blocks(geometry, state, *binding, "AMReXTaggingBlock",
                                generation);
    }
    nb::list blocks;
    auto const spacing = geometry.CellSizeArray();
    auto block_type = driver_module_.attr("AMReXTaggingBlock");
    for (amrex::MFIter iterator(tags); iterator.isValid(); ++iterator) {
      auto const valid = iterator.validbox();
      nb::list lower;
      nb::list upper;
      nb::list centers;
      for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
        int const count = valid.length(axis);
        lower.append(valid.smallEnd(axis));
        upper.append(valid.bigEnd(axis));
        centers.append(make_centers_array(count, config_.lower[axis],
                                          valid.smallEnd(axis), spacing[axis]));
      }
      blocks.append(block_type(nb::none(), nb::tuple(centers),
                               nb::make_tuple(nb::tuple(lower),
                                              nb::tuple(upper)),
                               generation));
    }
    return blocks;
  }

  void tag_cells(int level, amrex::Geometry const &geometry,
                 amrex::MultiFab const &state, amrex::TagBoxArray &tags) {
    nb::gil_scoped_acquire acquire;
    nb::object generation = driver_module_.attr("_LeaseGeneration")();
    FieldCallbackBinding const *binding =
        refinement_binding_ ? &*refinement_binding_ : nullptr;
    nb::list blocks =
        build_tagging_blocks(geometry, state, tags, binding, generation);
    nb::object context = driver_module_.attr("AMReXTaggingContext")(
        nb::arg("level") = level, nb::arg("blocks") = blocks);
    LeaseScope lease(context);
    try {
      refinement_policy_(context);
      std::size_t block_index = 0;
      for (amrex::MFIter iterator(tags); iterator.isValid(); ++iterator) {
        auto mask = nb::cast<nb::ndarray<nb::ro, nb::device::cpu>>(
            blocks[block_index++].attr("_tags"));
        auto const valid = iterator.validbox();
        validate_mask_shape(mask, valid,
                            "refinement block mask has an invalid shape");
        auto const *data = static_cast<bool const *>(mask.data());
        auto tag_values = tags.array(iterator);
        for (amrex::BoxIterator cell(valid); cell.ok(); ++cell) {
          auto const &index = cell();
          std::int64_t offset = 0;
          for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
            offset +=
                static_cast<std::int64_t>(index[axis] - valid.smallEnd(axis)) *
                mask.stride(axis);
          }
          if (data[offset]) {
            tag_values(index) = amrex::TagBox::SET;
          }
        }
      }
    } catch (nb::python_error &error) {
      pyquokka::native::fail_from_python_callback(
          error, "Python mesh callback failed: ");
    } catch (pyquokka::runtime::FatalError const &) {
      throw;
    } catch (std::exception const &error) {
      amrex::Abort(std::string("Python mesh callback failed: ") + error.what());
    } catch (...) {
      amrex::Abort("Python mesh callback failed with an unknown exception");
    }
  }

  pyquokka::runtime::AmrHierarchyConfig config_;
  nb::module_ driver_module_;
  std::vector<FieldCallbackBinding> initializers_;
  nb::object refinement_policy_;
  std::optional<FieldCallbackBinding> refinement_binding_;
  std::unique_ptr<pyquokka::runtime::AmrHierarchy> hierarchy_;
};

} // namespace

void bind_native_amr_driver(nb::module_ &module) {
  nb::class_<pyquokka::runtime::RuntimeEnvironment>(module,
                                                    "RuntimeEnvironment")
      .def(
          "__init__",
          [](pyquokka::runtime::RuntimeEnvironment *self, int max_grid_size,
             bool enable_profiler, bool raise_fatal_errors) {
            new (self) pyquokka::runtime::RuntimeEnvironment(
                max_grid_size, enable_profiler,
                raise_fatal_errors
                    ? pyquokka::runtime::FatalErrorPolicy::RaiseWhenSerial
                    : pyquokka::runtime::FatalErrorPolicy::Abort);
          },
          nb::arg("max_grid_size"), nb::arg("enable_profiler") = false,
          nb::arg("raise_fatal_errors") = false)
      .def("close", &pyquokka::runtime::RuntimeEnvironment::close)
      .def_prop_ro(
          "raises_fatal_errors",
          &pyquokka::runtime::RuntimeEnvironment::raises_fatal_errors)
      .def_prop_ro("owns_runtime",
                   &pyquokka::runtime::RuntimeEnvironment::owns_runtime);
  nb::class_<pyquokka::runtime::AmrHierarchy>(module, "_AmrHierarchy");
  nb::class_<PythonAmrCore>(module, "NativeAmrCore")
      .def(nb::init<nb::object>(), nb::arg("compiled"))
      .def("init_from_scratch", &PythonAmrCore::init_from_scratch,
           nb::arg("time"))
      .def("clear", &PythonAmrCore::clear)
      .def_prop_ro("finest_level", &PythonAmrCore::finest_level)
      .def_prop_ro("max_level", &PythonAmrCore::maximum_level)
      .def("level_min", &PythonAmrCore::level_min, nb::arg("level"))
      .def("level_max", &PythonAmrCore::level_max, nb::arg("level"))
      .def_prop_ro("fine_coarse_bounds", &PythonAmrCore::fine_coarse_bounds)
      .def_prop_ro("_native_hierarchy", &PythonAmrCore::native_hierarchy,
                   nb::rv_policy::reference_internal);
}
