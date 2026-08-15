#include "amr_driver_bindings.hpp"

#include <AMReX_AmrCore.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_TagBox.H>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {

amrex::RealBox real_box(py::handle simulation) {
  auto domain = simulation.attr("domain");
  auto lower = py::cast<py::tuple>(domain.attr("lower"));
  auto upper = py::cast<py::tuple>(domain.attr("upper"));
  return {py::cast<amrex::Real>(lower[0]), py::cast<amrex::Real>(upper[0])};
}

int simulation_max_level(py::handle simulation) {
  return py::cast<int>(simulation.attr("amr").attr("max_level"));
}

amrex::Vector<int> base_cells(py::handle simulation) {
  int const dimension = py::cast<int>(simulation.attr("dimension"));
  auto values = py::cast<py::tuple>(
      simulation.attr("domain").attr("cells_tuple")(dimension));
  return {py::cast<int>(values[0])};
}

amrex::Vector<amrex::IntVect> refinement_ratios(py::handle simulation) {
  int const levels = simulation_max_level(simulation);
  int const ratio =
      py::cast<int>(simulation.attr("amr").attr("refinement_ratio"));
  return amrex::Vector<amrex::IntVect>(static_cast<std::size_t>(levels),
                                       amrex::IntVect(ratio));
}

amrex::Array<int, AMREX_SPACEDIM> periodicity(py::handle simulation) {
  auto periodic =
      py::cast<py::tuple>(simulation.attr("domain").attr("periodic"));
  return {py::cast<bool>(periodic[0]) ? 1 : 0};
}

int ghost_cells(py::handle compiled) {
  auto storage = compiled.attr("execution_plan").attr("storage");
  for (auto item : storage) {
    int const ghosts = py::cast<int>(item.attr("ghost_cells"));
    if (ghosts > 0)
      return ghosts;
  }
  return 0;
}

py::object one_callback(py::handle compiled) {
  auto callbacks = py::cast<py::dict>(compiled.attr("initial_conditions"));
  if (callbacks.size() != 1) {
    throw std::runtime_error("the prototype native AMR driver requires exactly "
                             "one initial condition");
  }
  return py::reinterpret_borrow<py::object>(callbacks.begin()->second);
}

class NativeAmrCore final : public amrex::AmrCore {
public:
  NativeAmrCore(py::object simulation, py::object compiled)
      : amrex::AmrCore(real_box(simulation), simulation_max_level(simulation),
                       base_cells(simulation), 0, refinement_ratios(simulation),
                       periodicity(simulation)),
        simulation_(std::move(simulation)), compiled_(std::move(compiled)),
        initial_condition_(one_callback(compiled_)),
        refinement_policy_(compiled_.attr("refinement_policy")),
        ghost_cells_(ghost_cells(compiled_)) {}

  py::dict state_old() const { return state_old_; }
  py::dict state_new() const { return state_new_; }

  py::object geometry(int level) {
    return py::cast(&Geom(level), py::return_value_policy::reference_internal,
                    py::cast(this));
  }

  void init_from_scratch(amrex::Real time) { InitFromScratch(time); }
  void clear_level(int level) { ClearLevel(level); }
  int finest_level() const { return finestLevel(); }
  int maximum_level() const { return maxLevel(); }

protected:
  void
  MakeNewLevelFromScratch(int level, amrex::Real time,
                          amrex::BoxArray const &boxes,
                          amrex::DistributionMapping const &mapping) override {
    allocate(level, time, boxes, mapping);
  }

  void
  MakeNewLevelFromCoarse(int level, amrex::Real time,
                         amrex::BoxArray const &boxes,
                         amrex::DistributionMapping const &mapping) override {
    if (time != 0.0) {
      throw std::runtime_error(
          "post-initialization level creation is deferred");
    }
    allocate(level, time, boxes, mapping);
  }

  void RemakeLevel(int, amrex::Real, amrex::BoxArray const &,
                   amrex::DistributionMapping const &) override {
    throw std::runtime_error("runtime regridding is disabled in the MVP");
  }

  void ClearLevel(int level) override {
    py::gil_scoped_acquire acquire;
    auto clear = [level](py::dict &states) {
      py::object key = py::int_(level);
      if (states.contains(key)) {
        py::object state = states[key];
        state.attr("clear")();
        states.attr("pop")(key);
      }
    };
    clear(state_old_);
    clear(state_new_);
  }

  void ErrorEst(int level, amrex::TagBoxArray &tags, amrex::Real,
                int) override {
    if (refinement_policy_.is_none())
      return;
    py::gil_scoped_acquire acquire;
    int const cells = base_cells(simulation_)[0] * (1 << level);
    auto domain = simulation_.attr("domain");
    auto lower_tuple = py::cast<py::tuple>(domain.attr("lower"));
    auto upper_tuple = py::cast<py::tuple>(domain.attr("upper"));
    double const lower = py::cast<double>(lower_tuple[0]);
    double const upper = py::cast<double>(upper_tuple[0]);
    double const dx = (upper - lower) / static_cast<double>(cells);
    py::array_t<double> centers(cells);
    auto center_values = centers.mutable_unchecked<1>();
    for (int index = 0; index < cells; ++index) {
      center_values(index) = lower + (static_cast<double>(index) + 0.5) * dx;
    }
    auto driver_module = py::module_::import("pyquokka.amr_driver");
    py::object context = driver_module.attr("_PolicyContext")(centers);
    try {
      refinement_policy_(context);
      auto mask = py::cast<
          py::array_t<bool, py::array::c_style | py::array::forcecast>>(
          context.attr("_tags"));
      auto values = mask.unchecked<1>();
      tags.setVal(amrex::TagBox::CLEAR);
      int start = -1;
      for (int index = 0; index <= cells; ++index) {
        bool const tagged = index < cells && values(index);
        if (tagged && start < 0)
          start = index;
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

private:
  void allocate(int level, amrex::Real time, amrex::BoxArray const &boxes,
                amrex::DistributionMapping const &mapping) {
    py::gil_scoped_acquire acquire;
    auto state =
        std::make_unique<amrex::MultiFab>(boxes, mapping, 1, ghost_cells_);
    state->setVal(std::numeric_limits<amrex::Real>::quiet_NaN());

    auto driver_module = py::module_::import("pyquokka.amr_driver");
    py::object generation = driver_module.attr("_LeaseGeneration")();
    py::capsule state_view_owner(state.get(), [](void *) {});
    py::list blocks;
    auto domain = simulation_.attr("domain");
    double const lower =
        py::cast<double>(py::cast<py::tuple>(domain.attr("lower"))[0]);
    int const cells = base_cells(simulation_)[0] * (1 << level);
    double const upper =
        py::cast<double>(py::cast<py::tuple>(domain.attr("upper"))[0]);
    double const dx = (upper - lower) / static_cast<double>(cells);

    for (amrex::MFIter iterator(*state); iterator.isValid(); ++iterator) {
      auto const valid = iterator.validbox();
      int const valid_lo = valid.smallEnd(0);
      int const count = valid.length(0);
      auto values = state->array(iterator);
      amrex::Real *pointer = &values(valid_lo, 0, 0, 0);
      py::array_t<amrex::Real> array(
          {static_cast<py::ssize_t>(count)},
          {static_cast<py::ssize_t>(sizeof(amrex::Real))}, pointer,
          state_view_owner);
      py::array_t<double> centers(count);
      auto center_values = centers.mutable_unchecked<1>();
      for (int index = 0; index < count; ++index) {
        center_values(index) =
            lower + (static_cast<double>(valid_lo + index) + 0.5) * dx;
      }
      blocks.append(driver_module.attr("AMReXBlock")(
          array, centers, py::make_tuple(valid_lo, valid.bigEnd(0)),
          generation));
    }
    py::object context = driver_module.attr("AMReXInitializationContext")(
        py::arg("level") = level, py::arg("time") = time,
        py::arg("geometry") = geometry(level), py::arg("blocks") = blocks);
    try {
      initial_condition_(context);
    } catch (...) {
      context.attr("invalidate")();
      throw;
    }
    context.attr("invalidate")();
    if (state->contains_nan(0, 1, 0)) {
      throw std::runtime_error("level " + std::to_string(level) +
                               " initial condition left NaNs");
    }
    state->FillBoundary(Geom(level).periodicity());
    py::object old =
        py::cast(state.release(), py::return_value_policy::take_ownership);
    state_old_[py::int_(level)] = old;
    state_new_[py::int_(level)] = old.attr("copy")();
  }

  py::object simulation_;
  py::object compiled_;
  py::object initial_condition_;
  py::object refinement_policy_;
  int ghost_cells_ = 0;
  py::dict state_old_;
  py::dict state_new_;
};

} // namespace

void bind_native_amr_driver(py::module_ &module) {
  py::class_<NativeAmrCore>(module, "NativeAmrCore")
      .def(py::init<py::object, py::object>(), py::arg("simulation"),
           py::arg("compiled"))
      .def("init_from_scratch", &NativeAmrCore::init_from_scratch,
           py::arg("time"))
      .def("clear_level", &NativeAmrCore::clear_level, py::arg("level"))
      .def("geom", &NativeAmrCore::geometry, py::arg("level"))
      .def_property_readonly("finest_level", &NativeAmrCore::finest_level)
      .def_property_readonly("max_level", &NativeAmrCore::maximum_level)
      .def_property_readonly("state_old", &NativeAmrCore::state_old)
      .def_property_readonly("state_new", &NativeAmrCore::state_new);
}
