// ABOUTME: Implements AMReX kernel entry points shared by Python bindings and the executor.
// ABOUTME: Bodies are factored out of the module bindings so both callers share one implementation.
#include "native_kernels.hpp"

#include <AMReX_FillPatchUtil.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_PhysBCFunct.H>

#include <AMReX_BC_TYPES.H>

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace pyquokka::native {

void advance_multifab_1d(std::uintptr_t api_address,
                         amrex::MultiFab const &old_state,
                         amrex::MultiFab &next_state,
                         amrex::MultiFab &face_flux, amrex::Real dx,
                         amrex::Real dt, amrex::Real velocity) {
  if (old_state.nComp() != 1 || next_state.nComp() != 1 ||
      face_flux.nComp() != 1 || old_state.nGrow() < 1 ||
      old_state.boxArray() != next_state.boxArray() ||
      face_flux.boxArray() != amrex::convert(
                                  old_state.boxArray(),
                                  amrex::IntVect::TheDimensionVector(0))) {
    throw py::value_error("incompatible MultiFab operator bindings");
  }
  auto const &api = component_api<pyquokka_advection_api_v1>(api_address);
  for (amrex::MFIter iterator(old_state); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    auto const ghost_box = amrex::grow(valid_box, 1);
    auto const flux_box = amrex::surroundingNodes(valid_box, 0);
    pyquokka::RealCellReadView1D const old_view(ghost_box,
                                                old_state.const_array(iterator));
    pyquokka::RealCellWriteView1D const next_view(valid_box,
                                                  next_state.array(iterator));
    pyquokka::RealFaceFluxView1D const flux_view(flux_box,
                                                 face_flux.array(iterator));
    int const status =
        api.advance(old_view, next_view, flux_view, dx, dt, velocity);
    if (status != 0) {
      throw py::value_error("native MultiFab advance failed with status " +
                            std::to_string(status));
    }
  }
}

void fill_patch_two_levels_1d(
    amrex::MultiFab &fine_state, amrex::Real time, amrex::MultiFab &coarse_old,
    amrex::Real coarse_old_time, amrex::MultiFab &coarse_new,
    amrex::Real coarse_new_time, amrex::Real fine_time,
    amrex::Geometry const &coarse_geometry,
    amrex::Geometry const &fine_geometry, int refinement_ratio) {
  if (refinement_ratio <= 0) {
    throw py::value_error("refinement ratio must be positive");
  }
  amrex::Vector<amrex::MultiFab *> coarse_sources{&coarse_old, &coarse_new};
  amrex::Vector<amrex::Real> coarse_times{coarse_old_time, coarse_new_time};
  amrex::Vector<amrex::MultiFab *> fine_sources{&fine_state};
  amrex::Vector<amrex::Real> fine_times{fine_time};
  amrex::Vector<amrex::BCRec> boundary_conditions(1);
  boundary_conditions[0].setLo(0, amrex::BCType::int_dir);
  boundary_conditions[0].setHi(0, amrex::BCType::int_dir);
  amrex::PhysBCFunctNoOp coarse_boundary;
  amrex::PhysBCFunctNoOp fine_boundary;
  amrex::FillPatchTwoLevels(
      fine_state, time, coarse_sources, coarse_times, fine_sources,
      fine_times, 0, 0, 1, coarse_geometry, fine_geometry, coarse_boundary, 0,
      fine_boundary, 0, amrex::IntVect(refinement_ratio),
      &amrex::cell_cons_interp, boundary_conditions, 0);
}

void average_down_1d(amrex::MultiFab const &fine_state,
                     amrex::MultiFab &coarse_state,
                     amrex::Geometry const &fine_geometry,
                     amrex::Geometry const &coarse_geometry,
                     int refinement_ratio) {
  amrex::average_down(fine_state, coarse_state, fine_geometry, coarse_geometry,
                      0, 1, amrex::IntVect(refinement_ratio));
}

FluxRegister1D::FluxRegister1D(amrex::MultiFab const &fine_state,
                               int refinement_ratio)
    : register_(fine_state.boxArray(), fine_state.DistributionMap(),
                amrex::IntVect(refinement_ratio), 1, 1) {
  if (refinement_ratio <= 0) {
    throw py::value_error("refinement ratio must be positive");
  }
  reset();
}

void FluxRegister1D::reset() { register_.setVal(0.0); }

void FluxRegister1D::add_coarse(amrex::MultiFab const &flux, amrex::Real dt) {
  register_.CrseInit(flux, 0, 0, 0, 1, -dt, amrex::FluxRegister::COPY);
}

void FluxRegister1D::add_fine(amrex::MultiFab const &flux, amrex::Real dt) {
  register_.FineAdd(flux, 0, 0, 0, 1, dt);
}

void FluxRegister1D::reflux(amrex::MultiFab &coarse_state,
                            amrex::Geometry const &coarse_geometry) {
  register_.Reflux(coarse_state, 1.0, 0, 0, 1, coarse_geometry);
}

void bind_native_kernels(pybind11::module_ &module) {
  using namespace pybind11::literals;
  py::class_<FluxRegister1D>(module, "FluxRegister1D")
      .def(py::init<amrex::MultiFab const &, int>(), py::arg("fine_state"),
           py::arg("refinement_ratio"))
      .def("reset", &FluxRegister1D::reset)
      .def("add_coarse", &FluxRegister1D::add_coarse, py::arg("flux"),
           py::arg("dt"))
      .def("add_fine", &FluxRegister1D::add_fine, py::arg("flux"),
           py::arg("dt"))
      .def("reflux", &FluxRegister1D::reflux, py::arg("coarse_state"),
           py::arg("coarse_geometry"));
  module.def("advance_multifab_1d", &advance_multifab_1d, py::arg("api_address"),
             py::arg("old_state"), py::arg("next_state"), py::arg("face_flux"),
             py::arg("dx"), py::arg("dt"), py::arg("velocity"));
  module.def(
      "fill_patch_two_levels_1d", &fill_patch_two_levels_1d,
      py::arg("fine_state"), py::arg("time"), py::arg("coarse_old"),
      py::arg("coarse_old_time"), py::arg("coarse_new"),
      py::arg("coarse_new_time"), py::arg("fine_time"),
      py::arg("coarse_geometry"), py::arg("fine_geometry"),
      py::arg("refinement_ratio"));
  module.def(
      "average_down_1d", &average_down_1d, py::arg("fine_state"),
      py::arg("coarse_state"), py::arg("fine_geometry"),
      py::arg("coarse_geometry"), py::arg("refinement_ratio"));
}

} // namespace pyquokka::native
