#include <AMReX_MultiFab.H>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include <cstdint>
#include <limits>

namespace py = pybind11;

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

} // namespace

PYBIND11_MODULE(_native, module) {
  module.doc() = "PyQuokka native runtime and pyAMReX interoperability spike";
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
