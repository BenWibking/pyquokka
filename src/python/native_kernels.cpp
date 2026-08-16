// ABOUTME: Binds native AMReX runtime primitives for inspection and focused
// tests. ABOUTME: This translation unit contains adaptation only, not runtime
// implementation.
#include "native_kernels.hpp"

namespace py = pybind11;

namespace pyquokka::native {

void bind_native_kernels(py::module_ &module) {
  using namespace pybind11::literals;
  using pyquokka::runtime::advance_multifab_1d;
  using pyquokka::runtime::average_down_1d;
  using pyquokka::runtime::fill_patch_two_levels_1d;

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
  module.def("advance_multifab_1d", &advance_multifab_1d,
             py::arg("api_address"), py::arg("old_state"),
             py::arg("next_state"), py::arg("face_flux"), py::arg("dx"),
             py::arg("dt"), py::arg("velocity"));
  module.def("fill_patch_two_levels_1d", &fill_patch_two_levels_1d,
             py::arg("fine_state"), py::arg("time"), py::arg("coarse_old"),
             py::arg("coarse_old_time"), py::arg("coarse_new"),
             py::arg("coarse_new_time"), py::arg("fine_time"),
             py::arg("coarse_geometry"), py::arg("fine_geometry"),
             py::arg("refinement_ratio"));
  module.def("average_down_1d", &average_down_1d, py::arg("fine_state"),
             py::arg("coarse_state"), py::arg("fine_geometry"),
             py::arg("coarse_geometry"), py::arg("refinement_ratio"));
}

} // namespace pyquokka::native
