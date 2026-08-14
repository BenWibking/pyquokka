#include <AMReX_MultiFab.H>

#include <pybind11/pybind11.h>

#include <pyquokka/runtime_abi.hpp>

namespace py = pybind11;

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
}

