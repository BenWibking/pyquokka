// ABOUTME: Declares Python bindings for native AMReX runtime primitives.
// ABOUTME: Implementations live in libpyquokka_runtime.
#pragma once

#include "amr_execution.hpp"

#include <pybind11/pybind11.h>

namespace pyquokka::native {

using pyquokka::runtime::component_api;
using pyquokka::runtime::FluxRegister1D;

void bind_native_kernels(pybind11::module_ &module);

} // namespace pyquokka::native
