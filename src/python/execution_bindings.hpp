// ABOUTME: Declares the native executor's pybind11 binding entry point.
#pragma once

#include <pybind11/pybind11.h>

namespace pyquokka::native {

void bind_native_execution(pybind11::module_ &module);

} // namespace pyquokka::native
