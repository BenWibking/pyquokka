// ABOUTME: Declares the native executor's nanobind binding entry point.
#pragma once

#include <nanobind/nanobind.h>

namespace pyquokka::native {

void bind_native_execution(nanobind::module_ &module);

} // namespace pyquokka::native
