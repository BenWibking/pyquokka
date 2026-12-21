// ABOUTME: Declares how native fatal errors and Python callback failures
// ABOUTME: cross the binding seam as pyquokka.errors.FatalRuntimeError.
#pragma once

#include <nanobind/nanobind.h>

#include <string_view>

namespace pyquokka::native {

// Reports a Python callback failure as a fatal runtime error. The exception is
// kept so that, when the fatal error is raised rather than aborted, it becomes
// the __cause__ of the FatalRuntimeError. Requires the GIL.
[[noreturn]] void fail_from_python_callback(nanobind::python_error &error,
                                            std::string_view prefix);

// Translates runtime::FatalError to pyquokka.errors.FatalRuntimeError.
void bind_fatal_errors(nanobind::module_ &module);

} // namespace pyquokka::native
