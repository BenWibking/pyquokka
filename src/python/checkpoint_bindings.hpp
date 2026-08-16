// ABOUTME: Declares bindings for native checkpoint inspection and restoration.
#pragma once

#include <pybind11/pybind11.h>

void bind_native_checkpoint(pybind11::module_ &module);
