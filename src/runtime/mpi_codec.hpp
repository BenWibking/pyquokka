// ABOUTME: Broadcasts strings and common::Value trees from the I/O rank via MPI.
// ABOUTME: Used for plan consensus and collective steering command distribution.
#pragma once

#include "value.hpp"

#include <string>

namespace pyquokka::runtime {

void broadcast_string(std::string &value);
void broadcast_value(common::Value &value);

} // namespace pyquokka::runtime
