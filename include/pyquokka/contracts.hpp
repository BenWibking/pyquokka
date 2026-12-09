#pragma once

#include <cstdint>

namespace pyquokka {

enum class AccessMode : std::uint8_t { read, create, contribute };
enum class Centering : std::uint8_t { cell, face };
enum class Persistence : std::uint8_t { checkpointed, transient };

} // namespace pyquokka
