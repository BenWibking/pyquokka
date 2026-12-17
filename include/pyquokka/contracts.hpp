#pragma once

#include <compare>
#include <cstdint>

namespace pyquokka {

enum class AccessMode : std::uint8_t { read, create, contribute };
enum class Centering : std::uint8_t { cell, face };
enum class Persistence : std::uint8_t { checkpointed, transient };
enum class ValueType : std::uint8_t { real64 };
enum class Layout : std::uint8_t { cell, face_vector };
enum class Sampling : std::uint8_t {
  cell_average,
  face_average,
  constant,
  composite_reduction,
};
enum class Evolution : std::uint8_t { none, conserved, constrained, carried };
enum class Measure : std::uint8_t { proper, comoving };
enum class Frame : std::uint8_t { none, grid, particle };
enum class CheckpointPolicy : std::uint8_t { always, never };
enum class AmrPolicy : std::uint8_t {
  conservative_cell_average,
  divergence_preserving,
};

struct DimensionSpec {
  std::int8_t mass = 0;
  std::int8_t length = 0;
  std::int8_t time = 0;
  std::int8_t temperature = 0;
  std::int8_t current = 0;

  static constexpr DimensionSpec dimensionless() noexcept { return {}; }
  static constexpr DimensionSpec mass_quantity() noexcept {
    return {1, 0, 0, 0, 0};
  }
  static constexpr DimensionSpec length_quantity() noexcept {
    return {0, 1, 0, 0, 0};
  }
  static constexpr DimensionSpec time_quantity() noexcept {
    return {0, 0, 1, 0, 0};
  }
  static constexpr DimensionSpec velocity() noexcept {
    return {0, 1, -1, 0, 0};
  }
  static constexpr DimensionSpec mass_density() noexcept {
    return {1, -3, 0, 0, 0};
  }
  static constexpr DimensionSpec momentum_density() noexcept {
    return {1, -2, -1, 0, 0};
  }
  static constexpr DimensionSpec energy_density() noexcept {
    return {1, -1, -2, 0, 0};
  }
  static constexpr DimensionSpec magnetic_flux_density() noexcept {
    return {1, 0, -2, 0, -1};
  }

  constexpr bool operator==(DimensionSpec const &) const noexcept = default;
};

struct HierarchyEpoch {
  std::uint64_t value = 0;

  constexpr bool operator==(HierarchyEpoch const &) const noexcept = default;
  constexpr auto operator<=>(HierarchyEpoch const &) const noexcept = default;
};

struct StageTimeId {
  int level = -1;
  std::int64_t level_step = -1;
  int stage_index = -1;

  [[nodiscard]] constexpr bool valid() const noexcept {
    return level >= 0 && level_step >= 0 && stage_index >= 0;
  }

  constexpr bool operator==(StageTimeId const &) const noexcept = default;
};

} // namespace pyquokka
