#pragma once

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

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

struct AxisRange {
  int lower = 0;
  int upper = 0;

  [[nodiscard]] constexpr int ghost_width() const noexcept {
    int const low = lower < 0 ? -lower : lower;
    int const high = upper < 0 ? -upper : upper;
    return low > high ? low : high;
  }

  constexpr bool operator==(AxisRange const &) const noexcept = default;
};

struct Stencil {
  std::array<AxisRange, 3> axes{};

  static constexpr Stencil zero() noexcept { return {}; }

  static constexpr Stencil isotropic(int radius, int dims = 3) noexcept {
    return isotropic_range(-radius, radius, dims);
  }

  static constexpr Stencil isotropic_range(int lower, int upper,
                                           int dims = 3) noexcept {
    Stencil result{};
    for (int axis = 0; axis < dims && axis < 3; ++axis) {
      result.axes[static_cast<std::size_t>(axis)] = {lower, upper};
    }
    return result;
  }

  // Reach of `radius` cells either way along one axis and none across it.
  // An out-of-range axis produces an invalid stencil so valid_for_dimension
  // rejects it instead of silently falling back to a zero stencil.
  static constexpr Stencil along(int axis, int radius) noexcept {
    Stencil result{};
    if (axis >= 0 && axis < 3) {
      result.axes[static_cast<std::size_t>(axis)] = {-radius, radius};
    } else {
      result.axes[0] = {1, -1};
    }
    return result;
  }

  static constexpr Stencil
  cells(std::initializer_list<AxisRange> ranges) noexcept {
    Stencil result{};
    std::size_t index = 0;
    for (auto const &range : ranges) {
      if (index < 3) {
        result.axes[index++] = range;
      }
    }
    return result;
  }

  [[nodiscard]] constexpr int axis_ghost_width(int axis) const noexcept {
    if (axis < 0 || axis >= 3) {
      return 0;
    }
    return axes[static_cast<std::size_t>(axis)].ghost_width();
  }

  [[nodiscard]] constexpr std::array<int, 3>
  ghost_axes(int dims = 3) const noexcept {
    std::array<int, 3> widths{0, 0, 0};
    for (int axis = 0; axis < dims && axis < 3; ++axis) {
      widths[static_cast<std::size_t>(axis)] = axis_ghost_width(axis);
    }
    return widths;
  }

  [[nodiscard]] constexpr int max_ghost_width(int dims = 3) const noexcept {
    int width = 0;
    for (int axis = 0; axis < dims && axis < 3; ++axis) {
      int const candidate = axis_ghost_width(axis);
      if (candidate > width) {
        width = candidate;
      }
    }
    return width;
  }

  [[nodiscard]] constexpr int min_lower(int dims = 3) const noexcept {
    int low = 0;
    for (int axis = 0; axis < dims && axis < 3; ++axis) {
      int const candidate = axes[static_cast<std::size_t>(axis)].lower;
      if (candidate < low) {
        low = candidate;
      }
    }
    return low;
  }

  [[nodiscard]] constexpr int max_upper(int dims = 3) const noexcept {
    int high = 0;
    for (int axis = 0; axis < dims && axis < 3; ++axis) {
      int const candidate = axes[static_cast<std::size_t>(axis)].upper;
      if (candidate > high) {
        high = candidate;
      }
    }
    return high;
  }

  // True when every active axis includes 0 (lower <= 0 <= upper) and every
  // inactive axis is zero. Matches validate_component_task in the compiler.
  [[nodiscard]] constexpr bool valid_for_dimension(int dims) const noexcept {
    for (int axis = 0; axis < 3; ++axis) {
      auto const &range = axes[static_cast<std::size_t>(axis)];
      if (axis < dims) {
        if (range.lower > 0 || range.upper < 0) {
          return false;
        }
      } else if (range.lower != 0 || range.upper != 0) {
        return false;
      }
    }
    return true;
  }

  // True when a kernel visiting an update cell may read the cell displaced
  // by (di, dj, dk) from it.
  [[nodiscard]] constexpr bool contains_cell_offset(int di, int dj,
                                                    int dk) const noexcept {
    return axes[0].lower <= di && di <= axes[0].upper &&
           axes[1].lower <= dj && dj <= axes[1].upper &&
           axes[2].lower <= dk && dk <= axes[2].upper;
  }

  // True when a kernel visiting a face normal to `axis` may read the cell at
  // (face index + normal) along that axis. Face f separates cells f - 1 and f
  // and its flux updates both, so a read must lie inside the declared range of
  // each: lower <= normal and normal + 1 <= upper (written normal < upper to
  // avoid signed overflow).
  [[nodiscard]] constexpr bool contains_face_offset(int axis,
                                                    int normal) const noexcept {
    if (axis < 0 || axis >= 3) {
      return false;
    }
    auto const &range = axes[static_cast<std::size_t>(axis)];
    return range.lower <= normal && normal < range.upper;
  }

  // True when a kernel visiting any cell of the update box grown by `extent`
  // may read the cell displaced by (di, dj, dk) from it. A grown box extends
  // `extent.axis_ghost_width(axis)` cells on both sides of each axis, as
  // runtime-bound read regions do, so both shifted ends must lie inside the
  // declared range.
  [[nodiscard]] constexpr bool
  contains_grown_cell_offset(Stencil const &extent, int di, int dj,
                             int dk) const noexcept {
    std::array<int, 3> const offsets{di, dj, dk};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      // Widen before adding so the comparison cannot overflow.
      long long const width = extent.axes[axis].ghost_width();
      long long const offset = offsets[axis];
      if (offset - width < axes[axis].lower ||
          offset + width > axes[axis].upper) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] constexpr bool is_zero(int dims = 3) const noexcept {
    for (int axis = 0; axis < dims && axis < 3; ++axis) {
      auto const &range = axes[static_cast<std::size_t>(axis)];
      if (range.lower != 0 || range.upper != 0) {
        return false;
      }
    }
    return true;
  }

  constexpr bool operator==(Stencil const &) const noexcept = default;
};

} // namespace pyquokka
