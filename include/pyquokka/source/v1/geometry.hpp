// ABOUTME: Typed cell index, physical coordinate, and owning box/geometry wrappers.
// ABOUTME: Separates local box offsets, level-global cell indices, and physical points.
#pragma once

#include <AMReX.H>
#include <AMReX_Array.H>
#include <AMReX_Box.H>
#include <AMReX_Geometry.H>
#include <AMReX_IntVect.H>
#include <AMReX_REAL.H>

#include <type_traits>

namespace pyquokka {

struct GlobalCellIndex {
  amrex::IntVect value{};

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int
  operator[](int axis) const noexcept {
    return value[axis];
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
  operator==(GlobalCellIndex const &other) const noexcept {
    return value == other.value;
  }
};

struct LocalCellIndex {
  amrex::IntVect value{};

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int
  operator[](int axis) const noexcept {
    return value[axis];
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
  operator==(LocalCellIndex const &other) const noexcept {
    return value == other.value;
  }
};

struct PhysicalPoint {
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> coords{};

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr amrex::Real
  operator[](int axis) const noexcept {
    return coords[axis];
  }
};

class BoxCoordinates {
public:
  explicit BoxCoordinates(amrex::Box box) noexcept : box_(box) {}

  [[nodiscard]] amrex::Box const &box() const noexcept { return box_; }

  [[nodiscard]] LocalCellIndex to_local(GlobalCellIndex global) const {
    if (!box_.contains(global.value)) {
      amrex::Abort("GlobalCellIndex is outside owning BoxCoordinates");
    }
    return LocalCellIndex{global.value - box_.smallEnd()};
  }

  [[nodiscard]] GlobalCellIndex to_global(LocalCellIndex local) const {
    GlobalCellIndex const global{box_.smallEnd() + local.value};
    if (!box_.contains(global.value)) {
      amrex::Abort("LocalCellIndex is outside owning BoxCoordinates");
    }
    return global;
  }

private:
  amrex::Box box_;
};

class LevelGeometry {
public:
  explicit LevelGeometry(amrex::Geometry const &geometry) noexcept
      : lower_(geometry.ProbLoArray()), dx_(geometry.CellSizeArray()) {}

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE PhysicalPoint
  cell_center(GlobalCellIndex global) const noexcept {
    PhysicalPoint point{};
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      point.coords[axis] =
          lower_[axis] +
          (static_cast<amrex::Real>(global.value[axis]) + 0.5) * dx_[axis];
    }
    return point;
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  cell_volume() const noexcept {
    amrex::Real volume = 1.0;
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      volume *= dx_[axis];
    }
    return volume;
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::GpuArray<
      amrex::Real, AMREX_SPACEDIM> const &
  dx() const noexcept {
    return dx_;
  }

private:
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> lower_{};
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx_{};
};

static_assert(!std::is_same_v<GlobalCellIndex, LocalCellIndex>);
static_assert(!std::is_convertible_v<GlobalCellIndex, LocalCellIndex>);
static_assert(!std::is_convertible_v<LocalCellIndex, GlobalCellIndex>);

} // namespace pyquokka
