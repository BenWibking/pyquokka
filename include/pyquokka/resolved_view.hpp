#pragma once

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_REAL.H>

#include <pyquokka/contracts.hpp>

#include <type_traits>
#include <utility>

namespace pyquokka {

template <typename T, Centering centering, AccessMode access>
class ResolvedView {
public:
  static_assert(!std::is_pointer_v<T>);
  static_assert(access != AccessMode::read || std::is_const_v<T>);
  static_assert(access == AccessMode::read || !std::is_const_v<T>);

  using value_type = T;
  static constexpr Centering data_centering = centering;
  static constexpr AccessMode access_mode = access;

  ResolvedView(amrex::Box region, amrex::Array4<T> array,
               int components = 1, int direction = -1) noexcept
      : region_(std::move(region)), array_(array), components_(components),
        direction_(direction) {}

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  [[nodiscard]] amrex::Array4<T> const &array() const noexcept {
    return array_;
  }

  [[nodiscard]] int components() const noexcept { return components_; }

  [[nodiscard]] int direction() const noexcept { return direction_; }

  [[nodiscard]] bool ok() const noexcept {
    if (!region_.ok() || !array_.ok() || components_ <= 0 ||
        array_.nComp() < components_ || !array_.contains(region_.smallEnd()) ||
        !array_.contains(region_.bigEnd())) {
      return false;
    }
    if constexpr (centering == Centering::cell) {
      return region_.cellCentered() && direction_ == -1;
    } else {
      if (direction_ < 0 || direction_ >= AMREX_SPACEDIM ||
          !region_.ixType().nodeCentered(direction_)) {
        return false;
      }
      for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
        if (axis != direction_ && !region_.ixType().cellCentered(axis)) {
          return false;
        }
      }
      return true;
    }
  }

private:
  amrex::Box region_;
  amrex::Array4<T> array_;
  int components_ = 1;
  int direction_ = -1;
};

using RealCellReadView =
    ResolvedView<amrex::Real const, Centering::cell, AccessMode::read>;
using RealCellWriteView =
    ResolvedView<amrex::Real, Centering::cell, AccessMode::create>;
using RealFaceFluxView =
    ResolvedView<amrex::Real, Centering::face, AccessMode::contribute>;
using CellMaskReadView =
    ResolvedView<int const, Centering::cell, AccessMode::read>;

} // namespace pyquokka
