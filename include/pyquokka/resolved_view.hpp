#pragma once

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_REAL.H>

#include <pyquokka/contracts.hpp>

#include <type_traits>
#include <utility>

namespace pyquokka {

template <typename T, Centering centering, AccessMode access>
class ResolvedView1D {
public:
  static_assert(!std::is_pointer_v<T>);
  static_assert(access != AccessMode::read || std::is_const_v<T>);
  static_assert(access == AccessMode::read || !std::is_const_v<T>);

  using value_type = T;
  static constexpr Centering data_centering = centering;
  static constexpr AccessMode access_mode = access;

  ResolvedView1D(amrex::Box region, amrex::Array4<T> array,
                 int components = 1) noexcept
      : region_(std::move(region)), array_(array), components_(components) {}

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  [[nodiscard]] amrex::Array4<T> const &array() const noexcept {
    return array_;
  }

  [[nodiscard]] int components() const noexcept { return components_; }

  [[nodiscard]] bool ok() const noexcept {
    if (!region_.ok() || !array_.ok() || components_ <= 0 ||
        array_.nComp() < components_ || !array_.contains(region_.smallEnd()) ||
        !array_.contains(region_.bigEnd())) {
      return false;
    }
    if constexpr (centering == Centering::cell) {
      return region_.cellCentered();
    } else {
      return region_.ixType().nodeCentered(0);
    }
  }

private:
  amrex::Box region_;
  amrex::Array4<T> array_;
  int components_ = 1;
};

using RealCellReadView1D =
    ResolvedView1D<amrex::Real const, Centering::cell, AccessMode::read>;
using RealCellWriteView1D =
    ResolvedView1D<amrex::Real, Centering::cell, AccessMode::create>;
using RealFaceFluxView1D =
    ResolvedView1D<amrex::Real, Centering::face, AccessMode::contribute>;
using CellMaskReadView1D =
    ResolvedView1D<int const, Centering::cell, AccessMode::read>;

} // namespace pyquokka
