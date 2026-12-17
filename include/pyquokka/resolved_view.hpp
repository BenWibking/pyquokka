#pragma once

#include <AMReX.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_REAL.H>

#include <pyquokka/contracts.hpp>
#include <pyquokka/source/v1/quantity.hpp>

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

// Concrete typed views over resolved AMReX arrays. Structural checks (view
// validity, component count, axis) run once at view construction rather than
// inside physics callbacks.
template <typename QuantityT> class CellReadView {
public:
  using quantity_type = QuantityT;

  explicit CellReadView(RealCellReadView const &view)
      : region_(view.region()), array_(view.array()) {
    if (!view.ok() || view.components() != QuantityT::components) {
      amrex::Abort("invalid typed CellReadView binding");
    }
  }

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  [[nodiscard]] amrex::Box valid_box(int ghost_cells) const noexcept {
    return amrex::grow(region_, -ghost_cells);
  }

  [[nodiscard]] amrex::Box
  valid_box(amrex::IntVect const &ghost_axes) const noexcept {
    return amrex::grow(region_, -ghost_axes);
  }

  [[nodiscard]] amrex::Box valid_box(Stencil const &stencil) const noexcept {
    auto const widths = stencil.ghost_axes(AMREX_SPACEDIM);
    return amrex::grow(
        region_, -amrex::IntVect(AMREX_D_DECL(widths[0], widths[1], widths[2])));
  }

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  at(int i, int j, int k) const noexcept {
    if constexpr (QuantityT::components == 1) {
      return QuantityAccess::make<QuantityT>(array_(i, j, k, 0));
    } else {
      amrex::GpuArray<amrex::Real, QuantityT::components> values{};
      for (int c = 0; c < QuantityT::components; ++c) {
        values[c] = array_(i, j, k, c);
      }
      return QuantityAccess::make<QuantityT>(values);
    }
  }

private:
  amrex::Box region_;
  amrex::Array4<amrex::Real const> array_;
};

template <typename FluxT, Axis A> class FaceFluxView {
public:
  using flux_type = FluxT;
  static constexpr Axis axis = A;

  explicit FaceFluxView(RealFaceFluxView const &view)
      : region_(view.region()), array_(view.array()) {
    if (!view.ok() || view.components() != FluxT::components ||
        view.direction() != static_cast<int>(A)) {
      amrex::Abort("invalid typed FaceFluxView binding");
    }
  }

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
  store(int i, int j, int k, FluxT const &flux) const noexcept {
    if constexpr (FluxT::components == 1) {
      array_(i, j, k, 0) = flux.raw();
    } else {
      auto const &values = flux.raw();
      for (int c = 0; c < FluxT::components; ++c) {
        array_(i, j, k, c) = values[c];
      }
    }
  }

private:
  amrex::Box region_;
  amrex::Array4<amrex::Real> array_;
};

template <typename QuantityT> class DirectionalFluxView {
public:
  using quantity_type = QuantityT;
  using flux_type = FluxOf<QuantityT>;

#if AMREX_SPACEDIM == 1
  explicit DirectionalFluxView(FaceFluxView<flux_type, Axis::x> x) noexcept
      : x_(x) {}
#elif AMREX_SPACEDIM == 2
  DirectionalFluxView(FaceFluxView<flux_type, Axis::x> x,
                      FaceFluxView<flux_type, Axis::y> y) noexcept
      : x_(x), y_(y) {}
#elif AMREX_SPACEDIM == 3
  DirectionalFluxView(FaceFluxView<flux_type, Axis::x> x,
                      FaceFluxView<flux_type, Axis::y> y,
                      FaceFluxView<flux_type, Axis::z> z) noexcept
      : x_(x), y_(y), z_(z) {}
#endif

  template <Axis A>
  [[nodiscard]] FaceFluxView<flux_type, A> const &axis() const noexcept {
    if constexpr (A == Axis::x) {
      return x_;
    }
#if AMREX_SPACEDIM >= 2
    else if constexpr (A == Axis::y) {
      return y_;
    }
#endif
#if AMREX_SPACEDIM >= 3
    else if constexpr (A == Axis::z) {
      return z_;
    }
#endif
  }

private:
  FaceFluxView<flux_type, Axis::x> x_;
#if AMREX_SPACEDIM >= 2
  FaceFluxView<flux_type, Axis::y> y_;
#endif
#if AMREX_SPACEDIM >= 3
  FaceFluxView<flux_type, Axis::z> z_;
#endif
};

template <typename RateT> class CellRateView {
public:
  using rate_type = RateT;

  explicit CellRateView(RealCellWriteView const &view)
      : region_(view.region()), array_(view.array()) {
    if (!view.ok() || view.components() != RateT::components) {
      amrex::Abort("invalid typed CellRateView binding");
    }
  }

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
  store(int i, int j, int k, RateT const &rate) const noexcept {
    if constexpr (RateT::components == 1) {
      array_(i, j, k, 0) = rate.raw();
    } else {
      auto const &values = rate.raw();
      for (int c = 0; c < RateT::components; ++c) {
        array_(i, j, k, c) = values[c];
      }
    }
  }

private:
  amrex::Box region_;
  amrex::Array4<amrex::Real> array_;
};

} // namespace pyquokka
